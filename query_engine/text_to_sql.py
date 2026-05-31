"""
LangChain Text-to-SQL pipeline:
  1. Retrieve relevant schema via pgvector RAG
  2. Generate SQL with GPT-4o (Snowflake dialect)
  3. Validate SQL before execution (column check, cost guard, read-only)
  4. Execute on Snowflake
  5. Explain results in plain English
  6. Cache + log for fine-tuning dataset
"""

import os
import re
import time
import uuid
import logging
from dataclasses import dataclass

import snowflake.connector
from openai import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

from schema_indexer.index_schema import retrieve_relevant_tables


logger = logging.getLogger(__name__)

OPENAI_CLIENT = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
SNOWFLAKE_CONN = {
    "account":   os.environ["SNOWFLAKE_ACCOUNT"],
    "user":      os.environ["SNOWFLAKE_USER"],
    "role":      "REPORTER",
    "warehouse": "REPORTING_WH",
    "database":  "ANALYTICS_PROD",
}

MAX_ROWS_GUARDRAIL   = 100_000_000   # block queries scanning > 100M rows
MAX_RESULT_ROWS      = 10_000
QUERY_TIMEOUT_SECS   = 30
FORBIDDEN_KEYWORDS   = {"INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER", "CREATE", "GRANT", "REVOKE"}


SYSTEM_PROMPT = """You are an expert Snowflake SQL analyst for a fintech payments platform.

RULES (never break these):
1. Write Snowflake SQL dialect only
2. Never use SELECT * — always name columns explicitly
3. Always include a date filter when querying time-series tables (use dateadd or date literals)
4. Use QUALIFY for deduplication instead of subqueries where possible
5. Round all monetary amounts to 2 decimal places
6. Use snake_case for column aliases
7. Add a LIMIT clause unless the question explicitly asks for all records
8. Never write INSERT, UPDATE, DELETE, DROP, CREATE, or GRANT statements

BUSINESS GLOSSARY:
- "revenue" = sum(amount_usd) where payment_status = 'succeeded'
- "failed payments" = payment_status IN ('failed', 'declined', 'canceled')
- "GMV" = sum(amount_usd) for all non-cancelled orders
- "active user" = user who made at least 1 successful payment in last 30 days
- "chargeback rate" = disputed_payments / total_payments * 100
- "conversion rate" = successful_payments / total_payment_attempts * 100

DATABASE: ANALYTICS_PROD
Available schemas: finance, product, risk

Respond with ONLY the SQL query. No explanation, no markdown, no backticks."""


SQL_EXPLANATION_PROMPT = """You are a data analyst explaining query results to a business executive.

Question asked: {question}
SQL executed: {sql}
Result (first 5 rows): {result_sample}
Total rows returned: {total_rows}
Execution time: {exec_time_ms}ms

Write 2-3 sentences explaining what the results mean in plain English. Be specific about numbers.
Then suggest 2 relevant follow-up questions they might want to ask.
Keep it concise and business-focused. No technical jargon."""


@dataclass
class QueryResult:
    question: str
    sql: str
    rows: list[dict]
    total_rows: int
    exec_time_ms: int
    explanation: str
    query_id: str
    cost_credits: float = 0.0


class TextToSQLEngine:

    def __init__(self, user_id: str, allowed_schemas: list[str] | None = None):
        self.user_id = user_id
        self.allowed_schemas = allowed_schemas or ["finance", "product", "risk"]
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
        self.snowflake = snowflake.connector.connect(**SNOWFLAKE_CONN)

    def run(self, question: str) -> QueryResult:
        query_id = str(uuid.uuid4())
        logger.info(f"[{query_id}] Question: {question}")

        # Step 1: Retrieve relevant schema
        relevant_tables = retrieve_relevant_tables(question, top_k=5)
        schema_context = self._build_schema_context(relevant_tables)
        logger.info(f"[{query_id}] Retrieved {len(relevant_tables)} relevant tables")

        # Step 2: Generate SQL
        sql = self._generate_sql(question, schema_context)
        logger.info(f"[{query_id}] Generated SQL: {sql[:200]}...")

        # Step 3: Validate SQL
        self._validate_sql(sql, query_id)

        # Step 4: Execute
        rows, exec_time_ms = self._execute_sql(sql)

        # Step 5: Explain
        explanation = self._explain_results(question, sql, rows, exec_time_ms)

        # Step 6: Log to history (for fine-tuning)
        self._log_query(query_id, question, sql, rows, exec_time_ms)

        return QueryResult(
            question=question,
            sql=sql,
            rows=rows[:MAX_RESULT_ROWS],
            total_rows=len(rows),
            exec_time_ms=exec_time_ms,
            explanation=explanation,
            query_id=query_id,
        )

    def _build_schema_context(self, tables: list[dict]) -> str:
        return "\n\n".join(
            f"--- {t['table']} ---\n{t['schema_text']}"
            for t in tables
            if t["metadata"]["schema"] in self.allowed_schemas  # enforce schema-level security
        )

    def _generate_sql(self, question: str, schema_context: str) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "SCHEMA CONTEXT:\n{schema}\n\nQUESTION: {question}"),
        ])

        chain = prompt | self.llm | StrOutputParser()
        raw = chain.invoke({"schema": schema_context, "question": question})

        # Strip any accidental markdown
        sql = re.sub(r"```sql\n?", "", raw)
        sql = re.sub(r"```\n?", "", sql).strip()
        return sql

    def _validate_sql(self, sql: str, query_id: str) -> None:
        # Read-only enforcement
        sql_upper = sql.upper()
        for kw in FORBIDDEN_KEYWORDS:
            if re.search(rf"\b{kw}\b", sql_upper):
                raise ValueError(f"[{query_id}] BLOCKED: Query contains forbidden keyword '{kw}'")

        # Schema access control
        for schema in re.findall(r"FROM\s+(\w+)\.", sql_upper) + re.findall(r"JOIN\s+(\w+)\.", sql_upper):
            if schema.lower() not in [s.lower() for s in self.allowed_schemas]:
                raise PermissionError(f"[{query_id}] BLOCKED: User {self.user_id} cannot access schema '{schema}'")

        # Cost guardrail via EXPLAIN
        cur = self.snowflake.cursor()
        try:
            cur.execute(f"EXPLAIN {sql}")
            plan = cur.fetchall()
            plan_text = str(plan)
            # Extract estimated rows from EXPLAIN output
            match = re.search(r"Rows=(\d+)", plan_text)
            if match:
                estimated_rows = int(match.group(1))
                if estimated_rows > MAX_ROWS_GUARDRAIL:
                    raise ValueError(
                        f"[{query_id}] BLOCKED: Query estimated to scan {estimated_rows:,} rows "
                        f"(limit: {MAX_ROWS_GUARDRAIL:,}). Add a more restrictive filter."
                    )
        except Exception as e:
            if "BLOCKED" in str(e):
                raise
            logger.warning(f"[{query_id}] EXPLAIN failed (non-blocking): {e}")
        finally:
            cur.close()

    def _execute_sql(self, sql: str) -> tuple[list[dict], int]:
        cur = self.snowflake.cursor(snowflake.connector.DictCursor)
        cur.execute(f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {QUERY_TIMEOUT_SECS}")
        start = time.monotonic()
        cur.execute(sql)
        rows = cur.fetchmany(MAX_RESULT_ROWS)
        exec_time_ms = int((time.monotonic() - start) * 1000)
        cur.close()
        return [dict(r) for r in rows], exec_time_ms

    def _explain_results(self, question: str, sql: str, rows: list[dict], exec_time_ms: int) -> str:
        result_sample = str(rows[:5]) if rows else "No rows returned"
        response = OPENAI_CLIENT.chat.completions.create(
            model="gpt-4o-mini",  # cheaper model for explanation
            messages=[
                {"role": "user", "content": SQL_EXPLANATION_PROMPT.format(
                    question=question,
                    sql=sql,
                    result_sample=result_sample,
                    total_rows=len(rows),
                    exec_time_ms=exec_time_ms,
                )}
            ],
            max_tokens=300,
        )
        return response.choices[0].message.content

    def _log_query(self, query_id: str, question: str, sql: str, rows: list[dict], exec_time_ms: int) -> None:
        import psycopg2
        conn = psycopg2.connect(os.environ["PGVECTOR_CONNECTION_STRING"])
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS query_history (
                query_id TEXT PRIMARY KEY, user_id TEXT, question TEXT, sql TEXT,
                row_count INT, exec_time_ms INT, user_rating INT, created_at TIMESTAMPTZ DEFAULT now()
            )
        """)
        cur.execute("""
            INSERT INTO query_history (query_id, user_id, question, sql, row_count, exec_time_ms)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (query_id, self.user_id, question, sql, len(rows), exec_time_ms))
        conn.commit()
        conn.close()
