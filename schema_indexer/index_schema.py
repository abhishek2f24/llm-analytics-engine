"""
Schema indexer: crawls Snowflake information_schema, generates embeddings,
stores in pgvector for retrieval-augmented SQL generation.

Run: python index_schema.py --warehouse snowflake --database ANALYTICS_PROD
Re-run automatically on schema change (triggered by dbt CI or Airflow DAG).
"""

import os
import json
import hashlib
from dataclasses import dataclass, field
from typing import Generator

import snowflake.connector
import psycopg2
from openai import OpenAI


OPENAI_CLIENT    = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
EMBEDDING_MODEL  = "text-embedding-3-large"
EMBEDDING_DIM    = 3072
PGVECTOR_CONN    = os.environ["PGVECTOR_CONNECTION_STRING"]
SNOWFLAKE_CONN   = {
    "account":   os.environ["SNOWFLAKE_ACCOUNT"],
    "user":      os.environ["SNOWFLAKE_USER"],
    "role":      "REPORTER",
    "warehouse": "REPORTING_WH",
    "database":  os.environ.get("SNOWFLAKE_DATABASE", "ANALYTICS_PROD"),
}


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    is_nullable: bool
    comment: str = ""


@dataclass
class TableInfo:
    schema_name: str
    table_name: str
    row_count: int
    columns: list[ColumnInfo] = field(default_factory=list)
    comment: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}"

    def to_embedding_text(self) -> str:
        """
        Rich text representation for embedding.
        Includes column names, types, comments — maximises retrieval accuracy.
        """
        col_descriptions = "\n".join(
            f"  - {c.name} ({c.data_type}){': ' + c.comment if c.comment else ''}"
            for c in self.columns
        )
        return f"""
Table: {self.full_name}
Description: {self.comment or 'No description'}
Row count: ~{self.row_count:,}
Columns:
{col_descriptions}
        """.strip()

    def to_metadata(self) -> dict:
        return {
            "schema": self.schema_name,
            "table": self.table_name,
            "full_name": self.full_name,
            "row_count": self.row_count,
            "columns": [c.name for c in self.columns],
            "column_types": {c.name: c.data_type for c in self.columns},
        }

    def schema_hash(self) -> str:
        """Fingerprint for detecting schema changes."""
        sig = json.dumps(self.to_metadata(), sort_keys=True)
        return hashlib.sha256(sig.encode()).hexdigest()[:16]


def fetch_snowflake_schema(schemas: list[str]) -> Generator[TableInfo, None, None]:
    conn = snowflake.connector.connect(**SNOWFLAKE_CONN)
    cur = conn.cursor()

    schema_filter = ", ".join(f"'{s.upper()}'" for s in schemas)

    cur.execute(f"""
        select
            t.table_schema,
            t.table_name,
            t.comment,
            coalesce(t.row_count, 0) as row_count
        from information_schema.tables t
        where t.table_schema in ({schema_filter})
          and t.table_type = 'BASE TABLE'
        order by t.table_schema, t.table_name
    """)
    tables = cur.fetchall()

    for schema_name, table_name, comment, row_count in tables:
        cur.execute(f"""
            select column_name, data_type, is_nullable, comment
            from information_schema.columns
            where table_schema = '{schema_name}'
              and table_name = '{table_name}'
            order by ordinal_position
        """)
        columns = [
            ColumnInfo(name=row[0], data_type=row[1], is_nullable=row[2] == "YES", comment=row[3] or "")
            for row in cur.fetchall()
        ]

        yield TableInfo(
            schema_name=schema_name,
            table_name=table_name,
            comment=comment or "",
            row_count=int(row_count),
            columns=columns,
        )

    conn.close()


def embed_text(text: str) -> list[float]:
    response = OPENAI_CLIENT.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def upsert_to_pgvector(table: TableInfo, embedding: list[float]) -> None:
    conn = psycopg2.connect(PGVECTOR_CONN)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS schema_embeddings (
            id          SERIAL PRIMARY KEY,
            full_name   TEXT NOT NULL UNIQUE,
            schema_name TEXT NOT NULL,
            table_name  TEXT NOT NULL,
            content     TEXT NOT NULL,
            metadata    JSONB NOT NULL,
            schema_hash TEXT NOT NULL,
            embedding   vector(%s),
            indexed_at  TIMESTAMPTZ DEFAULT now()
        )
    """, (EMBEDDING_DIM,))

    cur.execute("""
        CREATE INDEX IF NOT EXISTS schema_embeddings_vector_idx
        ON schema_embeddings USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100)
    """)

    cur.execute("""
        INSERT INTO schema_embeddings (full_name, schema_name, table_name, content, metadata, schema_hash, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (full_name) DO UPDATE SET
            content     = EXCLUDED.content,
            metadata    = EXCLUDED.metadata,
            schema_hash = EXCLUDED.schema_hash,
            embedding   = EXCLUDED.embedding,
            indexed_at  = now()
        WHERE schema_embeddings.schema_hash != EXCLUDED.schema_hash
    """, (
        table.full_name,
        table.schema_name,
        table.table_name,
        table.to_embedding_text(),
        json.dumps(table.to_metadata()),
        table.schema_hash(),
        embedding,
    ))

    conn.commit()
    conn.close()


def retrieve_relevant_tables(question: str, top_k: int = 5) -> list[dict]:
    """
    Semantic search: embed the user's question, find most relevant tables.
    Called by the LangChain query pipeline before SQL generation.
    """
    question_embedding = embed_text(question)

    conn = psycopg2.connect(PGVECTOR_CONN)
    cur = conn.cursor()

    cur.execute("""
        SELECT full_name, content, metadata,
               1 - (embedding <=> %s::vector) AS similarity
        FROM schema_embeddings
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (question_embedding, question_embedding, top_k))

    results = [
        {"table": row[0], "schema_text": row[1], "metadata": row[2], "similarity": float(row[3])}
        for row in cur.fetchall()
    ]

    conn.close()
    return results


def main(schemas: list[str]):
    print(f"[Schema Indexer] Indexing schemas: {schemas}")
    indexed, skipped = 0, 0

    for table in fetch_snowflake_schema(schemas):
        content = table.to_embedding_text()
        embedding = embed_text(content)
        upsert_to_pgvector(table, embedding)
        indexed += 1
        print(f"[Schema Indexer] Indexed: {table.full_name} ({len(table.columns)} columns, ~{table.row_count:,} rows)")

    print(f"[Schema Indexer] Complete. Indexed: {indexed}, Skipped (unchanged): {skipped}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--database",  required=True)
    parser.add_argument("--schemas",   nargs="+", default=["finance", "product", "risk"])
    args = parser.parse_args()

    SNOWFLAKE_CONN["database"] = args.database
    main(args.schemas)
