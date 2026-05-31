"""
FastAPI gateway for the LLM Analytics Engine.
Endpoints: query, feedback, schema-refresh, health.
"""

import os
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from query_engine.text_to_sql import TextToSQLEngine, QueryResult


app = FastAPI(
    title="LLM Analytics Engine",
    description="Natural language analytics over Snowflake data warehouse",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

security = HTTPBearer()


class QueryRequest(BaseModel):
    question: str
    max_rows: int = 1000

    class Config:
        json_schema_extra = {
            "example": {"question": "What is total revenue by country last 30 days?"}
        }


class QueryResponse(BaseModel):
    query_id: str
    question: str
    sql: str
    rows: list[dict]
    total_rows: int
    exec_time_ms: int
    explanation: str


class FeedbackRequest(BaseModel):
    query_id: str
    rating: int  # 1=thumbs up, -1=thumbs down
    comment: str = ""


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    token = credentials.credentials
    # In production: validate JWT, extract user_id + allowed_schemas from claims
    return {"user_id": "demo_user", "allowed_schemas": ["finance", "product", "risk"]}


@app.post("/query", response_model=QueryResponse)
async def run_query(
    request: QueryRequest,
    user: dict = Depends(get_current_user),
    background_tasks: BackgroundTasks = BackgroundTasks(),
) -> QueryResponse:
    if len(request.question.strip()) < 5:
        raise HTTPException(status_code=400, detail="Question too short")

    try:
        engine = TextToSQLEngine(
            user_id=user["user_id"],
            allowed_schemas=user["allowed_schemas"],
        )
        result: QueryResult = engine.run(request.question)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return QueryResponse(
        query_id=result.query_id,
        question=result.question,
        sql=result.sql,
        rows=result.rows[:request.max_rows],
        total_rows=result.total_rows,
        exec_time_ms=result.exec_time_ms,
        explanation=result.explanation,
    )


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest, user: dict = Depends(get_current_user)):
    import psycopg2
    conn = psycopg2.connect(os.environ["PGVECTOR_CONNECTION_STRING"])
    cur = conn.cursor()
    cur.execute(
        "UPDATE query_history SET user_rating = %s WHERE query_id = %s AND user_id = %s",
        (request.rating, request.query_id, user["user_id"]),
    )
    conn.commit()
    conn.close()
    return {"status": "feedback recorded", "query_id": request.query_id}


@app.post("/schema/refresh")
async def refresh_schema(
    schemas: list[str] = ["finance", "product", "risk"],
    user: dict = Depends(get_current_user),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    from schema_indexer.index_schema import main as index_main
    background_tasks.add_task(index_main, schemas)
    return {"status": "schema indexing started in background", "schemas": schemas}


@app.get("/health")
async def health():
    return {"status": "healthy", "version": "1.0.0"}
