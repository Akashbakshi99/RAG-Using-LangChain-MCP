import asyncio
import logging
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from rag.logging_config import configure_logging
from rag.pipeline import RagPipeline, build_pipeline
from rag.retry import NonRetryableError
from rag.settings import get_settings

configure_logging()
logger = logging.getLogger(__name__)

# Fail fast: validate required settings at process startup, not on first request.
get_settings()

app = FastAPI(title="RAG Pipeline API")

_pipeline: Optional[RagPipeline] = None


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    trace: Dict


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline(get_settings())
    return _pipeline


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    settings = get_settings()
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    _: None = Depends(require_api_key),
    pipeline: RagPipeline = Depends(get_pipeline),
) -> QueryResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    timeout = get_settings().request_timeout_seconds
    try:
        # pipeline.query does blocking network I/O (Pinecone, Jina, Gemini). Run it
        # in a worker thread so it never blocks the event loop, and cap it with a
        # timeout so a slow upstream returns 504 instead of hanging the client.
        # Note: the thread can't be cancelled, so on timeout it keeps running to
        # completion in the background — only the client is released.
        result = await asyncio.wait_for(
            run_in_threadpool(pipeline.query, request.question), timeout=timeout
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="query timed out") from exc
    except NonRetryableError as exc:
        raise HTTPException(status_code=503, detail=f"upstream quota exceeded: {exc}") from exc
    except Exception as exc:
        logger.exception("query failed")
        raise HTTPException(status_code=502, detail=f"upstream error: {exc}") from exc
    return QueryResponse(answer=result.answer, sources=result.sources, trace=result.trace)


@app.get("/health")
async def health(pipeline: RagPipeline = Depends(get_pipeline)) -> Dict[str, str]:
    try:
        await run_in_threadpool(pipeline.index.describe_index_stats)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"unhealthy: {exc}") from exc
    return {"status": "ok"}
