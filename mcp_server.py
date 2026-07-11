import logging
from typing import Dict, List, Optional

from fastmcp import FastMCP
from pydantic import BaseModel

from rag.logging_config import configure_logging
from rag.pipeline import RagPipeline, build_pipeline
from rag.retry import NonRetryableError
from rag.settings import get_settings

configure_logging()
logger = logging.getLogger(__name__)

# Fail fast: validate required settings at process startup, not on first request.
get_settings()

mcp = FastMCP("rag-pipeline")

_pipeline: Optional[RagPipeline] = None


class QueryDocumentsResult(BaseModel):
    answer: str
    sources: List[Dict]
    trace: Dict


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline(get_settings())
    return _pipeline


def answer_question(question: str) -> QueryDocumentsResult:
    if not question.strip():
        raise ValueError("question must not be empty")
    try:
        result = get_pipeline().query(question)
    except NonRetryableError as exc:
        raise RuntimeError(f"upstream quota exceeded: {exc}") from exc
    return QueryDocumentsResult(answer=result.answer, sources=result.sources, trace=result.trace)


@mcp.tool()
def query_documents(question: str) -> QueryDocumentsResult:
    """Answer a question using the ingested document via hybrid retrieval RAG."""
    return answer_question(question)


# if __name__ == "__main__":
#     mcp.run()
if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000, path="/mcp")