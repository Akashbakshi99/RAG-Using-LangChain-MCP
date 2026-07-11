from dataclasses import dataclass
from typing import List, Sequence

import httpx

from rag.retry import retry_with_backoff

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


@dataclass(frozen=True)
class RerankedMatch:
    id: str
    text: str
    page: int
    rerank_score: float


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError, httpx.TransportError))
def rerank_documents(
    query: str,
    matches: Sequence,
    model: str,
    api_key: str,
    top_n: int,
) -> List[RerankedMatch]:
    """Reorder ``matches`` by true query relevance using Jina's cross-encoder
    reranker, keeping the top ``top_n``. ``matches`` is any sequence of objects
    exposing ``id``, ``text`` and ``page`` (e.g. VectorMatch)."""
    if not matches:
        return []

    documents = [m.text for m in matches]
    response = httpx.post(
        JINA_RERANK_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "query": query, "top_n": top_n, "documents": documents},
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()["results"]

    reranked: List[RerankedMatch] = []
    for item in results:
        source = matches[item["index"]]
        reranked.append(
            RerankedMatch(
                id=source.id,
                text=source.text,
                page=source.page,
                rerank_score=item["relevance_score"],
            )
        )
    return reranked
