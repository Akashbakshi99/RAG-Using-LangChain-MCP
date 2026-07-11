from dataclasses import dataclass
from typing import Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from rag.retry import retry_with_backoff
from rag.settings import Settings


@dataclass(frozen=True)
class VectorMatch:
    id: str
    text: str
    page: int
    score: float
    values: Optional[List[float]] = None


def get_pinecone_index(settings: Settings, dimension: int):
    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = [idx["name"] for idx in pc.list_indexes()]
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=dimension,
            metric="dotproduct",  # required for sparse/hybrid vectors
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(settings.pinecone_index_name)


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def upsert_hybrid(index, ids, dense, sparse, texts, pages, doc_ids) -> None:
    payload = [
        {
            "id": cid,
            "values": vec,
            "sparse_values": sv,
            "metadata": {"text": text, "page": page, "doc_id": did},
        }
        for cid, vec, sv, text, page, did in zip(ids, dense, sparse, texts, pages, doc_ids)
    ]
    index.upsert(vectors=payload)


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def hybrid_query(index, dense, sparse, top_k, include_values: bool = False) -> List[VectorMatch]:
    result = index.query(
        vector=dense,
        sparse_vector=sparse,
        top_k=top_k,
        include_metadata=True,
        include_values=include_values,
    )
    matches = []
    for match in result["matches"]:
        meta = match["metadata"]
        matches.append(
            VectorMatch(
                id=match["id"],
                text=meta["text"],
                page=meta["page"],
                score=match["score"],
                values=match.get("values") or None,
            )
        )
    return matches


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def fetch_vectors(index, ids: List[str]) -> Dict[str, List[float]]:
    result = index.fetch(ids=ids)
    return {vid: vec["values"] for vid, vec in result["vectors"].items()}


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def fetch_all(index, ids: List[str]) -> Dict[str, dict]:
    result = index.fetch(ids=ids)
    return {
        vid: {"values": vec["values"], "metadata": vec.get("metadata", {})}
        for vid, vec in result["vectors"].items()
    }


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def delete_by_doc(index, doc_id: str) -> int:
    # Serverless Pinecone does not support metadata-filtered delete; list IDs by
    # the doc's prefix and delete them explicitly.
    ids: List[str] = []
    for page in index.list(prefix=f"{doc_id}-"):
        ids.extend(page)
    if ids:
        index.delete(ids=ids)
    return len(ids)
