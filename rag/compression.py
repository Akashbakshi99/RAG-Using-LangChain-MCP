import math
from dataclasses import dataclass
from typing import Dict, List

from rag.reranking import RerankedMatch


@dataclass(frozen=True)
class CompressionResult:
    kept: List[RerankedMatch]
    dropped: List[RerankedMatch]
    threshold: float
    kept_similarities: List[float]
    dropped_similarities: List[float]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compress_by_similarity(
    query_embedding: List[float],
    fused_results: List[RerankedMatch],
    chunk_embeddings: Dict[str, List[float]],
    threshold: float,
) -> CompressionResult:
    kept: List[RerankedMatch] = []
    dropped: List[RerankedMatch] = []
    kept_sims: List[float] = []
    dropped_sims: List[float] = []

    for match in fused_results:
        similarity = cosine_similarity(query_embedding, chunk_embeddings[match.id])
        if similarity >= threshold:
            kept.append(match)
            kept_sims.append(similarity)
        else:
            dropped.append(match)
            dropped_sims.append(similarity)

    return CompressionResult(
        kept=kept,
        dropped=dropped,
        threshold=threshold,
        kept_similarities=kept_sims,
        dropped_similarities=dropped_sims,
    )
