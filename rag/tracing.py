from typing import Dict, List

from rag.compression import CompressionResult
from rag.vector_store import VectorMatch


def build_trace(
    hybrid_results: List[VectorMatch],
    reranked_results: List,
    compression: CompressionResult,
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int,
    final_answer: str,
) -> Dict:
    return {
        "hybrid_results": [
            {"id": m.id, "chunk": m.text, "page": m.page, "score": m.score}
            for m in hybrid_results
        ],
        "rerank_results": [
            {"id": m.id, "chunk": m.text, "page": m.page, "rerank_score": m.rerank_score}
            for m in reranked_results
        ],
        "compression": {
            "threshold": compression.threshold,
            "kept": [
                {"id": m.id, "chunk": m.text, "similarity": sim}
                for m, sim in zip(compression.kept, compression.kept_similarities)
            ],
            "dropped": [
                {"id": m.id, "chunk": m.text, "similarity": sim}
                for m, sim in zip(compression.dropped, compression.dropped_similarities)
            ],
        },
        "tokens": {
            "embedding_tokens": embedding_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        "final_answer": final_answer,
    }
