import logging
import uuid
from dataclasses import dataclass
from typing import Dict, List

from pinecone_text.hybrid import hybrid_convex_scale

from rag.compression import compress_by_similarity
from rag.embeddings import embed_query, get_embeddings_client
from rag.generation import build_prompt, generate_answer, get_llm_client
from rag.reranking import RerankedMatch, rerank_documents
from rag.settings import Settings
from rag.sparse import encode_query, load_encoder
from rag.tracing import build_trace
from rag.vector_store import fetch_vectors, get_pinecone_index, hybrid_query

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryResult:
    answer: str
    sources: List[Dict]
    trace: Dict


def count_tokens(text: str) -> int:
    # Rough local token estimate for the trace's observability metric only. We
    # deliberately avoid ChatGoogleGenerativeAI.get_num_tokens here: it makes a
    # blocking Gemini count_tokens API call, which would add a network round-trip
    # and quota cost to every query just to populate a trace field.
    return len(text.split())


class RagPipeline:
    def __init__(self, settings: Settings, index, embeddings_client, llm_client, sparse_encoder):
        self.settings = settings
        self.index = index
        self.embeddings_client = embeddings_client
        self.llm_client = llm_client
        self.sparse_encoder = sparse_encoder

    def query(self, question: str) -> QueryResult:
        request_id = str(uuid.uuid4())
        log = logging.LoggerAdapter(logger, {"request_id": request_id})
        log.info("query started: %s", question)

        dense = embed_query(self.embeddings_client, question)
        sparse = encode_query(self.sparse_encoder, question)
        scaled_dense, scaled_sparse = hybrid_convex_scale(dense, sparse, alpha=self.settings.hybrid_alpha)
        embedding_tokens = count_tokens(question)

        hybrid_results = hybrid_query(
            self.index, scaled_dense, scaled_sparse,
            top_k=self.settings.hybrid_top_k, include_values=True,
        )
        log.info("hybrid hits=%d", len(hybrid_results))

        try:
            reranked_results = rerank_documents(
                question, hybrid_results,
                model=self.settings.reranker_model,
                api_key=self.settings.jina_api_key,
                top_n=self.settings.rerank_top_k,
            )
            # Use the reranker's sharp relevance scores to drop chunks it judged
            # irrelevant, instead of letting the weaker cosine filter decide alone.
            relevant = [
                m for m in reranked_results
                if m.rerank_score >= self.settings.rerank_score_threshold
            ]
        except Exception as exc:
            # Fail soft: a reranker outage must not take the whole query down.
            # Fall back to Pinecone's hybrid order; its scores aren't comparable
            # to rerank scores, so skip the threshold cutoff.
            log.warning("reranker unavailable, falling back to hybrid order: %s", exc)
            reranked_results = [
                RerankedMatch(id=m.id, text=m.text, page=m.page, rerank_score=m.score)
                for m in hybrid_results[: self.settings.rerank_top_k]
            ]
            relevant = reranked_results
        log.info("reranked to %d, %d above threshold", len(reranked_results), len(relevant))

        chunk_embeddings: Dict[str, List[float]] = {
            m.id: m.values for m in hybrid_results if m.values is not None
        }
        missing = [m.id for m in relevant if m.id not in chunk_embeddings]
        if missing:
            chunk_embeddings.update(fetch_vectors(self.index, missing))

        compression = compress_by_similarity(
            dense, relevant, chunk_embeddings, self.settings.compression_similarity_threshold
        )
        log.info("compression kept=%d dropped=%d", len(compression.kept), len(compression.dropped))

        if not compression.kept:
            answer = "The document does not contain information to answer this question."
            trace = build_trace(hybrid_results, reranked_results, compression, 0, 0, embedding_tokens, answer)
            return QueryResult(answer=answer, sources=[], trace=trace)

        prompt = build_prompt(question, compression.kept, self.settings.max_context_chars)
        generation = generate_answer(self.llm_client, prompt)

        sources = [
            {"id": m.id, "page": m.page, "chunk": m.text, "score": sim}
            for m, sim in zip(compression.kept, compression.kept_similarities)
        ]
        trace = build_trace(
            hybrid_results, reranked_results, compression,
            generation.prompt_tokens, generation.completion_tokens, embedding_tokens, generation.answer,
        )
        log.info("query completed, prompt_tokens=%d completion_tokens=%d",
                 generation.prompt_tokens, generation.completion_tokens)
        return QueryResult(answer=generation.answer, sources=sources, trace=trace)


def build_pipeline(settings: Settings) -> RagPipeline:
    embeddings_client = get_embeddings_client(settings)
    index = get_pinecone_index(settings, dimension=settings.dense_dim)
    llm_client = get_llm_client(settings)
    sparse_encoder = load_encoder(settings.bm25_params_path)
    return RagPipeline(settings, index, embeddings_client, llm_client, sparse_encoder)
