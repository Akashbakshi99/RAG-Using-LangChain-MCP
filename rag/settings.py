from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    google_api_key: str
    pinecone_api_key: str
    pinecone_index_name: str = "rag-hybrid"
    api_key: str
    jina_api_key: str

    embedding_model: str = "models/gemini-embedding-001"
    generation_model: str = "gemini-flash-lite-latest"
    reranker_model: str = "jina-reranker-v2-base-multilingual"

    chunk_size: int = 500
    chunk_overlap: int = 100

    # Hybrid retrieval (dense + BM25 sparse, fused by Pinecone)
    dense_dim: int = 3072              # gemini-embedding-001 output dim (matches legacy `demo`)
    hybrid_alpha: float = 0.5          # 1.0 = dense only, 0.0 = sparse only
    hybrid_top_k: int = 10             # candidates fed to the reranker
    bm25_params_path: str = "bm25_params.json"
    embeddings_cache_path: str = "embeddings_cache.jsonl"
    data_dir: str = "data"

    rerank_top_k: int = 5
    rerank_score_threshold: float = 0.2

    compression_similarity_threshold: float = 0.75
    max_context_chars: int = 6000

    request_timeout_seconds: float = 30
    rate_limit_per_minute: int = 60

    retry_attempts: int = 3
    retry_backoff_seconds: float = 1.0


@lru_cache
def get_settings() -> Settings:
    return Settings()

