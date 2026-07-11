from typing import List

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag.retry import retry_with_backoff
from rag.settings import Settings


def get_embeddings_client(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.google_api_key
    )


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def embed_texts(client, texts: List[str]) -> List[List[float]]:
    return client.embed_documents(texts)


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def embed_query(client, text: str) -> List[float]:
    return client.embed_query(text)
