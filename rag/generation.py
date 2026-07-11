from dataclasses import dataclass
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI

from rag.reranking import RerankedMatch
from rag.retry import NonRetryableError, retry_with_backoff
from rag.settings import Settings


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    prompt_tokens: int
    completion_tokens: int


class QuotaExceededError(NonRetryableError):
    pass


def get_llm_client(settings: Settings) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.generation_model, google_api_key=settings.google_api_key
    )


def build_prompt(question: str, context_chunks: List[RerankedMatch], max_context_chars: int) -> str:
    context_parts: List[str] = []
    total = 0
    for chunk in context_chunks:
        piece = f"[page {chunk.page}] {chunk.text}"
        if total + len(piece) > max_context_chars:
            break
        context_parts.append(piece)
        total += len(piece)
    context = "\n\n".join(context_parts)
    return (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


@retry_with_backoff(retryable_exceptions=(ConnectionError, TimeoutError))
def generate_answer(client, prompt: str) -> GenerationResult:
    try:
        response = client.invoke(prompt)
    except Exception as exc:
        message = str(exc).lower()
        if "429" in message or "quota" in message or "rate limit" in message:
            raise QuotaExceededError(str(exc)) from exc
        raise

    usage = getattr(response, "usage_metadata", None) or {}
    return GenerationResult(
        answer=response.content,
        prompt_tokens=usage.get("input_tokens", 0),
        completion_tokens=usage.get("output_tokens", 0),
    )
