"""Simple interactive tester for the RAG pipeline.

Usage:
    python ask.py "your question here"     # one-shot: ask a single question
    python ask.py                          # interactive: keep asking questions

Requires real GOOGLE_API_KEY / PINECONE_API_KEY in .env and that you have
already run `python ingest.py` (so chunks.json + the Pinecone index exist).
"""
import sys

from rag.logging_config import configure_logging
from rag.pipeline import build_pipeline
from rag.retry import NonRetryableError
from rag.settings import get_settings


def ask(pipeline, question: str) -> None:
    try:
        result = pipeline.query(question)
    except NonRetryableError as exc:
        print(f"\n[quota/rate-limit hit] {exc}\n")
        return

    print(f"\nQ: {question}")
    print(f"A: {result.answer}")
    if result.sources:
        print("Sources:")
        for s in result.sources:
            page = int(s["page"])
            snippet = s["chunk"].replace("\n", " ")[:70]
            print(f"  - p{page} (score {s['score']:.3f}): {snippet}...")
    else:
        print("Sources: (none — answer not found in the document)")
    print()


def main() -> None:
    configure_logging()
    pipeline = build_pipeline(get_settings())

    if len(sys.argv) > 1:
        ask(pipeline, " ".join(sys.argv[1:]))
        return

    print("RAG tester ready. Type a question (or 'quit' to exit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        ask(pipeline, question)


if __name__ == "__main__":
    main()
