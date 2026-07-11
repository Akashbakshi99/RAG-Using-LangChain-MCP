import argparse
import logging
import sys
from pathlib import Path
from typing import List

from rag.chunking import Chunk, load_pdf, split_documents
from rag.embedding_cache import append_cache, embed_with_cache, load_cache
from rag.embeddings import embed_texts, get_embeddings_client
from rag.ids import normalize_text, slug
from rag.logging_config import configure_logging
from rag.settings import get_settings
from rag.sparse import encode_documents, fit_encoder, load_encoder
from rag.vector_store import delete_by_doc, fetch_all, get_pinecone_index, upsert_hybrid

logger = logging.getLogger(__name__)


def collect_chunks(data_dir: str, chunk_size: int, chunk_overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        doc_id = slug(pdf.stem)
        docs = load_pdf(str(pdf))
        chunks.extend(split_documents(docs, chunk_size, chunk_overlap, doc_id=doc_id))
    return chunks


def rebuild(settings) -> int:
    chunks = collect_chunks(settings.data_dir, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise FileNotFoundError(f"no PDFs found under {settings.data_dir}")
    texts = [c.text for c in chunks]

    # BM25 IDF fit on the ENTIRE corpus, then persist for query time.
    fit_encoder(texts, settings.bm25_params_path)
    encoder = load_encoder(settings.bm25_params_path)
    sparse = encode_documents(encoder, texts)

    cache = load_cache(settings.embeddings_cache_path)
    client = get_embeddings_client(settings)
    all_vectors, newly = embed_with_cache(client, chunks, cache, embed_texts)
    append_cache(settings.embeddings_cache_path, newly)
    logger.info("embedded %d new chunks, reused %d from cache", len(newly), len(chunks) - len(newly))

    index = get_pinecone_index(settings, dimension=settings.dense_dim)
    upsert_hybrid(
        index,
        ids=[c.id for c in chunks],
        dense=[all_vectors[c.id] for c in chunks],
        sparse=sparse,
        texts=texts,
        pages=[c.page for c in chunks],
        doc_ids=[c.doc_id for c in chunks],
    )
    logger.info("upserted %d hybrid vectors into %s", len(chunks), settings.pinecone_index_name)
    return len(chunks)


def migrate_from(settings, old_index_name: str) -> int:
    """Backfill the embedding cache from a legacy index so rebuild costs no Gemini calls.

    Legacy chunk IDs differ from the new content-hash IDs, so match by normalized
    chunk text via the stored metadata.
    """
    chunks = collect_chunks(settings.data_dir, settings.chunk_size, settings.chunk_overlap)
    old_settings = settings.model_copy(update={"pinecone_index_name": old_index_name})
    old_index = get_pinecone_index(old_settings, dimension=settings.dense_dim)

    legacy_ids: List[str] = []
    for page in old_index.list():
        legacy_ids.extend(page)
    fetched = fetch_all(old_index, legacy_ids)
    by_text = {
        normalize_text(v["metadata"]["text"]): v["values"]
        for v in fetched.values() if "text" in v.get("metadata", {})
    }
    backfill = {}
    for c in chunks:
        vec = by_text.get(normalize_text(c.text))
        if vec is not None:
            backfill[c.id] = vec
    append_cache(settings.embeddings_cache_path, backfill)
    logger.info("migrated %d dense vectors from %s into cache", len(backfill), old_index_name)
    return rebuild(settings)


def delete_document(settings, doc_id: str) -> int:
    index = get_pinecone_index(settings, dimension=settings.dense_dim)
    removed = delete_by_doc(index, doc_id)
    logger.info("deleted %d vectors for doc_id=%s; re-fitting remaining corpus", removed, doc_id)
    rebuild(settings)  # re-fit BM25 IDF on the remaining corpus
    return removed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--migrate-from", dest="migrate_from")
    parser.add_argument("--delete", dest="delete")
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()
    if args.delete:
        removed = delete_document(settings, args.delete)
        print(f"Deleted {removed} vectors for {args.delete}.")
    elif args.migrate_from:
        count = migrate_from(settings, args.migrate_from)
        print(f"Migrated and ingested {count} chunks (zero new embeddings where cached).")
    else:  # default: rebuild
        count = rebuild(settings)
        print(f"Ingested {count} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
