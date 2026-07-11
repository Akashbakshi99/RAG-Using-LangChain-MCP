import os
from typing import List

import nltk
from pinecone_text.sparse import BM25Encoder

# pinecone-text's BM25Encoder tokenizes with NLTK's punkt model. That data is not
# installed with the package, so fit()/encode_*() raise LookupError on a fresh
# environment. Anchor a data dir to the project root (overridable with NLTK_DATA),
# register it, and download punkt once if missing. In a container, pre-populate
# this dir at build time (`python -m nltk.downloader -d nltk_data punkt_tab`) so
# no network call happens at runtime.
_DEFAULT_NLTK_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nltk_data"
)


def _ensure_nltk() -> None:
    data_dir = os.environ.get("NLTK_DATA") or _DEFAULT_NLTK_DIR
    if data_dir not in nltk.data.path:
        nltk.data.path.insert(0, data_dir)
    try:
        nltk.data.find("tokenizers/punkt_tab/english/collocations.tab")
    except LookupError:
        os.makedirs(data_dir, exist_ok=True)
        nltk.download("punkt_tab", download_dir=data_dir, quiet=True)


_ensure_nltk()


def fit_encoder(texts: List[str], path: str) -> None:
    """Fit BM25 IDF on the ENTIRE corpus, then persist params for query time."""
    encoder = BM25Encoder()
    encoder.fit(texts)
    encoder.dump(path)


def load_encoder(path: str) -> BM25Encoder:
    encoder = BM25Encoder()
    encoder.load(path)
    return encoder


def encode_documents(encoder: BM25Encoder, texts: List[str]) -> List[dict]:
    encoded = encoder.encode_documents(texts)
    return encoded if isinstance(encoded, list) else [encoded]


def encode_query(encoder: BM25Encoder, text: str) -> dict:
    return encoder.encode_queries(text)
