import hashlib
import re


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower())
    return re.sub(r"-+", "-", s).strip("-")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_id(doc_id: str, text: str, ordinal: int = 0) -> str:
    digest = hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]
    base = f"{doc_id}-{digest}"
    return f"{base}-{ordinal}" if ordinal > 0 else base
