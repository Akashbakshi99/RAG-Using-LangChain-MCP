from dataclasses import dataclass
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.ids import chunk_id


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    page: int
    doc_id: str


def load_pdf(path: str) -> List[Document]:
    return PyPDFLoader(path).load()


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    doc_id: str = "doc",
) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Chunk] = []
    seen: dict = {}
    for doc in documents:
        page = doc.metadata.get("page", 0)
        for piece in splitter.split_text(doc.page_content):
            cid = chunk_id(doc_id, piece)
            ordinal = seen.get(cid, 0)
            seen[cid] = ordinal + 1
            final_id = chunk_id(doc_id, piece, ordinal=ordinal)
            chunks.append(Chunk(id=final_id, text=piece, page=page, doc_id=doc_id))
    return chunks
