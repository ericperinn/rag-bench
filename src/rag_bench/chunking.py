"""Split documents into chunks that remember their character offsets."""

from __future__ import annotations

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_bench.schema import Chunk, Document


def make_splitter(size: int, overlap: float) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=int(size * overlap),
        add_start_index=True,
    )


def split_documents(docs: list[Document], size: int, overlap: float) -> list[Chunk]:
    splitter = make_splitter(size, overlap)
    chunks: list[Chunk] = []
    for doc in docs:
        pieces = splitter.create_documents([doc.text], metadatas=[{"doc_id": doc.doc_id}])
        for i, piece in enumerate(pieces):
            start = _locate(doc.text, piece.page_content, piece.metadata["start_index"])
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{size}:{i}",
                    doc_id=doc.doc_id,
                    start=start,
                    end=start + len(piece.page_content),
                    text=piece.page_content,
                )
            )
    return chunks


def _locate(text: str, piece: str, hint: int) -> int:
    """Trust the splitter's start_index, but verify it: offsets are what relevance relies on."""
    if hint >= 0 and text[hint : hint + len(piece)] == piece:
        return hint
    found = text.find(piece)
    if found < 0:
        raise ValueError(f"chunk text not found in its document: {piece[:60]!r}")
    return found


def to_langchain(chunks: list[Chunk]) -> list[LCDocument]:
    return [
        LCDocument(
            page_content=c.text,
            metadata={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "start": c.start, "end": c.end},
            id=c.chunk_id,
        )
        for c in chunks
    ]
