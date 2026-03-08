from __future__ import annotations

from .config import Chunk


def chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[Chunk] = []
    start = 0
    cid = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(Chunk(text=chunk, source=source, chunk_id=cid))
            cid += 1
        if end == length:
            break
        start = end - overlap

    return chunks


def chunk_corpus(docs: list[tuple[str, str]], chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for source, text in docs:
        all_chunks.extend(chunk_text(text, source=source, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
