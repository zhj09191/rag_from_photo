from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import Chunk, SearchResult, ensure_dir


class FaissStore:
    def __init__(self, embedding_model: str) -> None:
        self.embedding_model_name = embedding_model
        self.encoder = SentenceTransformer(embedding_model)
        self.index: faiss.Index | None = None
        self.texts: list[str] = []
        self.sources: list[str] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def build(self, chunks: list[Chunk]) -> None:
        self.texts = [c.text for c in chunks]
        self.sources = [f"{c.source}#chunk-{c.chunk_id}" for c in chunks]

        vectors = self._embed(self.texts)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

    def save(self, index_dir: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Index is empty, build first.")

        out = ensure_dir(index_dir)
        faiss.write_index(self.index, str(out / "faiss.index"))
        payload = {
            "embedding_model": self.embedding_model_name,
            "texts": self.texts,
            "sources": self.sources,
        }
        (out / "meta.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path, embedding_model: str) -> "FaissStore":
        idx_path = Path(index_dir)
        meta = json.loads((idx_path / "meta.json").read_text(encoding="utf-8"))

        store = cls(embedding_model=embedding_model)
        store.index = faiss.read_index(str(idx_path / "faiss.index"))
        store.texts = meta["texts"]
        store.sources = meta["sources"]
        return store

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if self.index is None:
            raise RuntimeError("Index is not loaded")

        qv = self._embed([query])
        scores, ids = self.index.search(qv, top_k)

        out: list[SearchResult] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            out.append(SearchResult(text=self.texts[idx], source=self.sources[idx], score=float(score)))
        return out
