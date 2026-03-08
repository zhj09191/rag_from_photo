from __future__ import annotations

import argparse

from src.chunking import chunk_corpus
from src.ingest import load_corpus
from src.vector_store import FaissStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for RAG")
    parser.add_argument("--data_dir", default="data", help="Directory of source documents")
    parser.add_argument("--index_dir", default="index", help="Directory to save FAISS index")
    parser.add_argument("--embedding_model", default="shibing624/text2vec-base-chinese", help="SentenceTransformer model")
    parser.add_argument("--chunk_size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()

    docs = load_corpus(args.data_dir)
    if not docs:
        raise SystemExit(f"No supported documents found under {args.data_dir}")

    chunks = chunk_corpus(docs, chunk_size=args.chunk_size, overlap=args.overlap)
    store = FaissStore(embedding_model=args.embedding_model)
    store.build(chunks)
    store.save(args.index_dir)

    print(f"Loaded docs: {len(docs)}")
    print(f"Created chunks: {len(chunks)}")
    print(f"Index saved to: {args.index_dir}")


if __name__ == "__main__":
    main()
