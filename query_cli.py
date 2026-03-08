from __future__ import annotations

import argparse

from src.rag_pipeline import Generator, build_context_only_answer
from src.vector_store import FaissStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions on local FAISS index")
    parser.add_argument("--index_dir", default="index")
    parser.add_argument("--embedding_model", default="shibing624/text2vec-base-chinese")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--llm_model", default="", help="Optional local LLM model name/path")
    args = parser.parse_args()

    store = FaissStore.load(index_dir=args.index_dir, embedding_model=args.embedding_model)
    contexts = store.search(args.question, top_k=args.top_k)

    if args.llm_model.strip():
        gen = Generator(args.llm_model)
        answer = gen.answer(args.question, contexts)
    else:
        answer = build_context_only_answer(args.question, contexts)

    print("=" * 60)
    print("Answer:")
    print(answer)
    print("=" * 60)
    print("Retrieved contexts:")
    for i, c in enumerate(contexts, start=1):
        print(f"[{i}] score={c.score:.4f} source={c.source}")
        print(c.text[:240].replace("\n", " "))
        print("-")


if __name__ == "__main__":
    main()
