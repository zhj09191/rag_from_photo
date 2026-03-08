from __future__ import annotations

import streamlit as st

from src.rag_pipeline import Generator, build_context_only_answer
from src.vector_store import FaissStore

st.set_page_config(page_title="RAG Demo", page_icon="📚", layout="wide")
st.title("RAG 检索增强问答 Demo")

with st.sidebar:
    st.header("配置")
    index_dir = st.text_input("索引目录", value="index")
    embedding_model = st.text_input("Embedding 模型", value="shibing624/text2vec-base-chinese")
    top_k = st.slider("Top-K", min_value=1, max_value=10, value=3)
    llm_model = st.text_input("LLM 模型（可选）", value="")

question = st.text_area("输入问题", value="RAG 是什么？", height=120)

if st.button("检索并回答", type="primary"):
    try:
        store = FaissStore.load(index_dir=index_dir, embedding_model=embedding_model)
        contexts = store.search(question, top_k=top_k)

        if llm_model.strip():
            gen = Generator(llm_model)
            answer = gen.answer(question, contexts)
        else:
            answer = build_context_only_answer(question, contexts)

        st.subheader("答案")
        st.write(answer)

        st.subheader("检索片段")
        for i, c in enumerate(contexts, start=1):
            with st.expander(f"Top {i} | score={c.score:.4f} | {c.source}"):
                st.write(c.text)
    except Exception as exc:
        st.error(str(exc))
