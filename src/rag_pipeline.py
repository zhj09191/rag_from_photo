from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from .config import SearchResult


SYSTEM_PROMPT = "你是一个严谨的中文知识问答助手。请仅根据提供的检索内容回答，并尽量简洁。"


class Generator:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        self.pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,
        )

    def answer(self, question: str, contexts: list[SearchResult]) -> str:
        context_text = "\n\n".join(
            [f"[来源] {c.source}\n[内容] {c.text}" for c in contexts]
        )
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"检索内容：\n{context_text}\n\n"
            f"问题：{question}\n"
            f"回答："
        )
        out = self.pipe(prompt)[0]["generated_text"]
        return out[len(prompt):].strip() if out.startswith(prompt) else out.strip()


def build_context_only_answer(question: str, contexts: list[SearchResult]) -> str:
    if not contexts:
        return "没有检索到相关内容。"

    top = contexts[0]
    return (
        f"问题：{question}\n"
        f"基于检索到的最相关片段，答案可能是：\n{top.text}\n"
        f"（来源：{top.source}，相似度：{top.score:.4f}）"
    )
