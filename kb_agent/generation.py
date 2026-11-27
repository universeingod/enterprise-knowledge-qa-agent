from __future__ import annotations

from openai import OpenAI

from kb_agent.config import cfg
from kb_agent.retrieval import hybrid_retrieve
from kb_agent.rerank import rerank
import time
import logging

client = OpenAI(api_key=cfg.llm.api_key, base_url=cfg.llm.base_url)

def generate(query: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """给定问题 + 已检索到的 chunks，构造 prompt 并调用 LLM 生成答案。
    单独拆出来，评测时能复用同一批 chunks 测生成质量，不用重复检索。"""
    t0 = time.time()
    messages = [
        {"role" : "system", "content" : "你只根据提供的资料回答，资料里没有就直说不知道，不要编。"},
    ]
    context = "\n".join(f"[来源{i + 1} | {chunk['doc']} 第{chunk['page']}页]\n{chunk['text']}" for i, chunk in enumerate(chunks))
    messages.append({"role" : "user", "content" : f"资料片段: \n{context}\n\n问题:{query}\n请基于资料回答，并标注答案来自哪个来源。"})
    response = client.chat.completions.create(
        model=cfg.llm.model,
        messages=messages,
        max_tokens=1024,
        temperature=cfg.llm.temperature,
        stream=False,
    )
    answer = response.choices[0].message.content
    sources = [{"doc" : chunk["doc"], "page": chunk["page"]} for chunk in chunks]
    cost_ms = (time.time() - t0) *1000
    logger = logging.getLogger(__name__)
    logger.info(f"生成完成 | 耗时{cost_ms:.0f}ms")
    return answer, sources


def ask(query : str) -> tuple[str, list[dict]]:
    # 混合检索 → rerank
    candidates = hybrid_retrieve(query, cfg.rerank.candidate_n)
    chunks = rerank(query, candidates)

    # 拒答阈值：top-1 分数低于阈值 → 直接拒答，不调 LLM
    if chunks and chunks[0].get("rerank_score", 0) < cfg.rerank.reject_threshold:
        return "知识库中没有相关资料，无法回答。", []

    return generate(query, chunks)
