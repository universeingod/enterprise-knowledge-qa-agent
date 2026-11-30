"""
管道式问答（默认路径）：固定流程 检索→重排→拒答→生成。
- ask(): 主入口，评测过（hit@5/MRR/recall@20/拒答/faithfulness），返回结构化 sources
- rewrite_query(): 多轮追问改写
- generate(): 生成，被 eval.py 的 faithfulness 评测使用，勿删

适用：简单事实问答（便宜、快、确定性强）。
复杂场景的 Agent 入口见 kb_agent/agent.py。
"""
from __future__ import annotations

from openai import OpenAI
from kb_agent.retry import retry
from kb_agent.config import cfg
from kb_agent.retrieval import hybrid_retrieve
from kb_agent.rerank import rerank
import time
import logging

client = OpenAI(api_key=cfg.llm.api_key, base_url=cfg.llm.base_url)

@retry(retries=2)
def rewrite_query(query: str, history: list[dict]) -> str:
    """用历史把省略追问改写成完整查询，供检索用。"""
    if not history:
        return query
    hist_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    prompt = (
        "你是查询改写器。根据对话历史，把用户当前问题改写成独立、完整的查询，方便检索。\n"
        "如果问题本身已经完整（不依赖历史），直接返回原问题。\n"
        "只输出改写后的查询，不要解释。\n\n"
        f"对话历史:\n{hist_text}\n\n"
        f"当前问题: {query}\n改写后的查询:"
    )
    resp = client.chat.completions.create(
        model=cfg.llm.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
        temperature= 0.0,    
    )
    return resp.choices[0].message.content.strip()

@retry(retries=2)
def generate(query: str, chunks: list[dict], history: list[dict] | None = None) -> tuple[str, list[dict]]:
    """给定问题 + 已检索到的 chunks，构造 prompt 并调用 LLM 生成答案。
    单独拆出来，评测时能复用同一批 chunks 测生成质量，不用重复检索。"""
    t0 = time.time()
    history = history or []
    messages = [
        {"role" : "system", "content" : "你只根据提供的资料回答，资料里没有就直说不知道，不要编。"},
    ]
    messages.extend(history[-4:])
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


def ask(query : str, history: list[dict] | None = None) -> tuple[str, list[dict]]:
    history = history or []
    search_query = rewrite_query(query, history) if history else query
    if search_query != query:
        logger = logging.getLogger(__name__)
        logger.info(f"查询改写：{query} -> {search_query}")
    
    # 混合检索 → rerank
    candidates = hybrid_retrieve(search_query, cfg.rerank.candidate_n)
    chunks = rerank(search_query, candidates)
    # 拒答阈值：top-1 分数低于阈值 → 直接拒答，不调 LLM
    if chunks and "rerank_score" in chunks[0] and chunks[0]["rerank_score"] < cfg.rerank.reject_threshold:
        return "知识库中没有相关资料，无法回答。", []

    return generate(query, chunks, history)
