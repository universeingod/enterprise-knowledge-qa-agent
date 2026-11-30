"""
ReAct Agent（复杂场景路径）：LLM 自己决定检索几次、用什么 query、什么时候答。
- search_kb: 检索工具（复用 hybrid_retrieve + rerank）
- ask_agent(): ReAct 循环入口

适用：需要多步推理 / 多查询的复杂问题（灵活，但更慢更贵）。
简单问答走 generation.ask()（默认路径）。
"""

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from kb_agent.config import cfg
from kb_agent.retrieval import hybrid_retrieve
from kb_agent.rerank import rerank

@tool
def search_kb(query: str) -> str:
    """在知识库中检索与 query 最相关的资料，返回 top-5片段"""
    candidates = hybrid_retrieve(query, cfg.rerank.candidate_n)
    chunks = rerank(query, candidates)
    if not chunks:
        return "知识库中没有找到相关资料。"
    return "\n".join(f"[{c['doc']} 第{c['page']}页] {c['text']}" for c in chunks)

model = ChatOpenAI(
    model=cfg.llm.model,
    base_url=cfg.llm.base_url,
    api_key=cfg.llm.api_key,
    temperature=cfg.llm.temperature,
    max_retries=2,
)

agent = create_react_agent(
    model,
    [search_kb],
    prompt="你是企业知识库问答助手。回答必须基于 search_kb 返回的资料，资料里没有就直说不知道，不要编造。如果检索到的资料不足以回答，请换关键词继续检索，不要急着编答案。",
)

def ask_agent(question: str, history: list[dict] | None = None) -> str:
    """问 Agent，返回最终回答。"""
    history = history or []
    msgs = [(m["role"], m["content"]) for m in history[-4:]] + [("user", question)]
    result = agent.invoke({"messages": msgs})
    #for m in result["messages"]:
        #print(type(m).__name__, getattr(m, "tool_calls", None), str(m.content)[:60])
    return result["messages"][-1].content