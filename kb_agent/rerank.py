import dashscope
from kb_agent.config import cfg
import time, logging
from kb_agent.retry import retry

client = dashscope.Client(api_key=cfg.rerank.api_key)

@retry(retries=2)
def _rerank_call(query: str, candidates: list[dict], top_n: int | None = None) -> list[dict]:
    t0 = time.time()

    docs = [c["text"] for c in candidates]
    resp = client.rerank.create(
        model=cfg.rerank.model,
        query=query,
        documents=docs,
        top_n=top_n,
    )

    ranked = []
    for r in resp.results:
        chunk = dict(candidates[r.index])
        chunk["rerank_score"] = r.relevance_score
        ranked.append(chunk)

    time_cost = (time.time() - t0) * 1000
    logger = logging.getLogger(__name__)
    logger.info(f"重排 {len(ranked)}块 | 耗时 {time_cost:.0f}ms")

    return ranked

def rerank(query: str, candidates: list[dict], top_n: int | None = None) -> list[dict]:
    """重排入口：重试 + 降级。失败降级为不重排，返回候选前 top_n。"""
    top_n = top_n or cfg.rerank.top_n
    if not candidates:
        return []
    try:
        return _rerank_call(query, candidates, top_n)
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning(f"rerank 失败，降级为不重排：{e}")
        return candidates[:top_n]