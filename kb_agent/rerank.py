import dashscope
from kb_agent.config import cfg
import time, logging

client = dashscope.Client(api_key=cfg.rerank.api_key)

def rerank(query: str, candidates: list[dict], top_n: int | None = None) -> list[dict]:
    t0 = time.time()
    top_n = top_n or cfg.rerank.top_n
    if not candidates:
        return []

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