from __future__ import annotations

import chromadb
from kb_agent.config import cfg
from kb_agent.embedding import embed
import time
import logging
import jieba
from rank_bm25 import BM25Okapi


client = chromadb.PersistentClient(path=cfg.rag.persist_dir)


def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    top_k = top_k or cfg.rag.top_k
    collection = client.get_or_create_collection(name="project4", metadata={"hnsw:space": "cosine"})
    t0 = time.time()
    qvec = embed(query)
    res = collection.query(query_embeddings=[qvec], n_results=top_k)
    result = []
    for cid, text, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
        page = meta.get("page")
        doc = meta.get("doc")
        result.append({"id" : cid, "text" : text, "page" : page, "doc" : doc})

    cost_ms = (time.time() - t0) * 1000
    logger = logging.getLogger(__name__)
    logger.debug(f"向量检索 {len(result)}块 | 耗时 {cost_ms:.0f}ms")
    return result

def bm25_retrieve(query: str, top_k: int | None = None) -> list[dict]:
    top_k = top_k or cfg.rag.top_k

    collection = client.get_or_create_collection(name="project4", metadata={"hnsw:space": "cosine"})
    t0 = time.time()
    data = collection.get()
    ids = data["ids"]
    corpus = data["documents"]
    metas = data["metadatas"]

    tokenized = [jieba.lcut(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized)

    scores = bm25.get_scores(jieba.lcut(query))
    top_idx =  scores.argsort()[::-1][:top_k]

    result = []
    for idx in top_idx:
        result.append({
            "id" : ids[idx],
            "text" : corpus[idx],
            "page" : metas[idx]["page"],
            "doc" : metas[idx]["doc"],
            "bm25_score" : scores[idx],
        })
    cost_ms = (time.time() - t0) * 1000
    logger = logging.getLogger(__name__)
    logger.debug(f"bm检索 {len(result)}块 | 耗时 {cost_ms:.0f}ms")
    return result

def hybrid_retrieve(query: str, top_k: int | None = None, k: int=60) -> list[dict]:
    top_k = top_k or cfg.rag.top_k
    n = top_k * 4

    t0 = time.time()

    try:
        vec = retrieve(query, n)
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning(f"向量检索失败，降级为纯 BM25：{e}")
        return bm25_retrieve(query, top_k)    # 降级：只用关键词检索

    bm = bm25_retrieve(query, n)

    vec_rank = {c["id"] : i for i, c in enumerate(vec)}
    bm_rank = {c["id"] : i for i, c in enumerate(bm)}

    merged = {}
    for c in vec:
        merged[c["id"]] = c
    for c in bm:
        merged.setdefault(c["id"], c)

    rrf = {}
    for cid in merged:
        r_v = vec_rank.get(cid, n)
        r_b = bm_rank.get(cid, n)
        rrf[cid] = 1/(k + r_v) + 1/(k + r_b)
    
    order = sorted(rrf, key=rrf.get, reverse=True)[:top_k]

    cost_ms = (time.time() - t0) * 1000
    logger = logging.getLogger(__name__)
    logger.info(f"混合检索 {len(order)}块 | 耗时 {cost_ms:.0f}ms")

    return [merged[t] for t in order]