import json
from openai import OpenAI
from kb_agent.retrieval import retrieve, hybrid_retrieve
from kb_agent.rerank import rerank
from kb_agent.generation import generate
from kb_agent.config import cfg

judge_client = OpenAI(api_key=cfg.llm.api_key, base_url=cfg.llm.base_url)


def load_eval_set(path: str = "eval/eval_set.jsonl") -> list[dict]:
    eval_data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            eval_data.append(item)

        return eval_data

def evaluate(name: str, retriever, items: list[dict], top_k: int = 5) -> tuple[float, float]:
    hits = 0
    mrr = 0.0
    n = 0

    for item in items:
        if item["type"] != "normal":
            continue
        question, gold = item["question"], item["gold"]
        chunks = retriever(question, top_k)
        n += 1
        hit = False
        for rank, c in enumerate(chunks, start=1):
            if gold in c["text"]:
                hit = True
                mrr += 1.0 / rank
                break
        if hit:
            hits += 1

    return hits / n, mrr / n

def evaluate_recall(item: list[dict], top_k: int = 20) -> float:
    """recall@top_k：重排之前，gold 是否出现在候选池里（只测检索召回，排除重排影响）。"""
    hits = 0
    n = 0
    for item in items:
        if item["type"] != "normal":
            continue
        candidates = hybrid_retrieve(item["question"], top_k)
        n += 1
        if any(item["gold"] in c["text"] for c in candidates):
            hits += 1
    return hits / n

def inspect_recall(item: list[dict]) -> None:
    """按题打印诊断：gold 是否在20候选(recall) / top-1 rerank分 / 是否进top-5。"""
    print("\n按题诊断：recall=gold在不在20候选 | top1=重排最高分 | top5=重排后进没进前5")
    print("-" * 72)
    for item in items:
        if item["type"] != "normal":
            continue
        q = item["question"]
        gold = item["gold"]
        candidates = hybrid_retrieve(q, cfg.rerank.candidate_n)
        in_20 = any(gold in c["text"] for c in candidates)
        chunks = rerank(q, candidates)
        top1 = chunks[0].get("rerank_score", 0.0) if chunks else 0.0
        in_5 = any(gold in c["text"] for c in chunks)
        r = "✓" if in_20 else "✗"
        t5 = "✓" if in_5 else "✗"
        print(f"recall={r} | top1={top1:.3f} | top5={t5} | {q}")

def evaluate_reject(items: list[dict], threshold: float) -> float:
    """trap 题：top-1 分数 < 阈值 = 正确拒答。"""
    correct = 0
    n = 0
    for item in items:
        if item["type"] != "trap":
            continue
        candidates = hybrid_retrieve(item["question"], cfg.rerank.candidate_n)
        chunks = rerank(item["question"], candidates)
        n += 1
        if not chunks or chunks[0].get("rerank_score", 0) < threshold:
            correct += 1
    return correct / n

def judge_faithful(context: str, answer: str) -> str:
    """LLM 判 faithfulness：答案是否忠于资料（有没有编造）。返回「忠实」/「编造」。"""
    prompt = (
        "你是评审。给你一段【资料】和一个【答案】。\n"
        "判断答案的核心事实，是否与【资料】里的信息意思一致。\n"
        "注意：措辞不同不算编造，只看意思对不对；答案里'来源X/第X页'这类标注忽略不计。\n"
        "只有答案编造了资料里根本没有的事实，才判「编造」；核心意思一致就判「忠实」。\n"
        "只输出两个字：忠实 或 编造。\n\n"
        f"【资料】\n{context}\n\n【答案】\n{answer}"
    )
    resp = judge_client.chat.completions.create(
        model=cfg.llm.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def evaluate_generation(items: list[dict]) -> tuple[float, int, list[dict]]:
    """生成层评测：faithfulness（答案是否忠于检索到的资料，防编造）。

    对每条 normal 题：检索出 top chunks 当「依据」→ 真实走生成 → LLM 判是否忠实。
    """
    faithful = 0
    generated = 0
    details = []
    for item in items:
        if item["type"] != "normal":
            continue
        q = item["question"]
        candidates = hybrid_retrieve(q, cfg.rerank.candidate_n)
        chunks = rerank(q, candidates)
        # 会触发拒答的题不生成（拒答正确率在 evaluate_reject 里单独测）
        if not chunks or chunks[0].get("rerank_score", 0) < cfg.rerank.reject_threshold:
            details.append({"question": q, "verdict": "拒答"})
            continue
        context = "\n".join(c["text"] for c in chunks)
        answer, _ = generate(q, chunks)
        verdict = judge_faithful(context, answer)
        generated += 1
        if "忠实" in verdict:
            faithful += 1
        details.append({"question": q, "verdict": verdict, "answer": answer[:50]})
    rate = faithful / generated if generated else 0.0
    return rate, generated, details


def inspect_scores(items: str) -> None:
    """打印每道题的 top-1 rerank_score，观察分布来定阈值。"""
    for item in items:
        question = item["question"]
        candidates = hybrid_retrieve(question, cfg.rerank.candidate_n)
        chunks = rerank(question, candidates)
        top = chunks[0]["rerank_score"] if chunks else 0.0
        print(f"[{item['type']:<6}] {top:.3f} {question}")

def main():

    retrievers = {
        "纯向量": lambda q, k: retrieve(q, k),
        "混合检索": lambda q, k: hybrid_retrieve(q, cfg.rerank.candidate_n)[:k],
        "混合 + rerank": lambda q, k: rerank(q, hybrid_retrieve(q, cfg.rerank.candidate_n), k),
    }

    print(f"{'检索方式':<14}{'hit@5':<10}{'MRR':<10}")
    print("-" * 34)
    for name, retriever in retrievers.items():
        hit_rate, mrr = evaluate(name, retriever, items)
        print(f"{name:<14}{hit_rate:<10.3f}{mrr:<10.3f}")

if __name__ == "__main__":
    items = load_eval_set()
    #inspect_scores(items)
    main()
    inspect_recall(items)
    recall = evaluate_recall(items)
    print(f"recall@20（重排前候选池命中）: {recall:.3f}")

    reject_rate = evaluate_reject(items, cfg.rerank.reject_threshold)
    print(f"拒答正确率: {reject_rate:.3f}（5 条 trap 题）")

    print("\n--- 生成层评测（faithfulness，LLM 判） ---")
    faithful_rate, generated, details = evaluate_generation(items)
    print(f"faithfulness: {faithful_rate:.3f}（{generated} 条生成）")
    for d in details:
        print(f"  [{d['verdict']:<6}] {d['question']}")
