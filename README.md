# 企业知识库问答 Agent

本项目为企业知识库问答 Agent，面向内部文档问答场景；它缓解企业文档查询难、大模型容易编造幻觉的问题；其搭载混合检索、拒答防幻觉能力，自带评测闭环、配置化管理与测试体系，支持 Docker 一键部署。

## 架构图

```
            用户问题
               │
        ┌──────▼──────┐
        │  FastAPI 薄壳 │  /ask  /build_index  /health
        └──────┬──────┘
               │
        ┌──────▼──────────────┐
        │  检索链路             │
        │  ① 混合检索          │  BM25 + 向量 + RRF，召回 20
        │  ② Rerank 精排       │  gte-rerank-v2，精排到 5
        └──────┬──────────────┘
               │ top-5 chunks（带 rerank_score）
        ┌──────▼──────┐
        │  LLM 生成     │  DeepSeek，低于阈值直接拒答
        └──────┬──────┘
               │
          回答 + 来源页码

  离线建库（build_index）：
  文档(pdf/docx/md/txt) → 解析 → 切分 chunk → embedding(百炼) → ChromaDB
```

## 快速开始

**本地**

1. `pip install -r requirements.txt`
2. 填 `.env`：`DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`
3. `python run.py build`（建库）
4. `python run.py ask "差旅费每天上限多少？"`，或 `uvicorn api.main:app` 起 API

**Docker**

```bash
docker compose up --build
```

## 目录结构

```
kb_agent/          # ingestion 解析切分 / retrieval 混合检索 / rerank 精排 / generation 生成+拒答 / embedding / config
api/               # FastAPI 薄壳 main.py + schemas.py
config/config.yaml # 所有参数可配（chunk_size/top_k/阈值/模型名）
eval/              # eval_set.jsonl 28题(23 normal+5 trap) + eval.py（hit@k/MRR/recall@20/拒答/faithfulness）
tests/             # pytest 单测 + 集成测试
data/docs/         # 知识库文档（白皮书/报销/年假/加班）
run.py             # CLI: build/ask/ingest/delete
Dockerfile / docker-compose.yml / requirements.txt
```

## 评测结果

评测集 28 题（23 normal + 5 trap），指标：hit@5 / MRR / recall@20 / 拒答正确率 / faithfulness。

| 检索方式 | hit@5 | MRR |
|---|---|---|
| 纯向量 | 0.870 | 0.841 |
| 混合检索（BM25+向量+RRF） | 0.870 | 0.815 |
| 混合 + rerank | 0.870 | 0.848 |

- **recall@20**：0.870（重排前，23 题中 3 题 gold 未进候选）
- **拒答正确率**：1.0（5 条陷阱题全部正确拒答）
- **faithfulness**：1.0（20 条生成 0 编造，判官按语义判）

**同义改写实验**（8 条改写题，3 条被拒答）：同义改写对检索层鲁棒（recall@20 不掉），但对重排层敏感——gte-rerank-v2 排序正确（答案进 top-5）却打分失真，被"拒答只看 top1 分数"放大成假拒答。

| 改写题 | recall | top1分 | top5 | 根因 |
|---|---|---|---|---|
| 报销单要经过谁批准 | ✓ | 0.278 | ✓ | rerank 打分低 → 假拒答 |
| 哪些时间的加班可以换成调休 | ✓ | 0.282 | ✓ | rerank 打分低 → 假拒答 |
| 报销单据最晚要多久交上去 | ✗ | 0.256 | ✗ | 检索漏召回（原题也漏） |

完整评测见 [评测报告.md](评测报告.md)。

## Roadmap（规划中）

- 多轮会话 + 上下文管理
- 流式输出
- 引用追踪
