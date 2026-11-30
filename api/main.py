from fastapi import FastAPI, HTTPException
import logging
import uuid

from api.schemas import AskRequest, AskResponse
from kb_agent.ingestion import build_index
from kb_agent.generation import ask
from kb_agent.logging_conf import setup_logging
from kb_agent.agent import ask_agent

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI()

sessions: dict[str, list[dict]] = {}

@app.get("/health")
def health_check():
    return {"status" : "OK"}

@app.post("/build_index")
def api_build():
    """离线建库入库"""
    task_id = uuid.uuid4().hex[:8]
    logger.info(f"[BUILD-{task_id}] 开始入库任务")
    chunk_count = build_index()
    logger.info(f"[BUILD-{task_id}] 入库完成，共{chunk_count}块")
    return {"status" : "OK", "chunk_count" : chunk_count}

@app.post("/ask", response_model=AskResponse)  # 管道式：默认路径，简单事实问答
def api_ask(req: AskRequest):
    """问答接口，复用原有ask，带rid链路追踪"""
    sid = req.session_id or uuid.uuid4().hex[:8]
    history = sessions.get(sid, [])
    logger.info(f"[{sid}] 接收问题 {req.query[:20]}...")
    try:
        answer, sources = ask(req.query, history)
    except Exception as e:
        logger.error(f"[{sid}] 问答失败：{e}")
        raise HTTPException(status_code=503, detail="问答服务暂时不可用，请稍后重试")
    history.append({"role": "user", "content": req.query})
    history.append({"role": "assistant", "content": answer})
    sessions[sid] = history
    logger.info(f"[{sid}] 完成")
    return AskResponse(answer=answer, sources=sources)

@app.post("/ask_agent", response_model=AskResponse)  # Agent 式：复杂场景（多步推理/多查询）
def api_ask_agent(req: AskRequest):
    sid = req.session_id or uuid.uuid4().hex[:8]
    history = sessions.get(sid, [])
    logger.info(f"[{sid}] 接收问题 {req.query[:20]}...")
    try:
        answer = ask_agent(req.query, history)
    except Exception as e:
        logger.error(f"[{sid}] agent 问答失败: {e}")
        raise HTTPException(status_code=503, detail="问答服务暂时不可用，请稍后重试")
    history.append({"role": "user", "content": req.query})
    history.append({"role": "assistant", "content": answer})
    sessions[sid] = history
    logger.info(f"[{sid}] 完成")
    return AskResponse(answer=answer, sources=[])
    