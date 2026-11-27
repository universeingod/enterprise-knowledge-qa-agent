from fastapi import FastAPI
import logging
import uuid

from api.schemas import AskRequest, AskResponse
from kb_agent.ingestion import build_index
from kb_agent.generation import ask
from kb_agent.logging_conf import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI()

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

@app.post("/ask", response_model=AskResponse)
def api_ask(req: AskRequest):
    """问答接口，复用原有ask，带rid链路追踪"""
    rid = uuid.uuid4().hex[:8]
    logger.info(f"[{rid}] 接收问题 {req.query[:20]}...")
    answer, sources = ask(req.query)
    logger.info(f"[{rid}] 完成")
    return AskResponse(answer=answer, sources=sources)
