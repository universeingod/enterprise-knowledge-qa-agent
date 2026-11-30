import dashscope
from kb_agent.config import cfg
from http import HTTPStatus
from kb_agent.retry import retry

dashscope.api_key = cfg.embedding.api_key

@retry(retries=2)
def embed(text: str) -> list[float]:
    #把一句话转成向量（一串数字）
    resp = dashscope.TextEmbedding.call(model=cfg.embedding.model, input=text)
    if resp.status_code == HTTPStatus.OK:
        return resp.output["embeddings"][0]["embedding"]
    else:
        raise RuntimeError(f"embedding 失败, {resp}")
