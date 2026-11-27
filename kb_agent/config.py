from pathlib import Path
BASE = Path(__file__).resolve().parent.parent
yaml_path = BASE/"config"/"config.yaml"
import yaml
import os
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

class LLMConfig(BaseModel):
    model: str
    base_url: str
    api_key: str | None = None
    temperature: float

class RAGConfig(BaseModel):
    chunk_size: int
    chunk_overlap: int
    top_k: int
    docs_dir: str
    persist_dir : str

class EmbeddingConfig(BaseModel):
    model: str
    api_key: str | None = None

class RerankConfig(BaseModel):
    model: str
    candidate_n: int
    top_n: int
    api_key: str | None = None
    reject_threshold: float

class Config(BaseModel):
    rag: RAGConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    rerank: RerankConfig


with open(yaml_path, "r", encoding="utf-8") as f:
    cfg = Config(**yaml.safe_load(f))
cfg.llm.api_key = os.getenv("DEEPSEEK_API_KEY")
cfg.embedding.api_key = os.getenv("DASHSCOPE_API_KEY")
cfg.rerank.api_key = os.getenv("DASHSCOPE_API_KEY")
