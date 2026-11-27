from __future__ import annotations
import chromadb
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from kb_agent.embedding import embed
from kb_agent.config import cfg
import os
import glob
import logging


client = chromadb.PersistentClient(path=cfg.rag.persist_dir)

def parse_file(path: str) -> list[tuple[int, str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(path)
        result = []
        for i, page in enumerate(reader.pages, start = 1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                result.append((i, page_text))
        return result

    elif ext == ".docx":
        doc = Document(path)
        paras = [p.text for p in doc.paragraphs]
        full_text = "\n".join(paras)
        return [(1, full_text)]
    
    elif ext in (".md", ".txt"):
        return [(1, open(path, encoding="utf-8").read())]
    else:
        return []

def split_chunks(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.rag.chunk_size,
        chunk_overlap=cfg.rag.chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""]
    )
    return splitter.split_text(text)

def ingest_file(path: str) -> int:
    filename = os.path.basename(path)
    chunks, pages = [], []
    for page_num, page_text in parse_file(path):
        for c in split_chunks(page_text):
            chunks.append(c)
            pages.append(page_num)
    if not chunks:
        return 0
    collection = client.get_or_create_collection(
        name="project4", 
        metadata={"hnsw:space": "cosine"}
        )
    collection.add(
        ids=[f"{filename}#{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=[embed(c) for c in chunks],
        metadatas=[{"doc" : filename, "page" : pages[i]} for i in range(len(pages))],
    )
    return len(chunks)

def delete_doc(doc_name: str) -> int:
    """删除某个文档的所有 chunk，返回删掉的条数。"""
    collection = client.get_or_create_collection(
        name="project4",
        metadata={"hnsw:space": "cosine"},
    )
    result = collection.delete(where={"doc" : doc_name})

    file_path = os.path.join(cfg.rag.docs_dir, doc_name)
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"已删除文件: {file_path}")
    return result

def build_index(docs_dir = None) -> int:
    if docs_dir is None:
        docs_dir = cfg.rag.docs_dir

    try:
        client.delete_collection("project4")
    except Exception:
        pass
    total = 0
    for path in glob.glob(os.path.join(docs_dir, "*")):
        if not path.lower().endswith((".pdf", ".docx", ".md", ".txt")):
            continue
        try:
            total += ingest_file(path)
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"跳过 {os.path.basename(path)}：解析失败 {e}")

    return total

