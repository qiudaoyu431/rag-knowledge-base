"""企业私有知识库与 RAG 智能问答系统 —— FastAPI 入口。

启动：uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

from . import store
from .llm import generate_answer, llm_configured
from .rag import HybridIndex, chunk_text

BASE = Path(__file__).resolve().parent.parent
_index = HybridIndex([])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.init_db()
    _rebuild_index()
    yield


app = FastAPI(title="企业私有知识库 RAG 问答系统", version="1.0.0", lifespan=lifespan)


def _rebuild_index() -> None:
    global _index
    _index = HybridIndex(store.load_chunks())



def _parse_upload(name: str, raw: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in {".txt", ".md"}:
        for enc in ("utf-8", "gb18030"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        raise HTTPException(400, "文本编码无法识别，请使用 UTF-8")
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception as exc:
            raise HTTPException(400, f"PDF 解析失败：{exc}") from exc
        if not text.strip():
            raise HTTPException(400, "PDF 未提取到文本（可能是扫描件，需 OCR）")
        return text
    raise HTTPException(400, "仅支持 .txt / .md / .pdf 文件")


@app.get("/api/health")
def health() -> dict:
    docs = store.list_documents()
    return {
        "status": "ok",
        "documents": len(docs),
        "chunks": len(_index.chunks),
        "llm_mode": "llm" if llm_configured() else "extractive",
    }


@app.post("/api/documents")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Query(500, ge=100, le=2000),
    overlap: int = Query(80, ge=0, le=500),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "文件为空")
    text = _parse_upload(file.filename or "未命名", raw)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise HTTPException(400, "文档无有效文本内容")
    doc_id = store.add_document(file.filename or "未命名", len(raw), chunks)
    _rebuild_index()
    return {"id": doc_id, "name": file.filename, "chunk_count": len(chunks)}


@app.get("/api/documents")
def documents() -> list[dict]:
    return store.list_documents()


@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: int) -> dict:
    if not store.delete_document(doc_id):
        raise HTTPException(404, "文档不存在")
    _rebuild_index()
    return {"deleted": doc_id}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=10)
    alpha: float = Field(0.6, ge=0.0, le=1.0, description="向量检索权重")


def _hit_payload(rank: int, hit) -> dict:
    return {
        "rank": rank,
        "doc_id": hit.chunk.doc_id,
        "doc_name": hit.chunk.doc_name,
        "chunk_seq": hit.chunk.seq,
        "text": hit.chunk.text,
        "vector_score": hit.vector_score,
        "bm25_score": hit.bm25_score,
        "fusion_score": hit.fusion_score,
        "rerank_score": hit.rerank_score,
        "features": hit.features,
    }


@app.post("/api/search")
def search(req: AskRequest) -> dict:
    """检索调试接口：返回混合检索各路分数，供前端调试面板展示。"""
    hits = _index.search(req.question, top_k=req.top_k, alpha=req.alpha)
    return {"query": req.question, "hits": [_hit_payload(i + 1, h) for i, h in enumerate(hits)]}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    hits = _index.search(req.question, top_k=req.top_k, alpha=req.alpha)
    answer, mode = generate_answer(req.question, hits)
    return {
        "question": req.question,
        "answer": answer,
        "mode": mode,
        "citations": [_hit_payload(i + 1, h) for i, h in enumerate(hits)],
    }


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(BASE / "static" / "index.html")
