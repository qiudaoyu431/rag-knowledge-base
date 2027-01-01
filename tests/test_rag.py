import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_DB_PATH"] = "data/test_rag.db"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rag import Chunk, HybridIndex, chunk_text, tokenize  # noqa: E402


def test_chunk_text_respects_size_and_overlap():
    text = "。".join(f"这是第{i}句话，内容用于测试分块逻辑" for i in range(40)) + "。"
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 260 for c in chunks)  # 含重叠拼接的容差


def test_tokenize_chinese_bigrams_and_english():
    toks = tokenize("年假制度 FastAPI 框架")
    assert "年假" in toks and "fastapi" in toks


def _index() -> HybridIndex:
    return HybridIndex(
        [
            Chunk(1, 1, "考勤制度.md", 0, "工龄满十年不满二十年的员工，年假为十天。"),
            Chunk(2, 2, "产品手册.md", 0, "云盘企业版每席位每月六十元，存储空间不限。"),
            Chunk(3, 1, "考勤制度.md", 1, "休息日加班优先安排调休，无法调休按两倍工资支付。"),
        ]
    )


def test_hybrid_search_ranks_relevant_first():
    hits = _index().search("年假有多少天", top_k=2)
    assert hits and hits[0].chunk.id == 1
    assert hits[0].vector_score > 0 and hits[0].rerank_score > 0


def test_search_empty_index():
    assert HybridIndex([]).search("任意问题") == []


def test_api_upload_ask_with_citation(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setenv("RAG_DB_PATH", str(db))
    import app.store as store

    monkeypatch.setattr(store, "DB_PATH", db)
    with TestClient(app) as client:
        content = "年假制度：工龄满十年的员工年假为十天，年假可拆分使用。".encode()
        r = client.post(
            "/api/documents",
            files={"file": ("制度.md", content, "text/markdown")},
        )
        assert r.status_code == 200 and r.json()["chunk_count"] >= 1
        r = client.post("/api/ask", json={"question": "年假有多少天？"})
        data = r.json()
        assert r.status_code == 200
        assert "十天" in data["answer"]
        assert data["citations"][0]["doc_name"] == "制度.md"
        assert client.get("/api/health").json()["documents"] >= 1


def test_api_rejects_unsupported_file():
    with TestClient(app) as client:
        r = client.post(
            "/api/documents", files={"file": ("x.exe", b"123", "application/octet-stream")}
        )
        assert r.status_code == 400
