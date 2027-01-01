"""SQLite 存储：文档元数据 + 分块文本。向量索引在内存中由分块重建。"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .rag import Chunk

DB_PATH = Path(os.getenv("RAG_DB_PATH", "data/rag.db"))


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                text TEXT NOT NULL
            );
            """
        )


def add_document(name: str, size_bytes: int, chunks: list[str]) -> int:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO documents(name,size_bytes,chunk_count,created_at) VALUES(?,?,?,?)",
            (name, size_bytes, len(chunks), now),
        )
        doc_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks(doc_id,seq,text) VALUES(?,?,?)",
            [(doc_id, i, t) for i, t in enumerate(chunks)],
        )
    return int(doc_id)


def list_documents() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: int) -> bool:
    with _conn() as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        cur = conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    return cur.rowcount > 0


def load_chunks() -> list[Chunk]:
    with _conn() as conn:
        rows = conn.execute(
            """SELECT c.id, c.doc_id, d.name AS doc_name, c.seq, c.text
               FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.id"""
        ).fetchall()
    return [Chunk(**dict(r)) for r in rows]
