"""离线评测：用示例文档 + 测试集跑 Recall@k 与引用命中率，输出真实报告。

用法：python scripts/evaluate.py   （结果写入 docs/评测报告.md）
指标定义：
  Recall@k   = 期望文档出现在前 k 条召回中的问题占比
  引用命中率 = 答案引用片段中包含期望关键词的问题占比
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["RAG_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "eval.db")

from fastapi.testclient import TestClient  # noqa: E402

import app.store as store  # noqa: E402

store.DB_PATH = Path(os.environ["RAG_DB_PATH"])
from app.main import app  # noqa: E402


def main() -> None:
    questions = json.loads((ROOT / "data/eval_questions.json").read_text("utf-8"))
    rows = []
    with TestClient(app) as client:
        for doc in sorted((ROOT / "data/sample_docs").glob("*.md")):
            r = client.post(
                "/api/documents",
                files={"file": (doc.name, doc.read_bytes(), "text/markdown")},
            )
            r.raise_for_status()
        for q in questions:
            data = client.post(
                "/api/ask", json={"question": q["question"], "top_k": 5}
            ).json()
            cites = data["citations"]
            recall1 = bool(cites) and cites[0]["doc_name"] == q["expected_doc"]
            recall5 = any(c["doc_name"] == q["expected_doc"] for c in cites)
            joined = "".join(c["text"] for c in cites)
            cite_hit = any(k in joined for k in q["keywords"])
            rows.append((q["question"], recall1, recall5, cite_hit))
    n = len(rows)
    r1 = sum(r[1] for r in rows) / n
    r5 = sum(r[2] for r in rows) / n
    ch = sum(r[3] for r in rows) / n
    lines = [
        "# 评测报告（离线抽取式模式，示例文档 3 篇）",
        "",
        f"- 测试问题数：{n}",
        f"- Recall@1：{r1:.1%}",
        f"- Recall@5：{r5:.1%}",
        f"- 引用命中率：{ch:.1%}",
        "",
        "| 问题 | Recall@1 | Recall@5 | 引用命中 |",
        "|---|---|---|---|",
    ]
    for q, a, b, c in rows:
        lines.append(f"| {q} | {'✓' if a else '✗'} | {'✓' if b else '✗'} | {'✓' if c else '✗'} |")
    report = "\n".join(lines) + "\n"
    (ROOT / "docs/评测报告.md").write_text(report, "utf-8")
    print(report)


if __name__ == "__main__":
    main()
