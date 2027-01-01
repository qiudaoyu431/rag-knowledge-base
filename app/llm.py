"""生成环节：有 OpenAI-compatible 配置时走真模型，否则抽取式回答。

环境变量：
  LLM_BASE_URL  如 https://api.openai.com/v1（或任意兼容服务）
  LLM_API_KEY   密钥（切勿提交到仓库）
  LLM_MODEL     如 gpt-4o-mini / qwen-plus / deepseek-chat
无配置时不报错：从召回片段中抽取与问题最相关的句子拼装答案，并标注引用，
保证离线可演示、答案可溯源、不编造。
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .rag import Hit, tokenize

_SENT = re.compile(r"[^。！？!?\n]+[。！？!?]?")


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"))


def _extractive_answer(question: str, hits: list[Hit]) -> str:
    q_tokens = set(tokenize(question))
    picked: list[tuple[float, int, str]] = []
    for idx, hit in enumerate(hits):
        for sent in _SENT.findall(hit.chunk.text):
            sent = sent.strip().lstrip("#").strip()
            if len(sent) < 8:
                continue
            overlap = len(q_tokens & set(tokenize(sent)))
            score = overlap + hit.rerank_score
            picked.append((score, idx, sent))
    picked.sort(key=lambda x: -x[0])
    seen, parts = set(), []
    for _, idx, sent in picked:
        if sent in seen:
            continue
        seen.add(sent)
        parts.append(f"{sent}[{idx + 1}]")
        if len(parts) >= 4:
            break
    if not parts:
        return "知识库中未检索到与该问题相关的内容，请换个问法或先上传相关文档。"
    return "根据知识库检索结果：" + "".join(parts)


def _llm_answer(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] 来源《{h.chunk.doc_name}》：{h.chunk.text}"
        for i, h in enumerate(hits)
    )
    payload = {
        "model": os.environ["LLM_MODEL"],
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": "你是企业知识库助手。只能依据给定资料回答，"
                "每条结论后标注引用编号如[1]；资料不足时明确说不知道，不要编造。",
            },
            {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
        ],
    }
    req = urllib.request.Request(
        os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['LLM_API_KEY']}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()


def generate_answer(question: str, hits: list[Hit]) -> tuple[str, str]:
    """返回 (答案, 模式)。LLM 调用失败时自动降级为抽取式，保证可用性。"""
    if not hits:
        return "知识库中未检索到与该问题相关的内容，请换个问法或先上传相关文档。", "extractive"
    if llm_configured():
        try:
            return _llm_answer(question, hits), "llm"
        except Exception:
            pass  # 降级不中断服务，模式字段会如实标注
    return _extractive_answer(question, hits), "extractive"
