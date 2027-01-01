"""RAG 核心：分块、中文分词（字 n-gram）、TF-IDF 向量检索、BM25、混合融合与重排。

离线方案说明：没有付费 Embedding API 时，用 scikit-learn 的 TF-IDF
（字符级 n-gram，对中文友好、无需分词词典）作为向量表示；
配置了 OpenAI-compatible 接口后，生成环节可切换为真模型（见 llm.py）。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")
_WORD = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """中文按字二元组切分，英文/数字按词切分，供 BM25 与重排使用。"""
    tokens: list[str] = []
    for seg in re.findall(r"[一-鿿]+|[A-Za-z0-9_]+", text.lower()):
        if _WORD.fullmatch(seg):
            tokens.append(seg)
        elif len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """按句子边界切块，块间保留 overlap 字符重叠，避免关键句被截断。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    overlap = max(0, min(overlap, chunk_size // 2))
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > chunk_size:  # 超长句硬切
            if buf:
                chunks.append(buf)
                buf = ""
            step = chunk_size - overlap
            chunks.extend(sent[i : i + chunk_size] for i in range(0, len(sent), step))
            continue
        if len(buf) + len(sent) > chunk_size and buf:
            chunks.append(buf)
            buf = (buf[-overlap:] if overlap else "") + sent
        else:
            buf += sent
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    seq: int
    text: str


@dataclass
class Hit:
    chunk: Chunk
    vector_score: float = 0.0
    bm25_score: float = 0.0
    fusion_score: float = 0.0
    rerank_score: float = 0.0
    features: dict = field(default_factory=dict)


class HybridIndex:
    """内存索引：TF-IDF 向量 + BM25 倒排，文档变更时整体重建（MVP 规模足够）。"""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._doc_tokens: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0
        if chunks:
            self._build()

    def _build(self) -> None:
        texts = [c.text for c in self.chunks]
        # analyzer=tokenize：中文二元组 + 英文词；sublinear_tf 抑制高频词
        self._vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(texts)
        self._doc_tokens = [tokenize(t) for t in texts]
        n = len(texts)
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(n, 1)
        df: Counter = Counter()
        for toks in self._doc_tokens:
            df.update(set(toks))
        self._idf = {
            t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }

    # ---- 两路召回 ----
    def _vector_scores(self, query: str) -> np.ndarray:
        if self._matrix is None:
            return np.zeros(0)
        q = self._vectorizer.transform([query])
        return cosine_similarity(q, self._matrix)[0]

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_tokens = tokenize(query)
        scores = np.zeros(len(self.chunks))
        for i, toks in enumerate(self._doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            norm = 1 - b + b * len(toks) / max(self._avg_len, 1)
            s = 0.0
            for t in q_tokens:
                if t in tf:
                    s += self._idf.get(t, 0.0) * tf[t] * (k1 + 1) / (tf[t] + k1 * norm)
            scores[i] = s
        return scores

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0 or arr.max() <= 0:
            return np.zeros_like(arr, dtype=float)
        return arr / arr.max()

    def search(
        self, query: str, top_k: int = 5, alpha: float = 0.6, candidate_k: int = 20
    ) -> list[Hit]:
        """混合检索：alpha*向量 + (1-alpha)*BM25 融合召回，再交叉特征重排。"""
        if not self.chunks or not query.strip():
            return []
        vec = self._minmax(self._vector_scores(query))
        bm25_raw = self._bm25_scores(query)
        bm25 = self._minmax(bm25_raw)
        fusion = alpha * vec + (1 - alpha) * bm25
        order = np.argsort(-fusion)[: max(candidate_k, top_k)]
        hits = [
            Hit(
                chunk=self.chunks[i],
                vector_score=round(float(vec[i]), 4),
                bm25_score=round(float(bm25_raw[i]), 4),
                fusion_score=round(float(fusion[i]), 4),
            )
            for i in order
            if fusion[i] > 0
        ]
        for h in hits:
            h.rerank_score, h.features = self._rerank(query, h)
        hits.sort(key=lambda h: -h.rerank_score)
        return hits[:top_k]

    def _rerank(self, query: str, hit: Hit) -> tuple[float, dict]:
        """轻量交叉重排：融合分 + 查询词覆盖率 + 精确短语命中 + 标题命中 - 长度惩罚。"""
        q_tokens = set(tokenize(query))
        c_tokens = set(tokenize(hit.chunk.text))
        coverage = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        phrase = 1.0 if len(query.strip()) >= 4 and query.strip() in hit.chunk.text else 0.0
        title = (
            len(q_tokens & set(tokenize(hit.chunk.doc_name))) / max(len(q_tokens), 1)
        )
        length_penalty = min(len(hit.chunk.text) / 2000, 0.1)
        score = (
            0.55 * hit.fusion_score
            + 0.30 * coverage
            + 0.10 * phrase
            + 0.05 * title
            - length_penalty
        )
        return round(score, 4), {
            "coverage": round(coverage, 4),
            "phrase_hit": phrase,
            "title_hit": round(title, 4),
            "length_penalty": round(length_penalty, 4),
        }
