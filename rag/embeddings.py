"""Embedding and reranking models (free, local, CPU-friendly).

- Embeddings: BAAI/bge-small-en-v1.5 (384-d, 33M params, strong on MTEB retrieval for its size).
- Reranker:   cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params, ~10 ms / pair on CPU).

A dependency-free "hash" embedder exists ONLY for offline unit tests / CI (EMBEDDING_BACKEND=hash).
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

import numpy as np

from .config import settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self._query_prefix + text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, dtype="float32")[0]


_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder(Embedder):
    """Feature-hashed bag of words + bigrams. Deterministic; for tests only."""

    def __init__(self, dim: int = 512):
        self.name, self.dim = "hash-bow", dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        toks = _WORD.findall(text.lower())
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), "float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model)


# --------------------------------------------------------------------------- reranker
class Reranker:
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=512)
        self.name = model_name

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        logits = self.model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [1.0 / (1.0 + math.exp(-float(x))) for x in np.atleast_1d(logits)]  # sigmoid -> 0..1


class LexicalReranker(Reranker):
    """Query-term coverage. Test fallback only."""

    name = "lexical-coverage"
    _STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "what",
             "how", "which", "does", "do", "did", "by", "with", "that", "this", "it", "be", "as", "at", "from"}

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = {t for t in _WORD.findall(query.lower()) if t not in self._STOP}
        if not q:
            return [0.0] * len(passages)
        return [len(q & set(_WORD.findall(p.lower()))) / len(q) for p in passages]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    if settings.embedding_backend == "hash":
        return LexicalReranker()
    return CrossEncoderReranker(settings.reranker_model)
