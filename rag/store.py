"""Persistent vector store: FAISS (inner-product on L2-normalised vectors = cosine) + BM25.

Layout on disk (data/index/):
    faiss.index      FAISS IndexFlatIP
    vectors.npy      raw embeddings (lets us rebuild on delete without re-embedding)
    chunks.jsonl     chunk metadata + text, row-aligned with the vectors

The corpus is small (thousands of chunks), so exact search (Flat) is both fastest to build and
100% recall. For millions of chunks swap in IndexHNSWFlat / IVF-PQ (see README "Scaling").
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings
from .embeddings import get_embedder
from .models import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "be", "by",
         "with", "that", "this", "it", "as", "at", "from", "we", "our", "which", "what", "how", "does", "do"}


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class VectorStore:
    def __init__(self, index_dir: Path | None = None):
        self.dir = Path(index_dir or settings.index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.embedder = get_embedder()
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, self.embedder.dim), dtype="float32")
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        self.bm25: BM25Okapi | None = None
        self._load()

    # ------------------------------------------------------------------ persistence
    @property
    def _paths(self):
        return self.dir / "faiss.index", self.dir / "vectors.npy", self.dir / "chunks.jsonl", self.dir / "meta.json"

    def _load(self) -> None:
        idx_p, vec_p, chk_p, meta_p = self._paths
        if not (idx_p.exists() and vec_p.exists() and chk_p.exists()):
            return
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        if meta.get("embedder") and meta["embedder"] != self.embedder.name:
            # Embedding model changed -> stored vectors are incompatible. Start clean.
            self.reset()
            return
        self.vectors = np.load(vec_p)
        self.chunks = [Chunk.model_validate_json(line) for line in chk_p.read_text().splitlines() if line.strip()]
        self.index = faiss.read_index(str(idx_p))
        if self.index.ntotal != len(self.chunks):  # corrupted state -> rebuild from vectors
            self._rebuild()
        self._build_bm25()

    def _save(self) -> None:
        idx_p, vec_p, chk_p, meta_p = self._paths
        faiss.write_index(self.index, str(idx_p))
        np.save(vec_p, self.vectors)
        chk_p.write_text("\n".join(c.model_dump_json() for c in self.chunks))
        meta_p.write_text(json.dumps({"embedder": self.embedder.name, "dim": self.embedder.dim}))

    def _rebuild(self) -> None:
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        if len(self.vectors):
            self.index.add(self.vectors)

    def _build_bm25(self) -> None:
        self.bm25 = BM25Okapi([bm25_tokens(c.text) for c in self.chunks]) if self.chunks else None

    # ------------------------------------------------------------------ mutations
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed_documents([c.text for c in chunks])
        with self._lock:
            self.chunks.extend(chunks)
            self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
            self.index.add(vecs)
            self._build_bm25()
            self._save()

    def delete_source(self, source: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c.source != source]
            removed = len(self.chunks) - len(keep)
            if removed:
                self.chunks = [self.chunks[i] for i in keep]
                self.vectors = self.vectors[keep] if keep else np.zeros((0, self.embedder.dim), "float32")
                self._rebuild()
                self._build_bm25()
                self._save()
            return removed

    def reset(self) -> None:
        with self._lock:
            self.chunks = []
            self.vectors = np.zeros((0, self.embedder.dim), dtype="float32")
            self.index = faiss.IndexFlatIP(self.embedder.dim)
            self.bm25 = None
            for p in self._paths:
                p.unlink(missing_ok=True)

    # ------------------------------------------------------------------ queries
    def has_source(self, source: str) -> bool:
        return any(c.source == source for c in self.chunks)

    def sources(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for c in self.chunks:
            s = out.setdefault(c.source, {"chunks": 0, "pages": set(), "flagged": 0})
            s["chunks"] += 1
            s["pages"].add(c.page)
            s["flagged"] += int(c.injection_flag)
        return {k: {"chunks": v["chunks"], "pages": len(v["pages"]), "flagged_chunks": v["flagged"]}
                for k, v in sorted(out.items())}

    def _allowed(self, sources: list[str] | None) -> np.ndarray | None:
        if not sources:
            return None
        return np.array([c.source in sources for c in self.chunks], dtype=bool)

    def vector_search(self, query: str, k: int, sources: list[str] | None = None) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q = self.embedder.embed_query(query).reshape(1, -1)
        allowed = self._allowed(sources)
        # over-fetch when filtering, then apply metadata filter
        fetch = len(self.chunks) if allowed is not None else min(k, len(self.chunks))
        scores, ids = self.index.search(q, fetch)
        out = []
        for i, s in zip(ids[0], scores[0]):
            if i < 0 or (allowed is not None and not allowed[i]):
                continue
            out.append((int(i), float(s)))
            if len(out) >= k:
                break
        return out

    def bm25_search(self, query: str, k: int, sources: list[str] | None = None) -> list[tuple[int, float]]:
        if not self.bm25:
            return []
        toks = bm25_tokens(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        allowed = self._allowed(sources)
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
