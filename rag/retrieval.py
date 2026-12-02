"""Retrieval pipeline.

    query ──► dense (FAISS, top candidate_k) ─┐
          └─► sparse (BM25, top candidate_k) ─┴► Reciprocal Rank Fusion ─► near-duplicate removal
                                                    ─► cross-encoder rerank ─► top_k

Improvements over plain vector search (the brief asks for at least one):
  1. Hybrid search  - BM25 catches exact terms embeddings blur (numbers, acronyms: "BLEU 28.4", "DPR").
  2. RRF fusion     - rank-based, so no score calibration between BM25 and cosine is needed.
  3. Dedup          - drops near-identical passages (overlap regions, repeated abstracts) so top-k
                      context is diverse.
  4. Reranking      - a cross-encoder reads query+passage jointly; much more precise than bi-encoder
                      similarity, and gives a calibrated 0..1 score we use for the refusal decision.
  5. Metadata filter- restrict search to selected documents.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from .config import settings
from .embeddings import get_reranker
from .models import RetrievedChunk
from .store import VectorStore

Mode = Literal["vector", "hybrid", "hybrid+rerank"]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def remove_near_duplicates(store: VectorStore, ordered_ids: list[int], threshold: float) -> list[int]:
    kept: list[int] = []
    for i in ordered_ids:
        v = store.vectors[i]
        if all(float(np.dot(v, store.vectors[j])) < threshold for j in kept):
            kept.append(i)
    return kept


def retrieve(
    store: VectorStore,
    query: str,
    top_k: int | None = None,
    mode: Mode = "hybrid+rerank",
    sources: list[str] | None = None,
) -> list[RetrievedChunk]:
    top_k = top_k or settings.top_k
    cand_k = max(settings.candidate_k, top_k * 3)

    dense = store.vector_search(query, cand_k, sources)
    dense_scores = dict(dense)

    if mode == "vector":
        ids = [i for i, _ in dense]
        ids = remove_near_duplicates(store, ids, settings.dedup_threshold)[:top_k]
        return [RetrievedChunk(chunk=store.chunks[i], vector_score=dense_scores[i]) for i in ids]

    sparse = store.bm25_search(query, cand_k, sources)
    sparse_scores = dict(sparse)
    fused = reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in sparse]], settings.rrf_k)
    ordered = sorted(fused, key=fused.get, reverse=True)
    ordered = remove_near_duplicates(store, ordered, settings.dedup_threshold)

    def make(i: int) -> RetrievedChunk:
        vs = dense_scores.get(i)
        if vs is None:  # chunk came only from BM25: compute its cosine for display/threshold
            vs = float(np.dot(store.vectors[i], store.embedder.embed_query(query)))
        return RetrievedChunk(chunk=store.chunks[i], vector_score=vs, bm25_score=sparse_scores.get(i),
                              fused_score=fused[i])

    if mode == "hybrid" or not settings.use_reranker:
        return [make(i) for i in ordered[:top_k]]

    # rerank a bounded pool (cost is linear in pool size)
    pool = [make(i) for i in ordered[: max(top_k * 3, 15)]]
    scores = get_reranker().score(query, [r.chunk.text for r in pool])
    for r, s in zip(pool, scores):
        r.rerank_score = float(s)
    pool.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
    return pool[:top_k]
