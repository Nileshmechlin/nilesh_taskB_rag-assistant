"""Typed data structures shared across the pipeline."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str              # e.g. "attention_is_all_you_need.pdf::p3::c2"
    source: str                # file name
    page: int                  # 1-based page number (1 for txt/md)
    chunk_index: int           # position of the chunk within the document
    text: str
    n_tokens: int
    injection_flag: bool = False      # chunk contains instruction-like text
    injection_matches: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    vector_score: Optional[float] = None   # cosine similarity
    bm25_score: Optional[float] = None
    fused_score: Optional[float] = None    # reciprocal rank fusion
    rerank_score: Optional[float] = None   # cross-encoder probability (0..1)

    @property
    def best_score(self) -> float:
        for s in (self.rerank_score, self.vector_score, self.fused_score):
            if s is not None:
                return float(s)
        return 0.0


class Citation(BaseModel):
    ref: str                   # "S1", "S2" ... as shown to the model
    chunk_id: str
    source: str
    page: int
    valid: bool = True         # citation points to a passage that was actually retrieved


class EvidenceClaim(BaseModel):
    claim: str
    citations: list[str] = Field(default_factory=list)   # ["S1", "S3"]
    support_score: float = 0.0                           # lexical support vs cited passages


class Answer(BaseModel):
    query: str
    status: Literal["answered", "insufficient_evidence", "rejected", "blocked", "error"]
    answer: str
    evidence: list[EvidenceClaim] = Field(default_factory=list)
    inference: list[str] = Field(default_factory=list)   # model reasoning NOT directly in sources
    conflicts: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    security_events: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    groundedness: float = 0.0
    relevance: float = 0.0
    citation_validity: float = 0.0
    latency_ms: float = 0.0
    timings: dict[str, float] = Field(default_factory=dict)
    model: str = ""


class IngestResult(BaseModel):
    source: str
    status: Literal["ingested", "skipped", "failed"]
    message: str
    pages: int = 0
    chunks: int = 0
