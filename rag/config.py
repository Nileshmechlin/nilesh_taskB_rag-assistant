"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    # --- paths -------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    # --- chunking ----------------------------------------------------------
    # ~180-230 words per chunk: one paragraph/sub-section of a paper. See README "Chunking rationale".
    chunk_size_tokens: int = int(_env("CHUNK_SIZE", "300"))
    chunk_overlap_tokens: int = int(_env("CHUNK_OVERLAP", "50"))
    min_chunk_tokens: int = int(_env("MIN_CHUNK_TOKENS", "25"))

    # --- models ------------------------------------------------------------
    embedding_backend: str = _env("EMBEDDING_BACKEND", "sentence-transformers")  # or "hash" (offline tests)
    embedding_model: str = _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    use_reranker: bool = _env("USE_RERANKER", "true").lower() == "true"

    llm_provider: str = _env("LLM_PROVIDER", "ollama")  # "ollama" | "groq"
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "qwen2.5:3b")
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "llama-3.1-8b-instant")
    llm_timeout_s: int = int(_env("LLM_TIMEOUT", "180"))
    llm_temperature: float = float(_env("LLM_TEMPERATURE", "0.0"))

    # --- retrieval ---------------------------------------------------------
    top_k: int = int(_env("TOP_K", "5"))
    candidate_k: int = int(_env("CANDIDATE_K", "20"))  # pool size per retriever before fusion
    rrf_k: int = 60
    dedup_threshold: float = float(_env("DEDUP_THRESHOLD", "0.92"))

    # --- grounding / refusal ----------------------------------------------
    # Minimum cross-encoder sigmoid score of the best passage to even attempt an answer.
    min_rerank_score: float = float(_env("MIN_RERANK_SCORE", "0.10"))
    # Used when reranker is disabled: minimum cosine similarity of best passage.
    min_vector_score: float = float(_env("MIN_VECTOR_SCORE", "0.45"))

    # --- guardrails --------------------------------------------------------
    max_query_chars: int = int(_env("MAX_QUERY_CHARS", "1000"))
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "25"))


settings = Settings()
