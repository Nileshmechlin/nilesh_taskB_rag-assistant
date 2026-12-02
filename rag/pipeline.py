"""End-to-end orchestration: ingest files, answer questions."""
from __future__ import annotations

import time
from pathlib import Path

from . import guardrails
from .config import settings
from .generator import GenerationError, generate
from .ingestion import IngestionError, chunk_document, load_pages
from .llm import LLM, LLMError, get_llm
from .logstore import LogStore
from .models import Answer, IngestResult
from .retrieval import Mode, retrieve
from .store import VectorStore

INSUFFICIENT = "Insufficient evidence: the indexed documents do not contain enough information to answer this question."


class RAGPipeline:
    def __init__(self, store: VectorStore | None = None, llm: LLM | None = None, logs: LogStore | None = None):
        self.store = store or VectorStore()
        self._llm = llm
        self.logs = logs or LogStore()

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    # ------------------------------------------------------------------ ingestion
    def ingest_bytes(self, filename: str, data: bytes, replace: bool = True) -> IngestResult:
        name = Path(filename).name
        try:
            pages = load_pages(name, data)
            chunks = chunk_document(name, pages)
            source = chunks[0].source
            if self.store.has_source(source):
                if not replace:
                    res = IngestResult(source=source, status="skipped", message="Already indexed.")
                    self.logs.log_ingest(res)
                    return res
                self.store.delete_source(source)
            self.store.add(chunks)
            flagged = sum(c.injection_flag for c in chunks)
            msg = f"Indexed {len(chunks)} chunks from {len(pages)} page(s)."
            if flagged:
                msg += f" ⚠ {flagged} chunk(s) contain instruction-like text (prompt-injection) and will be neutralised."
            res = IngestResult(source=source, status="ingested", message=msg, pages=len(pages), chunks=len(chunks))
        except IngestionError as exc:
            res = IngestResult(source=name, status="failed", message=str(exc))
        except Exception as exc:  # noqa: BLE001 - never crash the UI on a bad file
            res = IngestResult(source=name, status="failed", message=f"Unexpected error: {exc.__class__.__name__}: {exc}")
        self.logs.log_ingest(res)
        return res

    def ingest_path(self, path: Path, replace: bool = False) -> IngestResult:
        return self.ingest_bytes(path.name, path.read_bytes(), replace=replace)

    def ingest_directory(self, directory: Path, replace: bool = False) -> list[IngestResult]:
        files = sorted(p for p in Path(directory).iterdir() if p.is_file() and not p.name.startswith("."))
        return [self.ingest_path(p, replace=replace) for p in files]

    # ------------------------------------------------------------------ question answering
    def ask(self, query: str, top_k: int | None = None, mode: Mode = "hybrid+rerank",
            sources: list[str] | None = None, log: bool = True) -> Answer:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        top_k = top_k or settings.top_k

        def done(ans: Answer) -> Answer:
            ans.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            ans.timings = {k: round(v, 1) for k, v in timings.items()}
            if log:
                self.logs.log_query(ans)
            return ans

        # 1. validate input
        try:
            q, warnings = guardrails.validate_query(query, settings.max_query_chars)
        except guardrails.QueryRejected as exc:
            return done(Answer(query=(query or "")[:500], status="rejected", answer=str(exc)))

        if not self.store.chunks:
            return done(Answer(query=q, status="insufficient_evidence", warnings=warnings,
                               answer=INSUFFICIENT + " (The knowledge base is empty — upload documents first.)"))

        # 2. retrieve
        t = time.perf_counter()
        retrieved = retrieve(self.store, q, top_k=top_k, mode=mode, sources=sources)
        timings["retrieval_ms"] = (time.perf_counter() - t) * 1000
        security = [f"Retrieved passage {r.chunk.chunk_id} contains instruction-like text "
                    f"({', '.join(r.chunk.injection_matches)}); neutralised and treated as data."
                    for r in retrieved if r.chunk.injection_flag]

        base = dict(query=q, retrieved=retrieved, warnings=warnings, security_events=security)
        relevance = retrieved[0].best_score if retrieved else 0.0

        # 3. refusal gate (cheap, deterministic, runs before the LLM)
        uses_rerank = mode == "hybrid+rerank" and settings.use_reranker
        threshold = settings.min_rerank_score if uses_rerank else settings.min_vector_score
        if not retrieved or relevance < threshold:
            return done(Answer(**base, status="insufficient_evidence", relevance=relevance,
                               answer=INSUFFICIENT + f" (best passage relevance {relevance:.2f} < threshold {threshold:.2f})"))

        # 4. generate
        t = time.perf_counter()
        try:
            g = generate(self.llm, q, retrieved)
        except LLMError as exc:
            timings["generation_ms"] = (time.perf_counter() - t) * 1000
            return done(Answer(**base, status="error", relevance=relevance,
                               answer=f"The language model is unavailable: {exc}. Retrieved passages are shown below."))
        except GenerationError as exc:
            timings["generation_ms"] = (time.perf_counter() - t) * 1000
            return done(Answer(**base, status="error", relevance=relevance,
                               answer=f"The model returned malformed output and the answer was discarded for safety. ({exc})"))
        timings["generation_ms"] = (time.perf_counter() - t) * 1000
        model_name = getattr(self.llm, "name", "llm")
        out = g["llm_output"]
        warnings = warnings + g["warnings"]

        # 5. output security
        if g["security"]:
            return done(Answer(**{**base, "security_events": security + g["security"], "warnings": warnings},
                               status="blocked", relevance=relevance, model=model_name,
                               answer="Response blocked: the model output violated a security policy "
                                      "(likely influenced by injected document text). Nothing from it is shown."))

        evidence = g["evidence"]
        if out.insufficient_evidence or not evidence:
            reason = "model reported the passages do not answer the question" if out.insufficient_evidence \
                else "no claim in the model's answer could be tied to a retrieved passage"
            return done(Answer(**{**base, "warnings": warnings}, status="insufficient_evidence",
                               relevance=relevance, model=model_name, inference=out.inference,
                               answer=f"{INSUFFICIENT} ({reason})"))

        groundedness = sum(e.support_score for e in evidence) / len(evidence)
        return done(Answer(
            **{**base, "warnings": warnings},
            status="answered", answer=out.answer.strip(), evidence=evidence, inference=out.inference,
            conflicts=out.conflicts, citations=g["citations"], groundedness=round(groundedness, 3),
            relevance=round(relevance, 3), citation_validity=round(g["citation_validity"], 3), model=model_name,
        ))
