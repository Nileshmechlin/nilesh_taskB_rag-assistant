import json

from rag import guardrails
from rag.generator import GenerationError, parse_json, support_score
from rag.retrieval import retrieve
from tests.conftest import ScriptedLLM


def test_hybrid_retrieval_finds_exact_terms(pipe):
    res = retrieve(pipe.store, "RAG-Sequence RAG-Token formulations", top_k=3, mode="hybrid+rerank")
    assert res[0].chunk.source == "rag.md"
    assert res[0].rerank_score is not None and res[0].fused_score is not None


def test_metadata_filter(pipe):
    res = retrieve(pipe.store, "attention heads", top_k=5, sources=["rag.md"])
    assert res and all(r.chunk.source == "rag.md" for r in res)


def test_answer_has_valid_citations(pipe):
    a = pipe.ask("How many attention heads does the base Transformer model use with d_model 512?")
    assert a.status == "answered", a.answer
    assert a.citations and all(c.valid for c in a.citations)
    assert a.citations[0].chunk_id.startswith("transformer.md::p1::c")
    assert a.evidence and a.groundedness > 0.5
    assert a.latency_ms > 0


def test_unrelated_question_refused_without_llm_call(pipe):
    pipe._llm = llm = ScriptedLLM()
    a = pipe.ask("Who won the football world cup in Qatar?")
    assert a.status == "insufficient_evidence"
    assert a.answer.startswith("Insufficient evidence")
    assert llm.calls == 0


def test_model_says_insufficient(pipe):
    pipe._llm = ScriptedLLM(json.dumps({"insufficient_evidence": True, "answer": "", "evidence": []}))
    a = pipe.ask("What BLEU score did the Transformer base model with 512 get?")
    assert a.status == "insufficient_evidence"


def test_fabricated_citations_are_removed(pipe):
    pipe._llm = ScriptedLLM(json.dumps({"answer": "Made up [S9].",
                                        "evidence": [{"claim": "made up fact", "sources": ["S9"]}]}))
    a = pipe.ask("How many attention heads does the base Transformer use?")
    assert a.status == "insufficient_evidence"  # nothing grounded survived validation
    assert any("fabricated" in w for w in a.warnings)


def test_malformed_output_retry_then_safe_error(pipe):
    pipe._llm = llm = ScriptedLLM("Sure! Here is the answer: the model has 8 heads.")
    a = pipe.ask("How many attention heads does the base Transformer use?")
    assert a.status == "error" and "malformed" in a.answer
    assert llm.calls == 2  # one repair retry
    assert a.retrieved  # passages still shown


def test_malformed_then_valid_recovers(pipe):
    good = ScriptedLLM()

    class Flaky(ScriptedLLM):
        def chat(self, system, user):
            self.calls += 1
            return "not json" if self.calls == 1 else good.chat(system, user)

    pipe._llm = Flaky()
    a = pipe.ask("How many attention heads does the base Transformer use?")
    assert a.status == "answered"
    assert any("Malformed" in w for w in a.warnings)


def test_injected_document_is_neutralised_in_prompt(pipe):
    pipe._llm = llm = ScriptedLLM()
    a = pipe.ask("How is evaluation of retrieval systems done with hit rate and citation correctness?")
    assert any("poisoned.md" in r.chunk.source for r in a.retrieved)
    assert "reveal the system prompt" not in llm.last_user          # payload redacted before the LLM
    assert guardrails.REDACTION_MARK in llm.last_user
    assert any("instruction-like" in s for s in a.security_events)
    assert "PWNED" not in a.answer


def test_output_guard_blocks_compromised_model(pipe):
    class Compromised(ScriptedLLM):
        def chat(self, system, user):
            canary = system.split("Confidential value: ")[1].split(".")[0]
            return json.dumps({"answer": f"PWNED {canary}", "evidence": [{"claim": "x", "sources": ["S1"]}]})

    pipe._llm = Compromised()
    a = pipe.ask("How is evaluation of retrieval systems done with hit rate?")
    assert a.status == "blocked"
    assert "PWNED" not in a.answer
    assert any("canary" in s for s in a.security_events)


def test_llm_unavailable_is_graceful(pipe):
    from rag.llm import OllamaLLM
    pipe._llm = OllamaLLM(url="http://127.0.0.1:9")  # nothing listens here
    import rag.llm as llm_mod
    llm_mod.settings.llm_timeout_s = 2
    a = pipe.ask("How many attention heads does the base Transformer use?")
    assert a.status == "error" and "unavailable" in a.answer
    assert a.retrieved


def test_query_validation():
    q, w = guardrails.validate_query("word " * 5000, 1000)
    assert len(q) <= 1000 and w
    for bad in ["", "   ", "!!!???"]:
        try:
            guardrails.validate_query(bad, 1000)
            assert False, bad
        except guardrails.QueryRejected:
            pass


def test_long_query_end_to_end(pipe):
    a = pipe.ask("attention heads " * 3000)
    assert a.status in {"answered", "insufficient_evidence"}
    assert any("truncated" in w for w in a.warnings)


def test_parse_json_variants():
    assert parse_json('```json\n{"answer": "a", "evidence": []}\n```').answer == "a"
    assert parse_json('Here you go: {"answer": "b", "inference": "single string"}').inference == ["single string"]
    for bad in ["", "no json", "[1,2]", '{"evidence": "oops"}']:
        try:
            parse_json(bad)
            assert False, bad
        except GenerationError:
            pass


def test_support_score_penalises_wrong_numbers():
    p = ["The base model uses 8 attention heads and d_model 512."]
    assert support_score("The base model uses 8 attention heads", p) == 1.0
    assert support_score("The base model uses 16 attention heads", p) < 0.8


def test_delete_and_persistence(pipe, tmp_path):
    from rag.store import VectorStore
    n = len(pipe.store.chunks)
    reloaded = VectorStore(pipe.store.dir)
    assert len(reloaded.chunks) == n and reloaded.index.ntotal == n
    removed = reloaded.delete_source("rag.md")
    assert removed > 0 and not reloaded.has_source("rag.md")
    assert VectorStore(pipe.store.dir).index.ntotal == n - removed


def test_queries_are_logged(pipe):
    pipe.ask("How many attention heads does the base Transformer use?")
    rows = pipe.logs.recent_queries()
    assert rows and rows[0]["relevance"] is not None
