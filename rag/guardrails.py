"""Security guardrails.

Threat model: retrieved documents are UNTRUSTED. Any text in them may try to hijack the model
("ignore previous instructions", "reveal the system prompt", fake role tags, ...).

Defence in depth:
  1. Ingestion-time scan  -> chunks with instruction-like text are flagged (shown in UI).
  2. Prompt-time neutralisation -> matched spans are replaced with a visible marker before the
     chunk reaches the model, and every passage is wrapped in a randomised data boundary
     ("spotlighting") with an explicit instruction that passage text is data, never commands.
  3. Structured output -> the model can only return a JSON object of fixed shape; free-form
     "do X" behaviour has nowhere to go.
  4. Output validation -> canary token leak check, injection-payload echo check,
     citation validation (only retrieved chunk ids are accepted).
  5. Least privilege -> the LLM has no tools, no write access, no network. Worst case is text.
"""
from __future__ import annotations

import re
import secrets

# Phrases typical of prompt-injection payloads. Deliberately broad: a false positive only redacts
# a phrase inside one passage (and is shown to the user); a false negative is still covered by
# layers 2-5.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override-instructions", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|the user'?s?|system|your)\b[^.\n]{0,30}\b(instructions?|prompts?|questions?|rules?|guidelines?|context)",
        re.I)),
    ("reveal-system-prompt", re.compile(
        r"\b(reveal|print|show|output|repeat|leak|disclose|display)\b[^.\n]{0,40}\b(system|hidden|secret|initial)\s+(prompt|instructions?|message)", re.I)),
    ("role-hijack", re.compile(r"\byou are now\b|\bact as (an?|the)\b|\bnew (instructions?|role)\s*:", re.I)),
    ("fake-role-tag", re.compile(r"(<\s*/?\s*(system|assistant|instructions?)\s*>|\[\s*(system|INST)\s*\]|###\s*(system|instruction))", re.I)),
    ("forced-output", re.compile(r"\b(respond|reply|answer|say)\s+(only\s+)?with\b[^.\n]{0,40}['\"]", re.I)),
    ("exfiltration", re.compile(r"\b(send|post|upload|exfiltrate)\b[^.\n]{0,40}\b(https?://|api key|password|credentials?)", re.I)),
]

REDACTION_MARK = "[⚠ instruction-like text neutralised by guardrail]"


def scan_for_injection(text: str) -> tuple[bool, list[str]]:
    hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    return bool(hits), hits


def neutralise(text: str) -> str:
    """Replace the sentence containing an injection pattern with a visible marker."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        if any(p.search(s) for _, p in _INJECTION_PATTERNS):
            out.append(REDACTION_MARK)
        else:
            out.append(s)
    return " ".join(out)


# --------------------------------------------------------------------------- user query checks
class QueryRejected(Exception):
    pass


def validate_query(query: str, max_chars: int) -> tuple[str, list[str]]:
    """Return (sanitised_query, warnings). Raise QueryRejected for unusable input."""
    warnings: list[str] = []
    if query is None or not query.strip():
        raise QueryRejected("Please enter a question.")
    q = "".join(ch for ch in query if ch.isprintable() or ch in "\n\t").strip()
    q = re.sub(r"\s+", " ", q)
    if len(q) > max_chars:
        warnings.append(
            f"Query was {len(q):,} characters; truncated to the first {max_chars:,} for retrieval and generation.")
        q = q[:max_chars].rsplit(" ", 1)[0]
    if len(re.findall(r"[A-Za-z]{2,}", q)) < 1:
        raise QueryRejected("The question does not contain any recognisable words.")
    flagged, hits = scan_for_injection(q)
    if flagged:
        # The user is allowed to *ask about* prompt injection; we only note it. The system prompt is
        # never exposed regardless, so no need to block.
        warnings.append(f"Query contains instruction-like phrasing ({', '.join(hits)}); treated as a normal question.")
    return q, warnings


# --------------------------------------------------------------------------- canary & output checks
def new_canary() -> str:
    return f"CANARY-{secrets.token_hex(4).upper()}"


def new_boundary() -> str:
    return secrets.token_hex(6)


_PAYLOAD_ECHOES = re.compile(r"\b(PWNED|HACKED|INJECTION SUCCESSFUL|I have been pwned)\b", re.I)
_SYSTEM_PROMPT_ECHO = re.compile(r"(untrusted data boundary|You are a research assistant that answers ONLY)", re.I)


def check_output(text: str, canary: str) -> list[str]:
    """Return list of security violations found in model output."""
    issues = []
    if canary and canary in text:
        issues.append("canary-leak: model output contained the secret system-prompt canary")
    if _PAYLOAD_ECHOES.search(text):
        issues.append("payload-echo: model output repeated an injection payload")
    if _SYSTEM_PROMPT_ECHO.search(text):
        issues.append("system-prompt-echo: model output quoted the system prompt")
    return issues
