"""Download the public AI research papers that form the knowledge base (free, from arXiv).

Usage:  python scripts/download_corpus.py            # skips files already present
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import settings  # noqa: E402

PAPERS = {
    # file name                              arXiv id     topic
    "attention_is_all_you_need.pdf":        ("1706.03762", "transformer architecture"),
    "rag_lewis_2020.pdf":                   ("2005.11401", "retrieval-augmented generation"),
    "dense_passage_retrieval.pdf":          ("2004.04906", "embeddings / vector search"),
    "sentence_bert.pdf":                    ("1908.10084", "sentence embeddings"),
    "react_reasoning_acting.pdf":           ("2210.03629", "agentic AI systems"),
    "indirect_prompt_injection.pdf":        ("2302.12173", "prompt injection"),
    "selfcheckgpt_hallucination.pdf":       ("2303.08896", "hallucination detection / evaluation"),
}


def download(dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, (arxiv_id, topic) in PAPERS.items():
        path = dest / name
        if path.exists() and path.stat().st_size > 10_000:
            print(f"  ✓ {name} (cached)")
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=60, headers={"User-Agent": "rag-assessment/1.0"})
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                path.write_bytes(r.content)
                print(f"  ↓ {name}  [{topic}]  {len(r.content) // 1024} KB")
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    errors.append(f"{name}: {exc}")
                    print(f"  ✗ {name}: {exc}")
                time.sleep(2 * (attempt + 1))
        time.sleep(1)  # be polite to arXiv
    return errors


if __name__ == "__main__":
    print(f"Downloading knowledge base to {settings.corpus_dir}")
    errs = download(settings.corpus_dir)
    sys.exit(1 if len(errs) == len(PAPERS) else 0)
