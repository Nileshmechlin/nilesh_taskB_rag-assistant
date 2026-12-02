"""Run the evaluation dataset from the command line (the UI has the same button).

    python scripts/run_eval.py [--top-k 5] [--mode hybrid+rerank]
Writes eval/results/metrics.json and eval/results/per_question.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.evaluation import run_evaluation  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid+rerank", choices=["vector", "hybrid", "hybrid+rerank"])
    args = ap.parse_args()
    pipe = RAGPipeline()
    res = run_evaluation(pipe, top_k=args.top_k, mode=args.mode,
                         progress=lambda i, n, qid: print(f"[{i}/{n}] {qid}", flush=True))
    print(json.dumps(res["metrics"], indent=2))
