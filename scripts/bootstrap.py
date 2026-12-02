"""First-run setup: download papers (if missing) and index the corpus. Idempotent.

Run automatically by the Docker entrypoint and by `run.sh`; safe to run again.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import settings  # noqa: E402
from scripts.download_corpus import download  # noqa: E402


def main() -> None:
    print("[bootstrap] ensuring knowledge base papers are present ...")
    download(settings.corpus_dir)

    from rag.pipeline import RAGPipeline  # heavy imports after download

    print("[bootstrap] loading embedding model and indexing corpus (first run downloads ~150 MB of models) ...")
    pipe = RAGPipeline()
    for r in pipe.ingest_directory(settings.corpus_dir, replace=False):
        print(f"  [{r.status:8}] {r.source}: {r.message}")
    print(f"[bootstrap] index ready: {len(pipe.store.chunks)} chunks from {len(pipe.store.sources())} documents")

    # warm the reranker so the first UI query is fast
    if settings.use_reranker:
        from rag.embeddings import get_reranker
        get_reranker().score("warm up", ["warm up"])


if __name__ == "__main__":
    main()
