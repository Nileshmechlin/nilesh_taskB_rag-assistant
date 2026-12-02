#!/usr/bin/env bash
# Local (non-Docker) single command:  ./run.sh
# Requires Python 3.10+ and Ollama installed (https://ollama.com). Creates .venv on first run.
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"

if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi

if [ "${LLM_PROVIDER:-ollama}" = "ollama" ]; then
  command -v ollama >/dev/null || { echo "Ollama not found: install from https://ollama.com or use docker compose up"; exit 1; }
  curl -s http://localhost:11434/api/tags >/dev/null || (ollama serve >/dev/null 2>&1 &) ; sleep 2
  ollama list | grep -q "${MODEL%%:*}" || ollama pull "$MODEL"
fi

.venv/bin/python scripts/bootstrap.py
exec .venv/bin/streamlit run app.py --server.maxUploadSize=25
