#!/usr/bin/env bash
# Preprocess -> train -> evaluate -> baselines -> figures.
# Before running, place the inputs described in data/README.md.
# Overwrites the model and baseline rows of results/metrics.csv, and the figures.
# On Windows, run it in Git Bash: PYTHON=venv/Scripts/python.exe bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"

"$PYTHON" src/model.py --setup
[ -f data/processed/val.pt ] || "$PYTHON" src/preprocess.py --step eeg
# Needs the Qwen3-Embedding-8B model, so it is skipped when its output exists.
[ -f data/processed/token_bank_qwen3_8b/embeddings.pt ] || "$PYTHON" src/preprocess.py --step text
"$PYTHON" src/train.py
"$PYTHON" src/evaluate.py
"$PYTHON" src/baselines.py
"$PYTHON" src/plot.py --history outputs/baseline/epoch_history.json
