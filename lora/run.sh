#!/usr/bin/env bash
# Run a Python script of this folder inside the vLLM Ergo image, with the GPUs:
#   ./run.sh train.py --data rows.jsonl --out my_adapter
#
# The image has what the training code needs (PyTorch, Triton, safetensors,
# sentencepiece). Any environment with those packages and the GPUs works too:
#   python train.py --data rows.jsonl --out my_adapter
# ../container.sh explains the Docker and Apptainer settings.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec ../container.sh python3 "$@"
