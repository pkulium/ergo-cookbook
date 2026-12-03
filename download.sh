#!/usr/bin/env bash
# Download the MXFP4 checkpoint (626 GB) and the DSpark draft model (6.5 GB) into the
# Hugging Face cache: $HF_HOME, default ~/.cache/huggingface.
# Needs: uv pip install huggingface_hub (part of requirements.txt)
set -euo pipefail
hf download Amazon-FMR/Ergo-dspark
hf download Amazon-FMR/Ergo --max-workers 16
