#!/usr/bin/env bash
# Serve Ergo with a LoRA adapter from train.py merged into the weights at load time
# (ergo_lora_plugin.py). Same ports and options as ../serve.sh; the server answers to
# the model names "ergo-lora" and "Amazon-FMR/Ergo".
#   ./serve_lora.sh [adapter folder] [extra vllm serve options]
#
# The adapter folder has to be visible inside the container: keep it in the cookbook
# folder, or add its location to ERGO_MOUNTS (see ../container.sh).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ADAPTER=$(realpath "${1:-$HERE/adapter}")
[ -f "$ADAPTER/adapter.safetensors" ] || { echo "no adapter.safetensors in $ADAPTER" >&2; exit 1; }
# vLLM finds the plugin through PYTHONPATH and the plugin finds the adapter through ERGO_LORA_ADAPTER.
export PYTHONPATH=$HERE
export ERGO_LORA_ADAPTER=$ADAPTER
export ERGO_PASS_ENV="PYTHONPATH ERGO_LORA_ADAPTER ${ERGO_PASS_ENV:-}"
exec "$HERE/../serve.sh" --served-model-name ergo-lora Amazon-FMR/Ergo "${@:2}"
