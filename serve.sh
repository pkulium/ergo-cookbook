#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo (MXFP4) with vLLM on one node with 8x NVIDIA H200.
#   ./serve.sh [extra vllm serve options]
#
# This is the h200_dep2_tp4 preset of https://recipes.vllm.ai/Amazon-FMR/Ergo: two
# data-parallel ranks of four GPUs each, the experts spread over all eight GPUs, and
# the DSpark draft model for speculative decoding. One API server per rank comes up
# on :8100 and :8101; run ./router.sh to put both behind :8000.
#
# For other hardware (B300, GB200, GB300) or the MXFP8 and BF16 checkpoints, replace
# the `vllm serve` options below with the ones the recipe page gives for your preset.
# container.sh explains the Docker and Apptainer settings.
set -euo pipefail
cd "$(dirname "$0")"
export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-1}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}
export VLLM_ALLREDUCE_USE_SYMM_MEM=${VLLM_ALLREDUCE_USE_SYMM_MEM:-0}
exec ./container.sh vllm serve Amazon-FMR/Ergo \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-prefix-caching \
  --async-scheduling \
  --enable-expert-parallel \
  --port 8100 \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --data-parallel-multi-port-external-lb \
  --moe-backend marlin \
  --all2all-backend allgather_reducescatter \
  --attention-backend FLASHINFER \
  --max-num-seqs 32 \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --reasoning-parser ergo \
  --speculative-config '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --draft-kv-pool \
  "$@"
