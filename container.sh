#!/usr/bin/env bash
# Run a command inside the vLLM image that supports Ergo, with all GPUs visible:
#   ./container.sh vllm serve Amazon-FMR/Ergo ...     (what serve.sh does)
#   ./container.sh python3 train.py ...               (what lora/run.sh does)
#
# Docker is the default. To use Apptainer, build a .sif once and point ERGO_SIF at it:
#   apptainer pull vllm-ergo.sif docker://vllm/vllm-openai:amazon-fmr-ergo
#   export ERGO_SIF=$PWD/vllm-ergo.sif
#
# Inside the container the cookbook folder and the Hugging Face cache sit at their
# host paths. The command starts in the current directory, which therefore has to
# be inside the cookbook folder (serve.sh and lora/run.sh take care of that).
#
# Settings (environment variables):
#   ERGO_IMAGE           Docker image (default vllm/vllm-openai:amazon-fmr-ergo)
#   ERGO_SIF             Apptainer image file; switches from Docker to Apptainer
#   ERGO_MOUNTS          more host folders to mount, separated by spaces
#   ERGO_PASS_ENV        names of more variables to pass into the container
#   ERGO_APPTAINER_ARGS  extra options for `apptainer exec`
#   ERGO_CUDA_COMPAT=1   Apptainer on a host whose NVIDIA driver is older than the
#                        image's CUDA: load the image's compat libcuda first
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: $0 command [arguments]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${ERGO_IMAGE:-vllm/vllm-openai:amazon-fmr-ergo}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

# Variables passed into the container when they are set and not empty.
PASS="HF_HOME HF_TOKEN HF_HUB_OFFLINE VLLM_USE_RUST_FRONTEND VLLM_ENGINE_READY_TIMEOUT_S NCCL_CUMEM_ENABLE
  VLLM_ALLREDUCE_USE_SYMM_MEM PYTHONUNBUFFERED PYTHONDONTWRITEBYTECODE ERGO_MODEL_DIR ${ERGO_PASS_ENV:-}"
# shellcheck disable=SC2206
mounts=("$HERE" "$HF_HOME" ${ERGO_MOUNTS:-})

if [ -n "${ERGO_SIF:-}" ]; then
  for name in $PASS; do
    if [ -n "${!name:-}" ]; then export "APPTAINERENV_$name=${!name}"; fi
  done
  if [ -n "${ERGO_CUDA_COMPAT:-}" ]; then
    export APPTAINERENV_LD_LIBRARY_PATH=/usr/local/cuda/compat:/.singularity.d/libs
    export APPTAINERENV_LD_PRELOAD=
  fi
  binds=()
  for path in "${mounts[@]}"; do binds+=(--bind "$path"); done
  # shellcheck disable=SC2086
  exec apptainer exec --nv --cleanenv ${ERGO_APPTAINER_ARGS:-} "${binds[@]}" --pwd "$PWD" "$ERGO_SIF" "$@"
fi

# --network host: the server listens on several ports (one API server per data-parallel rank).
args=(--rm --gpus all --privileged --ipc=host --network host -w "$PWD")
for path in "${mounts[@]}"; do args+=(-v "$path:$path"); done
for name in $PASS; do
  if [ -n "${!name:-}" ]; then args+=(-e "$name=${!name}"); fi
done
exec docker run "${args[@]}" --entrypoint "$1" "$IMAGE" "${@:2}"
