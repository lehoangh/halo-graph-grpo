#!/usr/bin/env bash
# One-GPU environmental GRPO on the graph task. Needs the vLLM server from ~/.cache/halo-vllm-extra/serve.sh.
# Usage: bash run_train.sh [config.yaml] [--key=value overrides...]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export HALO_SRC=${HALO_SRC:-$(ls -d "$HOME"/.cache/halo-graph-smoke/halo-*/ | head -1)}
venv=${HALO_TRAIN_VENV:-$HOME/.cache/halo-gpu-venv}
config=${1:-$here/graph-grpo-qwen3-4b-1gpu.yaml}
shift || true
cd "$here"
[[ -f data/train.jsonl ]] || PYTHONPATH="$HALO_SRC:$here" "$venv/bin/python" make_dataset.py data
# Ray actors inherit PYTHONPATH, so they can import graph_env.
export PYTHONPATH="$HALO_SRC:$here"
export LD_LIBRARY_PATH="$HOME/.cache/nvml-595.84${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"  # NVML matching the kernel driver
# Trainer and vLLM share one GPU; NCCL 2.31 refuses that weight-sync group unless this is set on both sides.
export NCCL_MULTI_RANK_GPU_ENABLE=1 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$venv/bin:$PATH"
exec "$venv/bin/torchrun" --nproc_per_node=1 --master_port="${MASTER_PORT:-29511}" train.py "$config" "$@"
