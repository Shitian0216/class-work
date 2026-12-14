#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${MIMIC_PYTHON:-python3}"
if [[ -z "${MIMIC_PYTHON:-}" && -x .venv/bin/python ]]; then
    python_bin="$PWD/.venv/bin/python"
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export XDG_CACHE_HOME="$PWD/.cache"
export CUDA_CACHE_PATH="$PWD/.cache/cuda"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
workers="${#devices[@]}"
options=(--output "runs/stage2_$(date +%Y%m%d_%H%M%S)" --tensorboard)

if (( workers < 2 )); then
    exec "$python_bin" -u -m multi_robot_mimic.train "${options[@]}" "$@"
fi
exec "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node "$workers" \
    --module multi_robot_mimic.train "${options[@]}" "$@"
