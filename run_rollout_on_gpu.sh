#!/usr/bin/env bash
# Run scripts/rollout.py on one physical GPU (same trick as run_on_gpu.sh).
# Usage: bash run_rollout_on_gpu.sh <gpu_index> <other rollout.py arguments...>
set -e
GPU="$1"; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
unset DISPLAY
exec python scripts/rollout.py "$@" \
  --device cuda:0 \
  --kit_args "--/renderer/activeGpu=$GPU --/renderer/multiGpu/enabled=false"
