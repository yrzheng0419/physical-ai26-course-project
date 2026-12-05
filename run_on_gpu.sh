#!/usr/bin/env bash
# Run scripts/datagen/generate.py on one physical GPU.
# Usage: bash run_on_gpu.sh <gpu_index> <other generate.py arguments...>
# Isaac Sim's Fabric only supports cuda:0, so the chosen GPU is made the only
# visible CUDA device (it becomes cuda:0), and the Vulkan renderer is pointed
# at the same physical card.
set -e
GPU="$1"; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
unset DISPLAY
exec python scripts/datagen/generate.py "$@" \
  --device cuda:0 \
  --kit_args "--/renderer/activeGpu=$GPU --/renderer/multiGpu/enabled=false"
