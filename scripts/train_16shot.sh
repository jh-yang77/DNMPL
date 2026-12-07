#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
SEED="${SEED:-1}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing imagenet/}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${PACKAGE_ROOT}/train.py" \
  --root "${DATA_ROOT}" \
  --seed "${SEED}" \
  --output-dir "${OUTPUT_ROOT}/imagenet_16shot_seed${SEED}" \
  --dataset-config "${PACKAGE_ROOT}/configs/datasets/imagenet.yaml" \
  --config "${PACKAGE_ROOT}/configs/trainers/DNMPL/vit_b16_16shot.yaml"
