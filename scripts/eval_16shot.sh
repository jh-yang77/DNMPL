#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
SEED="${SEED:-1}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing imagenet/}"
OOD_ROOT="${OOD_ROOT:?Set OOD_ROOT to the directory containing the OOD datasets}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the seed-specific checkpoint_selected file}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${PACKAGE_ROOT}/evaluate.py" \
  --checkpoint "${CHECKPOINT}" \
  --data-root "${DATA_ROOT}" \
  --ood-root "${OOD_ROOT}" \
  --seed "${SEED}" \
  --output-dir "${OUTPUT_ROOT}/eval_seed${SEED}" \
  --dataset-config "${PACKAGE_ROOT}/configs/datasets/imagenet.yaml" \
  --trainer-config "${PACKAGE_ROOT}/configs/trainers/DNMPL/vit_b16_16shot.yaml" \
  --batch-size "${BATCH_SIZE:-64}" \
  --workers 8 \
  --num-concepts 128 \
  --per-class-topk 3 \
  --response-temperature 100
