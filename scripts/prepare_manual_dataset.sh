#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets}"
OUTPUT="${OUTPUT:-${DATA_ROOT}/AquaSAGE-Combined}"
MODE="${MODE:-symlink}"

if [ $# -lt 3 ]; then
  echo "Usage: DATA_ROOT=/root/autodl-tmp/datasets $0 <prefix> <input_dir> <target_dir>"
  echo "Example: $0 lsui /root/autodl-tmp/datasets/LSUI/input /root/autodl-tmp/datasets/LSUI/target"
  exit 1
fi

PREFIX="$1"
INPUT_DIR="$2"
TARGET_DIR="$3"

python -m aquasage.training.prepare_data \
  --input-dir "${INPUT_DIR}" \
  --target-dir "${TARGET_DIR}" \
  --output-dir "${OUTPUT}" \
  --val-ratio "${VAL_RATIO:-0.1}" \
  --mode "${MODE}" \
  --prefix "${PREFIX}"
