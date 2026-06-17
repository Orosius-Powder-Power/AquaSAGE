#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/AquaSAGE}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets/UIE}"
RUN_DIR="${RUN_DIR:-/root/autodl-tmp/AquaSAGE-runs}"
CONFIG="${CONFIG:-configs/train.yaml}"

cd "${PROJECT_DIR}"

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt

mkdir -p "${RUN_DIR}"
AQUASAGE_DATA_ROOT="${DATA_ROOT}" AQUASAGE_RUN_DIR="${RUN_DIR}" \
python -m aquasage.training.train --config "${CONFIG}"

echo "Best checkpoint: ${RUN_DIR}/best.pt"
