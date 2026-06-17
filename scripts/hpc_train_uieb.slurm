#!/usr/bin/env bash
#SBATCH -J aquasage_uieb
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH -o /home/honghaoyang/scratch/AquaSAGE-runs/logs/%x-%j.out
#SBATCH -e /home/honghaoyang/scratch/AquaSAGE-runs/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/honghaoyang/project/AquaSAGE}"
DATA_ROOT="${AQUASAGE_DATA_ROOT:-/home/honghaoyang/scratch/datasets/AquaSAGE-UIEB}"
RUN_DIR="${AQUASAGE_RUN_DIR:-/home/honghaoyang/scratch/AquaSAGE-runs/uieb}"
EVAL_DIR="${AQUASAGE_EVAL_DIR:-/home/honghaoyang/scratch/AquaSAGE-runs/eval_uieb}"
CONDA_ENV="${CONDA_ENV:-hhy}"

mkdir -p /home/honghaoyang/scratch/AquaSAGE-runs/logs "${RUN_DIR}" "${EVAL_DIR}"

source ~/.bashrc
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"

echo "Job started at: $(date)"
hostname
nvidia-smi || true
python --version
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
PY

AQUASAGE_DATA_ROOT="${DATA_ROOT}" \
AQUASAGE_RUN_DIR="${RUN_DIR}" \
python -m aquasage.training.train --config configs/train_uieb.yaml

AQUASAGE_DATA_ROOT="${DATA_ROOT}" \
python -m aquasage.training.evaluate \
  --config configs/eval_uieb.yaml \
  --checkpoint "${RUN_DIR}/best.pt" \
  --output-dir "${EVAL_DIR}" \
  --save-images

mkdir -p "${PROJECT_DIR}/weights"
cp "${RUN_DIR}/best.pt" "${PROJECT_DIR}/weights/aquasage_best.pt"

echo "Job finished at: $(date)"
