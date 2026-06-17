#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/AquaSAGE}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/AquaSAGE-runs}"
CONFIG="${CONFIG:-configs/train_uieb.yaml}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval_uieb.yaml}"
DOWNLOAD_UIEB="${DOWNLOAD_UIEB:-0}"
DOWNLOAD_EUVP="${DOWNLOAD_EUVP:-0}"
PREPARE_UIEB="${PREPARE_UIEB:-1}"
TRAIN="${TRAIN:-1}"
EVAL="${EVAL:-1}"
SAVE_EVAL_IMAGES="${SAVE_EVAL_IMAGES:-0}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
PYTORCH_CUDA="${PYTORCH_CUDA:-cu128}"

cd "${PROJECT_DIR}"

echo "[AquaSAGE] Python and GPU status"
python --version || true
nvidia-smi || true

echo "[AquaSAGE] Creating virtualenv"
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

echo "[AquaSAGE] Installing training dependencies"
python -m pip install -i "${PIP_INDEX_URL}" -r requirements-train.txt

echo "[AquaSAGE] Installing PyTorch wheel for ${PYTORCH_CUDA}"
python -m pip install --upgrade torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${PYTORCH_CUDA}"

echo "[AquaSAGE] Installing Mamba GPU dependencies"
if ! python -m pip install -i "${PIP_INDEX_URL}" causal-conv1d mamba-ssm --no-build-isolation; then
  echo "[AquaSAGE] Mamba install failed with --no-build-isolation; retrying normal install."
  python -m pip install -i "${PIP_INDEX_URL}" causal-conv1d mamba-ssm
fi

mkdir -p "${DATA_ROOT}" "${RUN_ROOT}" weights
RUN_DIR="${AQUASAGE_RUN_DIR:-${RUN_ROOT}/$(basename "${CONFIG}" .yaml)}"
TRAIN_DATA_ROOT="${AQUASAGE_DATA_ROOT:-${DATA_ROOT}/AquaSAGE-UIEB}"

if [ "${DOWNLOAD_UIEB}" = "1" ]; then
  echo "[AquaSAGE] Downloading UIEB from official Google Drive links"
  python -m pip install -i "${PIP_INDEX_URL}" gdown
  mkdir -p "${DATA_ROOT}/downloads/uieb"
  cd "${DATA_ROOT}/downloads/uieb"
  gdown --fuzzy "https://drive.google.com/file/d/12W_kkblc2Vryb9zHQ6BfGQ_NKUfXYk13/view?usp=drive_open" -O raw-890.rar
  gdown --fuzzy "https://drive.google.com/file/d/1cA-8CzajnVEL4feBRKdBxjEe6hwql6Z7/view?usp=drive_open" -O reference-890.rar
  if ! command -v unar >/dev/null 2>&1; then
    apt-get update && apt-get install -y unar
  fi
  mkdir -p raw-890 reference-890
  unar -f raw-890.rar -o raw-890
  unar -f reference-890.rar -o reference-890
  cd "${PROJECT_DIR}"
fi

if [ "${DOWNLOAD_EUVP}" = "1" ]; then
  echo "[AquaSAGE] Downloading EUVP folder from official IRVLab Google Drive link"
  if [ -z "${EUVP_GDRIVE_URL:-}" ]; then
    echo "[AquaSAGE] Set EUVP_GDRIVE_URL to the Google Drive folder URL from the official IRVLab EUVP page."
    exit 1
  fi
  python -m pip install -i "${PIP_INDEX_URL}" gdown
  mkdir -p "${DATA_ROOT}/downloads/euvp"
  gdown --folder "${EUVP_GDRIVE_URL}" -O "${DATA_ROOT}/downloads/euvp" || {
    echo "[AquaSAGE] EUVP folder download failed. Please download it manually from the official IRVLab page."
  }
fi

if [ "${PREPARE_UIEB}" = "1" ]; then
  echo "[AquaSAGE] Preparing UIEB canonical split"
  RAW_DIR="${UIEB_RAW_DIR:-${DATA_ROOT}/downloads/uieb/raw-890}"
  REF_DIR="${UIEB_REF_DIR:-${DATA_ROOT}/downloads/uieb/reference-890}"
  python -m aquasage.training.prepare_data \
    --input-dir "${RAW_DIR}" \
    --target-dir "${REF_DIR}" \
    --output-dir "${DATA_ROOT}/AquaSAGE-UIEB" \
    --val-ratio 0.1 \
    --mode symlink \
    --prefix uieb
fi

if [ "${TRAIN}" = "1" ]; then
  echo "[AquaSAGE] Training with ${CONFIG}"
  AQUASAGE_DATA_ROOT="${TRAIN_DATA_ROOT}" \
  AQUASAGE_RUN_DIR="${RUN_DIR}" \
  python -m aquasage.training.train --config "${CONFIG}"
fi

CHECKPOINT="${CHECKPOINT:-${RUN_DIR}/best.pt}"
if [ -f "${CHECKPOINT}" ]; then
  cp "${CHECKPOINT}" weights/aquasage_best.pt
  echo "[AquaSAGE] Copied best checkpoint to weights/aquasage_best.pt"
fi

if [ "${EVAL}" = "1" ]; then
  echo "[AquaSAGE] Evaluating checkpoint ${CHECKPOINT}"
  EVAL_ARGS=()
  if [ "${SAVE_EVAL_IMAGES}" = "1" ]; then
    EVAL_ARGS+=(--save-images)
  fi
  AQUASAGE_DATA_ROOT="${TRAIN_DATA_ROOT}" \
  python -m aquasage.training.evaluate \
    --config "${EVAL_CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --output-dir "${RUN_ROOT}/eval_$(basename "${CONFIG}" .yaml)" \
    "${EVAL_ARGS[@]}"
fi

echo "[AquaSAGE] Done. Runs: ${RUN_ROOT}"
