#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-aquasage-uie:latest}"
PORT="${PORT:-8000}"
TAR_PATH="${TAR_PATH:-aquasage-uie.tar}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$(pwd)/weights}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required. Install Docker Desktop or Docker Engine first."
  exit 1
fi

if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  if [ -f "${TAR_PATH}" ]; then
    docker load -i "${TAR_PATH}"
  else
    docker build -t "${IMAGE_NAME}" .
  fi
fi

mkdir -p "${WEIGHTS_DIR}" backend/results backend/uploads
docker run --rm -it \
  --name aquasage-uie \
  -p "${PORT}:8000" \
  -v "${WEIGHTS_DIR}:/app/weights" \
  -v "$(pwd)/backend/results:/app/backend/results" \
  "${IMAGE_NAME}"
