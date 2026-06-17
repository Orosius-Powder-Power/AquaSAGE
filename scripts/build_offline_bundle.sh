#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-aquasage-uie:latest}"
BUNDLE_DIR="${BUNDLE_DIR:-offline_bundle}"
TAR_NAME="${TAR_NAME:-aquasage-uie.tar}"

docker build -t "${IMAGE_NAME}" .
rm -rf "${BUNDLE_DIR}"
mkdir -p "${BUNDLE_DIR}/weights" "${BUNDLE_DIR}/scripts" "${BUNDLE_DIR}/docs"
docker save "${IMAGE_NAME}" -o "${BUNDLE_DIR}/${TAR_NAME}"
cp -r weights/. "${BUNDLE_DIR}/weights/"
cp scripts/run_linux.sh scripts/run_windows.bat "${BUNDLE_DIR}/scripts/"
cp README.md "${BUNDLE_DIR}/README.md"
cp -r docs/. "${BUNDLE_DIR}/docs/"

cat > "${BUNDLE_DIR}/RUN_LINUX.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cp scripts/run_linux.sh ./run_linux.sh
chmod +x ./run_linux.sh
TAR_PATH=./aquasage-uie.tar ./run_linux.sh
EOF
chmod +x "${BUNDLE_DIR}/RUN_LINUX.sh"

echo "Offline bundle ready: ${BUNDLE_DIR}"
