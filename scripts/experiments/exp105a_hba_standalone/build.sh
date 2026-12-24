#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
GTSAM_DIR="${GTSAM_DIR:-/usr/local/lib/cmake/GTSAM}"

mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGTSAM_DIR="${GTSAM_DIR}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
ln -sf "${BUILD_DIR}/hba_cli" "${SCRIPT_DIR}/hba_cli"
echo "Built: ${SCRIPT_DIR}/hba_cli"
