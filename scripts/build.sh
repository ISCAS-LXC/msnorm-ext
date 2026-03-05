#!/usr/bin/env bash
set -euo pipefail

# --- args ---
FRESH=0
for arg in "$@"; do
  case "$arg" in
    --fresh) FRESH=1 ;;
    *)
      echo "Unknown argument: $arg"
      echo "Usage: $0 [--fresh]"
      exit 1
      ;;
  esac
done

# project root = directory of this script's parent
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.8}"
CUDA_ARCH="${CUDA_ARCH:-80}"
BUILD_DIR="${BUILD_DIR:-build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

echo "[info] ROOT_DIR=$ROOT_DIR"
echo "[info] PYTHON_BIN=$PYTHON_BIN"
echo "[info] CUDA_ARCH=$CUDA_ARCH"
echo "[info] BUILD_DIR=$BUILD_DIR"
echo "[info] BUILD_TYPE=$BUILD_TYPE"
echo "[info] FRESH=$FRESH"

if [[ "$FRESH" -eq 1 ]]; then
  echo "[fresh] removing build dir: $BUILD_DIR"
  rm -rf "$BUILD_DIR"
fi

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DPython3_EXECUTABLE="$(command -v "$PYTHON_BIN")" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"

cmake --build "$BUILD_DIR" -j

echo "[ok] build done"