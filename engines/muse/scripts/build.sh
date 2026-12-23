#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_ARCH="${MUSE_CUDA_ARCH:-121a}"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
REMOTE_HOST=""
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) CUDA_ARCH="${2:-121a}"; shift 2 ;;
    --build-dir) BUILD_DIR="${2:-}"; shift 2 ;;
    --remote) REMOTE_HOST="${2:-}"; shift 2 ;;
    -j|--jobs) JOBS="${2:-8}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "$REMOTE_HOST" ]]; then
  echo "[musespark] Syncing source to $REMOTE_HOST:/tmp/muse_src and building (arch=$CUDA_ARCH)..."
  ssh -n -o StrictHostKeyChecking=no "$REMOTE_HOST" "mkdir -p /tmp/muse_src"
  rsync -az --delete --exclude build --exclude bin --exclude fleet.conf "$ROOT_DIR/" "$REMOTE_HOST:/tmp/muse_src/"
  ssh -n -o StrictHostKeyChecking=no "$REMOTE_HOST" \
    "export PATH=/usr/local/cuda/bin:\$PATH && cmake -S /tmp/muse_src -B /tmp/muse_build -DCMAKE_BUILD_TYPE=Release -DMUSE_CUDA_ARCH='$CUDA_ARCH' && cmake --build /tmp/muse_build -j \$(nproc)"
  echo "[musespark] Remote build complete on $REMOTE_HOST:/tmp/muse_build"
  exit 0
fi

export PATH="/usr/local/cuda/bin:${PATH}"
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DMUSE_CUDA_ARCH="$CUDA_ARCH"
cmake --build "$BUILD_DIR" -j "$JOBS"
echo "[musespark] Local build complete in $BUILD_DIR"
