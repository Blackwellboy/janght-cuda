#!/usr/bin/env bash
# ============================================================================
# run_4x_spark.sh — Launch RadixArk/GLM-5.4-NVFP4 across 4x NVIDIA DGX Spark
#                   (switchless 2-hop 4x200GbE ConnectX-7 RoCEv2, TP=4)
# ============================================================================
set -euo pipefail

BIN_DIR="${GLM54_BIN_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)/bin/dgx-spark}"
PACK_DIR="${GLM54_PACK_DIR:-/home/eric/models/glm54-tp4}"
TOK_PATH="${GLM54_TOKENIZER:-/home/eric/models/GLM-5.4-NVFP4/tokenizer.json}"
PEERS="${GLM54_PEERS:-10.10.100.1:29620,10.10.100.2:29620,10.10.100.3:29620,10.10.100.4:29620}"
MAX_CTX="${GLM54_MAX_CTX:-16384}"
MTP_STEPS="${GLM54_MTP:-3}"
PORT="${GLM54_PORT:-8080}"
USER_SSH="${GLM54_USER:-eric}"

HOSTS=("10.10.100.2" "10.10.100.3" "10.10.100.4")
PIDS=()

cleanup() {
  echo "[run_4x_spark] Stopping remote workers..."
  for h in "${HOSTS[@]}"; do
    ssh -n "${USER_SSH}@${h}" "pkill -f glm54_worker || true" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

for idx in 0 1 2; do
  rank=$((idx + 1))
  h="${HOSTS[$idx]}"
  echo "[run_4x_spark] Starting Rank ${rank} worker on ${h}..."
  ssh -n "${USER_SSH}@${h}" "LD_LIBRARY_PATH=${BIN_DIR}:\$LD_LIBRARY_PATH ${BIN_DIR}/glm54_worker \
    --pack ${PACK_DIR}/rank${rank}.glm54 --peers ${PEERS} --rank ${rank} --world-size 4 \
    --max-ctx ${MAX_CTX} --mtp ${MTP_STEPS}" &
  PIDS+=($!)
done

sleep 1
echo "[run_4x_spark] Starting Rank 0 server on :${PORT}..."
LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}" "${BIN_DIR}/glm54_serve" \
  --pack "${PACK_DIR}/rank0.glm54" \
  --tokenizer "${TOK_PATH}" \
  --tp 4 \
  --peers "${PEERS}" \
  --max-ctx "${MAX_CTX}" \
  --mtp "${MTP_STEPS}" \
  --port "${PORT}"
