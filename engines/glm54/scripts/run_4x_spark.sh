#!/usr/bin/env bash
# ============================================================================
# run_4x_spark.sh — Launch RadixArk/GLM-5.4-NVFP4 across 4x NVIDIA DGX Spark
#                   (switchless 2-hop 4x200GbE ConnectX-7 RoCEv2, TP=4)
# ============================================================================
set -euo pipefail

if [ $# -gt 0 ]; then
  echo "run_4x_spark: this script takes no options (got: $*). It always starts four Sparks." >&2
  echo "Set GLM54_MAX_CTX, GLM54_PORT, GLM54_PACK_DIR and so on instead (list at the top of $0)," >&2
  echo "or start bin/dgx-spark/glm54_serve yourself for another number of Sparks (see its --help)." >&2
  exit 2
fi

BIN_DIR="${GLM54_BIN_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)/bin/dgx-spark}"
PACK_DIR="${GLM54_PACK_DIR:-/home/eric/models/glm54-tp4}"
TOK_PATH="${GLM54_TOKENIZER:-/home/eric/models/GLM-5.4-NVFP4/tokenizer.json}"
PEERS="${GLM54_PEERS:-10.10.100.1:29620,10.10.100.2:29620,10.10.100.3:29620,10.10.100.4:29620}"
MAX_CTX="${GLM54_MAX_CTX:-32768}"
MTP_STEPS="${GLM54_MTP:-0}"
DCP_FLAG="${GLM54_DCP_FLAG:---dcp}"
USE_DFLASH2="${GLM54_DFLASH2:-auto}"
PORT="${GLM54_PORT:-8080}"
USER_SSH="${GLM54_USER:-eric}"

HOSTS=("10.10.100.2" "10.10.100.3" "10.10.100.4")
# SSH destinations for ranks 1, 2 and 3, independent of the data links in GLM54_PEERS.
if [ -n "${GLM54_SSH_HOSTS+x}" ]; then
  if [[ ! $GLM54_SSH_HOSTS =~ ^([^,@[:space:]]+,){2}[^,@[:space:]]+$ ]]; then
    echo "GLM54_SSH_HOSTS needs three comma-separated hosts for ranks 1, 2 and 3" >&2
    exit 2
  fi
  IFS=, read -r -a HOSTS <<< "$GLM54_SSH_HOSTS"
fi
PIDS=()

cleanup() {
  echo "[run_4x_spark] Stopping remote workers..."
  for h in "${HOSTS[@]}"; do
    ssh -n "${USER_SSH}@${h}" "pkill -x glm54_worker 2>/dev/null || true" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

DFLASH2_ON=0
if [ "${USE_DFLASH2}" = "1" ] || { [ "${USE_DFLASH2}" = "auto" ] && [ -f "${PACK_DIR}/dflash2_rank0.glm54" ]; }; then
  DFLASH2_ON=1
fi

# The worker's shell parses these paths a second time.
printf -v REMOTE_PACK_DIR '%q' "$PACK_DIR"
for idx in 0 1 2; do
  rank=$((idx + 1))
  h="${HOSTS[$idx]}"
  DF_ARG=""
  if [ "${DFLASH2_ON}" = "1" ]; then DF_ARG="--dflash2 ${REMOTE_PACK_DIR}/dflash2_rank${rank}.glm54"; fi
  echo "[run_4x_spark] Starting Rank ${rank} worker on ${h}..."
  ssh -n "${USER_SSH}@${h}" "LD_LIBRARY_PATH=${BIN_DIR}:\$LD_LIBRARY_PATH ${BIN_DIR}/glm54_worker \
    --pack ${REMOTE_PACK_DIR}/rank${rank}.glm54 --peers ${PEERS} --rank ${rank} --world-size 4 \
    --max-ctx ${MAX_CTX} --mtp ${MTP_STEPS} ${DCP_FLAG} ${DF_ARG}" &
  PIDS+=($!)
done

sleep 1
DF_R0=()
if [ "${DFLASH2_ON}" = "1" ]; then DF_R0=(--dflash2 "${PACK_DIR}/dflash2_rank0.glm54"); fi
echo "[run_4x_spark] Starting Rank 0 server on :${PORT} (dcp=${DCP_FLAG}, dflash2=${DFLASH2_ON})..."
LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}" "${BIN_DIR}/glm54_serve" \
  --pack "${PACK_DIR}/rank0.glm54" \
  --tokenizer "${TOK_PATH}" \
  --tp 4 \
  --peers "${PEERS}" \
  --max-ctx "${MAX_CTX}" \
  --mtp "${MTP_STEPS}" \
  "${DCP_FLAG}" \
  "${DF_R0[@]}" \
  --port "${PORT}"
