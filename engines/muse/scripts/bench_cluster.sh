#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR=""
TP_OVERRIDE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --tp|--world-size) TP_OVERRIDE="${2:-}"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

[[ -n "$MODEL_DIR" ]] || { echo "Error: Pass --model <path-to-Muse-Glimmer-model-dir>" >&2; exit 1; }
[[ -f "$FLEET_CONF" ]] || { echo "Missing $FLEET_CONF (run './musespark discover' first)" >&2; exit 1; }

WORLD_SIZE=1
BIN_DIR="~/musespark/bin"
TCP_PORT=29720
while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"

TP="${TP_OVERRIDE:-$WORLD_SIZE}"
REMOTE_MODEL_DIR="${MODEL_DIR/#\~\//\$HOME/}"
ARGS_STR=""
for a in "${EXTRA_ARGS[@]}"; do
  printf -v _qa '%q' "$a"
  ARGS_STR+=" $_qa"
done

if [[ "$TP" == "4" ]]; then
  R0_IP="${RANK0_CTRL_IP:-${RANK1_PEER_IP:-${RANK0_SSH##*@}}}"
  WPIDS=()
  for r in 1 2 3; do
    _v="RANK${r}_SSH"
    ssh -n -o StrictHostKeyChecking=no "${!_v:?Missing $_v in $FLEET_CONF}" \
      "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} $BIN_DIR/muse_worker --model \"$REMOTE_MODEL_DIR\" --rank $r --world-size 4 --peer-ip $R0_IP --tcp-port $TCP_PORT" &
    WPIDS+=("$!")
  done
  sleep 0.5
  ssh -n -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} $BIN_DIR/muse_bench --model \"$REMOTE_MODEL_DIR\" --rank 0 --world-size 4 --peer-ip $R0_IP --tcp-port $TCP_PORT$ARGS_STR"
  for wp in "${WPIDS[@]}"; do wait "$wp" || true; done
elif [[ "$TP" == "2" ]]; then
  ssh -n -o StrictHostKeyChecking=no "$RANK1_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} $BIN_DIR/muse_worker --model \"$REMOTE_MODEL_DIR\" --rank 1 --world-size 2 --peer-ip $RANK1_PEER_IP --tcp-port $TCP_PORT --verbs $RANK1_VERBS" &
  WPID=$!
  sleep 0.5
  ssh -n -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} $BIN_DIR/muse_bench --model \"$REMOTE_MODEL_DIR\" --world-size 2 --peer-ip $RANK0_PEER_IP --tcp-port $TCP_PORT --verbs $RANK0_VERBS$ARGS_STR"
  wait "$WPID" || true
else
  ssh -n -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} $BIN_DIR/muse_bench --model \"$REMOTE_MODEL_DIR\" --world-size 1$ARGS_STR"
fi
