#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:-}"
NVFP4_MODE="${NVFP4_MODE:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --nvfp4) NVFP4_MODE="${2:-1}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL_DIR" ]]; then
  echo "Error: Set MODEL_DIR or pass --model <Kimi-K3.1-Pro-CYBER-JANGT-dir>" >&2
  exit 1
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './k3spark discover' first)" >&2
  exit 1
fi

source "$FLEET_CONF"

echo "[k3spark] Distributing binaries & packing 4096B-aligned O_DIRECT .k3w shards across all 4 Sparks..."
PIDS=()
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  ssh -n -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR \"\$(dirname $wt)\" && rm -f $BIN_DIR/k3w_pack $BIN_DIR/k3gb10_rank $BIN_DIR/k3front"
  scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/k3w_pack" "$ROOT_DIR/bin/k3gb10_rank" "$ROOT_DIR/bin/k3front" "$FLEET_CONF" "$host:$BIN_DIR/"
  ssh -n -o StrictHostKeyChecking=no "$host" "$BIN_DIR/k3w_pack --model \"$MODEL_DIR\" --rank $r --out $wt --nvfp4 $NVFP4_MODE" &
  PIDS+=("$!")
done

for p in "${PIDS[@]}"; do
  wait "$p"
done
echo "[k3spark] All 4 per-rank .k3w containers packed cleanly."
