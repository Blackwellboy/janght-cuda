#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:-}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --no-dspark) EXTRA_ARGS+=(--no-dspark); shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL_DIR" ]]; then
  echo "Error: Set MODEL_DIR or pass --model <path-to-Ergo-UNCENSORED-JANGHT3.0>" >&2
  exit 1
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './ergospark discover' first)" >&2
  exit 1
fi

while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"
REMOTE_MODEL_DIR="${MODEL_DIR/#\~\//\$HOME/}"

echo "[ergospark] Distributing binaries & packing per-rank .e3w shards across all 4 Sparks..."
PIDS=()
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  ssh -n -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR \"\$(dirname $wt)\" && rm -f $BIN_DIR/ergo_pack $BIN_DIR/ergo_rank $BIN_DIR/ergofront"
  scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/ergo_pack" "$ROOT_DIR/bin/ergo_rank" "$ROOT_DIR/bin/ergofront" "$FLEET_CONF" "$host:$BIN_DIR/"
  ssh -n -o StrictHostKeyChecking=no "$host" "chmod +x $BIN_DIR/ergo_pack $BIN_DIR/ergo_rank $BIN_DIR/ergofront && $BIN_DIR/ergo_pack --model-dir \"$REMOTE_MODEL_DIR\" --out-dir \"\$(dirname $wt)\" --rank $r ${EXTRA_ARGS[*]:-}" &
  PIDS+=("$!")
done

for p in "${PIDS[@]}"; do
  wait "$p"
done
echo "[ergospark] All 4 per-rank .e3w shards packed cleanly."
