#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"

if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || "$1" != --fleet || ! -f "${2:-}" ]]; then
    echo "Expected --fleet <existing fleet file>" >&2
    exit 1
  fi
  FLEET_CONF="$2"
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  pkill -x muse_server 2>/dev/null || true
  pkill -x muse_worker 2>/dev/null || true
  # The web server of `start --local`. The number may belong to another program by now.
  HTTP_PID_FILE="${RUN_DIR:-$HOME/musespark/run}/http.pid"
  HTTP_PID="$(cat "$HTTP_PID_FILE" 2>/dev/null || true)"
  HTTP_ARGS=()
  if [[ "$HTTP_PID" =~ ^[0-9]+$ && -r "/proc/$HTTP_PID/cmdline" ]]; then
    mapfile -d '' -t HTTP_ARGS 2>/dev/null < "/proc/$HTTP_PID/cmdline" || true
  fi
  # The script that process runs, started the way start_cluster.sh does it, so not an editor that has the file open.
  HTTP_SCRIPT=""
  [[ "${HTTP_ARGS[2]:-}" == --model-dir ]] && HTTP_SCRIPT="${HTTP_ARGS[1]:-}"
  if [[ "$HTTP_SCRIPT" == "$ROOT_DIR/scripts/muse_http_server.py" ]]; then
    kill "$HTTP_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$HTTP_PID" 2>/dev/null || break; sleep 0.1; done
  fi
  # Keep the record of a web server from another copy of this folder: its next start needs it.
  if [[ "$HTTP_SCRIPT" == "$ROOT_DIR/scripts/muse_http_server.py" || "$HTTP_SCRIPT" != */muse_http_server.py ]]; then
    rm -f "$HTTP_PID_FILE"
  fi
  echo "Stopped local muse processes."
  exit 0
fi

RUN_DIR="~/musespark/run"
while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"

failed=0
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  host="${!ssh_var:-}"
  [[ -n "$host" ]] || continue
  if ! ssh -n -o StrictHostKeyChecking=no "$host" "
    if [[ -f $RUN_DIR/http.pid ]]; then kill \$(cat $RUN_DIR/http.pid) 2>/dev/null || true; rm -f $RUN_DIR/http.pid; fi
    pkill -x muse_server 2>/dev/null || true
    pkill -x muse_worker 2>/dev/null || true
    for _ in \$(seq 1 30); do pgrep -x muse_server >/dev/null || pgrep -x muse_worker >/dev/null || break; sleep 0.1; done
  "; then
    echo "Could not confirm stop on $host" >&2
    failed=1
  fi
done
[[ "$failed" == 0 ]] || exit 1
echo "Stopped musespark cluster."
