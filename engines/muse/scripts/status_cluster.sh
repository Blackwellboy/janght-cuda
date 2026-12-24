#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
DEFAULT_PORT="8000"
[[ -f "$ROOT_DIR/.last_http_port" ]] && DEFAULT_PORT="$(cat "$ROOT_DIR/.last_http_port" 2>/dev/null || echo 8000)"
HTTP_PORT="${HTTP_PORT:-$DEFAULT_PORT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --port) HTTP_PORT="${2:-8000}"; shift 2 ;;
    *) shift ;;
  esac
done

[[ -f "$FLEET_CONF" ]] || { echo "Missing $FLEET_CONF (run './musespark discover' first)" >&2; exit 1; }

RUN_DIR="~/musespark/run"
while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"
RANK0_HOST="${RANK0_SSH##*@}"

printf "%-6s %-22s %-24s %-18s %-14s %-14s\n" "RANK" "HOSTNAME" "SSH_HOST" "DAEMON" "MEM_AVAIL" "GPU_CLOCK"
printf "%s\n" "----------------------------------------------------------------------------------------------------"

for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  host="${!ssh_var:-}"
  [[ -n "$host" ]] || continue
  INFO=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=4 "$host" "
    H=\$(hostname -s 2>/dev/null || hostname)
    SPID=\$(pgrep -x muse_server | head -n1 || true)
    WPID=\$(pgrep -x muse_worker | head -n1 || true)
    HPID=\$(cat $RUN_DIR/http.pid 2>/dev/null || true)
    if [[ -n \"\$HPID\" ]] && ! kill -0 \"\$HPID\" 2>/dev/null; then HPID=''; fi
    ST='stopped'
    [[ -n \"\$SPID\" ]] && ST=\"srv(\$SPID)\"
    [[ -n \"\$WPID\" ]] && ST=\"wrk(\$WPID)\"
    [[ -n \"\$HPID\" ]] && ST=\"\${ST}+http\"
    MA=\$(awk '/MemAvailable:/{printf \"%.2f GiB\", \$2/1048576.0}' /proc/meminfo)
    CLK=\$(nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader 2>/dev/null | head -n1 || echo 'n/a')
    printf '%s|%s|%s|%s\n' \"\$H\" \"\$ST\" \"\$MA\" \"\$CLK\"
  " 2>/dev/null || echo "unreachable|down|n/a|n/a")
  IFS='|' read -r hname st ma clk <<< "$INFO"
  printf "rank%-2d %-22s %-24s %-18s %-14s %-14s\n" "$r" "$hname" "$host" "$st" "$ma" "$clk"
done

echo ""
if HEALTH=$(curl -fsS --max-time 2 "http://${RANK0_HOST}:${HTTP_PORT}/health" 2>/dev/null); then
  echo "API Health: READY at http://${RANK0_HOST}:${HTTP_PORT}"
  echo "  $HEALTH"
else
  echo "API Health: NOT LISTENING on http://${RANK0_HOST}:${HTTP_PORT}"
fi
