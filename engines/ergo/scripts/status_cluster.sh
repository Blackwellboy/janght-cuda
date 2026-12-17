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

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './ergospark discover' first)" >&2
  exit 1
fi

while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"
RANK0_HOST="${RANK0_SSH##*@}"

printf "%-6s %-20s %-15s %-16s %-14s %-16s %s\n" "RANK" "HOSTNAME" "SSH_HOST" "DAEMON" "MEM_AVAIL" "GPU_CLOCK" "WEIGHTS"
printf "%s\n" "------------------------------------------------------------------------------------------------------------"

for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  INFO=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=4 "$host" "
    H=\$(hostname -s 2>/dev/null || hostname)
    PID=\$(pgrep -x ergo_rank | head -n1 || true)
    FPID=\$(pgrep -x ergofront | head -n1 || true)
    ST='stopped'
    [[ -n \"\$PID\" ]] && ST=\"up(\$PID)\"
    [[ -n \"\$FPID\" ]] && ST=\"\${ST}+http\"
    MA=\$(awk '/MemAvailable:/{printf \"%.2f GiB\", \$2/1048576.0}' /proc/meminfo)
    CLK=\$(nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader 2>/dev/null | head -n1 || echo 'n/a')
    WT_OK='missing'
    [[ -f $wt ]] && WT_OK=\$(du -h $wt 2>/dev/null | awk '{print \$1}')
    printf '%s|%s|%s|%s|%s\n' \"\$H\" \"\$ST\" \"\$MA\" \"\$CLK\" \"\$WT_OK\"
  " 2>/dev/null || echo "unreachable|down|n/a|n/a|n/a")
  IFS='|' read -r hname st ma clk wtok <<< "$INFO"
  printf "rank%-2d %-20s %-15s %-16s %-14s %-16s %s\n" "$r" "$hname" "$host" "$st" "$ma" "$clk" "$wtok"
done

echo ""
if curl -fsS --max-time 2 "http://${RANK0_HOST}:${HTTP_PORT}/health" >/dev/null 2>&1; then
  echo "API Health: READY at http://${RANK0_HOST}:${HTTP_PORT}"
  echo "  - OpenAI Chat Completions : http://${RANK0_HOST}:${HTTP_PORT}/v1/chat/completions"
  echo "  - OpenAI Responses API    : http://${RANK0_HOST}:${HTTP_PORT}/v1/responses"
  echo "  - Anthropic Messages API  : http://${RANK0_HOST}:${HTTP_PORT}/v1/messages"
  echo "  - Model List              : http://${RANK0_HOST}:${HTTP_PORT}/v1/models"
else
  echo "API Health: NOT LISTENING on http://${RANK0_HOST}:${HTTP_PORT}"
fi
