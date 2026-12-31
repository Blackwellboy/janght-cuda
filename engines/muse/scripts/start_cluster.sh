#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR=""
TP_OVERRIDE=""
HTTP_PORT="8000"
BACKEND_PORT="8090"
MAX_CTX="65536"
PREFILL_CHUNK=""
MODEL_NAME=""
API_KEY="${MUSE_API_KEY:-}"
EFFORT="medium"
NO_DFLASH2=0
LOCAL_MODE=0
WAIT_READY=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --fleet) FLEET_CONF="${2:-}"; shift 2 ;;
    --tp|--world-size) TP_OVERRIDE="${2:-}"; shift 2 ;;
    --port) HTTP_PORT="${2:-8000}"; shift 2 ;;
    --backend-port) BACKEND_PORT="${2:-8090}"; shift 2 ;;
    --max-ctx) MAX_CTX="${2:-65536}"; shift 2 ;;
    --chunk|--prefill-chunk) PREFILL_CHUNK="${2:-}"; shift 2 ;;
    --model-name) MODEL_NAME="${2:-}"; shift 2 ;;
    --api-key) API_KEY="${2:-}"; shift 2 ;;
    --effort|--reasoning-effort) EFFORT="${2:-medium}"; shift 2 ;;
    --no-dflash2) NO_DFLASH2=1; shift ;;
    --local) LOCAL_MODE=1; shift ;;
    --no-wait) WAIT_READY=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ "$LOCAL_MODE" == 1 && "${TP_OVERRIDE:-1}" != 1 ]]; then
  echo "Error: --local supports only --tp 1. Use a fleet for multiple ranks." >&2
  exit 1
fi
if [[ -z "$MODEL_DIR" ]]; then
  echo "Error: Pass --model <path-to-Muse-Glimmer-model-dir>" >&2
  exit 1
fi
if [[ -z "$MODEL_NAME" ]]; then
  MODEL_NAME="$(basename "${MODEL_DIR%/}")"
fi

# Locate prebuilt or locally built binaries
BIN_SRC=""
if [[ -x "$ROOT_DIR/build/muse_server" ]]; then
  BIN_SRC="$ROOT_DIR/build"
elif [[ -x "$ROOT_DIR/bin/dgx-spark/muse_server" ]]; then
  BIN_SRC="$ROOT_DIR/bin/dgx-spark"
fi

if [[ "$LOCAL_MODE" == "1" ]]; then
  [[ -d "$MODEL_DIR" ]] || { echo "Error: No local model directory '$MODEL_DIR'." >&2; exit 1; }
  [[ -n "$BIN_SRC" ]] || { echo "Error: No muse_server binary found. Run './musespark build' first." >&2; exit 1; }
  PY_BIN="${PYTHON_BIN:-/home/eric/hf_venv/bin/python3}"
  [[ -x "$PY_BIN" ]] || PY_BIN="$(command -v python3)"
  LOG_DIR="${LOG_DIR:-$HOME/musespark/logs}"
  RUN_DIR="${RUN_DIR:-$HOME/musespark/run}"
  mkdir -p "$LOG_DIR" "$RUN_DIR"
  OLD_HTTP="$(cat "$RUN_DIR/http.pid" 2>/dev/null || true)"
  if [[ -f "$RUN_DIR/http.pid" ]]; then kill "$(cat "$RUN_DIR/http.pid")" 2>/dev/null || true; rm -f "$RUN_DIR/http.pid"; fi
  pkill -x muse_server 2>/dev/null || true
  # They need a moment to finish and free their ports.
  for _ in $(seq 1 300); do
    pgrep -x muse_server >/dev/null || { [[ -n "$OLD_HTTP" ]] && kill -0 "$OLD_HTTP" 2>/dev/null; } || break
    sleep 0.1
  done
  # An unrelated listener can answer /health for a child that failed to bind.
  "$PY_BIN" - "$HTTP_PORT" "$BACKEND_PORT" <<'PYTHON'
import socket, sys, time

with socket.socket() as front, socket.socket() as back:
    for sock, name, host, value in ((front, "HTTP", "", sys.argv[1]),
                                    (back, "backend", "localhost", sys.argv[2])):
        try:
            port = int(value)
            if not 1 <= port <= 65535:
                raise ValueError("expected 1 to 65535")
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            for left in range(30, -1, -1):  # A server stopped just before may still hold it.
                try:
                    sock.bind((host, port))
                    break
                except OSError:
                    if not left:
                        raise
                    time.sleep(0.1)
            sock.listen()
        except (OSError, ValueError) as e:
            sys.exit(f"Cannot use {name} port {value}: {e}")
PYTHON
  CHUNK_VAL="${PREFILL_CHUNK:-2048}"
  DF_FLAG=""; [[ "$NO_DFLASH2" == "1" ]] && DF_FLAG="--no-dflash2"
  LD_LIBRARY_PATH="$BIN_SRC:${LD_LIBRARY_PATH:-}" \
    setsid "$BIN_SRC/muse_server" --model "$MODEL_DIR" --host 127.0.0.1 --port "$BACKEND_PORT" \
      --max-ctx "$MAX_CTX" --chunk "$CHUNK_VAL" --model-name "$MODEL_NAME" $DF_FLAG \
      > "$LOG_DIR/rank0.log" 2>&1 < /dev/null &
  rank0_pid=$!
  echo $rank0_pid > "$RUN_DIR/rank0.pid"
  setsid "$PY_BIN" "$ROOT_DIR/scripts/muse_http_server.py" \
      --model-dir "$MODEL_DIR" --model-name "$MODEL_NAME" \
      --backend-host 127.0.0.1 --backend-port "$BACKEND_PORT" \
      --host 0.0.0.0 --port "$HTTP_PORT" --default-reasoning-effort "$EFFORT" \
      ${API_KEY:+--api-key "$API_KEY"} \
      > "$LOG_DIR/http.log" 2>&1 < /dev/null &
  http_pid=$!
  echo $http_pid > "$RUN_DIR/http.pid"
  if [[ "$WAIT_READY" == "1" ]]; then
    echo -n "[musespark] Loading $MODEL_NAME locally (TP=1)"
    for _ in $(seq 1 90); do
      if curl -fsS --max-time 2 "http://127.0.0.1:${HTTP_PORT}/health" >/dev/null 2>&1; then
        echo " ready!"
        echo "API READY: http://127.0.0.1:${HTTP_PORT} (/v1/chat/completions, /v1/completions, /v1/messages)"
        exit 0
      fi
      echo -n "."
      sleep 1
      # A child which exited during load cannot become ready on a later poll.
      failed=""
      kill -0 "$rank0_pid" 2>/dev/null || failed=rank0
      kill -0 "$http_pid" 2>/dev/null || failed=http
      if [[ -n "$failed" ]]; then
        echo "Local $failed exited during startup. Check $LOG_DIR/$failed.log" >&2
        running() { grep -qx "$1" <<< "$(jobs -pr)"; }
        for name in rank0 http; do
          pid=$rank0_pid
          [[ "$name" == http ]] && pid=$http_pid
          # A muse_server that is still loading answers TERM only afterwards.
          if running "$pid"; then
            kill "$pid" 2>/dev/null || true
            for _ in $(seq 1 50); do running "$pid" || break; sleep 0.1; done
            if running "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
            wait "$pid" 2>/dev/null || true
          fi
          if [[ "$(cat "$RUN_DIR/$name.pid" 2>/dev/null)" == "$pid" ]]; then rm -f "$RUN_DIR/$name.pid"; fi
        done
        exit 1
      fi
    done
    echo ""
    echo "Timed out waiting for local Muse. It may still be starting. Check $LOG_DIR/rank0.log and $LOG_DIR/http.log" >&2
    exit 1
  fi
  exit 0
fi

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (run './musespark discover --nodes <host0>[,<host1>]' or pass --local)" >&2
  exit 1
fi

WORLD_SIZE=1
BIN_DIR="~/musespark/bin"
LOG_DIR="~/musespark/logs"
RUN_DIR="~/musespark/run"
PYTHON_BIN="/home/eric/hf_venv/bin/python3"
TCP_PORT=29720
while IFS= read -r _l || [[ -n "$_l" ]]; do
  _l="${_l%%#*}"; _l="${_l%$'\r'}"
  [[ "$_l" =~ ^[[:space:]]*([A-Z0-9_]+)=([^[:space:]]+)[[:space:]]*$ ]] && printf -v "${BASH_REMATCH[1]}" '%s' "${BASH_REMATCH[2]}"
done < "$FLEET_CONF"

TP="${TP_OVERRIDE:-$WORLD_SIZE}"
if [[ "$TP" != "1" && "$TP" != "2" && "$TP" != "4" ]]; then
  echo "Error: --tp must be 1, 2, or 4 (got $TP)" >&2
  exit 1
fi
if [[ "$TP" == "2" && -z "${RANK1_SSH:-}" ]]; then
  echo "Error: --tp 2 requires RANK1_SSH in $FLEET_CONF" >&2
  exit 1
fi
if [[ "$TP" == "4" && ( -z "${RANK1_SSH:-}" || -z "${RANK2_SSH:-}" || -z "${RANK3_SSH:-}" ) ]]; then
  echo "Error: --tp 4 requires RANK0_SSH..RANK3_SSH in $FLEET_CONF" >&2
  exit 1
fi

CHUNK_VAL="${PREFILL_CHUNK:-$([[ "$TP" == "4" ]] && echo 8192 || ([[ "$TP" == "2" ]] && echo 4096 || echo 2048))}"
RANK0_HOST="${RANK0_SSH##*@}"
REMOTE_MODEL_DIR="${MODEL_DIR/#\~\//\$HOME/}"

DF_FLAG=""
[[ "$NO_DFLASH2" == "1" ]] && DF_FLAG="--no-dflash2"

HOSTS=("$RANK0_SSH")
[[ "$TP" -ge 2 ]] && HOSTS+=("$RANK1_SSH")
[[ "$TP" == "4" ]] && HOSTS+=("$RANK2_SSH" "$RANK3_SSH")

# Check every rank we will start before stopping anything.
reachable() { ssh -n -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$1" true; }
for host in "${HOSTS[@]}"; do
  if ! reachable "$host"; then
    echo "Cannot reach $host over SSH. Aborting start." >&2
    exit 1
  fi
done
# A restart also stops workers outside the new TP. One that is offline must not
# block it: a restart with fewer ranks is how you carry on without that machine.
if [[ "${MUSE_RESTART:-0}" == 1 ]]; then
  for ((r=TP; r<4; r++)); do
    ssh_var="RANK${r}_SSH"
    [[ -n "${!ssh_var:-}" ]] || continue
    if reachable "${!ssh_var}"; then
      HOSTS+=("${!ssh_var}")
    else
      echo "Warning: cannot reach ${!ssh_var}, which this start doesn't use. An old worker may still run there." >&2
    fi
  done
fi

echo "$HTTP_PORT" > "$ROOT_DIR/.last_http_port" 2>/dev/null || true
echo "[musespark] Syncing binaries & stopping any prior Muse processes (TP=${TP})..."
PIDS=()
for idx in "${!HOSTS[@]}"; do
  h="${HOSTS[$idx]}"
  (
    ssh -n -o StrictHostKeyChecking=no "$h" "
      mkdir -p $BIN_DIR $LOG_DIR $RUN_DIR
      if [[ -f $RUN_DIR/http.pid ]]; then kill \$(cat $RUN_DIR/http.pid) 2>/dev/null || true; rm -f $RUN_DIR/http.pid; fi
      pkill -x muse_server 2>/dev/null || true
      pkill -x muse_worker 2>/dev/null || true
      for _ in \$(seq 1 30); do pgrep -x muse_server >/dev/null || pgrep -x muse_worker >/dev/null || break; sleep 0.1; done
    "
    if (( idx >= TP )); then exit 0; fi
    if [[ -n "$BIN_SRC" ]]; then
      scp -q -o StrictHostKeyChecking=no "$BIN_SRC/libmusej.so" "$BIN_SRC/muse_server" "$BIN_SRC/muse_worker" "$BIN_SRC/muse_bench" "$h:$BIN_DIR/"
      ssh -n -o StrictHostKeyChecking=no "$h" "chmod +x $BIN_DIR/muse_server $BIN_DIR/muse_worker $BIN_DIR/muse_bench"
    fi
    if [[ "$idx" == "0" ]]; then
      scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/scripts/muse_http_server.py" "$h:$BIN_DIR/muse_http_server.py"
      ssh -n -o StrictHostKeyChecking=no "$h" "chmod +x $BIN_DIR/muse_http_server.py"
    fi
  ) &
  PIDS+=("$!")
done
for p in "${PIDS[@]}"; do wait "$p"; done

# Check after stopping the old ranks so a restart can use the same port.
api_ready() {
  curl -fsS --noproxy '*' --max-time 2 "http://${RANK0_HOST}:${HTTP_PORT}/health" >/dev/null 2>&1
}
if api_ready; then
  echo "Port $HTTP_PORT already answers /health. Stop the existing server or choose another --port." >&2
  exit 1
fi

T0=$SECONDS
if [[ "$TP" == "4" ]]; then
  R0_IP="${RANK0_CTRL_IP:-${RANK1_PEER_IP:-$RANK0_HOST}}"
  for r in 1 2 3; do
    _v="RANK${r}_SSH"
    ssh -n -f -o StrictHostKeyChecking=no "${!_v}" \
      "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} setsid $BIN_DIR/muse_worker --model \"$REMOTE_MODEL_DIR\" --rank $r --world-size 4 --peer-ip $R0_IP --tcp-port $TCP_PORT --max-ctx $MAX_CTX --chunk $CHUNK_VAL $DF_FLAG > $LOG_DIR/rank${r}.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/rank${r}.pid" >/dev/null 2>&1
  done
  sleep 0.5
  ssh -n -f -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} setsid $BIN_DIR/muse_server --model \"$REMOTE_MODEL_DIR\" --rank 0 --world-size 4 --peer-ip $R0_IP --tcp-port $TCP_PORT --max-ctx $MAX_CTX --chunk $CHUNK_VAL --host 127.0.0.1 --port $BACKEND_PORT --model-name \"$MODEL_NAME\" $DF_FLAG > $LOG_DIR/rank0.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/rank0.pid" >/dev/null 2>&1
elif [[ "$TP" == "2" ]]; then
  ssh -n -f -o StrictHostKeyChecking=no "$RANK1_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} setsid $BIN_DIR/muse_worker --model \"$REMOTE_MODEL_DIR\" --rank 1 --world-size 2 --peer-ip $RANK1_PEER_IP --tcp-port $TCP_PORT --verbs $RANK1_VERBS --max-ctx $MAX_CTX --chunk $CHUNK_VAL $DF_FLAG > $LOG_DIR/rank1.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/rank1.pid" >/dev/null 2>&1
  sleep 0.5
  ssh -n -f -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} setsid $BIN_DIR/muse_server --model \"$REMOTE_MODEL_DIR\" --world-size 2 --peer-ip $RANK0_PEER_IP --tcp-port $TCP_PORT --verbs $RANK0_VERBS --max-ctx $MAX_CTX --chunk $CHUNK_VAL --host 127.0.0.1 --port $BACKEND_PORT --model-name \"$MODEL_NAME\" $DF_FLAG > $LOG_DIR/rank0.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/rank0.pid" >/dev/null 2>&1
else
  ssh -n -f -o StrictHostKeyChecking=no "$RANK0_SSH" \
    "LD_LIBRARY_PATH=$BIN_DIR:\${LD_LIBRARY_PATH:-} setsid $BIN_DIR/muse_server --model \"$REMOTE_MODEL_DIR\" --world-size 1 --max-ctx $MAX_CTX --chunk $CHUNK_VAL --host 127.0.0.1 --port $BACKEND_PORT --model-name \"$MODEL_NAME\" $DF_FLAG > $LOG_DIR/rank0.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/rank0.pid" >/dev/null 2>&1
fi

KEY_FLAG=""
if [[ -n "$API_KEY" ]]; then
  printf -v _qkey '%q' "$API_KEY"
  KEY_FLAG="--api-key $_qkey"
fi

ssh -n -f -o StrictHostKeyChecking=no "$RANK0_SSH" \
  "setsid $PYTHON_BIN $BIN_DIR/muse_http_server.py --model-dir \"$REMOTE_MODEL_DIR\" --model-name \"$MODEL_NAME\" --backend-host 127.0.0.1 --backend-port $BACKEND_PORT --host 0.0.0.0 --port $HTTP_PORT --default-reasoning-effort $EFFORT $KEY_FLAG > $LOG_DIR/http.log 2>&1 < /dev/null & echo \$! > $RUN_DIR/http.pid" >/dev/null 2>&1

if [[ "$WAIT_READY" == "1" ]]; then
  echo -n "[musespark] Loading $MODEL_NAME (TP=${TP}, max_ctx=${MAX_CTX})"
  for _ in $(seq 1 90); do
    if api_ready; then
      ELAPSED=$((SECONDS - T0))
      echo " done (${ELAPSED}s)!"
      echo ""
      echo "${TP}x DGX Spark Muse-Glimmer READY at http://${RANK0_HOST}:${HTTP_PORT}"
      echo "  - OpenAI Chat Completions : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/chat/completions"
      echo "  - OpenAI Completions      : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/completions"
      echo "  - Anthropic Messages API  : POST http://${RANK0_HOST}:${HTTP_PORT}/v1/messages"
      echo "  - Model List              : GET  http://${RANK0_HOST}:${HTTP_PORT}/v1/models"
      echo "  - Health Check            : GET  http://${RANK0_HOST}:${HTTP_PORT}/health"
      exit 0
    fi
    echo -n "."
    sleep 1
  done
  echo ""
  echo "Warning: Still starting or encountered an error. Check './musespark logs 0' and './musespark logs http'." >&2
  exit 1
fi
