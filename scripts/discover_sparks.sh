#!/usr/bin/env bash
# ============================================================================
# discover_sparks.sh — Auto-detect DGX Spark (GB10 sm_121a) GPUs, ConnectX-7
#                      200GbE/400GbE RoCEv2 links, and exact peer HCA pairing
#
# Handles both direct 2x Spark cabling AND 4x Spark ring topologies where
# local port f0 connects to peer port f1 on the same /24 RoCE subnet.
#
# Usage:
#   scripts/discover_sparks.sh [--peer <ssh_host>] [--port 29620] [--eval]
# ============================================================================
set -euo pipefail

PEER_HOST=""
TCP_PORT="29620"
EVAL_MODE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --peer) PEER_HOST="$2"; shift 2 ;;
        --port) TCP_PORT="$2"; shift 2 ;;
        --eval) EVAL_MODE=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--peer <ssh_host>] [--port 29620] [--eval]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

# Collect local active RoCE devices: "<hca> <iface> <ip> <subnet24> <rate>"
collect_local_roce() {
    local d state iface ip_cidr ip sub rate
    for d in /sys/class/infiniband/*; do
        [[ -d "$d" ]] || continue
        local hca
        hca="$(basename "$d")"
        state="$(cat "$d/ports/1/state" 2>/dev/null || true)"
        [[ "$state" == *"ACTIVE"* ]] || continue
        rate="$(cat "$d/ports/1/rate" 2>/dev/null | awk '{print $1$2}' || echo "unknown")"
        iface=""
        if [[ -d "$d/device/net" ]]; then
            iface="$(ls "$d/device/net" 2>/dev/null | head -n1 || true)"
        fi
        ip=""
        sub=""
        if [[ -n "$iface" ]]; then
            ip_cidr="$(ip -4 -o addr show dev "$iface" 2>/dev/null | awk '{print $4}' | head -n1 || true)"
            ip="${ip_cidr%%/*}"
            if [[ -n "$ip" ]]; then
                sub="${ip%.*}"
            fi
        fi
        printf '%s %s %s %s %s\n' "$hca" "${iface:-none}" "${ip:-none}" "${sub:-none}" "$rate"
    done | sort
}

collect_remote_roce() {
    local host="$1"
    ssh -o BatchMode=yes -o ConnectTimeout=3 "$host" '
        for d in /sys/class/infiniband/*; do
            [ -d "$d" ] || continue
            hca=$(basename "$d")
            state=$(cat "$d/ports/1/state" 2>/dev/null || true)
            case "$state" in *ACTIVE*) ;; *) continue ;; esac
            rate=$(cat "$d/ports/1/rate" 2>/dev/null | awk "{print \$1\$2}" || echo "unknown")
            iface=""
            if [ -d "$d/device/net" ]; then iface=$(ls "$d/device/net" 2>/dev/null | head -n1 || true); fi
            ip=""
            sub=""
            if [ -n "$iface" ]; then
                ip_cidr=$(ip -4 -o addr show dev "$iface" 2>/dev/null | awk "{print \$4}" | head -n1 || true)
                ip=${ip_cidr%%/*}
                if [ -n "$ip" ]; then sub=${ip%.*}; fi
            fi
            printf "%s %s %s %s %s\n" "$hca" "${iface:-none}" "${ip:-none}" "${sub:-none}" "$rate"
        done | sort
    ' 2>/dev/null || true
}

LOCAL_ROCE="$(collect_local_roce)"

# Auto-probe adjacent peer IP on active RoCE /24 subnets if --peer was omitted
if [[ -z "$PEER_HOST" && -n "$LOCAL_ROCE" ]]; then
    while read -r _hca _if _ip _sub _rate; do
        [[ "$_ip" != "none" && "$_sub" != "none" ]] || continue
        last_oct="${_ip##*.}"
        for cand_oct in 1 2; do
            [[ "$cand_oct" == "$last_oct" ]] && continue
            cand_ip="${_sub}.${cand_oct}"
            if ping -c 1 -W 1 "$cand_ip" >/dev/null 2>&1; then
                if ssh -o BatchMode=yes -o ConnectTimeout=2 "$cand_ip" 'true' >/dev/null 2>&1; then
                    PEER_HOST="$cand_ip"
                    break 2
                fi
            fi
        done
    done <<< "$LOCAL_ROCE"
fi

LOCAL_VERBS=""
PEER_VERBS=""
LOCAL_IP=""
PEER_IP=""
MATCHED_RAILS=0

if [[ -n "$PEER_HOST" && -n "$LOCAL_ROCE" ]]; then
    REMOTE_ROCE="$(collect_remote_roce "$PEER_HOST")"
    if [[ -n "$REMOTE_ROCE" ]]; then
        while read -r lhca lif lip lsub lrate; do
            [[ "$lsub" != "none" ]] || continue
            while read -r rhca rif rip rsub rrate; do
                [[ "$rsub" == "$lsub" && "$rip" != "$lip" ]] || continue
                if [[ -z "$LOCAL_IP" ]]; then
                    LOCAL_IP="$lip"
                    PEER_IP="$rip"
                fi
                if [[ "$MATCHED_RAILS" -lt 2 ]]; then
                    LOCAL_VERBS="${LOCAL_VERBS:+${LOCAL_VERBS},}${lhca}"
                    PEER_VERBS="${PEER_VERBS:+${PEER_VERBS},}${rhca}"
                    MATCHED_RAILS=$((MATCHED_RAILS + 1))
                fi
                break
            done <<< "$REMOTE_ROCE"
        done <<< "$LOCAL_ROCE"
    fi
fi

PEERS_ARG=""
if [[ -n "$LOCAL_IP" && -n "$PEER_IP" ]]; then
    PEERS_ARG="${LOCAL_IP}:${TCP_PORT},${PEER_IP}:${TCP_PORT}"
fi

if [[ "$EVAL_MODE" -eq 1 ]]; then
    printf 'SPARK_PEER_HOST=%q\n' "$PEER_HOST"
    printf 'SPARK_LOCAL_IP=%q\n' "$LOCAL_IP"
    printf 'SPARK_PEER_IP=%q\n' "$PEER_IP"
    printf 'SPARK_LOCAL_VERBS=%q\n' "$LOCAL_VERBS"
    printf 'SPARK_PEER_VERBS=%q\n' "$PEER_VERBS"
    printf 'SPARK_PEERS_ARG=%q\n' "$PEERS_ARG"
    printf 'SPARK_MATCHED_RAILS=%q\n' "$MATCHED_RAILS"
    exit 0
fi

echo "================================================================"
echo "  DGX Spark (GB10 sm_121a) Hardware & ConnectX-7 Fabric Probe"
echo "================================================================"
echo "Host          : $(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | sed 's/^/GPU           : /'
fi
free -h | awk 'NR==2 {printf "Unified RAM   : %s total, %s available\n", $2, $7}'
echo "--- Local Active RoCEv2 HCAs ---"
if [[ -n "$LOCAL_ROCE" ]]; then
    printf "  %-16s %-14s %-16s %-10s %-10s %s\n" "HCA" "NetDev" "IPv4" "Rate" "ActiveMTU" "PktSeqErr"
    LOW_MTU=0
    while read -r hca iface ip sub rate; do
        mtu="?"
        if [[ -r "/sys/class/infiniband/${hca}/ports/1/lid" && -n "$iface" && "$iface" != "none" ]]; then
            dev_mtu="$(cat "/sys/class/net/${iface}/mtu" 2>/dev/null || echo "")"
            if [[ -n "$dev_mtu" ]]; then
                if [[ "$dev_mtu" -ge 4200 ]]; then mtu="4096(mtu${dev_mtu})"
                elif [[ "$dev_mtu" -ge 2100 ]]; then mtu="2048(mtu${dev_mtu})"; LOW_MTU=1
                else mtu="1024(mtu${dev_mtu})"; LOW_MTU=1
                fi
            fi
        fi
        seq_err="$(cat "/sys/class/infiniband/${hca}/ports/1/hw_counters/packet_seq_err" 2>/dev/null || echo "n/a")"
        printf "  %-16s %-14s %-16s %-10s %-10s %s\n" "$hca" "$iface" "$ip" "$rate" "$mtu" "$seq_err"
    done <<< "$LOCAL_ROCE"
    if [[ "$LOW_MTU" -eq 1 ]]; then
        echo "  [TIP] One or more CX7 links are below MTU 9000 (active_mtu=4096). Raising MTU to 9000 on both peers boosts RoCEv2 throughput."
    fi
else
    echo "  (none detected — single-node 1x DGX Spark mode)"
fi
echo "--- CUDA / cuBLASLt Side-by-Side ---"
CUDA_FOUND=0
for cdir in /usr/local/cuda-13.* /usr/local/cuda; do
    [[ -d "$cdir" ]] || continue
    [[ "$cdir" == "/usr/local/cuda" && "$CUDA_FOUND" -eq 1 ]] && continue
    cver=""
    [[ -x "${cdir}/bin/nvcc" ]] && cver="$("${cdir}/bin/nvcc" --version 2>/dev/null | awk '/release/{print $6}' | tr -d ',')"
    ltlib="$(ls -1 "${cdir}/targets/sbsa-linux/lib/libcublasLt.so.13."* 2>/dev/null | head -n1 || true)"
    [[ -n "$ltlib" ]] && ltlib="$(basename "$ltlib")"
    printf "  %-24s nvcc=%-10s cublasLt=%s\n" "$cdir" "${cver:-n/a}" "${ltlib:-n/a}"
    CUDA_FOUND=1
done
echo "--- Peer Pairing ---"
if [[ "$MATCHED_RAILS" -gt 0 ]]; then
    echo "  Peer SSH Host : ${PEER_HOST}"
    echo "  Matched Rails : ${MATCHED_RAILS}x ConnectX-7 RoCEv2"
    echo "  Rank 0 (local): --verbs ${LOCAL_VERBS} (${LOCAL_IP})"
    echo "  Rank 1 (peer) : --verbs ${PEER_VERBS} (${PEER_IP})"
    echo "  Bootstrap     : --peers ${PEERS_ARG}"
else
    echo "  No reachable RoCEv2 peer paired (pass --peer <ssh_host> to pair 2x Spark)."
fi
echo "================================================================"
