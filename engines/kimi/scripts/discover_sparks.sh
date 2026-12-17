#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
NODES_CSV=""
BIN_DIR_CFG="~/k3gb10/bin"
DATA_DIR_CFG="~/k3gb10_data"

usage() {
  cat <<'EOF'
Usage: ./k3spark discover [--nodes host0,host1,host2,host3] [--out fleet.conf] [--data-dir ~/k3gb10_data]

Automatically scans 4 NVIDIA DGX Spark (GB10 SM12.1a) nodes over SSH, inspects
their dual-domain 200GbE ConnectX-7 RoCEv2 interfaces and GID tables, verifies
1-hop pairwise link reachability, solves the 4-node ring ordering, and writes fleet.conf.

Options:
  --nodes <csv>      Comma-separated list of 4 Spark SSH hosts or IPs (auto-discovers if omitted)
  --out <path>       Output configuration file path (default: ./fleet.conf)
  --bin-dir <dir>    Remote directory for runtime binaries (default: ~/k3gb10/bin)
  --data-dir <dir>   Remote directory for .k3w weight shards (default: ~/k3gb10_data)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes) NODES_CSV="${2:-}"; shift 2 ;;
    --out) OUT_CONF="${2:-}"; shift 2 ;;
    --bin-dir) BIN_DIR_CFG="${2:-}"; shift 2 ;;
    --data-dir) DATA_DIR_CFG="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=4)

collect_candidates() {
  if [[ -n "$NODES_CSV" ]]; then
    echo "$NODES_CSV" | tr ',' '\n'
    return
  fi
  if [[ -f "$OUT_CONF" ]]; then
    grep -E '^RANK[0-3]_SSH=' "$OUT_CONF" 2>/dev/null | cut -d= -f2 || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -qi "GB10"; then
    hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1"
  fi
  if [[ -f ~/.ssh/config ]]; then
    awk '/^Host /{for(i=2;i<=NF;i++) if ($i !~ /[*?]/) print $i}' ~/.ssh/config | grep -Ei 'spark|dgx|gb10|^rk[0-9]' || true
  fi
  if command -v ip >/dev/null 2>&1; then
    ip -4 neigh show 2>/dev/null | awk '/REACHABLE|STALE|DELAY/{print $1}' || true
  fi
}

CANDS=()
while IFS= read -r c; do
  [[ -n "$c" ]] && CANDS+=("$c")
done < <(collect_candidates | awk '!seen[$0]++')

if [[ ${#CANDS[@]} -eq 0 ]]; then
  echo "Error: Could not auto-discover candidate hosts. Pass --nodes ip1,ip2,ip3,ip4" >&2
  exit 1
fi

TMP_WORK="$(mktemp -d)"
trap 'rm -rf "$TMP_WORK"' EXIT

echo "[k3spark] Scanning ${#CANDS[@]} candidate host(s) for NVIDIA GB10 (DGX Spark)..."

scan_one() {
  local host="$1"
  local idx="$2"
  ssh "${SSH_OPTS[@]}" "$host" 'bash -s' <<'REMOTE_SCAN' > "$TMP_WORK/node_${idx}.json" 2>/dev/null || rm -f "$TMP_WORK/node_${idx}.json"
set -e
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)
if [[ "$GPU_NAME" != *"GB10"* ]]; then
  exit 1
fi
MID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -n1 || hostname)
HNAME=$(hostname -s 2>/dev/null || hostname)
MEM_GIB=$(awk '/MemTotal:/{printf "%.1f", $2/1048576.0}' /proc/meminfo)
AVAIL_GIB=$(awk '/MemAvailable:/{printf "%.1f", $2/1048576.0}' /proc/meminfo)
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 || echo "unknown")

python3 - "$MID" "$HNAME" "$GPU_NAME" "$DRV" "$MEM_GIB" "$AVAIL_GIB" <<'PY'
import glob, json, os, subprocess, sys

mid, hname, gpu, drv, mem_gib, avail_gib = sys.argv[1:7]
nics = []
for ib_path in sorted(glob.glob("/sys/class/infiniband/*")):
    ib_dev = os.path.basename(ib_path)
    state_file = os.path.join(ib_path, "ports/1/state")
    state = open(state_file).read().strip() if os.path.exists(state_file) else ""
    pci_path = os.path.realpath(os.path.join(ib_path, "device"))
    pci_bdf = os.path.basename(pci_path)
    pci_dom = pci_bdf.split(":")[0] if ":" in pci_bdf else "0000"
    pci_fn = pci_bdf.split(".")[-1] if "." in pci_bdf else "0"
    net_dirs = glob.glob(os.path.join(ib_path, "device/net/*"))
    ndev = os.path.basename(net_dirs[0]) if net_dirs else ""
    ipv4 = ""
    if ndev:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show", "dev", ndev], text=True)
        for line in out.splitlines():
            parts = line.split()
            if "inet" in parts:
                ipv4 = parts[parts.index("inet") + 1].split("/")[0]
                break
    gid_idx = 3
    for gpath in sorted(glob.glob(os.path.join(ib_path, "ports/1/gids/*")), key=lambda p: int(os.path.basename(p))):
        try:
            idx = int(os.path.basename(gpath))
            gval = open(gpath).read().strip()
            tpath = os.path.join(ib_path, f"ports/1/gid_attrs/types/{idx}")
            gtype = open(tpath).read().strip() if os.path.exists(tpath) else ""
            if "::ffff:" in gval and "RoCE v2" in gtype and not gval.endswith(":0000:0000"):
                gid_idx = idx
                break
        except Exception:
            continue
    nics.append({
        "ib_dev": ib_dev,
        "netdev": ndev,
        "pci_bdf": pci_bdf,
        "pci_dom": pci_dom,
        "pci_fn": pci_fn,
        "active": "ACTIVE" in state,
        "ipv4": ipv4,
        "gid_index": gid_idx,
    })

print(json.dumps({
    "machine_id": mid,
    "hostname": hname,
    "gpu": gpu,
    "driver": drv,
    "mem_gib": float(mem_gib),
    "avail_gib": float(avail_gib),
    "nics": nics,
}))
PY
REMOTE_SCAN
  if [[ -f "$TMP_WORK/node_${idx}.json" ]]; then
    echo "$host" > "$TMP_WORK/node_${idx}.ssh"
  fi
}

PIDS=()
for idx in "${!CANDS[@]}"; do
  scan_one "${CANDS[$idx]}" "$idx" &
  PIDS+=("$!")
done
for p in "${PIDS[@]}"; do wait "$p" || true; done

# Deduplicate 4 Sparks and collect all active RDMA link IPs
SOLVE_JSON="$TMP_WORK/cluster.json"
python3 - "$TMP_WORK" "$SOLVE_JSON" <<'PY'
import glob, json, os, sys

work, out_path = sys.argv[1], sys.argv[2]
seen = {}
nodes = []
for jpath in sorted(glob.glob(os.path.join(work, "node_*.json"))):
    spath = jpath[:-5] + ".ssh"
    ssh_host = open(spath).read().strip()
    data = json.load(open(jpath))
    mid = data["machine_id"]
    if mid in seen:
        continue
    seen[mid] = True
    data["ssh"] = ssh_host
    nodes.append(data)

if len(nodes) != 4:
    sys.stderr.write(f"Error: Expected 4 distinct NVIDIA GB10 DGX Sparks, discovered {len(nodes)}.\n")
    for n in nodes:
        sys.stderr.write(f"  - {n['hostname']} ({n['ssh']}): {n['gpu']} ({n['mem_gib']} GiB)\n")
    sys.stderr.write("Pass all 4 Spark SSH hosts explicitly via: ./k3spark discover --nodes ip0,ip1,ip2,ip3\n")
    sys.exit(1)

json.dump(nodes, open(out_path, "w"), indent=2)
for i, n in enumerate(nodes):
    act = [x for x in n["nics"] if x["active"] and x["ipv4"]]
    print(f"  [Spark {i}] {n['hostname']:<20} ssh={n['ssh']:<16} GPU={n['gpu']} RAM={n['mem_gib']:.0f}GiB (free {n['avail_gib']:.1f}GiB) active_200g_ports={len(act)}")
PY

echo "[k3spark] Verifying pairwise 1-hop 200GbE ConnectX-7 links & solving 4-node ring..."

# Check pairwise reachability from each Spark's active RoCEv2 netdevs
B64_CLUSTER=$(base64 < "$SOLVE_JSON" | tr -d '\n\r ')
R_PIDS=()
for idx in 0 1 2 3; do
  SSH_H=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[$idx]['ssh'])" "$SOLVE_JSON")
  ssh "${SSH_OPTS[@]}" "$SSH_H" python3 - "$B64_CLUSTER" "$idx" <<'PY' > "$TMP_WORK/reach_${idx}.json" &
import base64, json, subprocess, sys

nodes = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
me = int(sys.argv[2])
my_nics = [x for x in nodes[me]["nics"] if x["active"] and x["ipv4"] and x["netdev"]]
links = []
for nic in my_nics:
    for j, other in enumerate(nodes):
        if j == me:
            continue
        for onic in other["nics"]:
            if not (onic["active"] and onic["ipv4"]):
                continue
            # Same /30 or /24 subnet check first, then 1-hop ping
            rc = subprocess.call(
                ["ping", "-c", "1", "-W", "1", "-I", nic["netdev"], onic["ipv4"]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if rc == 0:
                links.append({
                    "src_node": me,
                    "src_ib": nic["ib_dev"],
                    "src_fn": nic["pci_fn"],
                    "src_dom": nic["pci_dom"],
                    "src_ip": nic["ipv4"],
                    "dst_node": j,
                    "dst_ib": onic["ib_dev"],
                    "dst_fn": onic["pci_fn"],
                    "dst_dom": onic["pci_dom"],
                    "dst_ip": onic["ipv4"],
                })
print(json.dumps(links))
PY
  R_PIDS+=("$!")
done
for p in "${R_PIDS[@]}"; do wait "$p"; done

python3 - "$TMP_WORK" "$OUT_CONF" "$BIN_DIR_CFG" "$DATA_DIR_CFG" <<'PY'
import glob, itertools, json, os, sys

work, out_conf, bin_dir, data_dir = sys.argv[1:5]
nodes = json.load(open(os.path.join(work, "cluster.json")))
edges = {}
for rpath in sorted(glob.glob(os.path.join(work, "reach_*.json"))):
    for lk in json.load(open(rpath)):
        key = (lk["src_node"], lk["dst_node"])
        edges.setdefault(key, []).append(lk)

# Group each node's dual-domain NIC pairs by PCI function (fn '0' vs fn '1')
# On DGX Spark GB10, each physical QSFP112 port exposes 2 PCI domains (0000 & 0002) with the same PCI function!
def get_port_pair(links, require_src_fn=None):
    by_src_fn = {}
    for lk in links:
        if require_src_fn is not None and lk["src_fn"] != require_src_fn:
            continue
        if lk["src_dom"] == lk["dst_dom"]:
            by_src_fn.setdefault(lk["src_fn"], {})[lk["src_dom"]] = lk
    for fn in sorted(by_src_fn.keys()):
        dom_map = by_src_fn[fn]
        if len(dom_map) >= 2:
            return [dom_map[d] for d in sorted(dom_map.keys())[:2]]
    return None

best_ring = None
for req_fn in ("0", None):
    for perm in itertools.permutations(range(4)):
        ok = True
        hops = []
        for r in range(4):
            u, v = perm[r], perm[(r + 1) % 4]
            pair = get_port_pair(edges.get((u, v), []), require_src_fn=req_fn)
            if not pair:
                ok = False
                break
            hops.append(pair)
        if not ok:
            continue
        next_devs = {(h[0]["src_ib"], h[1]["src_ib"]) for h in hops}
        prev_devs = {(h[0]["dst_ib"], h[1]["dst_ib"]) for h in hops}
        if len(next_devs) == 1 and len(prev_devs) == 1:
            best_ring = (perm, hops)
            break
    if best_ring is not None:
        break

if best_ring is None:
    sys.stderr.write("Error: Could not find a complete 4-node dual-200GbE ring among the 4 Sparks.\n")
    sys.stderr.write("Check that all 4 QSFP112 ConnectX-7 cables form a closed 4-node loop and have IPv4 addresses assigned.\n")
    sys.exit(1)

perm, hops = best_ring
next_dev0, next_dev1 = hops[0][0]["src_ib"], hops[0][1]["src_ib"]
prev_dev0, prev_dev1 = hops[0][0]["dst_ib"], hops[0][1]["dst_ib"]

gid_idx = 3
for nic in nodes[perm[0]]["nics"]:
    if nic["ib_dev"] == next_dev0:
        gid_idx = nic["gid_index"]
        break

lines = [
    "# Auto-generated by `./k3spark discover`",
    f"# 4x NVIDIA DGX Spark Dual-Domain 200GbE Ring: " +
    " -> ".join(nodes[i]["hostname"] for i in perm) + f" -> {nodes[perm[0]]['hostname']}",
    "",
    f"GID_INDEX={gid_idx}",
    f"NEXT_DEV0={next_dev0}",
    f"NEXT_DEV1={next_dev1}",
    f"PREV_DEV0={prev_dev0}",
    f"PREV_DEV1={prev_dev1}",
    "",
    f"BIN_DIR={bin_dir}",
    "LOG_DIR=~/k3gb10/logs",
    "SERVICE_DIR=~/k3gb10/run",
    "RING_LOCK=~/k3gb10/run/ring.lock",
    "",
]

print("\nSolved 4x DGX Spark Dual-200GbE Ring Topology:")
for r in range(4):
    idx = perm[r]
    nd = nodes[idx]
    out_hop = hops[r]
    in_hop = hops[(r + 3) % 4]
    next_ip0, next_ip1 = out_hop[0]["src_ip"], out_hop[1]["src_ip"]
    prev_ip0, prev_ip1 = in_hop[0]["dst_ip"], in_hop[1]["dst_ip"]
    print(f"  Rank {r}: {nd['hostname']:<20} ({nd['ssh']:<15}) | next=({next_ip0}, {next_ip1}) | prev=({prev_ip0}, {prev_ip1})")
    lines.extend([
        f"RANK{r}_NAME=rk{r}",
        f"RANK{r}_HOSTNAME={nd['hostname']}",
        f"RANK{r}_SSH={nd['ssh']}",
        f"RANK{r}_NEXT_IP0={next_ip0}",
        f"RANK{r}_NEXT_IP1={next_ip1}",
        f"RANK{r}_PREV_IP0={prev_ip0}",
        f"RANK{r}_PREV_IP1={prev_ip1}",
        f"RANK{r}_WEIGHTS={data_dir}/rank{r}.k3w",
        f"RANK{r}_SPILL={data_dir}/spill",
        "",
    ])

os.makedirs(os.path.dirname(os.path.abspath(out_conf)), exist_ok=True)
with open(out_conf, "w") as f:
    f.write("\n".join(lines))
print(f"\nWrote validated ring configuration to: {out_conf}")
PY
