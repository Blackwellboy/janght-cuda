# Hy4.1-flash Native Blackwell CUDA Engine (`engines/hy41`)

Clean-room native Blackwell CUDA inference runtime for **Hy4.1-flash NVFP4** on **2× and 4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)**.

> **Model Credit:** Based on [`lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`](https://huggingface.co/lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4) (based on `tencent/Hy4.1-flash`).

## Highlights

- **100% Clean-Room Dual-Arch Blackwell Binaries (`sm_120a;sm_121a`):** Zero compiler warnings, zero register spills across both `sm_120a` and `sm_121a`, prebuilt stripped binaries in [`bin/dgx-spark/`](bin/dgx-spark/).
- **Full Hy4.1-flash Architecture (100% Lossless):**
  - 42 layers with 4-stream **Super-iHC** (fused cross-sublayer post-expand + pre-reduce + RMSNorm)
  - Hybrid **Gated MLA Attention** (12 Sparse **DSA** layers with 4:1 FP32 Gated **Compressed Indexer** + 30 **SWA-512** layers, learnable attention sinks)
  - Dense Layer 0 + 41 **NVFP4 LatentMoE** layers (`512` routed experts, `top-16`, `1536` latent bottleneck, clamped SwiGLU + shared expert)
  - **Sharded SSD `io_uring` Engram** conditional memory (`4 × 29.5 GiB` tables at layers `[1, 11, 21, 31]` sharded `1 table/Spark` on `TP=4` and `2 tables/Spark` on `TP=2`, `O_DIRECT`, 512 MiB LRU cache, overlapped with GPU execution)
  - **Inline Zero-KV DFly2.1 Speculative Drafter** (5 dense MLA layers sharing target DSA KV & sparse indices, `fuse012` MTP fusion, sequential rank-128 `logit_correction`, and trained `confidence_head` adaptive early exit with **0-ULP greedy exact parity**)
- **Blackwell Kernel & Distributed Optimizations:**
  - **5-Subgraph Distributed CUDA Graphs** for `M=1` AR and `M=2..8` DFly2.1 verify (device-side `GraphStepMeta` + on-GPU DSA tail/pool prep), reaching **88%–92% of hardware DRAM + RoCEv2 wire speed-of-light**
  - **`M=128 / K=128` Single-Pass W4A4 FP4 Tensor Core Grouped MoE** (`mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.ue4m3`) with **L2-swizzled Down `atomicAdd`** (`1 MiB` L2-resident column slices)
  - **Blackwell BF16 Tensor Core Absorbed FlashMLA**: head-swizzled `BQ=32` `cp.async.cg.16` double-buffered SWA + transposed `K@Q^T` / `V^T@P^T` `H≤8` Sparse DSA (3 CTAs/SM) + `N=128` TC Indexer scoring
  - **Direct ConnectX-7 RoCEv2 Transport**: Switchless 2-hop 4×200GbE (`800 Gbps`/node) lossless exact BF16 `RS4+AG4` on `TP=4` and dual-rail 400GbE on `TP=2`, with lock-free trailer-poll active-spin proxy
- **Zero-Dependency HTTP/1.1 + SSE Server (`hy41_serve`):** OpenAI `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`: `no_think` / `low` / `medium` / `high` with `reasoning_content`), `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming), `/health`, `/v1/models`, and automatic multi-turn prefix-cache reuse.

---

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured on **NVIDIA DGX Spark (`GB10`, 48 SMs, 24 MiB L2, 121.69 GiB LPDDR5X UMA, 244.93 GB/s STREAM)** with full SSD `io_uring` Engram active, lossless exact BF16 KV/comm, and dual-arch `sm_120a;sm_121a` release binaries (`hy41_bench --all --max-tokens 128`, default `K=7, conf=0.45`):

| Metric | **4× DGX Spark (`TP=4`)** | **2× DGX Spark (`TP=2`)** |
|---|---:|---:|
| **Weight Pack / Rank (Load Time)** | `24.87 GiB` (`3.49 s`, `7.13 GB/s`) | `47.41 GiB` (`6.42 s`, `7.39 GB/s`) |
| **Free UMA Memory / Rank (64K MaxCtx)** | `86.73 / 121.69 GiB` | `63.23 / 121.69 GiB` |
| **SSD Engram Ownership (`L1, L11, L21, L31`)** | `[0, 1, 2, 3]` (1 table / Spark) | `[0, 1, 0, 1]` (2 tables / Spark) |
| **Pure Single-Stream AR (`M=1`)** | **`36.51 – 36.61 tok/s`** | **`23.52 – 23.55 tok/s`** |
| **DFly2.1 Speculative Prose** *(0-ULP Exact)* | **`52.92 tok/s`** (`accept=2.33`) | **`32.61 tok/s`** (`accept=2.29`) |
| **DFly2.1 Speculative Code** *(0-ULP Exact)* | **`65.13 tok/s`** (`accept=3.10`) | **`43.72 tok/s`** (`accept=3.66`) |
| **0-ULP Greedy Parity (Prose & Code)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill — `4K`** | **`3,412.1 tok/s`** (`TTFT 1.20 s`) | **`2,323.3 tok/s`** (`TTFT 1.76 s`) |
| **Cold Raw Prefill — `8K`** | **`3,386.9 tok/s`** (`TTFT 2.42 s`) | **`2,319.6 tok/s`** (`TTFT 3.53 s`) |
| **Cold Raw Prefill — `16K`** | **`3,304.6 tok/s`** (`TTFT 4.96 s`) | **`2,278.9 tok/s`** (`TTFT 7.19 s`) |
| **Cold Raw Prefill — `32K`** | **`3,219.4 tok/s`** (`TTFT 10.18 s`) | **`2,230.9 tok/s`** (`TTFT 14.69 s`) |
| **Exact Prefix-Cache Replay TTFT (`4K / 8K / 16K / 32K`)** | **`0.049 / 0.049 / 0.052 / 0.057 s`** | **`0.076 / 0.078 / 0.078 / 0.086 s`** |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** · Prefill **`3,312.8 tok/s`** (`9.54 s`) · Decode **`64.40 tok/s`** | **PASS** · Prefill **`2,320.4 tok/s`** (`13.62 s`) · Decode **`38.71 tok/s`** |
| **GPU SM Clock / Temp / Power** | `2,398–2,411 MHz` · `59–61 °C` · `12.5–14.4 W` | `2,392–2,398 MHz` · `65 °C` · `14.3–14.8 W` |

---

## Quickstart (`hy41spark`)

Prebuilt `aarch64` dual-arch (`sm_120a;sm_121a`) binaries are bundled in `engines/hy41/bin/dgx-spark/`.

### 1. Pack Checkpoint & SSD Engram Tables (One-Time)

```bash
# Download checkpoint (~211 GiB)
huggingface-cli download lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4 --local-dir ~/models/Hy4.1-flash-UNCENSORED-NVFP4

# Pack for 4x DGX Spark (TP=4: 24.87 GiB/rank + 4x 29.5 GiB Engram tables)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp4 \
  --engram-dir ~/models/hy41_engram \
  --tp 4

# Pack for 2x DGX Spark (TP=2: 47.41 GiB/rank, reuses existing Engram tables with --skip-engram)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp2 \
  --tp 2 --skip-engram
```

Distribute `rank{r}.hy41` to each Spark (plus `tokenizer.json` on Rank 0), and place 1 Engram table per Spark for `TP=4` (`rk1: L1`, `rk2: L11`, `rk3: L21`, `rk4: L31`) or 2 tables per Spark for `TP=2` (`rk1: L1,L21`, `rk2: L11,L31`) — ownership is automatically negotiated across all ranks at startup.

### 2. Start OpenAI + Anthropic HTTP/SSE Server

```bash
# 4x DGX Spark (TP=4)
./engines/hy41/scripts/hy41spark start \
  --tp 4 \
  --pack ~/models/hy41_tp4 \
  --engram-dir ~/models/hy41_engram_tp4 \
  --hosts rk1,rk2,rk3,rk4 \
  --peers 10.10.100.1,10.10.100.2,10.10.100.3,10.10.100.4 \
  --port 8000

# 2x DGX Spark (TP=2)
./engines/hy41/scripts/hy41spark start \
  --tp 2 \
  --pack ~/models/hy41_tp2 \
  --engram-dir ~/models/hy41_engram_tp2 \
  --hosts rk1,rk2 \
  --peers 10.10.100.1,10.10.100.2 \
  --port 8000
```

### 3. Benchmark & Stop

```bash
# Full verification suite (AR, DFly2.1, 0-ULP parity, 4K-32K Cold Prefill & Replay, 32K NIAH)
./engines/hy41/scripts/hy41spark bench \
  --tp 4 --pack ~/models/hy41_tp4 --engram-dir ~/models/hy41_engram_tp4 --all

# Stop all ranks cleanly
./engines/hy41/scripts/hy41spark stop --tp 4
```

### 4. Build From Source (Optional)

```bash
cd engines/hy41
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHY41_CUDA_ARCH="120a;121a"
cmake --build build -j
```

---

## API Examples

```bash
# OpenAI Chat Completions (SSE streaming + high reasoning effort)
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash",
    "messages": [{"role": "user", "content": "Explain Josephson junctions concisely."}],
    "reasoning_effort": "high",
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Anthropic Messages API
curl http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Write a C++17 SPSC ring buffer."}]
  }'
```
