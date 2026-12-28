# Muse-Glimmer-1.5-30B — Native Blackwell CUDA Runtime (`1×`, `2×` & `4×` NVIDIA DGX Spark)

Native zero-framework C++/CUDA Blackwell (`sm_121a` DGX Spark GB10 & `sm_120a` RTX PRO Blackwell) inference engine for **ALL Muse-Glimmer JANG quants** (plus BF16) with bundled **DFlash2 adaptive speculative decoding**, **202.9 TFLOPS FP8 prefill**, **switchless 2-hop 800Gbps ConnectX-7 RoCEv2 TP=4** & **400GbE TP=2**, **distributed CUDA Graphs**, **0 register spills**, and **OpenAI + Anthropic streaming SSE APIs**.

## Supported Models (`1×` `TP=1`, `2×` `TP=2`, & `4×` `TP=4` DGX Spark)

| Model | Quantization Format | `1×` VRAM | `2×` VRAM / rank | `4×` VRAM / rank | DFlash2 Drafter (`1× / 2× / 4×`) |
|---|---|---:|---:|---:|---|
| [`dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M`](https://huggingface.co/dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M) | 6/8-bit JANG Affine (`g=64`) | `23.55 GiB` | `12.46 GiB` | `6.96 GiB` | Bundled (`1.67 / 0.96 / 0.61 GiB`) |
| `Muse-Glimmer-1.5-30B-UNCENSORED-JANG_4M` | 4/6/8-bit JANG Affine (`g=64`) | `18.72 GiB` | `10.05 GiB` | `5.75 GiB` | Bundled (`1.67 / 0.96 / 0.61 GiB`) |
| `Muse-Glimmer-1.5-30B-UNCENSORED-JANGH2` | 2-bit JANGH2 Odd-Cubic + H32 + 6/8-bit | `12.09 GiB` | `6.73 GiB` | `4.10 GiB` | Bundled (`1.67 / 0.96 / 0.61 GiB`) |
| `Muse-Glimmer-30B-JANG_2D-CRACK` | Mixed 2/3/4-bit Affine (fused `Gate 3b + Up 2b`) | `12.03 GiB` | `6.31 GiB` | `3.47 GiB` | Pure AR |
| Dense BF16 checkpoints | Native BF16 | `~60 GiB` | `~31 GiB` | `~16 GiB` | Optional |

## Architecture & Kernel Optimizations

- **Exact Muse-Glimmer 52-Layer Hybrid Architecture:** `39` Sliding-Window Attention (`W = 2048`, RoPE `θ = 500k`) + `13` Global NoPE layers (`GQA 32:2`, `head_dim = 128`), attention output gating, dual-epsilon sandwich RMSNorm (`1e-5` / `1e-8`), `logit_softcapping = 20.0`, and `output_multiplier = 0.19611613513818404`. On `TP = 4`, KV heads are replicated pairwise (`{r0, r1} → KV0`, `{r2, r3} → KV1`, `GQA-8` per rank, zero KV communication) and `lm_head` uses Block-16 cyclic sharding to balance active draft vocabulary evenly (`1/4` per Spark).
- **Zero-Spill Blackwell INT8 DP4A Decode & Verify (`muse_kernels_int8.cu`):**
  - 4-cols/warp, 32-cols/CTA `64`-element-group SMEM-X DP4A with coalesced `ld_stream_u4` across **all bit widths `{2, 3, 4, 5, 6, 8}`** and bijective bank-conflict-free XOR SMEM swizzles (**0 warnings, 0 bytes stack frame, 0 register spills** across EVERY kernel on both `sm_120a` and `sm_121a`).
  - Unified single-PRMT DP4A kernel for `JANGH2` (`M = 1..16`), two-width fused `Gate(3b) + Up(2b) + SwiGLU` for `JANG_2D-CRACK`, and fused `Q+K+V+AttnGate` / `KV` projections.
- **202.9 TFLOPS Row-Scaled FP8 E4M3 Cold Prefill & Zero-Bubble PIPE-4 MXFP8 AllReduce (`muse_fp8_prefill.cu`, `muse_comm_kernels.cu`):**
  - `cublasLt` row-scaled FP8 GEMMs with 1-cycle PTX `cvt.rn.satfinite.e4m3x2.f32` quantization, streaming `st.global.cs.v4.u32` weight dequant/comm stores, and 3-slot `d_sw[3]` asynchronous dequant stream overlapping **415/416 weight dequantizations** behind compute/attention/RoCE.
  - **Single-Pass SMEM-Cached Fused `SwiGLU → Row-FP8`** (`s_act[10240]` = 20 KiB for `TP=2/4`, computing `silu(g)*u` + H32 once), **Fused Raw `c0 * sx * sw` Prefill AllReduce** (eliminating `d_o` BF16 DRAM round-trips), and **128B-Coalesced `uint4` (`st_wt_u4`/`ld_cv_u4`) Full-Range `UE8M0` Block-32 MXFP8 `RS4+AG4` (TP=4) / Exchange (TP=2)** pipelined across 4 slots to overlap 100% of `stage`/`reduce`/`unpack` behind ConnectX-7 RDMA.
  - Blackwell BF16 Tensor Core (`mma.sync m16n8k16`) **`GQA-16` (`TP=1/2`), `GQA-8` (`TP=4`), and `GQA-4` Non-Causal (`DFlash2`)** FlashAttention + Shared-KV Split-KV attention with chunk-safe SWA ring capacity (`sliding_window + max_chunk + 64`) scaling cleanly through `32K–262K+` context.
- **Switchless 2-Hop 800Gbps ConnectX-7 RoCEv2 Ring & Distributed CUDA Graphs (`muse_comm.cpp`):**
  - Auto-pairs `/24` ConnectX-7 HCAs (`CW=2 + CCW=2` = 4×200GbE = `800 Gbps`/Spark on `TP=4`; dual-rail `400GbE` on `TP=2`) with lock-free `ibv_alloc_td`/`parent_pd` QPs, 4-rank inline RDMA control mailbox, hybrid **Lock-Free 2-Hop Trailer-Poll** (`<= 64 KiB`, zero remote CQE / zero `ibv_poll_cq`) + **Relay-First `P=2/4`** (`> 64 KiB`), and full-model distributed CUDA Graphs for both the 52-layer target and 5-layer DFlash2 drafter.
- **Lossless Adaptive DFlash2 + Exact 0-ULP Top-2 Tree + O(1) 5-Gram Prompt-Lookup (`muse_dflash2.cu`):**
  - **0-ULP bit-exact parity** (`128/128` synthetic & `256/256` real Prose/Code) against Pure AR for **both `T = 0` greedy AND seeded `T = 1.0`** (`top_k=64, top_p=0.95`), including dedicated zero-overhead **Exact Fork CTAs** in `GQA-8`/`GQA-16` Split-KV attention so top-2 tree forks hit bit-identical tiles, splits, and SWA windows to Pure AR.
  - RowParallel TP-sharded `fc` (`120 → 30 MB`/Spark on `TP=4`), fused `conv0 + Q8` & `conv1 + add + RMSNorm + Q8` (`-30` kernel launches/draft), and dynamic row-indexed active draft vocab (`32,768` base + live prompt/recent high IDs + Muse control tokens; override via `MUSE_DRAFT_BASE_VOCAB`).

## Measured Benchmarks (Real Hardware, Dual-Arch `sm_120a;sm_121a`, 0 Spills)

### `4×` NVIDIA DGX Spark (`TP = 4`, Switchless 2-Hop 800Gbps ConnectX-7 RoCEv2 + Distributed CUDA Graphs, `chunk = 8192`)

All 3 DFlash2 models verified **`128/128` (synthetic) & `256/256` (real Prose & Code) 0-ULP parity** on both `T = 0` and `T = 1.0` (`54–66°C` @ `2,398–2,405 MHz`).

| Model (`4×` Spark `TP=4`) | Pure AR | DFlash2 `T = 0` *(Real Prose / Code)* | DFlash2 `T = 1.0` *(Real Prose / Code)* | Draft / Verify | Cold Prefill `2K / 8K / 16K / 32K` | Prefix `2048 + 1` |
|---|---:|---|---|---:|---|---|
| **`JANG_6M`** (`6.96 + 0.61 GiB`) | **26.15 tok/s** | **150.80 tok/s** (`5.77×`) · *Prose `54.4` / Code `61.4` / HTTP SSE `64.3`* | **60.99 tok/s** (`2.33×`) · *Prose `54.3` / Code `57.9`* | `4.64 / 44.8 ms` | **`4,822 / 5,738 / 5,673 / 5,347 tok/s`** | `422 → 48.4 ms` |
| **`JANG_4M`** (`5.75 + 0.61 GiB`) | **31.18 tok/s** | **160.19 tok/s** (`5.14×`) · *Prose `55.2` / Code `64.9`* | **75.21 tok/s** (`2.42×`) · *Prose `54.6` / Code `58.7`* | `4.57 / 35.0 ms` | **`4,895 / 5,726 / 5,679 / 5,360 tok/s`** | `417 → 40.2 ms` |
| **`JANGH2`** (`4.10 + 0.61 GiB`) | **37.51 tok/s** | **158.20 tok/s** (`4.22×`) · *Prose `63.3–65.1` / Code `87.1–116.5`* | **124.92 tok/s** (`3.35×`) · *Prose `71.9` / Code `80.8`* | `4.58 / 29.1 ms` | **`4,926 / 5,759 / 5,682 / 5,355 tok/s`** | `417 → 33.2 ms` |
| **`JANG_2D-CRACK`** (`3.47 GiB`) | **38.32 tok/s** | — | — | — | **`5,092 / 5,828 / 5,724 / 5,372 tok/s`** | `400 → 33.1 ms` |

### `2×` NVIDIA DGX Spark (`TP = 2`, Dual-Rail 400GbE ConnectX-7 RoCEv2 + PIPE-4 MXFP8 + Distributed CUDA Graphs, `chunk = 4096`)

| Model (`2×` Spark `TP=2`) | Pure AR | DFlash2 `T = 0` | DFlash2 `T = 1.0` | Draft / Verify | Cold Prefill `2K / 8K / 16K / 32K` | Prefix `2048 + 1` |
|---|---:|---:|---:|---:|---|---|
| **`JANG_6M`** (`12.46 + 0.96 GiB`) | **15.40 tok/s** | **82.34 tok/s** (`5.35×`) | **40.70 tok/s** (`2.65×`) | `6.48 / 66.9 ms` | **`3,454 / 3,925 / 3,828 / 3,575 tok/s`** | `599 → 72.8 ms` |
| **`JANG_4M`** (`10.05 + 0.96 GiB`) | **18.44 tok/s** | **118.86 tok/s** (`6.45×`) | **27.87 tok/s** (`1.52×`) | `6.47 / 60.3 ms` | **`3,524 / 3,963 / 3,855 / 3,595 tok/s`** | `582 → 60.8 ms` |
| **`JANGH2`** (`6.73 + 0.96 GiB`) | **26.09 tok/s** | **94.33 tok/s** (`3.62×`) | **111.23 tok/s** (`4.28×`) | `6.31 / 40.2 ms` | **`3,565 / 3,994 / 3,878 / 3,620 tok/s`** | `565 → 44.4 ms` |
| **`JANG_2D-CRACK`** (`6.31 GiB`) | **23.75 tok/s** | — | — | — | **`3,679 / 4,037 / 3,908 / 3,631 tok/s`** | `555 → 46.4 ms` |

### `1×` NVIDIA DGX Spark (`TP = 1`, `GB10 sm_121a`, `128/128` 0-ULP Parity on `T = 0` & `T = 1.0`, `chunk = 2048`)

| Model (`1×` Spark `TP=1`) | Pure AR | DFlash2 `T = 0` | DFlash2 `T = 1.0` | Cold Prefill `2K / 8K / 16K / 32K` | Prefix `2048 + 1` |
|---|---:|---:|---:|---|---|
| **`JANG_6M`** (`23.55 + 1.67 GiB`) | **9.12 tok/s** | **67.22 tok/s** (`7.37×`) | **14.48 tok/s** (`1.60×`) | **`2,111 / 2,113 / 2,049 / 1,905 tok/s`** | `983 → 117.0 ms` |
| **`JANG_4M`** (`18.72 + 1.67 GiB`) | **11.39 tok/s** | **62.32 tok/s** (`5.47×`) | **16.69 tok/s** (`1.47×`) | **`2,161 / 2,158 / 2,087 / 1,913 tok/s`** | `952 → 94.4 ms` |
| **`JANGH2`** (`12.09 + 1.67 GiB`) | **17.53 tok/s** | **76.73 tok/s** (`4.38×`) | **31.36 tok/s** (`1.79×`) | **`2,204 / 2,196 / 2,123 / 1,934 tok/s`** | `942 → 62.8 ms` |
| **`JANG_2D-CRACK`** (`12.03 GiB`) | **16.49 tok/s** | — | — | **`2,295 / 2,227 / 2,152 / 1,975 tok/s`** | `900 → 65.7 ms` |

### Long-Context Needle-in-a-Haystack (`30K` NIAH, Exact Verbatim Recall `QUANTUM-FALCON-84729-OMEGA`)

| Test | Hardware | Model | Cold Prefill TTFT | Decode Speed | Exact Recall |
|---|---|---|---:|---:|---|
| `30K` NIAH | `4×` Spark (`TP=4`, `chunk=8192`) | `JANG_6M` / `JANG_4M` / `JANGH2` | **`6.54 s` / `6.55 s` / `6.56 s`** | **`69.7` / `80.4` / `92.6 tok/s`** | **EXACT PASS** (all 3) |
| `30K` NIAH | `2×` Spark (`TP=2`, `chunk=4096`) | `JANG_6M` / `JANGH2` | **`8.47 s` / `8.38 s`** | **`49.9` / `75.2 tok/s`** | **EXACT PASS** (both) |
| `30K` NIAH | `1×` Spark (`TP=1`, `chunk=2048`) | `JANG_6M` | `16.45 s` | `40.3 tok/s` | **EXACT PASS** |

## Quick Start (`./musespark`)

```bash
cd engines/muse

# Option A: 1x DGX Spark (local or remote)
./musespark discover --nodes eric@erics-dgx-spark.local
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M --tp 1 --port 8000

# Option B: 2x DGX Spark (dual-rail 400GbE ConnectX-7 RoCEv2)
./musespark discover --nodes eric@erics-dgx-spark.local,eric@10.10.100.2
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M --tp 2 --port 8000

# Option C: 4x DGX Spark (switchless 2-hop 800Gbps ConnectX-7 RoCEv2 ring)
./musespark discover --nodes eric@10.10.100.1,eric@10.10.100.2,eric@10.10.100.3,eric@10.10.100.4
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M --tp 4 --port 8000

# Works identically with JANG_4M, JANGH2, and JANG_2D-CRACK!
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANGH2 --tp 4 --port 8000

# Cluster lifecycle
./musespark status
./musespark logs 0        # 0 = muse_server, 1..3 = muse_worker, http = frontend
./musespark restart
./musespark stop
```

### Building from Source (`sm_121a` DGX Spark or Dual-Arch `120a;121a`)

```bash
# Native DGX Spark (GB10)
./musespark build --arch 121a

# Dual-arch Blackwell (RTX PRO 6000 Blackwell + DGX Spark)
./musespark build --arch "120a;121a"
```

Prebuilt stripped dual-arch (`sm_120a;sm_121a`) `aarch64` DGX Spark binaries ship in `bin/dgx-spark/`.

## API Examples (Production Agent OpenAI & Anthropic Streaming SSE)

The HTTP server implements Muse-Glimmer's exact `chat_template.jinja` (`reasoning_effort`: `low`, `medium`, `high`, `xhigh`), routes `to=self` to OpenAI `reasoning_content` / Anthropic `thinking`, routes `to=user` to `content` / `text`, parses `<atem:function_calls>` into OpenAI `tool_calls` / Anthropic `tool_use`, and includes full Production Agent APIs: **`O(N)` `SpecialTokenTrie`**, **Compiled JSON Schema FSM + 256-slot FNV-1a Bitmask LRU** (activating automatically after `to=self` reasoning), stateful **`/v1/responses`** (`POST`, `GET/{id}`, `DELETE/{id}`, `previous_response_id`, `instructions`, `store`, bounded LRU), exact Anthropic **`stop_sequence`**, and a **4 ms Zero-Overhead Smooth SSE Token Pacer**.

```bash
# OpenAI Chat Completions (Streaming SSE + Reasoning Effort)
curl -N http://erics-dgx-spark.local:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M",
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": true,
    "stream_options": {"include_usage": true},
    "messages": [{"role": "user", "content": "What is 38 * 45? Show the exact integer."}]
  }'

# Anthropic Messages API (Streaming SSE + Thinking + Tool Use)
curl -N http://erics-dgx-spark.local:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M",
    "max_tokens": 384,
    "temperature": 0.0,
    "stream": true,
    "thinking": {"type": "enabled", "budget_tokens": 64},
    "messages": [{"role": "user", "content": "Write a 3-line Python function fib(n)."}]
  }'
```

## Community Contributors

- **[@Blackwellboy](https://github.com/Blackwellboy)** — PRs `#84, #95, #103–#299, #308, #310, #314`: clean KV context-limit stop guard, lost-backend error reporting, null/optional tool arguments, stop strings, streaming usage reporting, `/v1/responses` tool calls, `tool_choice: "none"`, exact draft-vs-AR split-KV parity, local port/wait hardening, row-FP8 fallback kernel when cuBLASLt declines a prompt multiply (#308), `n=1` request validation (#310), and CPU startup barrier test stub (#314).
