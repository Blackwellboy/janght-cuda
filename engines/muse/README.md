# Muse-Glimmer-1.5-30B — Native Blackwell CUDA Runtime (`1×` & `2×` NVIDIA DGX Spark)

Native zero-framework C++/CUDA Blackwell (`sm_121a` DGX Spark GB10 & `sm_120a` RTX PRO Blackwell) inference engine for **ALL Muse-Glimmer JANG quants** (plus BF16) with bundled **DFlash2 adaptive speculative decoding**, **202.9 TFLOPS FP8 prefill**, **dual-rail 400GbE ConnectX-7 RoCEv2 TP=2**, **distributed CUDA Graphs**, and **OpenAI + Anthropic streaming SSE APIs**.

## Supported Models (`1×` Spark `TP=1` & `2×` Spark `TP=2`)

| Model | Quantization Format | `1×` Spark VRAM | `2×` Spark VRAM / rank | DFlash2 Drafter |
|---|---|---:|---:|---|
| [`dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M`](https://huggingface.co/dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M) | 6/8-bit JANG Affine (`g=64`) | `23.55 GiB` | `12.46 GiB` | Bundled (`1.67 GiB`) |
| `Muse-Glimmer-1.5-30B-UNCENSORED-JANG_4M` | 4/6/8-bit JANG Affine (`g=64`) | `18.72 GiB` | `10.05 GiB` | Bundled (`1.67 GiB`) |
| `Muse-Glimmer-1.5-30B-UNCENSORED-JANGH2` | 2-bit JANGH2 Odd-Cubic + H32 + 6/8-bit | `12.09 GiB` | `6.73 GiB` | Bundled (`1.67 GiB`) |
| `Muse-Glimmer-30B-JANG_2D-CRACK` | Mixed 2/3/4-bit Affine (fused `Gate 3b + Up 2b`) | `12.03 GiB` | `6.31 GiB` | Pure AR |
| Dense BF16 checkpoints | Native BF16 | `~60 GiB` | `~31 GiB` | Optional |

## Architecture & Kernel Optimizations

- **Exact Muse-Glimmer 52-Layer Hybrid Architecture:** `39` Sliding-Window Attention (`W = 2048`, RoPE `θ = 10k`) + `13` Global NoPE layers (`GQA 32:2`, `head_dim = 128`), attention output gating, dual-epsilon sandwich RMSNorm (`1e-5` / `1e-8`), `logit_softcapping = 30.0`, and `output_multiplier = 0.08838834764831845`.
- **Zero-Spill Blackwell INT8 DP4A Decode & Verify (`muse_kernels_int8.cu`):**
  - 4-cols/warp, 32-cols/CTA `64`-element-group SMEM-X DP4A with coalesced `ld_stream_u4` across **all bit widths `{2, 3, 4, 5, 6, 8}`** and bijective bank-conflict-free XOR SMEM swizzles (`0` register spills on every hot kernel across `sm_120a` and `sm_121a`).
  - Unified single-PRMT DP4A kernel for `JANGH2` (`M = 1..16`), two-width fused `Gate(3b) + Up(2b) + SwiGLU` for `JANG_2D-CRACK`, and fused `Q+K+V+AttnGate` / `KV` projections.
- **202.9 TFLOPS Row-Scaled FP8 E4M3 Cold Prefill (`muse_fp8_prefill.cu`, `muse_comm_kernels.cu`):**
  - `cublasLt` row-scaled FP8 GEMMs with 3-slot `d_sw[3]` asynchronous dequant stream overlapping **415/416 weight dequantizations** behind compute/attention/RoCE.
  - Fused vectorized `SwiGLU → Row-FP8`, fused `Residual + Sandwich-Norm → Row-FP8` (1× Spark) and zero-copy RDMA `AllReduce + Sandwich-Norm → Row-FP8` (2× Spark, with inline H32 transform for `JANGH2`).
  - Blackwell BF16 Tensor Core (`mma.sync m16n8k16`) GQA-16 FlashAttention for prefill + Shared-KV Split-KV attention for `M = 1..32` scaling seamlessly through `32K–262K+` context.
- **Full-Model Distributed CUDA Graphs (`1×` & `2×` Spark):**
  - Captures both the 52-layer target forward (`M = 1..16`) and the 5-layer DFlash2 drafter with device-resident dynamic position/KV scalars and exact `next_slot_` RoCE ring parity tracking across Rank 0 & Rank 1.
- **Lossless Adaptive DFlash2 + Top-2 Tree + O(1) 5-Gram Prompt-Lookup + 32K Dynamic Draft Vocab (`muse_dflash2.cu`):**
  - **0-ULP bit-exact parity** (`128/128`) against Pure AR for **both `T = 0` greedy AND seeded `T = 1.0`** via deterministic Philox4x32 Gumbel-Max verification.
  - Dynamic row-indexed active draft vocab (`32,768` base + live prompt/recent high IDs + Muse control tokens `[200000..200032)`) cuts drafter LM-head latency by `5.8 ms/cycle` with `0.00%` acceptance loss (override via `MUSE_DRAFT_BASE_VOCAB`).
  - Early-position 2-fork tree verification inside the same `M <= 16` verify tile + O(1) incremental 32K 5-gram prompt lookup + trailing-2048 512-row FP8 `commit_taps`.

## Measured Benchmarks (Real Hardware)

### `1×` NVIDIA DGX Spark (`GB10`, `sm_121a`, `128/128` 0-ULP Parity on `T = 0` & `T = 1.0`)

| Model (`1×` Spark) | Pure AR | DFlash2 `T = 0` | DFlash2 `T = 1.0` | Cold Prefill `2K / 8K / 16K / 32K` | Prefix `2048 + 1` |
|---|---:|---:|---:|---|---|
| **`JANG_6M`** (`23.55 GiB`) | **9.12 tok/s** | **56.86 tok/s** (`6.24×`) | **46.18 tok/s** (`5.08×`) | **`2,112 / 2,114 / 2,050 / 1,907 tok/s`** | `966 → 118 ms` |
| **`JANG_4M`** (`18.72 GiB`) | **11.43 tok/s** | **67.32 tok/s** (`5.89×`) | **57.62 tok/s** (`5.07×`) | **`2,010 / 2,116 / 2,075 / 1,935 tok/s`** | `1,029 → 93 ms` |
| **`JANGH2`** (`12.09 GiB`) | **17.54 tok/s** | **77.92 tok/s** (`4.44×`) | **68.83 tok/s** (`3.93×`) | **`2,191 / 2,198 / 2,131 / 1,964 tok/s`** | `933 → 63 ms` |
| **`JANG_2D-CRACK`** (`12.03 GiB`) | **16.39 tok/s** | — | — | **`2,323 / 2,239 / 2,163 / 1,997 tok/s`** | `891 → 66 ms` |

### `2×` NVIDIA DGX Spark (`TP = 2`, Dual-Rail 400GbE ConnectX-7 RoCEv2 + Distributed CUDA Graphs)

| Model (`2×` Spark `TP=2`) | Pure AR | DFlash2 `T = 0` | DFlash2 `T = 1.0` | Draft / Verify | Cold Prefill `2K / 8K / 16K / 32K` | Prefix `2048 + 1` |
|---|---:|---:|---:|---:|---|---|
| **`JANG_6M`** (`12.46 GiB/rank`) | **15.51 tok/s** | **83.66 tok/s** (`5.53×`) | **72.26 tok/s** | `5.79 / 67.6 ms` | **`2,919 / 3,261 / 3,203 / 3,034 tok/s`** | `702 → 72.6 ms` |
| **`JANG_4M`** (`10.05 GiB/rank`) | **17.81 tok/s** | **90.00 tok/s** (`5.05×`) | **85.75 tok/s** | `6.91 / 63.6 ms` | **`2,969 / 3,283 / 3,217 / 3,012 tok/s`** | `691 → 61.5 ms` |
| **`JANGH2`** (`6.73 GiB/rank`) | **26.68 tok/s** | **122.86 tok/s** (`4.60×`) | **102.46 tok/s** | `6.89 / 49.1 ms` | **`2,931 / 3,281 / 3,184 / 2,979 tok/s`** | `681 → 46.7 ms` |
| **`JANG_2D-CRACK`** (`6.31 GiB/rank`) | **23.91 tok/s** | — | — | — | **`3,021 / 3,258 / 3,197 / 3,055 tok/s`** | `656 → 51.2 ms` |

### Long-Context Needle-in-a-Haystack (`NIAH`, Exact Recall `QUANTUM-FALCON-84729-OMEGA`)

| Test | Hardware | Model | Cold Prefill TTFT | Prefill Speed | Decode Speed | Recall |
|---|---|---|---:|---:|---:|---|
| `15.5K` NIAH | `1×` Spark | `JANG_6M` / `JANGH2` | `7.85 s` / `7.49 s` | `1,974` / `2,069 tok/s` | `40.67` / `54.65 tok/s` | **PASS** |
| `31.1K` NIAH | `1×` Spark | `JANG_6M` / `JANGH2` | `16.45 s` / `15.96 s` | `1,893` / `1,951 tok/s` | `40.30` / `52.31 tok/s` | **PASS** |
| `31.1K` NIAH | `2×` Spark | `JANG_6M` | **`10.26 s`** | **`3,036 tok/s`** | **`52.62 tok/s`** | **PASS** |

## Quick Start (`./musespark`)

```bash
cd engines/muse

# Option A: 1x DGX Spark (local or remote)
./musespark discover --nodes eric@erics-dgx-spark.local
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M --tp 1 --port 8000

# Option B: 2x DGX Spark (dual-rail 400GbE ConnectX-7 RoCEv2)
./musespark discover --nodes eric@erics-dgx-spark.local,eric@10.10.100.2
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANG_6M --tp 2 --port 8000

# Works identically with JANG_4M, JANGH2, and JANG_2D-CRACK!
./musespark start --model ~/models/Muse-Glimmer-1.5-30B-UNCENSORED-JANGH2 --tp 2 --port 8000

# Cluster lifecycle
./musespark status
./musespark logs 0        # 0 = muse_server, 1 = muse_worker, http = frontend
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

Prebuilt `aarch64` DGX Spark (`sm_121a`) binaries ship in `bin/dgx-spark/`.

## API Examples (OpenAI & Anthropic Streaming SSE)

The HTTP server implements Muse-Glimmer's exact `chat_template.jinja` (`reasoning_effort`: `low`, `medium`, `high`, `xhigh`), routes `to=self` to OpenAI `reasoning_content` / Anthropic `thinking`, routes `to=user` to `content` / `text`, and parses `<atem:function_calls>` into OpenAI `tool_calls` / Anthropic `tool_use`.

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
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true,
    "thinking": {"type": "enabled", "budget_tokens": 128},
    "messages": [{"role": "user", "content": "Write a concise Python fib(n) function."}]
  }'
```
