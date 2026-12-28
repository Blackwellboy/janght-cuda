# GLM-5.4-NVFP4 (`RadixArk/GLM-5.4-NVFP4`) + Native TP=4 `DFlash2` — 4× NVIDIA DGX Spark Runtime

Clean-room, zero-dependency C++/CUDA distributed inference engine and OpenAI-compatible HTTP/SSE server for **[`RadixArk/GLM-5.4-NVFP4`](https://huggingface.co/RadixArk/GLM-5.4-NVFP4)** (106-effective-layer `GlmLoop` MoE + Dual-Bank `SWA-128` + DSA `IndexShare` + native `NVFP4` MoE) with native TP=4 **[`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2)** speculative decoding across **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** over a switchless 2-hop 4×200GbE ConnectX-7 RoCEv2 ring (`800 Gbps`/node).

Prebuilt stripped dual-architecture (`sm_120a;sm_121a`) `aarch64` binaries ship in [`bin/dgx-spark/`](../../bin/dgx-spark/): `libglm54.so`, `glm54_pack`, `glm54_worker`, and `glm54_serve`.

- **Lossless & Bit-Exact Deterministic:** `1,024`-token NLL = **`1.287170`** (`<= 1.2887` BF16 baseline), zero-duplication `DCP=4` exact **`ΔNLL = 0.000000`**, `8,192`-token NLL = **`0.165449`**, `100%` `0`-ULP `PARITY_PROSE_128=PASS` between AR and DFlash2, `100%` `exact_0ulp=PASS` Prefix Cache Replay (`1.75–2.19 ms` TTFT up to `15,461×` speedup), `0` compiler warnings, `0` register spills across `sm_120a` and `sm_121a`.
- **Zero-Duplication `DCP=4` Exact BF16 KV + Indexer Sharding:** Only **`0.16 / 0.25 / 0.43 / 0.79 GiB/Spark`** at `4K / 8K / 16K / 32K` (`5.87 GiB/Spark` at `256K`) with zero KV loss and zero duplication across ranks.
- **Zero-Dependency Production Agent HTTP/1.1 + SSE Server (`glm54_serve`):** Includes exact HuggingFace `tokenizer.json` Byte-Level BPE (`cl100k` regex) with **`O(N)` `SpecialTokenTrie`**, `/health`, `/v1/models`, `/tokenize`, `/v1/chat/completions` (streaming SSE & non-streaming), stateful **`/v1/responses`** (`POST`, `GET/{id}`, `DELETE/{id}`, `previous_response_id`, `instructions`, `store`, bounded LRU), Anthropic **`/v1/messages`** (exact `stop_sequence`), `/v1/completions`, **Compiled JSON Schema FSM + 256-slot FNV-1a Bitmask LRU** (`response_format` / `text.format` with post-`</think>` activation), **4 ms Zero-Overhead Smooth SSE Token Pacer**, `<think>...</think>` -> `reasoning_content`, native OpenAI `tools` -> `<tools>` / `<tool_call>` -> structured `tool_calls` JSON, exact prefix cache telemetry (`cached_tokens`), and disconnected/stalled client 30 s I/O timeout + clean `SIGTERM` shutdown.

---

## Hardware & Requirements

- **Nodes:** 4× NVIDIA DGX Spark (`aarch64`, Grace + GB10 `sm_121a`, 128 GB UMA each, CUDA 13.0+, passwordless SSH from Rank 0 to Ranks 1–3)
- **Interconnect:** Switchless 4-node dual-rail ConnectX-7 200GbE RoCEv2 ring (`800 Gbps`/node, auto-paired `ibverbs` RDMA)
- **Weights:** [`RadixArk/GLM-5.4-NVFP4`](https://huggingface.co/RadixArk/GLM-5.4-NVFP4) (+ optional [`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) drafter)

---

## Quick Start (4× DGX Spark)

```bash
# 1. One-time streaming TP=4 pack (~98.25 GiB/Spark target + ~566 MiB/Spark DFlash2)
bin/dgx-spark/glm54_pack \
  --model-dir ~/models/GLM-5.4-NVFP4 \
  --out-dir ~/models/glm54-tp4 \
  --tp 4

# Optional: pack native TP=4 Inferact/GLM-5.4-DFlash2 drafter
bin/dgx-spark/glm54_pack \
  --dflash2-dir ~/models/GLM-5.4-DFlash2 \
  --out-dir ~/models/glm54-tp4 \
  --tp 4

# Copy rank{1..3}.glm54 (and dflash2_rank{1..3}.glm54) to Sparks 2..4, then launch:
GLM54_PACK_DIR=~/models/glm54-tp4 GLM54_TOKENIZER=~/models/GLM-5.4-NVFP4/tokenizer.json \
  engines/glm54/scripts/run_4x_spark.sh
```

`run_4x_spark.sh` auto-detects `dflash2_rank*.glm54`, defaults to `--dcp` (override with `GLM54_DCP_FLAG=--no-dcp` for peak short-context decode speed), and serves OpenAI HTTP + SSE on `:8080`:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "RadixArk/GLM-5.4-NVFP4",
    "messages": [{"role": "user", "content": "Explain switchless RoCEv2 rings in 2 sentences."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true,
    "enable_thinking": true,
    "reasoning_effort": "low"
  }'
```

---

## Verified 4× DGX Spark Benchmarks (`sm_121a`, CUDA 13.0)

### 1. Single-Stream Decode (Pure AR & Native TP=4 `DFlash2`)

| Workload | Mode | Cold Decode | Cached Replay | Notes / Acceptance |
|---|---|---:|---:|---|
| **Pure AR (`M=1`, short prose, `--no-dcp`)** | AR (`CUDA Graphs`) | **`23.28–23.40 tok/s`** | **`23.35 tok/s`** | `42.75 ms`/tok (`90.3%` DRAM+RoCE ceiling), `1K NLL = 1.287170` |
| **Pure AR (`M=1`, `4K` ctx)** | AR (`CUDA Graphs`) | **`16.95 tok/s`** | — | Exact BF16 KV + DSA IndexShare |
| **Pure AR (`M=1`, zero-dup `DCP=4`)** | AR (`CUDA Graphs`) | **`20.67 tok/s`** | — | `ΔNLL = 0.000000`, `4×` smaller KV/Spark |
| **Easy Code / Boilerplate (`512` tok, engine)** | **DFlash2 TP=4** | **`87.78 tok/s`** | **`89.0 tok/s`** | `95.6%` accept (`+1 = 17.62 tok/cycle`), `exact_0ulp=PASS` |
| **Easy Code / Boilerplate (Live HTTP SSE)** | **DFlash2 TP=4** | **`92.3 tok/s`** | — | `264` chunks, `+1 = 24.09 tok/cycle`, `52–53°C @ 2,398–2,424 MHz` |
| **Math (`512` tok)** | **DFlash2 TP=4** | **`47.45 tok/s`** | **`49.1 tok/s`** | `85.5%` accept |
| **Code / HumanEval (`512` tok)** | **DFlash2 TP=4** | **`46.03–47.30 tok/s`** | **`47.9–48.9 tok/s`** | `86.3–89.7%` accept |
| **Chat / Raw Prose (`128`–`512` tok)** | **DFlash2 TP=4** | **`44.49–49.69 tok/s`** | **`45.6–49.7 tok/s`** | `draft 4.39 ms`, `verify 98.7 ms`, **`PARITY_PROSE_128=EXACT_0ULP_PASS`** |
| **Native `<tool_call>` + Replay (`glm54_serve`)** | **DFlash2 TP=4** | `0.98 s` wall | **`0.23 s` wall** | `finish_reason=tool_calls`, `cached_tokens=170/170`, `exact_match=True` |

### 2. Cold Raw Prefill (`0%` Cache) & Exact Prefix Cache Replay (`4K`–`32K`)

| Prompt Length | Cold Prefill (`--no-dcp`) | Cold Prefill (`DCP=4`, Zero-Dup KV) | `DCP=4` KV+Idx / Spark | `DCP=4` Replay TTFT (`exact_0ulp`) |
|---|---:|---:|---:|---:|
| **`4,096` tok (`4K`)** | **`1,235–1,243 tok/s`** (`3.30–3.32 s`) | **`1,232.7 tok/s`** (`3.32 s`) | `0.16 GiB` | **`1.90 ms`** (`1,752×`, `PASS`) |
| **`8,192` tok (`8K`)** | **`1,163.0 tok/s`** (`7.04 s`) | **`1,149.0 tok/s`** (`7.13 s`) | `0.25 GiB` | **`1.75 ms`** (`4,071×`, `PASS`) |
| **`16,384` tok (`16K`)** | **`1,114.2 tok/s`** (`14.70 s`) | **`1,094.0 tok/s`** (`14.98 s`) | `0.43 GiB` | **`2.19 ms`** (`6,826×`, `PASS`) |
| **`32,768` tok (`32K`)** | **`1,080.2 tok/s`** (`30.33 s`, **`+59.7%`**) | **`1,044.7 tok/s`** (`31.36 s`, **`+54.4%`**) | `0.79 GiB` | **`2.03 ms`** (`15,461×`, `PASS`) |

---

## Key Architecture & Kernel Optimizations

1. **Ulysses-4 64-Head Sparse FP8 FlashMLA (`k_mla_sparse_64h_fp8_bn32_db`):** 512 threads, `100,352 B` SMEM, `128` regs, `0` stack / `0` spills, `4×` less KV gather (`128 GB` vs `512 GB`), hardware `exp2f` (`MUFU.EX2`) + `__fdividef` (`MUFU.RCP`), direct local `o_lat` write, fused remote Block-32 `MXFP8` output, write-through `Q` quantize+AllToAll, and 4-chunk 4-slot RoCE AllToAll (`mla` `1,966 -> 1,155 ms`/4K chunk at `8K–32K`).
2. **4× Query-Sharded 2-Query-Per-CTA Bank-Conflict-Free Prefill Indexer (`k_indexer_scores_tc_2q`):** `[32][136]` padded SMEM (zero bank conflicts), `2×` fewer `k_cache` loads with K-fragment register reuse, and zero-traffic `tk_dst` AllGather elision under all-layer Ulysses-4 (`idx` `326.7 -> 104.9 ms` at `16K`, `3.1×` faster, `0`-ULP bit-exact).
3. **Full-Range `UE8M0` Block-32 OCP `MXFP8` (`VEC32_UE8M0`) Wide Attention Prefill GEMMs:** `q_b` (`4096×2048`) and `o_proj` (`6144×4096`) across all 106 effective layers (`-150 ms`/4K chunk, strictly lossless `1K NLL = 1.287170 <= 1.2887` BF16).
4. **Zero-Bank-Conflict `256×64` NVFP4 W4A4 TC MoE + Fused `i32` RoCE AllReduce:** `q4 ^ ((row >> 1) & 3)` conflict-free SMEM swizzle, `2 CTAs/SM` 63-reg `0`-spill `tc_dn` (`579 -> 434 ms`), and MoE `sh_down + i32` reduce fused directly into 4-chunk `PIPE-4` MXFP8 RoCE AllReduce (`red` `83.5 -> 0.1 ms`).
5. **Native TP=4 `Inferact/GLM-5.4-DFlash2` Speculative Decoding & Zero-Local-Mem SASS:** `INT6-G32` drafter linear projections, fused `conv1 + add + rmsnorm`, split-8 Top-16 + 2-digit BPE counter SAM, silicon-calibrated adaptive `choose_verify_k`, in-graph GPU argmax AllGather (`draft = 4.39 ms`, `verify = 98.7 ms`, `0`-ULP greedy parity), event-based `sync_stream_or_event` RoCE synchronization, and register-only MoE router/grouped accumulators (**`28/28` kernel tests PASS, `0` warnings, `0` spills, `0` odd-UR `LDGSTS`, and `0` `STL`/`LDL` local-memory ops across all 504 kernels** on `sm_120a;sm_121a`).

---

## Community Contributors

- **[@Blackwellboy](https://github.com/Blackwellboy)** — PRs `#85, #86, #91, #101, #102, #103–#299, #300, #301, #310–#313`: malformed-request infinite-loop fix, HTTP error on refused engine requests, streamed tool calls, prefix reuse, request fields, atomic packs, disconnected/stalled client engine release + `SIGTERM` wakeup, skip-tile `__syncthreads()` barriers across all 4 sparse MLA prefill kernels, `bench_batch` buffer fix, exact BPE/templates & launcher path checks, named `tool_choice` enforcement + malformed-argument tool-call fallback (#300), `chat_template_kwargs.{clear_thinking,reasoning_effort}` (#301), `n=1` request validation (#310), Anthropic Messages user-text/tool-result ordering (#311), CLI missing-option-value reporting (#312), and half-closed (`shutdown(SHUT_WR)`) HTTP client support (#313).

---

## Building from Source

```bash
cmake -S engines/glm54 -B build_glm54 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DGLM54_CUDA_ARCH="120a;121a"
cmake --build build_glm54 -j 1
LD_LIBRARY_PATH=build_glm54 build_glm54/test_glm54_kernels
```
