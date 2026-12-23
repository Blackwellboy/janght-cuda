# Kimi-K3.1-Pro-CYBER-JANGT — Native 4× NVIDIA DGX Spark (`SM12.1a`) Engine

Standalone native **C++20 / CUDA 13 (`SM12.1a`) + dual-200GbE `ibverbs` RDMA + Rust (`k3front`)** inference engine for **[`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT)** (`405.93 GB`, 93 layers, `MoonViT-V2` 27-layer vision encoder + `PatchMergerMLPV2`, and bundled 5-layer `dflash2/` speculative drafter) across **4× NVIDIA DGX Spark (`GB10`, `SM12.1a`, `128 GB` unified LPDDR5X-8533 each)**.

No Python, PyTorch, SGLang, vLLM, Triton, Docker, or NCCL is used in the serving path. The entire distributed runtime ships as three precompiled `aarch64` binaries (`bin/k3gb10_rank`, `bin/k3w_pack`, `bin/k3front` — `~10.2 MB` total) managed by the `./k3spark` auto-discovery CLI.

## Key Capabilities

- **Zero-Config 4× DGX Spark Auto-Discovery (`./k3spark discover`):** Automatically scans 4 DGX Sparks over SSH, inspects dual-domain 200GbE ConnectX-7 RoCEv2 interfaces and GID tables, verifies pairwise 1-hop link reachability, solves the clockwise 4-node ring, and writes a validated `fleet.conf`.
- **`9.54 s` `O_DIRECT` NVMe Model Load (`13.71 s` Total Cold Boot):** Page-aligned `.k3w` rank containers (`91.72 GiB/Spark`) stream directly from NVMe into unified GPU memory at **`42.08 – 42.37 GB/s` aggregate** (`10.32 – 10.79 GB/s` per Spark), building `1,970.8 MiB/rank` of zero-prep `W8A16-g64/row` and INT4-g32 LM-head shadows in-flight during boot.
- **Up to `641.8 tok/s` Zero-Duplication Cold Prefill (`0%` Cache, `TP=4 + DCP=4`):** Native `SM12.1a` Tensor Core prefill with **fused gated/GLU-to-FP8 activation quantization**, **Per-32 FP8-E4M3 wire AllReduce, `qlat`/`iq` AllGather (`1.71×` wire reduction), `gate+down` AllGather (`1.45×`), and DCP-MLA combine**, WY-16 Tensor Core KDA (`T ≥ 32`), and **L2-resident N-stripped FP8 GEMM (`M ≥ 49`)** sustaining **`641.8 tok/s` (`2K`)**, **`607.6 tok/s` (`4K`)**, **`577.1 tok/s` (`8K`)**, **`553.9 tok/s` (`16K`)**, **`528.6 tok/s` (`38K` live HTTP)**, **`480.1 tok/s` (`64K`)**, **`464.6 tok/s` (`100K`)**, and **`350.2 tok/s` cumulative `0 → 1,048,320` (`1M`) cold prefill**.
- **`2.39 ms` TTFT Agentic Prefix Cache 2.0 + Live-Slot Parking:** GPU-resident zero-sync D2D `PrefixCheckpoint` pool (`20` entries, `~0.29 ms` D2D save/restore) + reference-counted physical DSA FP8 KV pages + uncapped `0 → 1M` automatic multi-boundary checkpointing (System/Tool `<|end_of_msg|>`, last 2 turns, pre-think `transient_split_pos`, periodic `4K`/`8K`) + live-slot parking deliver **`2.39 ms` full-hit TTFT (`855,195 eff tok/s` at `2K`, `43.4 ms` at `38K`, `100%` exact parity)**, **`100%` turn-to-turn hits after `2,000`-token thinking-strip**, **`9.6×–10.2×` faster `B=4` shared-prefix TTFT (`0.52–2.11 s` vs `5.1–20.3 s`)**, **`15.9×` faster sub-4K edit (`418 ms`)**, **`28.7×` faster `20K` rollback (`524 ms`)**, and **`58.6×` faster `38K` refactor TTFT (`731 ms` vs `42.9 s`)**.
- **Frontier `SM12.1a` Decode + Output-Lossless Adaptive `DFlash2` (`K ∈ {2..8}`) + Long-Horizon Flat O(1) Anchor-Tracked 1M Baker `SkeletonSam` (`B = 1..4`):** Combines **Zero-Prep Native-BF16 `W8A16-g64/row` TC shadows**, **Certified Top-256 Exact BF16 Rescore INT4-g32 LM Head** (`1.03 ms`), **Coalesced 128B SMEM-Staged Native NVFP4 TC GEMM**, unified multi-query FP8 TC DSA verify (`k_dsa_score_fp8_tc_multi8`, `6×–8×` less `idx_k` DRAM traffic), consistent `splits=8` sparse MLA (**`100%` bit-exact `PureAR == DFlash2` greedy parity verified at both short and `38K` context**), and **Flat O(1) 2-way open-addressed `SkeletonSam` with Anchor-Tracked 1M 1-to-1 & 1-to-2 Baker Learner** — reaching **`15.98 tok/s` Pure AR**, **`31.24 tok/s` `38K` speculative prose (`+39.7%`)**, **`47.67 tok/s` `38K` long-range refactor (`+19.8%`, file near token ~1,500)**, **`50.12 tok/s` short-ctx refactor**, and **`46.06 tok/s` `B=4` shared-`18.6K` parallel sub-agents (`1.84×` faster wall)**!
- **True `1,048,576` (`1M`) Zero-Cache-Duplication Multi-Turn Scaling (`DCP = 4`):** Shards compressed FP8 MLA KV (`c_kv` + `index_k`, `pos % 4 == rank`) across all 4 Sparks with zero page duplication across multi-turn checkpoints — sustaining **`271.5 new tok/s` (`5,890.1 eff tok/s`) prefill** and **`34.89 tok/s` `DFlash2` (`12.13 tok/s` / `82.42 ms` Pure AR)** at **`1,048,320` tokens** with **`6.73 GiB` `MemAvailable` free per Spark**.
- **Full Vision (`MoonViT-V2` + `PatchMergerMLPV2`), Default `reasoning="max"`, `tool_choice="auto"`, & Multi-API Server:** Native BF16 27-layer `MoonViT-V2` vision encoder on Rank 0 (zero `.k3w` repack required), default `reasoning_effort="max"` with zero `reasoning_content` drops across streaming SSE/JSON/tool turns, full `tool_choice` (`"auto"`, `"required"`, `"none"`, named function), and drop-in compatibility with **OpenAI `/v1/chat/completions`**, **OpenAI `/v1/responses`** (Codex CLI / Responses SDK, including `previous_response_id`), and **Anthropic `/v1/messages` + `/v1/messages/count_tokens`** (Claude Code / Cursor / Cline).

## Hardware & OS Requirements

- **Nodes:** 4× NVIDIA DGX Spark (`aarch64`, Grace CPU + GB10 `SM12.1a`, 128 GB unified memory each, CUDA 13.0 driver, passwordless SSH between Rank 0 / controller and all 4 nodes)
- **Interconnect:** Switchless 4-node dual-port 200GbE ConnectX-7 RoCEv2 ring (`ibverbs` / RDMA enabled)
- **Weights:** [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT) (including `tiktoken.model`, `tokenizer_config.json`, `dflash2/`, and vision shards `model-00095`/`model-00096` on Rank 0)

## Quick Start (`./k3spark`)

```bash
git clone https://github.com/jjang-ai/kimi-k3.1-dealign-dgx-spark.git
cd kimi-k3.1-dealign-dgx-spark

# 1. Auto-discover all 4 DGX Sparks & solve the clockwise dual-200GbE RoCEv2 ring
./k3spark discover
# (Or specify SSH hosts explicitly: ./k3spark discover --nodes 10.10.100.2,10.10.100.3,10.10.100.4,10.10.100.1)

# 2. One-time parallel O_DIRECT .k3w rank shard pack (91.72 GiB/Spark)
./k3spark pack --model ~/models/Kimi-K3.1-Pro-CYBER-JANGT

# 3. Boot all 4 k3gb10_rank daemons + MoonViT-V2 + k3front HTTP/SSE server (~13.6s cold boot)
./k3spark start --model ~/models/Kimi-K3.1-Pro-CYBER-JANGT

# Check cluster health, GPU clocks & MemAvailable, or stop daemons
./k3spark status
./k3spark logs 0
./k3spark stop
```

## Measured Performance (`4× NVIDIA DGX Spark`, `GB10 SM12.1a`)

### 1. Boot, Hybrid Prefix Cache & Zero-Duplication Cold Prefill (`TP = 4` + `DCP = 4`)

| Metric / Workload | Measured Speed | Latency / Details |
|---|---:|---|
| **`O_DIRECT` NVMe Weight Load (`366.89 GiB`)** | **`42.08 – 42.37 GB/s`** | **`9.54 s`** max across 4 Sparks (`10.32 – 10.67 GB/s` per node) |
| **Total Cluster Cold Boot (`RDMA + Weights + Shadows + 1M KV`)** | **`13.71 s`** (`15.6 s` w/ `MoonViT-V2`) | Ready to serve HTTP requests (`7.42 – 7.81 GiB` RAM free/Spark) |
| **Prefix Cache `2,048 / 2,048` Full Hit** | **`855,195 eff tok/s`** | **`2.39 ms` TTFT** (`100%` greedy-exact parity, GPU D2D + Live-Slot Park) |
| **Prefix Cache `2,048 + 64` Multi-Turn Hit** | **`4,215.3 eff tok/s`** | **`501.03 ms` TTFT** (`cached=2048`) |
| **Prefix Cache `4,096 + 64` Shared System Prompt** | **`8,545.2 eff tok/s`** | **`486.82 ms` TTFT** (`cached=4096`, `100%` exact parity) |
| **Raw Cold Prefill (`512` toks, `0%` cache)** | **`447.3 tok/s`** | `1.14 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`2,048` toks, `0%` cache)** | **`641.8 tok/s`** | `3.19 s` (`TP=4` + `DCP=4`, fused GLU/gated FP8 + FP8-wire AG) |
| **Raw Cold Prefill (`4,096` toks, `0%` cache)** | **`607.6 tok/s`** | `6.74 s` (`TP=4` + `DCP=4`, FP8-wire `qlat`/`iq` + `gate+down`) |
| **Raw Cold Prefill (`8,192` toks, `0%` cache)** | **`577.1 tok/s`** | `14.19 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`16,384` toks, `0%` cache)** | **`553.9 tok/s`** | `29.58 s` (`TP=4` + `DCP=4`) |
| **Live HTTP Cold Prefill (`38,008` toks, `0%` cache)** | **`528.6 tok/s`** | `71.90 s` TTFT (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`32,768` / `65,536` / `100,000` toks)** | **`488.9` / `480.1` / `464.6 tok/s`** | `67.02 s` / `136.50 s` / `215.25 s` (`TP=4` + `DCP=4`, 1M validation run) |
| **Cumulative `0 → 1,048,320` (`1M`) Cold Prefill** | **`350.2 tok/s`** | `2,993.30 s` across entire `1M` context (`0` duplicated KV pages) |

### 2. Single-Stream (`B = 1`) & Batched (`B = 2..4`) Generation (`max_batch = 4`)

Live HTTP numbers below are **3-run medians** via `k3front` SSE with `MoonViT-V2`, `1M` KV pool, and prefix cache active (`100%` greedy-exact `PureAR == DFlash2` parity verified across engine `--bench` and live HTTP):

| Metric / Workload | Measured Speed | Latency / Details |
|---|---:|---|
| **`B=1` Base Pure Autoregressive Decode (`K = 0`, engine / HTTP)** | **`15.97` / `15.18 tok/s`** | **`62.63 ms/tok`** engine (`+8.3%`), `15.23` peak HTTP (`+6.3%`) |
| **`B=1` HTTP SSE `DFlash2 + COPY=8` Code Refactoring (`T = 0` / `T = 0.6`)** | **`50.12` / `50.05 tok/s`** | `41.52 / 41.55 tok/s` E2E (`+29.7–30.1%`, 1-to-1 & 1-to-2 Baker `SkeletonSam`) |
| **`B=1` HTTP SSE `DFlash2` OpenAPI JSON (`T = 0`)** | **`34.59 tok/s`** | `32.64 tok/s` E2E (`+49.1%`, survival-gated `K ≤ 8` drafting) |
| **`B=1` HTTP SSE `DFlash2` Python Code (`T = 0.6`)** | **`30.94 tok/s`** | `29.54 tok/s` E2E (`31.59` peak, `+10.3%`) |
| **`B=1` HTTP SSE Default `reasoning="max"` (`T = 0`)** | **`26.15 tok/s`** | `24.92 tok/s` E2E (`+9.2%`), zero `reasoning_content` drops |
| **`B=1` HTTP SSE `DFlash2` Technical Prose (`T = 0` / `T = 0.6`)** | **`23.24` / `23.58 tok/s`** | `22.13 / 22.43 tok/s` E2E (`25.90` peak, `+8.0%` @ `T=0`, `100%` exact parity) |
| **`B=1` Engine Adaptive `DFlash2` (`--bench`, `T = 0`)** | **`26.72 tok/s`** | `98.90 ms/step` (`2.64` emitted/step, `+46.6%` vs `18.23` baseline; `head_ver = 1.03 ms`) |
| **`B=2` Batched Adaptive `DFlash2` (engine / live HTTP `T = 0.6`)** | **`42.23` / `36.00 tok/s` agg** | Engine `+41.6%` (`123.5 ms/step`, `2.61`/stream/step) · HTTP `+29.6%` sum (`26.58` E2E) |
| **`B=4` Batched Adaptive `DFlash2` (engine / live HTTP `T = 0.6`)** | **`66.84` / `44.18 tok/s` agg** | Engine `+60.4%` (`134.7 ms/step`, `-34.8%` latency) · HTTP `+13.7%` sum / **`38.60` E2E** (`+11.4%`) |

*Optimizations active in `bin/k3gb10_rank`: Zero-Prep Native-BF16 `W8A16-g64/row` TC shadows (`0/255` exact sign-magnitude unpack, 0 spills), Certified Top-256 Exact BF16 Rescore INT4-g32 LM Head (`2.50×`), Coalesced 128B SMEM-Staged Native NVFP4 TC GEMM (`M ≥ 9`), Per-32 FP8-E4M3 wire AllReduce / DCP-MLA combine, L2-stripped FP8 prefill, `B=1` `K ≤ 8` exact-parity window (`T ≤ 8` FP16 `v7b_t1` MoE), 1-to-1 & 1-to-2 BPE-split persistent Baker `SkeletonSam` (`COPY=8`), Coupon-Collector `B=2/B=4` planner, and LRU CUDA Graph cache cap (`5.3–7.8 GiB` `MemAvailable` free/Spark).*

### 3. Harsh Multi-Turn & Long-Horizon Agentic Benchmark (`k3front` Live HTTP SSE)

Verified end-to-end against a 4-test long-horizon agentic suite (8-turn tool loop after a `2,000`-token thinking-strip, `4×` parallel branching sub-agents sharing an `18.6K` codebase, sub-4K prompt edit + `20K` rollback, and `38K` long-horizon cold prefill + greedy parity + refactoring a file near token ~1,500):

| Harsh Agentic Workload | Measured Result | Speedup vs Pre-Cache-2.0 |
|---|---|---|
| **8-Turn Agentic Tool Loop (`2,000`-tok Thinking-Strip)** | Turn 2: `16,977/18,012` cached (`2.95 s` TTFT) · Turns 3–7: `100%` turn-to-turn hits (`743 ms` Turn 7 TTFT) | Instant pre-think recovery, zero wipe |
| **`4×` Parallel Sub-Agents Sharing `18.6K` Prefix (`B = 4`)** | **`[18612×4]` (`99.9%` cached)** · TTFT **`0.52–2.11 s`** · Wall **`17.89 s`** · **`46.06 tok/s`** sum | **`9.6×–9.9×` faster TTFT**, **`1.84×` faster wall**, **`+32.5%` gen** |
| **Sub-4K Prompt Edit (`3,680 → 3,678` tok)** | **`3,650 / 3,678` cached** · **`417.7 ms` TTFT** | **`15.9×` faster TTFT** (`6.62 s → 0.42 s`) |
| **`20K` Mid-Horizon Rollback (`28,436 → 23,932` tok)** | **`23,891 / 23,932` cached** · **`523.5 ms` TTFT** · NIAH PASS | **`28.7×` faster TTFT** (`15.01 s → 0.52 s`, `103×` vs cold) |
| **`38,008`-tok Long-Horizon Cold Prefill + SpecProse + Parity** | Cold **`528.6 tok/s`** · Full-Hit TTFT **`43.4 ms`** · **`31.24 tok/s`** (`+39.7%`) · **`AR == DFlash2: True`** | **`100%` bit-exact 38K parity**, `+39.7%` decode |
| **`38K` Long-Range Code Refactor (file near token ~1,500)** | **`37,970 / 38,040` cached** · **`730.9 ms` TTFT** · **`47.67 tok/s`** decode | **`58.6×` faster TTFT** (`42.86 s → 0.73 s`), **`+19.8%` decode** |

### 4. `100K`-per-Turn Multi-Turn + Cold Prefill & Decode Scaling to `1,048,320` (`1M`) Tokens

Each turn appends `+100,000` new tokens (`+48,320` on Turn 11) onto zero-copy reference-counted Radix DSA pages (`DCP = 4`, `pos % 4 == rank`, `0` bytes of duplicated GPU KV memory), measuring marginal prefill, effective multi-turn prefill, cumulative `0 → L` cold prefill, full-hit TTFT, `Pure AR` decode, `DFlash2` decode, and minimum `MemAvailable` across all 4 Sparks:

| Turn | Total Context (`tokens`) | Marginal `+100K` Prefill | Multi-Turn Effective Prefill | Cumulative `0 → L` Cold Prefill | Full-Hit TTFT | `DFlash2` Decode (`B=1`) | `Pure AR` Decode (`B=1`) | Min `MemAvailable` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Turn 1** | **`100,000`** | **`464.6 tok/s`** (`215.25 s`) | `464.6 tok/s` | `215.25 s` (`464.6 tok/s`) | `4.8 ms` | **`32.58 tok/s`** (`3.93/step`) | `14.22 tok/s` (`70.31 ms`) | `7.59 GiB` |
| **Turn 2** | **`200,000`** | **`428.4 tok/s`** (`233.45 s`) | **`856.7 tok/s`** | `448.70 s` (`445.7 tok/s`) | `4.8 ms` | **`35.38 tok/s`** (`4.29/step`) | `13.96 tok/s` (`71.63 ms`) | `7.40 GiB` |
| **Turn 3** | **`300,000`** | **`404.7 tok/s`** (`247.07 s`) | **`1,214.2 tok/s`** | `695.77 s` (`431.2 tok/s`) | `4.9 ms` | **`29.49 tok/s`** (`3.71/step`) | `13.71 tok/s` (`72.95 ms`) | `7.18 GiB` |
| **Turn 4** | **`400,000`** | **`386.2 tok/s`** (`258.91 s`) | **`1,544.9 tok/s`** | `954.68 s` (`419.0 tok/s`) | `4.8 ms` | **`26.51 tok/s`** (`3.36/step`) | `13.34 tok/s` (`74.95 ms`) | `7.12 GiB` |
| **Turn 5** | **`500,000`** | **`368.1 tok/s`** (`271.64 s`) | **`1,840.7 tok/s`** | `1,226.32 s` (`407.7 tok/s`) | `5.4 ms` | **`30.04 tok/s`** (`3.71/step`) | `13.17 tok/s` (`75.95 ms`) | `7.08 GiB` |
| **Turn 6** | **`600,000`** | **`351.6 tok/s`** (`284.38 s`) | **`2,109.9 tok/s`** | `1,510.70 s` (`397.2 tok/s`) | `5.3 ms` | **`22.33 tok/s`** (`2.86/step`) | `12.91 tok/s` (`77.44 ms`) | `7.12 GiB` |
| **Turn 7** | **`700,000`** | **`334.4 tok/s`** (`299.08 s`) | **`2,340.5 tok/s`** | `1,809.78 s` (`386.8 tok/s`) | `5.8 ms` | **`29.81 tok/s`** (`4.07/step`) | `12.87 tok/s` (`77.71 ms`) | `6.92 GiB` |
| **Turn 8** | **`800,000`** | **`315.1 tok/s`** (`317.32 s`) | **`2,521.1 tok/s`** | `2,127.10 s` (`376.1 tok/s`) | `5.8 ms` | **`17.93 tok/s`** (`2.64/step`) | `12.49 tok/s` (`80.07 ms`) | `6.92 GiB` |
| **Turn 9** | **`900,000`** | **`298.7 tok/s`** (`334.73 s`) | **`2,688.7 tok/s`** | `2,461.83 s` (`365.6 tok/s`) | `6.1 ms` | **`27.26 tok/s`** (`4.14/step`) | `12.36 tok/s` (`80.88 ms`) | `6.81 GiB` |
| **Turn 10** | **`1,000,000`** | **`282.9 tok/s`** (`353.49 s`) | **`2,829.0 tok/s`** | `2,815.32 s` (`355.2 tok/s`) | `6.3 ms` | **`24.38 tok/s`** (`4.00/step`) | `12.21 tok/s` (`81.88 ms`) | `6.71 GiB` |
| **Turn 11** | **`1,048,320`** | **`271.5 tok/s`** (`177.98 s`) | **`5,890.1 tok/s`** | **`2,993.30 s` (`350.2 tok/s`)** | **`6.2 ms`** | **`34.89 tok/s`** (`5.79/step`) | **`12.13 tok/s`** (`82.42 ms`) | **`6.73 GiB`** |

## Multi-API HTTP/SSE Server (`k3front`)

By default `k3front` listens on `RANK0_SSH:8000` with **`thinking = true` and `reasoning_effort = "max"` enabled by default** unless overridden by request parameters.

### 1. OpenAI Chat Completions (`/v1/chat/completions` — Text, Vision & `tool_choice="auto"`)

```bash
# Default reasoning="max" (streams reasoning_content + content with zero drops)
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K3.1-Pro-CYBER-JANGT",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) + sqrt(3) is irrational."}],
    "stream": true
  }'

# Multimodal Vision (MoonViT-V2 + PatchMergerMLPV2)
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K3.1-Pro-CYBER-JANGT",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Extract all metrics and explain the architecture diagram."}
      ]
    }]
  }'
```

### 2. OpenAI Responses API (`/v1/responses` — Codex CLI & OpenAI SDKs)

Supports `instructions`, `previous_response_id` stateful multi-turn chaining (backed by the zero-copy GPU prefix cache), `input_image`, `reasoning.effort`, and streaming `function_call` / `function_call_output` items:

```bash
curl http://10.10.100.2:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kimi-K3.1-Pro-CYBER-JANGT",
    "input": "Write a lock-free MPSC ring buffer in C++20.",
    "stream": true
  }'
```

### 3. Messages API (`/v1/messages` & `/v1/messages/count_tokens` — Claude Code / Cursor)

Supports `thinking` blocks (`enabled` by default at `max` effort, or `{"type": "disabled"}`), base64/URL `image` blocks, `tool_use` / `tool_result` multi-turn loops, and `cache_read_input_tokens` telemetry:

```bash
ANTHROPIC_BASE_URL=http://10.10.100.2:8000 ANTHROPIC_API_KEY=local claude --model Kimi-K3.1-Pro-CYBER-JANGT
```

### Request Parameters & Defaults

| Field | Default | Description |
|---|---|---|
| `reasoning_effort` | **`"max"`** | `"max"`, `"high"`, `"low"`, or `"none"` (disables `<think>` channel; also accepts `chat_template_kwargs.thinking: false` or `thinking.type: "disabled"`) |
| `tool_choice` | **`"auto"`** (when `tools` provided) | `"auto"`, `"required"` / `"any"`, `"none"`, or forced function `{"type": "function", "function": {"name": "..."}}` |
| `max_tokens` | `16384` | Max generated tokens (`max_completion_tokens` / `max_output_tokens` also accepted) |
| `temperature` / `top_p` | `1.0` (`0.6` instant) / `0.95` | Defaults to `1.0` / `0.95` in thinking mode and `0.6` / `0.95` when thinking is disabled; `0.0` for deterministic greedy |
| `use_dflash` / `adaptive_dflash` / `copy_draft` | `true` / `true` / `true` | Controls lossless `DFlash2` (`K ∈ {2..8}` `B=1` exact-parity window) and `COPY=8` 1-to-1/1-to-2 Baker `SkeletonSam` drafting |
| `cache_prompt` | `true` | Enables Hybrid Zero-Copy Radix DSA + KDA + `DFlash2` + Vision Prefix Cache |

## License

Apache License 2.0 (`LICENSE`). Model weights are governed by the license in [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT).
