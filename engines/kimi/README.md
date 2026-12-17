# Kimi-K3.1-Pro-CYBER-JANGT — Native 4× NVIDIA DGX Spark (`SM12.1a`) Engine

Standalone native **C++20 / CUDA 13 (`SM12.1a`) + dual-200GbE `ibverbs` RDMA + Rust (`k3front`)** inference engine for **[`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT)** (`405.93 GB`, 93 layers, `MoonViT-V2` 27-layer vision encoder + `PatchMergerMLPV2`, and bundled 5-layer `dflash2/` speculative drafter) across **4× NVIDIA DGX Spark (`GB10`, `SM12.1a`, `128 GB` unified LPDDR5X-8533 each)**.

No Python, PyTorch, SGLang, vLLM, Triton, Docker, or NCCL is used in the serving path. The entire distributed runtime ships as three precompiled `aarch64` binaries (`bin/k3gb10_rank`, `bin/k3w_pack`, `bin/k3front` — `~10.2 MB` total) managed by the `./k3spark` auto-discovery CLI.

## Key Capabilities

- **Zero-Config 4× DGX Spark Auto-Discovery (`./k3spark discover`):** Automatically scans 4 DGX Sparks over SSH, inspects dual-domain 200GbE ConnectX-7 RoCEv2 interfaces and GID tables, verifies pairwise 1-hop link reachability, solves the clockwise 4-node ring, and writes a validated `fleet.conf`.
- **`9.45 s` `O_DIRECT` NVMe Model Load (`13.64 s` Total Cold Boot):** Page-aligned `.k3w` rank containers (`91.72 GiB/Spark`) stream directly from NVMe into unified GPU memory at **`42.22 – 42.37 GB/s` aggregate** (`10.42 – 10.79 GB/s` per Spark).
- **Up to `598.9 tok/s` Zero-Duplication Cold Prefill (`0%` Cache, `TP=4 + DCP=4`):** Native `SM12.1a` Tensor Core prefill sustaining **`598.9 tok/s` (`2K`)**, **`563.8 tok/s` (`4K`)**, **`524.2 tok/s` (`8K`)**, **`504.5 tok/s` (`16K`)**, **`488.9 tok/s` (`32K`)**, **`480.1 tok/s` (`64K`)**, **`464.6 tok/s` (`100K`)**, and **`350.2 tok/s` cumulative `0 → 1,048,320` (`1M`) cold prefill**.
- **`4.75 ms` TTFT Hybrid Zero-Copy Prefix Cache:** Reference-counted physical DSA FP8 KV pages + KDA recurrent checkpoints + `DFlash2` context ring + multimodal vision content-digest verification deliver **`4.75 – 6.3 ms` full-hit TTFT (`431,172+ eff tok/s` at `2K`, `> 160M eff tok/s` at `1M`)** and instant multi-turn hits across chat, tool-calling, and vision turns.
- **Output-Lossless Adaptive `DFlash2` (`K ∈ {2..6}`) + `COPY=1` Speculative Decoding (`B = 1..4`, `max_batch = 4`):** Confidence-scheduled variable verification (`K ∈ {2..6}`, up to 6 emitted tokens/step), deterministic 5-token 4-gram suffix copy drafting (`COPY=1`), zero-rollback 69-layer KDA state staging, and distributed residual Gumbel-Max rejection sampling — reaching **`46.13 tok/s` single-stream (`43.62 tok/s` live HTTP SSE code refactor, `33.58 tok/s` default `reasoning="max"`)**, **`58.73 tok/s` at `B=2`**, and **`79.79 tok/s` at `B=4`** (`40.98 tok/s` live HTTP SSE across 4 concurrent streams; `14.74 tok/s` / `67.84 ms/tok` Pure AR baseline).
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
| **`O_DIRECT` NVMe Weight Load (`366.89 GiB`)** | **`42.22 – 42.37 GB/s`** | **`9.45 s`** max across 4 Sparks (`10.42 – 10.79 GB/s` per node) |
| **Total Cluster Cold Boot (`RDMA + Weights + 1M KV`)** | **`13.64 s`** (`15.55 s` w/ `MoonViT-V2`) | Ready to serve HTTP requests (`9.1 – 11.7 GiB` RAM free/Spark) |
| **Prefix Cache `2,048 / 2,048` Full Hit** | **`431,172 eff tok/s`** | **`4.75 ms` TTFT** (`100%` greedy-exact parity) |
| **Prefix Cache `4,096 + 64` Shared System Prompt** | **`7,896.5 eff tok/s`** | **`526.82 ms` TTFT** (`cached=4096`, `100%` exact parity) |
| **Raw Cold Prefill (`512` toks, `0%` cache)** | **`427.4 tok/s`** | `1.20 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`2,048` toks, `0%` cache)** | **`598.9 tok/s`** | `3.42 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`4,096` toks, `0%` cache)** | **`563.8 tok/s`** | `7.26 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`8,192` toks, `0%` cache)** | **`524.2 tok/s`** | `15.63 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`16,384` toks, `0%` cache)** | **`504.5 tok/s`** | `32.47 s` (`TP=4` + `DCP=4`) |
| **Live HTTP `21,832`-tok Cold Needle-in-a-Haystack** | **`494.0 tok/s`** | `44.19 s` TTFT over live HTTP, **`100%` exact passkey retrieval** |
| **Raw Cold Prefill (`32,768` toks, `0%` cache)** | **`488.9 tok/s`** | `67.02 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`65,536` toks, `0%` cache)** | **`480.1 tok/s`** | `136.50 s` (`TP=4` + `DCP=4`) |
| **Raw Cold Prefill (`100,000` toks, `0%` cache)** | **`464.6 tok/s`** | `215.25 s` (`TP=4` + `DCP=4`) |
| **Cumulative `0 → 1,048,320` (`1M`) Cold Prefill** | **`350.2 tok/s`** | `2,993.30 s` across entire `1M` context (`0` duplicated KV pages) |

### 2. Single-Stream (`B = 1`) & Batched (`B = 2..4`) Generation (`max_batch = 4`)

| Metric / Workload | Measured Speed | Latency / Details |
|---|---:|---|
| **`B=1` Engine Adaptive `DFlash2` (`K = 6`, `T = 0`)** | **`41.86 – 46.13 tok/s`** | `109.2 ms/step` (`4.57 – 5.04` emitted/step, `100%` greedy-exact) |
| **`B=1` HTTP SSE `DFlash2 + COPY=1` Code Refactoring (`T = 0`)** | **`43.62 tok/s`** | `37.59 tok/s` E2E over live HTTP SSE |
| **`B=1` HTTP SSE Default `reasoning="max"` Math/Logic (`T = 0`)** | **`33.58 tok/s`** | Zero `reasoning_content` drops across JSON & SSE |
| **`B=1` HTTP SSE `DFlash2` TypeScript Code (`T = 0`)** | **`33.32 – 33.88 tok/s`** | `32.03 – 32.39 tok/s` E2E over live HTTP SSE (`100%` greedy-exact) |
| **`B=1` HTTP SSE `DFlash2` Extended Reasoning (`effort="high"`, `T = 0.6`)** | **`27.51 tok/s`** | `26.33 tok/s` E2E over live HTTP SSE |
| **`B=1` HTTP SSE `DFlash2` Technical Prose (`T = 0.6`)** | **`20.35 tok/s`** | `19.86 tok/s` E2E over live HTTP SSE |
| **`B=1` Base Pure Autoregressive Decode (`K = 0`)** | **`14.74 tok/s`** | **`67.84 ms/tok`** across 93 layers (`~195 GB/s` sustained/Spark) |
| **`B=2` Batched Adaptive `DFlash2` (`T = 0`)** | **`58.73 tok/s` agg** | `29.36 tok/s/stream` (`156.9 ms/step`, `4.61` emitted/stream/step) |
| **`B=4` Batched Adaptive `DFlash2` (`T = 0`)** | **`79.79 tok/s` agg** | `19.95 tok/s/stream` engine · **`40.98 tok/s` live HTTP SSE (`B = 4`)** |

### 3. `100K`-per-Turn Multi-Turn + Cold Prefill & Decode Scaling to `1,048,320` (`1M`) Tokens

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
| `use_dflash` / `adaptive_dflash` / `copy_draft` | `true` / `true` / `true` | Controls lossless `DFlash2` (`K ∈ {2..6}`) and 4-gram `COPY=1` speculative drafting |
| `cache_prompt` | `true` | Enables Hybrid Zero-Copy Radix DSA + KDA + `DFlash2` + Vision Prefix Cache |

## License

Apache License 2.0 (`LICENSE`). Model weights are governed by the license in [`dealignai/Kimi-K3.1-Pro-CYBER-JANGT`](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT).
