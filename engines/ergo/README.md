# Ergo-UNCENSORED-JANGHT3.0 — 4× NVIDIA DGX Spark Runtime

Prebuilt download-and-run distributed inference package for **[`dealignai/Ergo-UNCENSORED-JANGHT3.0`](https://huggingface.co/dealignai/Ergo-UNCENSORED-JANGHT3.0)** across **4× NVIDIA DGX Spark (`GB10`, 128 GB unified memory each)**.

No Python, PyTorch, vLLM, SGLang, Docker, or NCCL is required to run. Everything ships as three prebuilt `aarch64` binaries (`bin/ergo_rank`, `bin/ergo_pack`, `bin/ergofront`) managed by the `./ergospark` CLI.

- **Default Serving Profile:** Full **`1,048,576` (`1M`) context window**, **prefix caching ON**, **bundled `DSpark` speculative decoding ON**, **default max output `131,072` tokens** (matching `generation_config.json`, auto-clamped to remaining `1M` context), **`temperature = 1.0` / `top_p = 0.99`**, and **`--max-conc 4`** continuous batching.
- **Native Multi-API Server:** OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`) — all with streaming SSE, reasoning/thinking, tool calling, and optional API-key authentication.

## Hardware & OS Requirements

- **Nodes:** 4× NVIDIA DGX Spark (`aarch64`, Grace + GB10, 128 GB unified memory each, CUDA 13.0 driver, passwordless SSH between Rank 0 and all 4 nodes)
- **Interconnect:** Switchless 4-node dual-port 200GbE ConnectX-7 RoCEv2 ring (`ibverbs` / RDMA active)
- **Model Weights:** Download [`dealignai/Ergo-UNCENSORED-JANGHT3.0`](https://huggingface.co/dealignai/Ergo-UNCENSORED-JANGHT3.0) (`419.13 GB`, `2.986 bpw`, includes `tokenizer.json` and bundled `dspark/`)

## Quick Start (`./ergospark`)

```bash
git clone https://github.com/jjang-ai/ergo-dealignai-dgx-spark.git
cd ergo-dealignai-dgx-spark

# 1. Auto-discover all 4 DGX Sparks and generate fleet.conf
./ergospark discover
# (Or specify SSH hosts explicitly: ./ergospark discover --nodes 10.10.100.2,10.10.100.3,10.10.100.4,10.10.100.1)

# 2. One-time parallel weight pack into per-rank .e3w shards (~97.8 GiB/Spark)
./ergospark pack --model ~/models/Ergo-UNCENSORED-JANGHT3.0

# 3. Start all 4 engine daemons + HTTP/SSE API server (~11s cold boot, 1M context, prefix cache & DSpark ON)
./ergospark start --model ~/models/Ergo-UNCENSORED-JANGHT3.0

# Optional: custom port, API key, model alias, and concurrency
./ergospark start \
  --model ~/models/Ergo-UNCENSORED-JANGHT3.0 \
  --port 8000 \
  --model-name ergo-uncensored-janght3 \
  --api-key your-secret-key \
  --max-conc 4

# Cluster management
./ergospark status
./ergospark logs 0        # rank 0..3 or `front`
./ergospark restart       # reuses previous start flags, or pass new ones
./ergospark stop
```

## Measured Benchmarks (`4× NVIDIA DGX Spark`, Full `1M` Context Pool Active)

### 1. Boot, Cold Prefill (`0%` Cache) & Prefix Cache (`--prefill-chunk 8192` Default)

| Workload | Measured Speed | Latency / Notes |
|---|---:|---|
| **Cluster NVMe Weight Load (`391.1 GiB`)** | **`49.2 GB/s` agg** | **`8.6 s`** (`12.2 GB/s` per Spark; `~11–12 s` full boot) |
| **Live HTTP Cold Prefill (`16K` tok, NIAH)** | **`2,051 tok/s`** | `7.82 s`, exact recall |
| **Live HTTP Cold Prefill (`66.6K` tok, NIAH)** | **`1,877 tok/s`** | `35.5 s`, exact recall |
| **Live HTTP Cold Prefill (`169K` tok, NIAH)** | **`1,689 tok/s`** | `100.0 s`, exact recall |
| **Live HTTP Cold Prefill (`500K` tok, NIAH)** | **`1,188 tok/s`** | `7m 01s`, exact recall |
| **Live HTTP Cold Prefill (`1M` / `985K` tok, NIAH)** | **`836 tok/s`** | `19m 38s` (`+24%` faster `0 → 1M`), `3/3` exact recall |
| **Prefix Cache Replay (`16K` / `B = 4`, `64K–69K` KV)** | **`58K–314K eff tok/s`** | **`51–297 ms` TTFT** (`4/4` cache hit, `4/4` NIAH PASS) |
| **Prefix Cache Follow-Up (`66.6K` tok)** | **`246K eff tok/s`** | **`271 ms` PF / `359 ms` TTFT**, exact recall |
| **Prefix Cache Follow-Up (`500K` / `1M` tok)** | **`1.48M` / `2.69M eff tok/s`** | **`339 ms` / `366 ms` TTFT** at full `1M` context |

### 2. Single-Stream (`B = 1`) & Concurrent (`B = 4`) Generation

| Workload (Live HTTP) | Mode | Sustained Decode | E2E HTTP | Avg Tok / Round | Draft Acceptance |
|---|---|---:|---:|---:|---:|
| **Pure Autoregressive (`B = 1`, engine / HTTP)** | AR | **`24.0` / `23.0–23.2 tok/s`** | `22.6 tok/s` | `1.00` | — |
| **Technical Prose (`B = 1`, `T = 0.6` / `T = 1.0`)** | **DSpark** | **`29.0–33.1 tok/s`** | `28–32 tok/s` | `2.6–3.1` | `55–60%` |
| **Reasoning + Math (`B = 1`, `thinking = true`, `T = 0.6`)** | **DSpark** | **`38.5–57.9 tok/s`** | `36.5–54.0 tok/s` | `3.6–6.7` | `57–73%` |
| **Python Code / JSON (`B = 1`, `T = 0.6`, direct)** | **DSpark** | **`52.2–60.4 tok/s`** | `49.5–57.0 tok/s` | `6.0–6.8` | `74–82%` |
| **Math / Code Refactor (`B = 1`, direct)** | **DSpark** | **`63.4–123.5 tok/s`** | `58.0–116+ tok/s` | `7.3–31.9` | `81–100%` |
| **Concurrent `B = 4` Pure AR (`T = 0.6`, 1,024 tok)** | AR | **`46.2–46.6 agg tok/s`** | `45.7–45.9 agg tok/s` | `1.00` | — |
| **Concurrent `B = 4` Mixed (`T = 0.6` / `T = 0.0`)** | **DSpark** | **`64.7–82.7 agg tok/s`** | `54.2–56.7 agg tok/s` | `2.2–4.5` | `55–72%` |
| **Concurrent `B = 4` Diverse Code (`T = 0.6` / `T = 0.0`)** | **DSpark** | **`85.9–106.6 agg tok/s`** | `64.7–81.8 agg tok/s` | `4.5–7.8` | `66–82%` |
| **Concurrent `B = 4` Balanced Code/Refactor/JSON (`T = 0.6`)** | **DSpark** | **`119.7–130.2 agg tok/s`** | **`90.3–102.4 agg tok/s`** | `6.4–14.1` | `64–97%` |
| **Concurrent `B = 4 @ 17.2K` Cached Replay (`69K` KV)** | **DSpark** | **`91.2 agg tok/s`** | **`72.2–78.1 agg tok/s`** | `5.0–5.4` | `66–79%` |
| **Concurrent `B = 4 @ 213K` Extreme Long-Ctx (`851K` KV)** | **DSpark** | **`59.6 agg tok/s`** | `15.3 tok/s per user` | `4.0–4.9` | `52–66%` |

### 3. Live Long-Context Scaling (`16K → 1M` Context, `4× DGX Spark`)

Measured live end-to-end over HTTP with prefix caching enabled, pre-allocated `32.5 GiB` (`8.12 GiB/Spark`) `1M` KV pool, `0` new swap, `>= 3.10 GiB` free RAM per Spark, and **`100%` multi-depth needle recall** across `16K`, `66K`, `169K`, `500K`, and `1M`:

| Context | Cold `0 → L` Avg PF | Cached MT TTFT | **DSpark `B = 1`** | **Pure AR `B = 1`** | Min Free RAM / Spark | Recall |
|---:|---:|---:|---:|---:|---:|:---:|
| **`16K`** | **`2,051 tok/s`** (`7.8s`) | **`51 ms`** (`314K eff tok/s`) | **`91.2 agg`** (`B = 4`) | **`57.2 agg`** (`B = 4`) | `3.35 GiB` | **PASS (4/4)** |
| **`66.6K`** | **`1,877 tok/s`** (`35.5s`) | **`359 ms`** (`246K eff tok/s`) | **`26.7 tok/s`** | — | `3.10 GiB` | **PASS** |
| **`169K`** | **`1,689 tok/s`** (`100s`) | **`403 ms`** (`420K eff tok/s`) | **`29.1` prose / `39.1` code** | **`18.1 tok/s`** | `3.35 GiB` | **PASS** |
| **`500K`** | **`1,188 tok/s`** (`7m 01s`) | **`339 ms`** (`1.48M eff tok/s`) | **`21.6 tok/s`** (prose) | **`14.5 tok/s`** | `3.35 GiB` | **PASS** |
| **`1M` (`985K`)** | **`836 tok/s`** (`19m 38s`) | **`366 ms`** (`2.69M eff tok/s`) | **`23.5` prose / `37.1` code** | **`11.3 tok/s`** | **`3.10 GiB`** | **PASS (3/3)** |

- **4-Slot Multi-Conversation LRU Prefix Cache:** Distinct sequential sessions automatically distribute across all 4 slots (`empty-first` / LRU), preventing short template overlaps from evicting long cached conversations while maintaining instant multi-turn hits across thinking-strip and long-context follow-ups.
- **Exact Lossless Speculative Verification:** Greedy (`T = 0`) parity verified between Pure AR and DSpark, plus lossless stochastic verification for `T > 0`.

## API Endpoints (`ergofront`)

By default `ergofront` listens on `http://<RANK0_SSH>:8000` and serves `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`. When `--api-key` (or `ERGO_API_KEY`) is configured, both `Authorization: Bearer <key>` and `x-api-key: <key>` are accepted.

### OpenAI Chat Completions (`/v1/chat/completions`)

```bash
curl http://10.10.100.2:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "model": "ergo-uncensored-janght3",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    "temperature": 1.0,
    "top_p": 0.99,
    "stream": true
  }'
```

### OpenAI Responses API (`/v1/responses`)

```bash
curl http://10.10.100.2:8000/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "model": "ergo-uncensored-janght3",
    "instructions": "Be concise.",
    "input": "Explain how RoCEv2 flow control works.",
    "stream": true
  }'
```

### Anthropic Messages API (`/v1/messages`)

```bash
curl http://10.10.100.2:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-secret-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "ergo-uncensored-janght3",
    "messages": [{"role": "user", "content": "Write a minimal epoll HTTP echo server in C."}],
    "max_tokens": 4096,
    "stream": true
  }'
```

### Request Parameters & Defaults

| Field | Default | Description |
|---|---|---|
| `model` | `ergo-uncensored-janght3` | Model identifier (override via `--model-name`) |
| `max_tokens` / `max_output_tokens` | `131072` | Max tokens to generate (matching `generation_config.json`, auto-clamped to remaining `1,048,576` context) |
| `temperature` / `top_p` | `1.0` / `0.99` | Sampling parameters (`0.0` for deterministic greedy) |
| `enable_thinking` / `thinking` | Enabled | Reasoning channel (`enable_thinking: false`, `reasoning_effort: "none"`, or `thinking: {"type": "disabled"}` to disable) |
| `use_dspark` | `true` | Bundled DSpark speculative decoding (`false` for pure autoregressive) |
| `tools` | `null` | Function tool definitions (OpenAI & Anthropic schemas supported) |
| `stream` | `false` | Server-Sent Events streaming across all three APIs |

## License

Apache License 2.0 (`LICENSE`). Model weights are governed by the license in [`dealignai/Ergo-UNCENSORED-JANGHT3.0`](https://huggingface.co/dealignai/Ergo-UNCENSORED-JANGHT3.0).
