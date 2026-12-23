# Ergo-UNCENSORED-JANGHT3.0 — 4× NVIDIA DGX Spark Runtime

Prebuilt download-and-run distributed inference package for **[`dealignai/Ergo-UNCENSORED-JANGHT3.0`](https://huggingface.co/dealignai/Ergo-UNCENSORED-JANGHT3.0)** across **4× NVIDIA DGX Spark (`GB10`, 128 GB unified memory each)**.

No Python, PyTorch, vLLM, SGLang, Docker, or NCCL is required to run. Everything ships as three prebuilt `aarch64` binaries (`bin/ergo_rank`, `bin/ergo_pack`, `bin/ergofront`) managed by the `./ergospark` CLI.

- **Default Serving Profile:** Full **`1,048,576` (`1M`) context window**, **Ref-Counted Agentic Prefix Cache 2.0 ON** (zero-copy shared Global FP8 KV pages + GPU D2D SWA-512 / partial-tail / DSpark-2K checkpoints + thinking-strip immunity + checkpoint-aware batched suffix prefill), **bundled `DSpark` speculative decoding + Flat O(1) Anchor-Tracked 1M Baker `SkeletonSam` ON**, **default max output `131,072` tokens**, **`temperature = 1.0` / `top_p = 0.99`**, and **`--max-conc 4`** continuous batching.
- **Native Multi-API Server:** OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`) — all with streaming SSE, reasoning/thinking, tool calling, `cached_tokens` / `cache_read_input_tokens` usage telemetry, and optional API-key authentication.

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

| Workload (Live HTTP, `1M` KV Active) | Mode | Sustained Decode | E2E HTTP | Avg Tok / Round | Draft Acceptance |
|---|---|---:|---:|---:|---:|
| **Pure Autoregressive (`B = 1`, engine / HTTP)** | AR | **`27.2` / `25.9–26.0 tok/s`** (`+12%`) | `25.8–25.9 tok/s` | `1.00` | — |
| **Technical Prose (`B = 1`, `T = 0.0` / `T = 0.6`)** | **DSpark** | **`32.1–36.8 tok/s`** (`+6–21%`) | `32.0–36.5 tok/s` | `2.5–3.1` | `57–61%` |
| **Reasoning + Math (`B = 1`, `thinking = true`)** | **DSpark** | **`42.7–47.7 tok/s`** (`+11–24%`) | `42.5–44.1 tok/s` | `3.6–6.7` | `61–73%` |
| **Python Code / JSON (`B = 1`, direct)** | **DSpark** | **`52.0–66.0 tok/s`** (`+5–15%`) | `51.6–64.5 tok/s` | `5.4–8.2` | `74–89%` |
| **Math / Code Refactor (`B = 1`, direct)** | **DSpark** | **`55.7–110.6 tok/s`** (`+18–44%`) | `53.3–108.4 tok/s` | `7.3–21.7+` | `81–100%` |
| **Concurrent `B = 4` Pure AR (`1,024` tok)** | AR | **`44.9–46.6 agg tok/s`** (`67.7` engine) | `43.4–45.9 agg tok/s` | `1.00` | — |
| **Concurrent `B = 4` Mixed (`T = 0.6` / `T = 0.0`)** | **DSpark** | **`64.7–82.7 agg tok/s`** | `54.2–56.7 agg tok/s` | `2.2–4.5` | `55–72%` |
| **Concurrent `B = 4` Diverse Code (`T = 0.6` / `T = 0.0`)** | **DSpark** | **`85.9–106.6 agg tok/s`** | `64.7–81.8 agg tok/s` | `4.5–7.8` | `66–82%` |
| **Concurrent `B = 4` Balanced Code/Refactor/JSON (`T = 0.6`)** | **DSpark** | **`117.2–130.2 agg tok/s`** | **`84.6–102.4 agg tok/s`** | `6.4–14.1` | `64–97%` |
| **Concurrent `B = 4 @ 17.2K` Cached Replay (`69K` KV)** | **DSpark** | **`91.2 agg tok/s`** | **`72.2–78.1 agg tok/s`** | `5.0–5.4` | `66–79%` |
| **Concurrent `B = 4 @ 213K` Extreme Long-Ctx (`851K` KV)** | **DSpark** | **`59.6 agg tok/s`** | `15.3 tok/s per user` | `4.0–4.9` | `52–66%` |

*Includes 512B pre-swizzled INT4-g32 Tensor Core decode shadows (`wqkv`, `wo`, `shared_up`), bounded Top-256 exact FP8 Block-128 rescore INT4 LM Head, in-place 512B INT8 TC MoE router + per-32 INT8 token embeddings, 8/8-warp Global FP8 attention (`base_r += 16`) + multi-row-group Split-K suffix prefill + reversed-CTA cold prefill + consistent `num_splits = 96` (`R ≤ 33`) 46K+ parity, Ref-Counted Agentic Prefix Cache 2.0 (`8` GPU D2D SWA-512 + tail-page + `4` DSpark-2K checkpoints, `~240 MiB` worst-case), iterative multi-block causal DSpark (`K ≤ 24`) with per-slot `d_slot_kv_lo` clamping, and Flat O(1) Anchor-Tracked 1M 1-to-1 & 1-to-2 Baker `SkeletonSam` (`COPY=32`).*

### 3. Harsh Multi-Turn & Long-Horizon Agentic Benchmark (`ergofront` Live HTTP SSE, Full `1M` KV Pool)

Verified end-to-end against a 4-test long-horizon agentic suite (8-turn tool loop after a `2,000`-token thinking-strip, `4×` parallel branching sub-agents sharing a `22.9K` codebase, sub-4K prompt edit + `20K` rollback, and `46.9K` long-horizon cold prefill + greedy parity + refactoring a file near token ~1,500):

| Harsh Agentic Workload | Baseline | **Optimized (Waves E1–E3)** | Improvement |
|---|---|---|---|
| **Turn 2 after `2,000`-tok Thinking-Strip (`22.1K`)** | `0` cached · `11,526.7 ms` TTFT · `33.3 tok/s` | **`20,814` cached · `1,172.8 ms` TTFT · `37.5 tok/s`** | **`9.8×` faster TTFT**, `+12.5%` decode |
| **Turn 8 Long-Horizon Refactor (`25.8K`)** | `465.8 ms` TTFT · `39.6 tok/s` | **`463.1 ms` TTFT · `70.43 tok/s` (`14.1 tok/rnd`)** | **`+77.9%` (`1.78×`) faster decode** |
| **`4×` Parallel Sub-Agents Sharing `22.9K` Prefix (`B = 4`)** | `[0×4]` cached · TTFT `12.0–47.8 s` · Wall `55.86 s` · E2E `9.83 tok/s` | **`[22941–22944]` cached · TTFT `0.25–0.83 s` · Wall `5.47 s` · E2E `59.21 tok/s`** (`74.1` sum) | **`48×–58×` faster TTFT**, **`10.2×` faster wall**, **`6.0×` E2E** |
| **Sub-4K Prompt Edit (`4,495 → 4,493` tok)** | `0` cached · `2,497.7 ms` TTFT | **`4,479 / 4,493` cached · `173.7 ms` TTFT** | **`14.4×` faster TTFT** |
| **`20K` Mid-Horizon Rollback (`35,029 → 29,489` tok)** | `0` cached · `15,566.1 ms` TTFT | **`29,457 / 29,489` cached · `259.1 ms` TTFT** | **`60.1×` faster TTFT** |
| **`46,859`-tok Long-Horizon Cold PF + SpecProse + Parity** | `1,832.0 tok/s` · `37.07 tok/s` · `Parity=False` | **`1,850.4 tok/s` · `37.82 tok/s` (`83.1 ms` hit) · `Parity=True`** | **100% bit-exact 46K parity**, faster PF & decode |
| **`46.9K` Long-Range Code Refactor (file near token ~1,500)** | `0` cached · `25,446.1 ms` TTFT · `48.7 tok/s` | **`46,836 / 46,896` cached · `343.5 ms` TTFT · `70.95 tok/s`** (`14.1 tok/rnd`) | **`74.1×` faster TTFT**, **`+45.7%` decode** |

### 4. Live Long-Context Scaling (`16K → 1M` Context, `4× DGX Spark`)

Measured live end-to-end over HTTP with prefix caching enabled, pre-allocated `32.5 GiB` (`8.12 GiB/Spark`) `1M` KV pool, `0` new swap, `>= 3.10 GiB` free RAM per Spark, and **`100%` multi-depth needle recall** across `16K`, `66K`, `169K`, `500K`, and `1M`:

| Context | Cold `0 → L` Avg PF | Cached MT TTFT | **DSpark `B = 1`** | **Pure AR `B = 1`** | Min Free RAM / Spark | Recall |
|---:|---:|---:|---:|---:|---:|:---:|
| **`16K`** | **`2,051 tok/s`** (`7.8s`) | **`51 ms`** (`314K eff tok/s`) | **`91.2 agg`** (`B = 4`) | **`57.2 agg`** (`B = 4`) | `3.35 GiB` | **PASS (4/4)** |
| **`66.6K`** | **`1,877 tok/s`** (`35.5s`) | **`359 ms`** (`246K eff tok/s`) | **`26.7 tok/s`** | — | `3.10 GiB` | **PASS** |
| **`169K`** | **`1,689 tok/s`** (`100s`) | **`403 ms`** (`420K eff tok/s`) | **`29.1` prose / `39.1` code** | **`18.1 tok/s`** | `3.35 GiB` | **PASS** |
| **`500K`** | **`1,188 tok/s`** (`7m 01s`) | **`339 ms`** (`1.48M eff tok/s`) | **`21.6 tok/s`** (prose) | **`14.5 tok/s`** | `3.35 GiB` | **PASS** |
| **`1M` (`985K`)** | **`836 tok/s`** (`19m 38s`) | **`366 ms`** (`2.69M eff tok/s`) | **`23.5` prose / `37.1` code** | **`11.3 tok/s`** | **`3.10 GiB`** | **PASS (3/3)** |

- **Ref-Counted Agentic Prefix Cache 2.0 + Batched Suffix Prefill:** Zero-copy shared physical Global FP8 KV pages across all 4 active slots and 8 GPU-resident D2D checkpoints (exact SWA-512 + partial tail page + 4 MRU DSpark-2K slabs, `~240 MiB` worst-case), automatic `<ctrl100>` system/message/prompt-end/8K checkpointing for full thinking-strip immunity (`9.8×` faster after 2,000-tok thinking-strip), and checkpoint-aware `B=2..4` batched suffix prefill (`10.2×` faster `B=4` shared-prefix wall time).
- **Exact Lossless Speculative Verification:** `100%` bit-exact greedy (`T = 0`) parity verified between Pure AR and `DSpark + COPY=32` at both short and `46.9K` long context, plus lossless stochastic verification for `T > 0`.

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
