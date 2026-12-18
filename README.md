# janght-cuda

Unified, frontier-speed CUDA & Blackwell inference runtime for **JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8`) quantized models on **NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)** and **NVIDIA DGX Spark (`GB10`, `sm_121a`)**.

## Supported Hardware & Models

| Topology | Model | Engine | Transport / Speculative / Context |
|---|---|---|---|
| **4× RTX PRO 6000** (`TP=4, DCP=4`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + 1-shot AR+mHC + CE-overlapped prefill, Blackwell TC DSpark + `COPY=32` SAM, Native 1214 VL, **1M Context (`903.0 MiB` cluster / `225.7 MiB/GPU`)**, 0 HostMapped |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + cold-first tiered HostMapped (`5/40` MoE layers), 1M Context (`450.4 MiB/GPU`), VL + DSpark |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Staged PCIe Gen5 P2P (**100% VRAM fit**, `45.6 GiB` free/GPU), 1M Context (`451.5 MiB/GPU`), VL + DSpark |
| **1× RTX PRO 6000** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Single GPU + cold-first tiered HostMapped (`2/40` MoE layers), 1M Context (`900.9 MiB`), VL + DSpark |
| **1× DGX Spark** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Adaptive DSpark + SAM, Native 1214 VL, 1M Context (~900 MB KV), SSD `io_uring` Engram |
| **2× DGX Spark** (`TP=2`, RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Auto-detected dual-rail ConnectX-7 200GbE/400GbE RoCEv2, Adaptive DSpark + SAM, Native 1214 VL, 1M Context |
| **4× DGX Spark** (`TP=4`, RoCEv2) | `dealignai/Ergo-UNCENSORED-JANGHT3.0` / `Kimi-K3.1-Pro-CYBER-JANGT` | `engines/ergo`, `engines/kimi` | Adaptive DSpark (Ergo) / Adaptive DFlash2 (Kimi) |

## Verified RTX PRO 6000 Blackwell (`sm_120a`) Performance (Waves 1–5 + Unified API)

Measured on **RTX PRO 6000 Blackwell Max-Q Workstation Edition (`250 W` TDP cap, PCIe Gen5 switchless root complex)** with full 1M KV pool (`900.9–903.0 MiB` cluster total) and Native 1214 Vision active — zero hardcoded thermal/power throttling (standard 600 W RTX PRO 6000 Workstation/Server cards automatically sustain higher SM clocks under `B=8..32` and heavy prefill). All 4 profiles verified **0-ULP bit-exact** (`failures=0`), **0 register spills** across `sm_120a` & `sm_121a`, and **0 `compute-sanitizer` memcheck errors**.

| Profile | VRAM + HostMapped / GPU | Pure AR (`B=1`) | DSpark+SAM (`Prose / Code / JSON / Reason / SAM`) | Cold Prefill (`8K / 32K / 131K`) | `32K` Warm TTFT | Long-Ctx Decode (`32K / 131K / 1M`) | Continuous Batching (`B=4 / 8 / 16 / 32`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`4x-3.0`** | `44.8–55.5 GiB` + `0.00 GiB` | **`165.5 tok/s`** | **`587.6` (synth) · `267.3 / 281.7 / 335.4 / 282.1 / 1,194.0`** tok/s | **`20,390 / 23,187 / 24,924`** tok/s *(1M: `12,852` pp)* | **`59.4 ms`** (`25.2×`) *(HTTP: `23.1 ms`, `61.2×`)* | **`460.4 / 231.4 / 358.0`** tok/s | **`503.0 / 866.4 / 927.9 / 1,319.6`** tok/s |
| **`2x-3.0`** | `91.1 GiB` + `7.0–7.3 GiB` | **`98.8 tok/s`** | `140.2` (synth) · `114.9 / 152.8 / 159.1 / 143.0 / 481.8` tok/s | **`8,551 / 10,458 / 10,793`** tok/s | `205.5 ms` (`16.0×`) | `206.2 / 239.9` tok/s | `226.8 / 302.4` (`B=4/8`) tok/s |
| **`2x-1.4`** | `48.3–48.6 GiB` + `0.00 GiB` | **`130.9 tok/s`** | **`471.7` (synth) · `209.6 / 217.4 / 288.9 / 200.3 / 876.2`** tok/s | **`13,302 / 15,091 / 15,468`** tok/s | **`77.2 ms`** (`29.4×`) | **`276.5 / 311.5`** tok/s | **`403.6 / 561.6 / 634.4 / 936.3`** tok/s |
| **`1x-1.4`** | `90.9 GiB` + `3.6 GiB` | **`78.0 tok/s`** | `265.7` (synth) · `100.2 / 136.3 / 137.7 / 101.1 / 401.7` tok/s | **`5,596 / 6,496 / 6,546`** tok/s | **`175.3 ms`** (`29.5×`) | `130.5 / 225.0` tok/s | `251.8 / 241.9` (`B=4/8`) tok/s |

### Live Production HTTP Server (`ds41-serve`, `4x-3.0` + Full API & Distributed GPU Sampling)

| Live HTTP Benchmark (`ds41-serve`, real BPE + SSE) | Result |
|---|---|
| **Pure Code 1024 (`T=0.0` greedy)** | **`313.4 tok/s`** (`TTFT = 47.2 ms`) |
| **Pure Code 1024 (`T=0.6, top_p=0.95` distributed GPU radix)** | **`315.8 tok/s`** (`TTFT = 48.6 ms` — **0% sampling overhead!**) |
| **Reasoning 1024 (`thinking: {type: enabled}`)** | **`286.2 tok/s`** (`TTFT = 65.2 ms`) |
| **Cold Prefill `~4K / ~8K / ~16K / ~32K` (HTTP+BPE+SSE)** | **`13,275 / 17,934 / 21,719 / 24,109 tok/s`** (`321.7 / 475.4 / 784.5 / 1,412.9 ms`) |
| **Warm Prefix Hit `~32K` (Turn 2, auto shared-prefix breakpoint)** | **`34,050 / 34,063` cached (`99.96%`), `TTFT = 23.1 ms` (`61.2×` faster!)** |

## Quickstart (`1× / 2× / 4×` RTX PRO 6000 — Standardized CLI)

The top-level `./janght-rtxpro` CLI matches DGX Spark's `./ergospark` / `./k3spark` operator workflow (`discover`, `install`, `pack`, `start`, `restart`, `stop`, `status`, `logs`, `bench`):

```bash
# 1. Probe RTX PRO 6000 GPUs, PCIe P2P topology, packs & 1214 Engram (auto-recommends profile)
./janght-rtxpro discover

# 2. Build CUDA sm_120a runtime (libds41j.so, ds41j_pack, ds41j_bench) + Rust ds41-serve
#    (Pass --cuda-arch 121a for DGX Spark)
./janght-rtxpro install

# 3. Pack HuggingFace weights (one-time setup; --profile or explicit --model/--out/--tp)
./janght-rtxpro pack --profile 4x-3.0

# 4. Start OpenAI (/v1/chat/completions, /v1/responses) + Anthropic (/v1/messages, /anthropic/v1/messages) + Native 1214 VL server
#    Supports --profile auto|4x-3.0|2x-3.0|2x-1.4|1x-1.4, --port, --api-key, --model-name, --vision
./janght-rtxpro start --profile auto --port 8080 --vision --api-key my-secret-key
./janght-rtxpro status
./janght-rtxpro logs 50
./janght-rtxpro restart   # replays saved start flags cleanly
./janght-rtxpro stop

# 5. Run full 0-ULP parity, DSpark+SAM, Sampling, Prefix Cache, Long-Context, Batching & VL suite
./janght-rtxpro bench --profile 4x-3.0 --mode all --probes 3 --vision --test-1m --max-slots 32
```

## Architecture Highlights (`engines/ds41j`)

- **Wave 5A Cold Prefill Turbo (`2.0×–2.7×` speedup -> `24.9K pp/s` on `4×`, `15.5K` on `2×-1.4`, `10.8K` on `2×-3.0`, `6.5K` on `1×`)**:
  - 2-half Copy-Engine overlapped Encoder (`Layers 0..19`, un-split `BM=128` Routed MoE), exact 0-ULP Causal Decoder Pyramid (`Layers 20..39`), `8K` chunks with fused FP8-QDQ `128×4` swizzled FlashAttention epilogue (`BN=32`), FP8 `mma.m16n8k32` `k_jangt_pf_e4m3_tc` (`271 TF/s`), and chained cross-chunk `io_uring` Engram prefetching (`8 GiB` FP8 LRU cache).
- **Wave 5B Single-Stream Decode (`165.5 AR`, `587.6 DSpark`, `460.4 @ 32K`, `358.0 @ 1M`, `1,194 SAM`)**:
  - 1-round simultaneous PCIe P2P (`<= 80 KiB`), 1-warp zero-barrier `4×`-MLP `QMMA.SF` dual `wq_a+wkv` (`2,524 GB/s`), Blackwell FP16 TC JANGT/JANGH MoE (`mma.m16n8k16`), coalesced Affine8 LM head (`1,703 GB/s`), L2-pinned Split-KV Sparse FlashAttention (`ldmatrix` + `ldmatrix.trans` + FP4x2), and Dinkelbach Online-EMA Adaptive-K + zero-sync L2 Markov-256 + `COPY=32` SAM.
- **Wave 5C Continuous Batching `B=1..32` & Batched Spec Decode (`1,319.6 tok/s` @ `B=32` on `4×`, `936.3 tok/s` on `2×-1.4`, 0-ULP `64/64`)**:
  - Multi-tile `k_p2p_ar_mhc_fused` (`M <= 96`, 0 spills), batched `csa2_run_indexer_batch` with single coalesced P2P AllGather, batched adaptive DSpark verify (`B=1..8`), and 100% 0-ULP batch invariance (`B=2/4/8/16/32 slot-0 == B=1`).
- **Wave 5D Production Branching Prefix Cache (`ParkedPrefixPool`, `0-ULP`)**:
  - Zero-duplication `DCP=TP` `900.9–903.0 MiB` 1M KV pool (`225.7 MiB/GPU` on `4×`), in-place `adopt_slot` + in-flight `SlotState::Decode` COW sharing, decoupled 128-entry `ParkedPrefixPool` retention beyond `max_slots`, explicit `cache_breakpoint` + O(N) zero-double-BPE automatic shared-prefix breakpoints (`23.1 ms` 32K warm TTFT, `61.2×`), `bypass_cache` (`cache_prompt: false`), optional Host RAM L2 spill/restore (`DS41J_RAM_PREFIX_GIB`), and VL image content-hash isolation.
- **Unified OpenAI / Anthropic / Codex API & Exact Distributed GPU Sampling (`ds41-serve` + `ds41j_affine_head.cu`)**:
  - Endpoints: `POST /v1/chat/completions`, `POST /v1/responses` (Codex / Agents SDK, full streaming + non-streaming + tools + reasoning), `POST /v1/messages` & `/anthropic/v1/messages` (+ `/count_tokens`), `GET /v1/models` & `/v1/models/{id}`, `GET /health`, `OPTIONS` CORS preflight, and `--api-key` constant-time auth.
  - Exact distributed GPU `top_k -> top_p -> min_p` (4-pass 256-bin IEEE-754 float radix across `TP=1/2/4`, 0 spills, rank-invariant tie-break) + exact HF `repetition_penalty` + OpenAI `presence_penalty` / `frequency_penalty` with **zero decode slowdown**.
  - Full `thinking: {type: disabled|enabled|adaptive}`, `reasoning.effort` / `output_config.effort` / `chat_template_kwargs.reasoning_effort`, dynamic `max_model_len - prompt_len` token cap, `prompt_cache_key`, `cache_prompt: false`, Anthropic `cache_control` + `cache_creation/read_input_tokens`, and trailing assistant prefill (`prefix: true`).

## Directory Layout

```text
janght-cuda/
├── janght-rtxpro            # Top-level unified 1x/2x/4x RTX PRO 6000 Blackwell CLI
├── docs/
│   └── RTX_PRO_HANDOFF.md   # Architecture notes for RTX PRO Blackwell sm_120a port
├── engines/
│   ├── ds41j/               # Unified DeepSeek-V4.1-Flash-1214 JANGHT CUDA/C++/Rust engine (RTX PRO + Spark)
│   │   ├── front/           # Rust ds41-serve (OpenAI /v1/chat/completions + /v1/responses, Anthropic, VL, auth)
│   │   └── scripts/janght-rtxpro
│   ├── ergo/                # Ergo-UNCENSORED-JANGHT3.0 4x DGX Spark runtime (DSpark)
│   └── kimi/                # Kimi-K3.1-Pro-CYBER-JANGT 4x DGX Spark runtime (DFlash2)
├── bin/                     # Prebuilt platform binaries (populated on release build)
└── scripts/                 # Cluster discovery & unified launcher scripts
```

## License

MIT License. Includes MIT-licensed HTTP/tokenizer frontend and C ABI components derived from `ds41-fast` (Christopher Owen). See [`LICENSE`](LICENSE).
