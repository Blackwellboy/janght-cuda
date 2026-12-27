# Ling-3.3-flash Native Blackwell CUDA Engine (`engines/ling33`)

Clean-room native Blackwell CUDA inference runtime for **Ling-3.3-flash JANGT / JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8` + `Q8` LM Head + `DSpark` speculative drafter) on **1× and 2× NVIDIA DGX Spark (`GB10`, `sm_121a`)**.

> **Model Credits:**
> - Quantized checkpoints: [`dealignai/Ling-3.3-flash-UNCENSORED-JANGT1.5`](https://huggingface.co/dealignai/Ling-3.3-flash-UNCENSORED-JANGT1.5) (`TP=1`) and [`dealignai/Ling-3.3-flash-UNCENSORED-JANGHT3.0`](https://huggingface.co/dealignai/Ling-3.3-flash-UNCENSORED-JANGHT3.0) (`TP=2`)
> - Base model & clean DSpark drafter: [`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash) and [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (`draft_model.safetensors`)

## Highlights

- **Strictly Lossless Blackwell Binaries (`sm_121a`):** Zero compiler warnings, zero register spills, **0 odd-UR `LDGSTS`, and 0 local-memory (`STL`/`LDL`) ops across all 162 kernels** (`scripts/audit_blackwell_sass.py`), **exact `delta=0.000000` NLL**, and **0-ULP greedy parity (`AR == DSpark+SAM`, `mismatch=0`)**.
- **Full 72-Layer Hybrid Architecture (`63 KDA + 9 CSA-MLA`, `4 Dense + 68 MoE`):**
  - **KDA (Key-Driven Linear Attention, 63 layers):** Fused `conv1d (k=4, SiLU)` directly inside the `g_mid`-shifted 100% BF16 Tensor Core WY/UT chunked prefill kernel (`k_kda_wy_stage1` with compile-time unrolled register state -> 19.1 KiB SMEM, 4 CTAs/SM, 0 local-mem ops) + 4×32-col V-tiled `k_kda_tc_recurrence` + Zero-Journal speculative verify backup (`-1.32 GiB` VRAM, exact `O(retained)` replay).
  - **CSA-MLA (Compressed Sparse Attention MLA, 9 layers):** 16-warp 512-thread XOR-swizzled `ldmatrix.x4` + `ldmatrix.x2.trans` FlashMLA prefill (`k_flash_mla_prefill_tc`) + 2-token paired 64-Q-row dense causal FlashMLA (`k_flash_mla_prefill_tc64<true>`, halving dense KV L2 traffic on `TP=2`), exact radix-pass deterministic top-512 block selector (`k_csa_select_topk512`), and 6-slot MLA rollback journal.
  - **JANGT / JANGH MoE (`256` routed experts, `top-8`, `1.0b–3.0b` JANGT + `2b/3b/4b` JANGH):**
    - Decode/Verify (`M=1..16`): compile-time rate-specialized `warp_dot_jangt_row_nb` + warp-shuffle register FP32 LUT `warp_dot_jangh_row_nb`, `NB=2` weight-reusing gate/up, 128-row/CTA down, and zero-memset deterministic combine (`k_lmoe_det_sum`).
    - Cold Prefill (`M > 16`): fused Gate+Up FP8 prep (`k_lmoe_pf_prep_gu_jangt_fp8`), 5-warp 100%-efficiency `K=640` prep (`k_lmoe_pf_prep_jangt_fp8<160, 640>`), register-ALU JANGT decode (no SMEM LUT bank conflicts) + 4-reg `__byte_perm` JANGH FP8 LUT, adaptive `BM={64, 128}` software-pipelined Blackwell FP8 Tensor Core GEMMs, L2-pinned `N_GRP=8` tile ordering, and fixed-step integer-grid deterministic `atomicAdd` (`k_lmoe_pair_bounds` + `k_lmoe_sum_steps`) so repeated long prompts are 100% deterministic.
  - **DSpark + SAM Speculative Decoding:** 3-layer MLA + 128E top-4 MoE drafter (`sample_from_anchor`, `K=5`), fused `input_norm`/`final_norm` into `allreduce_residual_norm_bf16`, zero-sync GPU-direct 8-byte inline RDMA argmax (`ring_argmax_reduce_pair_gpu`), and deterministic newest-word Suffix Automaton (`skeleton_sam_match`) requiring zero per-step TP broadcast.
  - **Direct Dual-Rail ConnectX-7 RoCEv2 (`TP=2`) & Single-Graph Dynamic-Slot CUDA Graphs:** Dedicated `comm_stream_` 2-stream overlapped 8-chunk prefill AllReduce (`17.3 GB/s` end-to-end), single-shot `SmallStepMsg` RDMA control mailbox (96 B inline tokens), checksummed RDMA `exchange_small`, `CommRingCtrl` GPU dynamic slot selection (`dev_seq & 3` -> 1 single CUDA Graph per `M=1..6` across all 4 ring slots), and `poll(POLLRDHUP)` peer-loss fail-fast.
- **Zero-Dependency Production Agent HTTP/1.1 + SSE Server (`ling33_serve`):**
  - OpenAI `/v1/chat/completions` (streaming & non-streaming, `stream_options.include_usage`, `<think>` + `<tool_call>` parsing, `chat_template_kwargs.enable_thinking`, `generation_config.json` defaults, full context utilization), stateful **`/v1/responses`** (`POST`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `previous_response_id`, `instructions`, `store`), Anthropic `/v1/messages` (streaming & non-streaming, exact `stop_sequence`, `thinking: {type: "disabled"}`), `/v1/completions` (string, list, and token-ID prompts + `echo`), `/health`, `/v1/models`, compiled **JSON Schema FSM + 256-slot FNV-1a Bitmask LRU**, UMA `/proc/meminfo` `MemAvailable` multi-turn prefix checkpointing across `TP=1/2`, chunked transfer decoding, 30 s client socket timeouts, and an optional SSE token pacer (`--sse-pace-ms`, off by default).

---

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured unprofiled on **NVIDIA DGX Spark (`GB10`, 48 SMs, 24 MiB L2, 121.69 GiB LPDDR5X UMA)** with dual-rail ConnectX-7 200GbE RoCEv2 on `TP=2`, **0 compiler warnings, 0 spills, 0 odd-UR `LDGSTS`, 0 local-mem ops**, exact `delta=0.000000` NLL, and **0-ULP greedy parity (`AR == DSpark+SAM`, `mismatch=0`)**:

| Metric | **1× DGX Spark (`TP=1`)** `JANGT1.5` | **2× DGX Spark (`TP=2`)** `JANGHT3.0` |
|---|---:|---:|
| **Pack Size / Rank** | `82.6 GiB` (UMA direct load) | `102.29 GiB / rank` (`37.6–39.3 s` load) |
| **Exact NLL (`chunked` vs `m1_step`)** | `3.295518` vs `3.295518` (**`Δ = 0.000000`**) | `2.700438` vs `2.700438` (**`Δ = 0.000000`**) |
| **0-ULP Greedy Parity (`AR == DSpark`)** | **EXACT PASS (`mismatch=0`)** | **EXACT PASS (`mismatch=0`)** |
| **Pure Single-Stream AR (`M=1`, CUDA Graphs)** | **`10.93 tok/s`** | **`18.24 tok/s`** |
| **DSpark+SAM Prose** *(0-ULP Exact)* | **`16.87 – 18.59 tok/s`** (`1.55–1.71×`) | **`31.14 – 33.17 tok/s`** (`1.71–2.00×`, `acc=2.57–2.78`) |
| **DSpark+SAM Easy Code** *(0-ULP Exact)* | **`21.01 – 21.58 tok/s`** (`1.93–1.99×`) | **`38.76 – 41.96 tok/s`** (`2.13–2.31×`, `acc=3.56–3.94`) |
| **DSpark+SAM Long-Context Decode** | **`29.98 tok/s`** (`2.76×`) | **`42.22 – 52.38 tok/s`** |
| **Sustained Multi-Turn Agentic (`T1 → T4`)** | **`27.26 → 30.75 → 31.60 tok/s`** (`acc=5.20`) | **`21.97 → 27.50 → 53.62 → 48.29 tok/s`** (`acc=5.05`, `ttft=214.7 ms`) |
| **Cold Raw Prefill — `4K / 8K / 16K / 32K`** | **`799.0 tok/s`** sustained @ `32,739` tok | **`1,649.0 / 1,696.3 / 1,717.2 / 1,702.9 tok/s`** (`2.48 / 4.83 / 9.54 / 19.24 s`) |
| **Warm Prefix Replay TTFT** | **`272 ms`** (`4K`) | **`161.3 ms`** (`16K`, `59.1×`) · **`222.0 ms`** (`32K`, `86.7×`) |
| **32K NIAH Recall (`RUBY-FALCON-94217`)** | **PASS** (`32,739` tok, `799.0 tok/s`) | **PASS** (`30,079` tok via live HTTP `/v1/chat/completions`, `1,608.5 tok/s` E2E) |
| **Live `ling33_serve` Production Agent APIs** | **PASS** (Chat SSE, Responses, Anthropic, JSON FSM) | **PASS** (Chat SSE **`33.80 tok/s`**, Tools+`T=0.7`, JSON FSM, Responses CRUD, Anthropic, Completions) |
| **Active-Load GPU SM Clock / Temp** | `~2,400 MHz` · `~60 °C` | **`2,405–2,411 MHz`** · **`60–62 °C`** (both Sparks) |

> **Drafter integrity note:** The bundled `dspark/dspark.safetensors` inside the `dealignai/Ling-3.3-flash-UNCENSORED-{JANGT1.5,JANGHT3.0}` repositories contained zero-filled norm holes; `ling33_pack` automatically detects norm corruption and supports packing or atomically patching (`--replace-dspark`) the clean upstream [`inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark).

---

## Quickstart

### 1. Build From Source (`sm_121a`)

```bash
cd engines/ling33
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2. Pack Model & Clean Upstream DSpark Drafter

```bash
# 1x DGX Spark (TP=1, JANGT1.5)
./build/ling33_pack \
  --model ~/models/Ling-3.3-flash-UNCENSORED-JANGT1.5 \
  --dspark ~/models/Ling-3.3-flash-dspark/draft_model.safetensors \
  --out ~/packs/ling33_jangt15_tp1 --tp 1

# 2x DGX Spark (TP=2, JANGHT3.0)
./build/ling33_pack \
  --model ~/models/Ling-3.3-flash-UNCENSORED-JANGHT3.0 \
  --dspark ~/models/Ling-3.3-flash-dspark/draft_model.safetensors \
  --out ~/packs/ling33_janght30_tp2 --tp 2

# Or atomically replace/upgrade only the DSpark tail in an existing pack:
./build/ling33_pack --replace-dspark ~/models/Ling-3.3-flash-dspark/draft_model.safetensors \
  --out ~/packs/ling33_janght30_tp2 --tp 2
```

### 3. Serve (`1×` or `2×` DGX Spark)

```bash
# 1x DGX Spark
./build/ling33_serve --pack ~/packs/ling33_jangt15_tp1 --tp 1 --host 127.0.0.1 --port 8080

# 2x DGX Spark (Rank 1 worker on peer Spark, Rank 0 server on head Spark)
# Peer Spark (rank 1):
./build/ling33_worker --pack ~/packs/ling33_janght30_tp2 --peer 10.10.4.1 --port 29833 --ib-devs rocep1s0f1,roceP2p1s0f1 --max-ctx 36864
# Head Spark (rank 0):
./build/ling33_serve  --pack ~/packs/ling33_janght30_tp2 --tp 2 --comm-port 29833 --ib-devs rocep1s0f0,roceP2p1s0f0 --max-ctx 36864 --host 0.0.0.0 --port 8080
```

### 4. Benchmark & Verify

```bash
./build/ling33_bench --pack ~/packs/ling33_janght30_tp2 --tp 2 --port 29833 \
  --ib-devs rocep1s0f0,roceP2p1s0f0 --max-ctx 36864 --nll --prefill-len 4096 --multiturn --draft-k 5 --max-tokens 128
```

---

## Community Contributors

- **[@Blackwellboy](https://github.com/Blackwellboy)** — PRs `#190–#195, #200, #203, #211–#213, #217–#225, #227, #230, #235–#239`: whole-UTF-8/exact-stop streaming (#190), exact BPE split rules (#191), tool calls on all 3 chat routes (#192), atomic pack publishing (#193), launcher PID ownership & safe pre-restart validation (#194, #200, #213), missing-tensor pack guard (#195), 2-Spark startup sync (#203), EOS-at-limit `finish_reason` (#211), chunked HTTP request body decoding (#212), `generation_config.json` request defaults (#217), UMA `/proc/meminfo` `MemAvailable` multi-turn prefix checkpoints (#218), exact deterministic CSA top-512 & fixed-step MoE long prefill (#219), `POLLRDHUP` peer-loss fail-fast (#220), stalled-client 30 s socket timeouts (#221), `/v1/completions` list/ID prompts (#222), cut-off tool calls returned as text (#223), FP16 rounding carry fix in `ling33_pack` (#224), crash-safe atomic `--replace-dspark` with `flock` & corruption checks (#225), `skeleton_sam_match` newest-word copy fix (+6.7% file copying, #227), full-context utilization / over-context prompt rejection (#230), `--conf-stop` sampled draft broadcast (#235), rail-failure link consensus & 0-rail graph guard (#236), drafter SWA-2048 ring race fix & checkpoint save/restore (#237), sampled SAM suffix copying + drafter `top_k` (`33.6 → 45.2 tok/s` on 2× Spark, #238), and long system-prompt checkpointing (`3.76 s → 0.17 s`) + repeated greedy prompt logit reuse (`1.32 s → 0.01 s`, #239).
