# Hy4.1-flash Native Blackwell CUDA Engine (`engines/hy41`)

Clean-room native Blackwell CUDA inference runtime for **Hy4.1-flash NVFP4 & JANG (`JANGH2`, `JANG_4M`)** on **1×, 2×, and 4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)**.

> **Model Credits:**
> - Cyber NVFP4: [`lyber-ai/Hy4.1-Flash-Cyber-NVFP4`](https://huggingface.co/lyber-ai/Hy4.1-Flash-Cyber-NVFP4) (based on `tencent/Hy4.1-flash`)
> - NVFP4: [`lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`](https://huggingface.co/lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4) (based on `tencent/Hy4.1-flash`)
> - JANG Quantized: [`dealignai/Hy4.1-flash-UNCENSORED-JANGH2`](https://huggingface.co/dealignai/Hy4.1-flash-UNCENSORED-JANGH2) (`TP=1`) and [`dealignai/Hy4.1-flash-UNCENSORED-JANG_4M`](https://huggingface.co/dealignai/Hy4.1-flash-UNCENSORED-JANG_4M) (`TP=1/2`)

## Highlights

- **100% Clean-Room Dual-Arch Blackwell Binaries (`sm_120a;sm_121a`):** Zero compiler warnings, zero register spills, **0 odd-UR `LDGSTS`, and 0 local-memory (`STL`/`LDL`) ops across all 300 kernels** (`scripts/audit_blackwell_sass.py`; `600/600` on dual-arch `120a;121a`), stock CUDA 13.0 compatible prebuilt stripped binaries in [`bin/dgx-spark/`](bin/dgx-spark/).
- **Full Hy4.1-flash Architecture (Strictly Non-Lossy):**
  - 42 layers with 4-stream **Super-iHC** (1-kernel fused BF16 cross-sublayer post-expand + pre-reduce + RMSNorm for `M≤16` and 1-CTA 384-thread fused prefill)
  - Hybrid **Gated MLA Attention** (12 Sparse **DSA** layers with 4:1 FP32 Gated **Compressed Indexer** + 30 **SWA-512** layers, learnable attention sinks)
  - Dense Layer 0 + 41 **NVFP4 LatentMoE** layers (`512` routed experts, `top-16`, `1536` latent bottleneck, clamped SwiGLU + shared expert)
  - **Auto RAM-Resident + SSD `io_uring` Engram** conditional memory (`4 × 29.5 GiB` tables at layers `[1, 11, 21, 31]` sharded `1 table/Spark` on `TP=4` -> **100% RAM-resident, 0 SSD reads, monolithic 1-Graph decode**; `2 tables/Spark` on `TP=2` -> 1 RAM-resident + 1 `O_DIRECT` `io_uring` SSD with `6.0 GiB` LRU; `4 tables` on `TP=1` -> `O_DIRECT` `io_uring` SSD with **`6.0 GiB` LRU**) + K-sharded Engram projections
  - **Inline Zero-KV DFly2.1 + SAM Speculative Drafter** (5 dense MLA layers in DP4A `INT4-g32` sharing target DSA KV & sparse indices, `fuse012` MTP fusion, split/TP-sharded rank-128 `logit_correction`, 1-shot Distributed CUDA Graph of the DFly2.1 trunk, `{4,7}` adaptive draft hysteresis + `TP=1` MoE-bandwidth-aware cumulative survival stopping & `K≤7` SAM + `min_match=10` Suffix Automaton with **0-ULP greedy exact parity**)
- **Blackwell Kernel & Distributed Optimizations (Waves 6–7):**
  - **Sub-90 GiB Single-Spark UMA Weight Reclamation (`TP=1`)**: Single-pass `7.0+ GB/s` `O_DIRECT` split loader drops `13.06 GiB` of shadowed BF16 weights right after MXFP8/INT4-g32 quantization -> **`86.88 GiB` total resident weights** and **`18.72 GiB` free UMA** on a single `121.69 GiB` DGX Spark (unlocking **`6.0 GiB` Engram LRU** and `64K` context!)
  - **Block-32 MXFP8 Runtime Weight Shadows + 0-ULP Certified INT8-g32 Target LM Head**: `cuBLASLt` MXFP8 Tensor Core prefill + upfront-loaded shared-`x` 2-rows/warp MXFP8 GEMV decode + dequant-once weight-reusing `M=2..16` MXFP8 GEMM (`8×` fewer FP8->F32 conversions, 0-ULP bit-identical to `M=1`) + exact BF16 certified verification on top candidates (`0-ULP` argmax identical to BF16)
  - **Monolithic 1-Graph (`TP=4`) / 5-Subgraph (`TP=1/2`) CUDA Graphs** for `M=1` AR and `M=2..8` DFly2.1 verify, with 100% exact-FP32 0%-idle 1-pass `M=1` NVFP4 MoE (`384`/`768`/`1536`) and weight-reusing 0%-idle sub-warp verify MoE Down (`SUB_LANES=8/16/32`)
  - **DP-Prefill + Unabsorbed BF16 SWA (`TP=1/2/4`) + 2-CTA/SM 32-Head FP8 FlashMLA + Persistent-W NVFP4 MoE**:
    - Sequence-parallel DP-Prefill on `TP=2/4` (`0` attention AllReduces, SWA boundary shift, `976 B/tok` NVFP4 MoE AllGather, MXFP8 ReduceScatter) overlapped on a high-priority `comm_stream_` with `q_b`, `o_proj`, and shared-expert GEMMs
    - Lossless **Unabsorbed BF16 TC SWA** on **`TP=1`, `TP=2`, AND `TP=4`** (`BM=32, BN=16`, query-major L2-resident grid, `ldmatrix.x4/.x2/.x2.trans`, `exp2f`, `2 CTAs/SM`)
    - Zero-spill **`2 CTAs/SM` 32-Head Sparse DSA FP8 `m16n8k32` FlashMLA** (`47.2 KiB` SMEM via 2-half `kOffSc` VT pipeline, deterministic `-1` tile compaction)
    - **Persistent-SMEM Weight NVFP4 TC MoE Down** (`k_moe_tc_down_persist<3/6>`, 4-`n_tile` L2 swizzle, Blackwell `red.relaxed.gpu.global.add.v4.f32`)
  - **Direct ConnectX-7 RoCEv2 Transport**: Switchless 2-hop 4×200GbE (`800 Gbps`/node) on `TP=4` and dual-rail 400GbE on `TP=2`, with lock-free trailer-poll active-spin proxy
- **Zero-Dependency Production Agent HTTP/1.1 + SSE Server (`hy41_serve`):**
  - OpenAI `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`: `no_think`/`low`/`medium`/`high` + `chat_template_kwargs.enable_thinking`), stateful **`/v1/responses`** (`POST`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `previous_response_id` history stitching, `instructions`, `store`, bounded LRU), `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming, exact `stop_sequence`, `thinking: {type: "disabled"}`), `/health`, `/v1/models`, and automatic multi-turn prefix-cache reuse + `<0.5 ms` exact prompt replay.
  - **Native Zero-Slowdown Vision-Language (`VL`, Wave H5):** Rank-0 `vision.hy41` (~890 MiB BF16, 0 VRAM on worker ranks, auto-packed by `hy41_pack` or `--vision-only`), clean-room 27-layer ViT (`PatchEmbed + bilinear pos_emb`, `k_vis_sdpa_h72`, `rmsnorm_mlp_adapter` 2×2 `perceive` + `image_newline`), exact 3D interleaved M-RoPE (`mrope_section=[12, 10, 10]`), full CUDA-Graphed **DFly2.1+SAM decode after VL prefill (`93.14 tok/s` TP=2 / `54.32 tok/s` TP=1, `0-ULP` EXACT PASS)**, and **0.00% slowdown** to pure-text AR, DFly2.1, Cold Prefill, & Batching! Supports OpenAI `image_url`, Anthropic `image` (`base64`), and Responses `input_image` blocks (disable with `--no-vision`).
  - **Zero-ULP Multi-Slot Continuous Batching (`C=1..16`, Wave H4):** `hy41_serve --max-batch N --batch-ctx C` (defaults to `16` on `TP≥2`, `8` on `TP=1`, auto-clamped safely above 8 GiB keep-free). Solo requests run full DFly2.1+SAM and hand off cleanly at the next verify boundary (`<110 ms` TTFT) when concurrent clients arrive; `C=2..16` runs CUDA-Graphed multi-slot decode with auto Blackwell BF16 Tensor Core `M=9..16` (`205.56 tok/s` pure decode at `B=16`, `158.33 tok/s` live HTTP SSE `C=16`) and non-blocking per-job token pipes.
  - **Multi-Turn Prefix Cache (`--chat-cache-mb N`, Wave H3):** defaults to `4096 MiB` on both **`TP=1` and `TP=2`** (full SWA scatter across ranks!), plus `<0.5 ms` GPU exact prompt replay anchor (`5.8 ms` live 4K HTTP SSE replay).
  - **Compiled JSON Schema FSM + 256-Slot FNV-1a Bitmask LRU** (`response_format` / `text.format` with post-`</think:opensource>` activation), **`O(N)` `SpecialTokenTrie`** (zero BPE quadratic DoS), **Optional Smooth SSE Token Pacer (`HY41_SSE_PACE_MS`, off by default)**, **`io_uring` 15 s poll timeout + `IORING_OP_ASYNC_CANCEL`**, and per-client disconnect / 30 s I/O timeout engine release.

---

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured on **NVIDIA DGX Spark (`GB10`, 48 SMs, 24 MiB L2, 121.69 GiB LPDDR5X UMA, 244.93 GB/s STREAM)** with full Engram active, strictly non-lossy Block-32 MXFP8 + 0-ULP Certified INT8-g32 LM Head, and dual-arch `sm_120a;sm_121a` release binaries (`hy41_bench --all --max-tokens 128`, default `K=7, conf=0.55`):

| Metric | **4× DGX Spark (`TP=4`)** | **2× DGX Spark (`TP=2`)** | **1× DGX Spark (`TP=1`)** |
|---|---:|---:|---:|
| **Resident Weights / Rank** | `24.87` + `8.90 GiB` (`3.56 s` load) | `47.41` + `10.47 GiB` (`6.62 s` load) | **`86.88 GiB`** (`79.42` + `7.46 GiB`, `13.06 GiB` reclaimed) |
| **Free UMA Memory / Rank (64K MaxCtx)** | `46.10 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* | `20.60 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* | **`18.72 / 121.69 GiB`** *(incl. 6.0 GiB Engram LRU)* |
| **Engram Ownership (`L1, L11, L21, L31`)** | `[0, 1, 2, 3]` (**100% RAM**, 0 SSD reads, **1-Graph**) | `[0, 1, 0, 1]` (1 RAM + 1 SSD `io_uring`, 6 GiB LRU) | `[-1, -1, -1, -1]` (4 SSD `io_uring`, **6 GiB LRU**) |
| **Pure Single-Stream AR (`M=1`)** | **`57.26 – 58.18 tok/s`** | **`36.71 – 37.31 tok/s`** | **`21.50 – 21.93 tok/s`** |
| **DFly2.1 Speculative Prose** *(0-ULP Exact)* | **`82.76 tok/s`** (`accept=2.21`) | **`53.73 tok/s`** (`accept=2.31`) | **`30.11 tok/s`** (`accept=2.17`) |
| **DFly2.1 Speculative Code** *(0-ULP Exact)* | **`100.68 tok/s`** (`accept=3.05`) | **`62.88 tok/s`** (`accept=3.05`) | **`33.94 tok/s`** (`accept=2.84`) |
| **DFly2.1 + SAM Struct / Edit** *(0-ULP Exact)* | **`160.54 tok/s`** (`accept=6.68`) | **`87.92 tok/s`** (`accept=6.35`) | **`36.07 tok/s`** (`accept=3.66`) |
| **0-ULP Greedy Parity (Prose / Code / Struct)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill — `4K`** | **`7,630.7 tok/s`** (`TTFT 0.54 s`) | **`4,283.2 tok/s`** (`TTFT 0.96 s`) | **`2,217.5 tok/s`** (`TTFT 1.85 s`) |
| **Cold Raw Prefill — `8K`** | **`8,199.6 tok/s`** (`TTFT 1.00 s`) | **`4,546.2 tok/s`** (`TTFT 1.80 s`) | **`2,351.7 tok/s`** (`TTFT 3.48 s`) |
| **Cold Raw Prefill — `16K`** | **`8,158.6 tok/s`** (`TTFT 2.01 s`) | **`4,516.0 tok/s`** (`TTFT 3.63 s`) | **`2,351.4 tok/s`** (`TTFT 6.97 s`) |
| **Cold Raw Prefill — `32K`** | **`8,026.8 tok/s`** (`TTFT 4.08 s`) | **`4,453.9 tok/s`** (`TTFT 7.36 s`) | **`2,298.0 tok/s`** (`TTFT 14.26 s`) |
| **Exact Prefix-Cache Replay TTFT (`4K / 8K / 16K / 32K`)** | **`0.037 / 0.038 / 0.040 / 0.047 s`** | **`0.056 / 0.057 / 0.058 / 0.065 s`** | **`0.097 / 0.098 / 0.099 / 0.107 s`** |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** · Prefill **`8,295.4 tok/s`** (`3.81 s`) · Decode **`105.63 tok/s`** | **PASS** · Prefill **`4,570.2 tok/s`** (`6.92 s`) · Decode **`46.30 tok/s`** | **PASS** · Prefill **`2,427.4 tok/s`** (`13.02 s`) · Decode **`26.28 tok/s`** |
| **Active-Load GPU SM Clock / Temp / Power** | `2,470–2,502 MHz` · `54–69 °C` · `32–72 W` (`96%`) | `2,444–2,502 MHz` · `59–73 °C` · `35–77 W` (`96%`) | `2,431–2,496 MHz` · `63–80 °C` · `36–82 W` (`96%`) |
| **Live `hy41_serve` HTTP + SSE E2E** | **PASS** (`/health`, `/v1/models`, non-stream + multi-turn SSE) | **PASS** (`/health`, streaming SSE) | **PASS** (`/health`, `/v1/models`, non-stream + multi-turn SSE) |

### `lyber-ai/Hy4.1-Flash-Cyber-NVFP4` (`1×` & `2×` DGX Spark, Waves H1–H5)

Measured unprofiled on **NVIDIA DGX Spark (`GB10`, `sm_121a`, CUDA 13.5 / `libcublasLt 13.11`, `2405–2522 MHz`, `46–70 °C`)** with all 4 Engram tables (`[0, 1, 0, 1]` 1 RAM + 1 SSD `io_uring` 10 GiB chunked zero-malloc LRU on `TP=2`, 4 SSD `io_uring` 6 GiB LRU on `TP=1`), Partial-RAM `3-Sub` CUDA Graphs (`L0..L20` unbroken on `TP=2`), Monolithic 1-Shot Full-DFly2 CUDA Graph + exact Cauchy-Schwarz pruned `lc_out` + cumulative survival stopping + zero-sync 12-CTA batched `rollback_verify`, auto Blackwell BF16 Tensor Core `M=9..16`, `<0.5 ms` Exact Replay + `TP=2` multi-turn prefix cache, `C=1..16` Continuous Batching with solo-to-batch handoff, **Native Rank-0 27L ViT + 3D M-RoPE VL (`vision.hy41`, 0.00% text slowdown)**, **0/0 Blackwell SASS PASS (`300/300` `sm_121a` & `600/600` stock CUDA 13.0 dual-arch `sm_120a;sm_121a`)**, and **0-ULP exact greedy parity**:

| Metric | **2× DGX Spark (`TP=2`)** | **1× DGX Spark (`TP=1`)** |
|---|---:|---:|
| **Resident Weights / Rank** | **`50.13 GiB`** (`6.97–7.06 s` load, `6.92 GiB` BF16 reclaimed) | **`86.63 GiB`** (`12.82–13.13 s` load, `13.06 GiB` BF16 reclaimed) |
| **Free UMA Memory / Rank (w/ `vision.hy41`)** | **`25.58 GiB`** (64K ctx) · **`21.68 GiB`** (+`16×16K` BatchPool) | **`18.04 GiB`** (32K ctx, incl. 6.0 GiB Engram LRU) |
| **CUDA Graph Split** | **Partial-RAM `3-Sub`** (`L0..L20` unbroken) + **1-Shot Monolithic DFly2** | `5-Sub` + **1-Shot Monolithic DFly2** |
| **Pure Single-Stream AR (`T=0.0` / `T=0.9`)** | **`38.30 – 38.79`** / **`36.85 tok/s`** | **`22.41`** / **`21.49 tok/s`** |
| **DFly2.1 Speculative Prose (`T=0.0` / `T=0.9`)** | **`52.72 – 53.29`** / **`49.57 tok/s`** (`acc=2.22`) | **`31.09`** / **`29.06 tok/s`** (`acc=2.19`) |
| **DFly2.1 Speculative Code (`T=0.0` / `T=0.9`)** | **`53.95 – 54.56`** / **`53.76 tok/s`** (`acc=2.37`) | **`32.92`** / **`32.80 tok/s`** (`acc=2.35 / 2.70`) |
| **DFly2.1 + SAM Struct / Edit (`T=0.0` / `T=0.9`)** | **`114.66 – 120.12`** / **`98.84 tok/s`** (`acc=9.56`) | **`56.73`** / **`55.13 tok/s`** (`acc=6.40 / 6.74`) |
| **0-ULP Greedy Parity (Prose / Code / Struct / VL)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill (`4K / 8K / 16K / 32K`)** | **`4,924.7 / 5,428.2 / 5,409.3 / 5,375.8 tok/s`** | **`2,692 / 2,864 / 2,846 / 2,786 tok/s`** |
| **Exact Prompt Replay TTFT (`4K–32K` Engine / Live SSE)** | **`<0.5 ms`** (`0.000 s`) / **`5.8 ms`** (4K live SSE) | **`<0.5 ms`** (`0.000 s`) / **`6.4 ms`** (4K live SSE) |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** · Prefill **`5,465.2 tok/s`** (`5.77 s`) · Decode **`72.04 – 74.07 tok/s`** | **PASS** · Prefill **`2,844 tok/s`** · Decode **`43.17 tok/s`** |
| **Continuous Batching Pure Decode (`B=4 / 8 / 16`)** | **`88.46 / 119.28 / 205.56 tok/s`** (`B=8` mixed sparse `104.87`, `0-ULP` PASS) | **`50.77 / 66.22 tok/s`** (`B=4/8`, `0-ULP` PASS) |
| **Live HTTP/1.1 + SSE Batching (`C=1 / 4 / 8 / 16`)** | **`51.88 / 82.98 / 110.50 / 158.33 tok/s`** (Handoff `109 ms`, `0` leaks) | **`29.04 / 47.71 / 62.57 tok/s`** (`C=1/4/8`, Handoff `223 ms`, `0` leaks) |
| **Native Vision-Language (`512×384`, 204 vis toks)** | **AR `38.29`** · **DFly2.1 `93.14 tok/s`** (`acc=6.33`, **`297 ms` TTFT**, `0-ULP` PASS) | **AR `21.94`** · **DFly2.1 `54.32 tok/s`** (`acc=6.33`, **`442 ms` TTFT**, `0-ULP` PASS) |
| **Live HTTP VL (`/chat`, `/messages`, `/responses` + Mixed `C=5`)** | **ALL PASS** (`298.5 ms` SSE TTFT, exact OCR & shapes, `0` cross-talk) | **PASS** |

### JANG Quantized Models (`dealignai/Hy4.1-flash-UNCENSORED-JANGH2` & `JANG_4M`, `1× / 2×` DGX Spark)

Measured unprofiled on **NVIDIA DGX Spark (`GB10`, `sm_121a`, CUDA 13.5 / `libcublasLt 13.11`)** with all 4 Engram tables (`119 GiB`: `1 RAM + 3 SSD io_uring 10 GiB LRU` on `1× JANGH2`, `4 SSD io_uring 4 GiB LRU` on `1× JANG_4M`, `[0, 1, 0, 1]` `1 RAM + 1 SSD io_uring 10 GiB LRU` on `2× JANG_4M`), GB10 UMA fast-page placement (`HY41_FAST_PAGES=1` covering both `d_arena_` and `d_shadow_`), 2-stage double-buffered SMEM ping-pong + Blackwell `red.relaxed.gpu.global.add.v4.f32` JANG prefill MoE, bank-free transposed `float4` SMEM + vectorized 16-weight/step 2-bit/3-bit JANGH decode (incl. PR `#216`), zero-memset deterministic `M ≤ 2048` JANG MoE combine, long-context DSA CUDA Graphs, **0 warnings, 0 spills, 0 odd-UR `LDGSTS`, 0 local-mem ops across all 241 kernels**, `50/50` Python tests PASS, and **0-ULP exact parity (`diff=-1`)**:

| Metric | **1× Spark (`TP=1`)** `JANGH2` | **1× Spark (`TP=1`)** `JANG_4M` | **2× Spark (`TP=2`)** `JANG_4M` |
|---|---:|---:|---:|
| **Resident Weights / Rank** | **`44.38 GiB`** (`7.23 s` load, `13.06 GiB` reclaimed, `28.64 GiB` free UMA) | **`89.41 GiB`** (`13.57 s` load, `13.06 GiB` reclaimed, `14.03 GiB` free UMA) | **`52.22 GiB / rank`** (`6.99 s` load, `6.92 GiB/rank` reclaimed, `24.39 GiB` free UMA) |
| **Pure Single-Stream AR (`M=1`)** | **`24.91 tok/s`** | **`21.18 tok/s`** | **`36.06 tok/s`** |
| **DFly2.1 Prose / Code / Struct** *(0-ULP Exact)* | **`36.40 / 37.28 / 62.36 tok/s`** (`acc=2.25/2.35/5.33`) | **`29.47 / 28.48 / 48.61 tok/s`** (`acc=2.25/2.19/5.33`) | **`49.48 / 46.73 / 95.61 tok/s`** (`acc=2.29/2.19/8.53`) |
| **0-ULP Greedy Parity (Prose / Code / Struct)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill (`4K / 8K / 16K / 32K`)** | **`2,215.4 / 2,280.6 / 2,256.4 / 2,209.2 tok/s`** | **`1,581.8 / 1,727.8 / 1,731.9 / 1,705.7 tok/s`** | **`2,944.0 / 3,221.7 / 3,207.1 / 3,169.8 tok/s`** |
| **Exact Prefix Replay TTFT (`4K / 8K / 16K / 32K`)** | **`0.080 / 0.082 / 0.083 / 0.089 s`** | **`0.097 / 0.098 / 0.099 / 0.108 s`** | **`0.059 / 0.059 / 0.061 / 0.067 s`** |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** (`2,236.7 tok/s` prefill · **`47.92 tok/s`** decode) | **PASS** (`1,773.5 tok/s` prefill · **`39.85 tok/s`** decode) | **PASS** (`3,208.6 tok/s` prefill · **`66.34 tok/s`** decode) |
| **Active-Load GPU SM Clock / Temp** | `2,406 avg / 2,522 peak MHz` · `79 °C` | `2,430 avg / 2,528 peak MHz` · `79 °C` | `2,407 avg / 2,548 peak MHz` · `75 °C` |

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

# Pack for 1x DGX Spark (TP=1: 92.48 GiB pack -> 86.88 GiB resident in RAM after shadow reclamation!)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp1 \
  --engram-dir ~/models/hy41_engram \
  --tp 1
```

Distribute `rank{r}.hy41` to each Spark (plus `tokenizer.json` on Rank 0), and place 1 Engram table per Spark for `TP=4` (`rk1: L1`, `rk2: L11`, `rk3: L21`, `rk4: L31`), 2 tables per Spark for `TP=2` (`rk1: L1,L21`, `rk2: L11,L31`), or all 4 tables locally for `TP=1` — ownership is automatically negotiated at startup.

### 2. Start OpenAI + Anthropic HTTP/SSE Server

```bash
# 1x DGX Spark (TP=1, single node, 86.88 GiB weights + 18.7 GiB free UMA!)
./engines/hy41/scripts/hy41spark start \
  --tp 1 \
  --pack ~/models/hy41_tp1 \
  --engram-dir ~/models/hy41_engram \
  --port 8000

# 4x DGX Spark (TP=4)
./engines/hy41/scripts/hy41spark start \
  --tp 4 \
  --pack ~/models/hy41_tp4 \
  --engram-dir ~/models/hy41_engram \
  --hosts rk1,rk2,rk3,rk4 \
  --peers 10.10.100.1,10.10.100.2,10.10.100.3,10.10.100.4 \
  --port 8000

# 2x DGX Spark (TP=2)
./engines/hy41/scripts/hy41spark start \
  --tp 2 \
  --pack ~/models/hy41_tp2 \
  --engram-dir ~/models/hy41_engram \
  --hosts rk1,rk2 \
  --peers 10.10.100.1,10.10.100.2 \
  --port 8000
```

### 3. Benchmark & Stop

```bash
# Full verification suite (AR, DFly2.1, 0-ULP parity, 4K-32K Cold Prefill & Replay, 32K NIAH)
./engines/hy41/scripts/hy41spark bench \
  --tp 4 --pack ~/models/hy41_tp4 --engram-dir ~/models/hy41_engram --all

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

---

## Community Contributors

- **[@Blackwellboy](https://github.com/Blackwellboy)** — PRs `#68, #78, #80, #81, #83, #96, #97, #100, #103, #105, #107, #112, #118, #172–#176, #186–#188, #202, #204, #209, #210, #215, #216, #232`: exact `temperature > 0` speculative residual redraw, >512-token SWA multi-row ring fix, `--max-seq` prompt limit guard, full JSON parser, SWA overwritten-prefix reuse guard, thinking/finish-reason/UTF-8/BPE/`--host localhost` hardening, sparse attention barrier, atomic pack headers, launcher switches, disconnected/stalled client engine release, multi-chunk prefill cancellation (#209), half-closed streaming disconnect probe (#210), 746 MiB `d_pair_out` reclamation on NVFP4 packs (#215), 16-weight/step vectorized 3-bit JANGH decode (#216), deterministic long-prefill MoE & DSA (#204), exact BPE/tool-history/sampled-SAM fixes (#186–#188), and full tool calling across Chat/Responses/Messages (`tools`, `tool_choice`, `parallel_tool_calls`, #232).
