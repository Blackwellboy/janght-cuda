# Temporary Handoff: RTX PRO Blackwell (`sm_120a`) JANGHT CUDA Runtime

> **Status:** Temporary engineering handoff for adding **1× RTX PRO (`JANGHT1.4`)**, **2× RTX PRO (`JANGHT3.0`)**, and **4× RTX PRO (`JANGHT3.0` + Ergo/Kimi)** support to `jjang-ai/janght-cuda`.
> Delete or archive this file once RTX PRO support is merged and live-verified on hardware.

---

## 1. Goal & Target Configurations

This repository (`jjang-ai/janght-cuda`) houses the unified CUDA/Blackwell JANGHT inference stack across both **NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **NVIDIA RTX PRO Blackwell Workstation/Server (`GB202`, `sm_120a`, 96 GB GDDR7 per GPU)**.

The DGX Spark runtime (`engines/ds41j/`, `engines/ergo/`, `engines/kimi/`) is the reference implementation. Your task is to extend `engines/ds41j/` (and add an RTX PRO launcher, e.g. `./janght-rtxpro` or unified hardware target flag) to deliver peak-speed native execution on:

| Target | Model | TP | Weights / GPU | Free VRAM / GPU (96 GB) | Engram (203 GB) |
|---|---|---:|---:|---:|---|
| **1× RTX PRO 6000** | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `TP=1` | ~94.55 GiB? *(see §2 VRAM budget!)* | Tight — see §2 | Host RAM or NVMe `io_uring` |
| **2× RTX PRO 6000** | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `TP=2` | ~98.4 GiB/rank *(see §2 VRAM budget!)* | Tight — see §2 | Host RAM or NVMe `io_uring` |
| **4× RTX PRO 6000** | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `TP=4` | **~49.5 GiB/rank** | **~46 GiB free/GPU!** | Host RAM or NVMe `io_uring` |
| **4× RTX PRO 6000** | `dealignai/Ergo-UNCENSORED-JANGHT3.0` / `Kimi-K3.1-Pro-CYBER-JANGT` | `TP=4` | Fits comfortably | Ample | N/A |

---

## 2. Critical Hardware Differences: DGX Spark (`sm_121a`) vs RTX PRO 6000 (`sm_120a`)

### 2.1 Memory Capacity & VRAM Budget Alert (READ FIRST!)
RTX PRO 6000 Blackwell has **96 GB (89.4 GiB usable after ECC/context) GDDR7 @ ~1,792 GB/s** per GPU — **6.6× higher memory bandwidth** than DGX Spark's 273 GB/s LPDDR5X UMA, but **smaller per-GPU memory than Spark's 128 GB UMA**!

Check the exact packed footprint we measured on real `ds41j` packs:
- **`JANGHT1.4` (`TP=1`)**: `rank0.ds41j` = **`94.55 GiB`** (includes 1.3 GiB Vision ViT + ~1.5 GiB DSpark + ~0.5 GiB MXFP8 pre-swizzled scales + ~0.9 GiB 1M KV pool + scratch).
  - **1× RTX PRO (96 GB = ~89.4 GiB usable VRAM)** is ~5–7 GiB over pure-VRAM fit if every tensor sits in GDDR7 simultaneously!
  - **Clean RTX PRO `TP=1` / `TP=2` VRAM fit strategies** (pick/support cleanly without refusing to load):
    1. **Pin cold / low-BW tensors in pinned Host RAM (PCIe Gen5 x16 = 64 GB/s) or on-demand stage:**
       - `VisionWeights` (~1.2 GiB): only needed during image encoding — keep in pinned host memory or load/evict on demand, freeing ~1.2 GiB VRAM immediately.
       - `embed` (`affine6`: 515 MiB on 1.4, `affine8`: 680 MiB on 3.0): lookup-only (`M` rows/step = 5 KiB–100 KiB!) — zero perf loss living in pinned host memory (`cudaHostAllocMapped`)!
       - `hc_attn/hc_ffn` `fn` weights (`80 × [24, 20480] × 4B` = **157 MiB**) or `engram_wkv` (`2 × [25600, 6144] × 1B` = **314 MiB**, only touched on layers 1 & 14) or `dspark` weights (~1.5 GiB, optional when `--no-dspark` or paged).
       - **Cold MoE expert placement (for `1× JANGHT1.4` & `2× JANGHT3.0`):** Notice `rank0.ds41j` on `JANGHT3.0 TP=2` is **`98.44 GiB`** (~9–10 GiB over 96 GB VRAM). With PCIe Gen5 x16 (`~56 GB/s` sustained DMA), putting the ~10–12 GiB overflow (e.g., `embed` + `Vision` + selected cold expert slices or an LRU host-pinned expert backing buffer, OR `cudaMallocManaged` with `cudaMemAdviseSetPreferredLocation` for the small overflow tail) keeps >90% of weights in 1.8 TB/s GDDR7!
       - **Even better:** Check exact usable VRAM on target RTX PRO 6000 (`97,887 MiB` = `95.59 GiB` on 96 GB non-ECC/standard Workstation Edition vs ECC Server Edition!). On Workstation Edition (`95.6 GiB` VRAM!), moving just `Vision` (1.2 GiB) + `embed` (0.5 GiB) + `engram_wkv` (0.3 GiB) + skipping redundant raw MXFP8 scales where swizzled scales suffice (~0.6 GiB) makes **`1× JANGHT1.4` fit 100% resident in 96 GB GDDR7**!
       - For **`2× JANGHT3.0` (`98.44 GiB/rank` raw)**: moving `Vision` + `embed` + `engram_wkv` + `dspark` (or `~6–8 GiB` of layer-0..N `exp_down` / cold experts in zero-copy pinned host RAM with async double-buffered DMA prefetch from `layer L` while `layer L-1` computes!) lets `2× RTX PRO` run `JANGHT3.0` at nearly full GDDR7 speed!
       - For **`4× JANGHT3.0` (`TP=4`)**: each rank holds only **`~49.5 GiB`** — fits **100% in GDDR7 with ~45 GiB VRAM spare per GPU** (huge concurrent batch + multi-slot 1M prefix cache!).

### 2.2 Compute Architecture: `sm_120a` vs `sm_121a`
- **CMake target**: Add `CMAKE_CUDA_ARCHITECTURES` / `-gencode arch=compute_120a,code=sm_120a` (keep `sm_121a` for DGX Spark, or build fatbin `sm_120a;sm_121a`!).
- **Both `sm_120a` (RTX PRO Blackwell) and `sm_121a` (GB10)** share the exact same Blackwell ISA:
  - `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (used in `ds41j_attn_csa2.cu`)
  - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (used in `ds41j_janght_moe.cu`)
  - cuBLASLt block-scaled `MXFP8` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`) with `128×4` swizzled scales (used in `ds41j_mxfp8.cu`)
- **SM Count & Tuning Difference**:
  - GB10 (`sm_121a`): `48 SMs`, `273 GB/s` LPDDR5X (`~48–96` CTAs saturate DRAM).
  - RTX PRO 6000 (`sm_120a`): **`188 SMs`**, **`1,792 GB/s` GDDR7**!
  - **Actionable kernel tuning for 188 SMs**:
    - Any decode kernel launching `< 188` CTAs will under-utilize RTX PRO! Specifically check:
      - `k_mxfp8_gemv_*` (`src/kernels/ds41j_mxfp8.cu`): split-K or finer N-tiling (`1–2 rows/warp`) when `N` is small (`wkv N=512`, `wq_a N=1280`, `wo_b N=5120`) so grid ≥ 188–376 CTAs.
      - `k_mhc_pre_and_norm` (`src/kernels/ds41j_mxfp8.cu`): MUST parallelize across K / rows (not 1 CTA per token!) so all 188 SMs read `[24, 20480]`.
      - `k_jangt_moe_decode` / `k_jangh_moe_decode` (`src/kernels/ds41j_janght_moe.cu`): `grid = (N_blocks, topk)` with `1–2 rows/warp` easily generates 400–2000 CTAs — will fly on 188 SMs! Watch occupancy & L2 cache hit rate on `x_h` (shared across 6 experts).
      - `k_affine_lm_head` (`src/kernels/ds41j_affine_head.cu`): already coalesced SMEM-staged, generates `N / 4` CTAs (`16,160`–`32,320` CTAs!) — will hit ~1.5+ TB/s out of the box!
      - `k_csa2_sparse_flash_attn` & `k_csa2_indexer_tc` (`src/kernels/ds41j_attn_csa2.cu`): on `M=1` decode, `64/TP` Q heads ÷ 16 heads/CTA = only 2–4 CTAs unless split-K over the 512 selected sparse KV tokens! **Add Split-K (`SPLIT_K = 8..16`) over the 512 top-k KV positions for `M <= 8` decode** so 188 SMs saturate GDDR7 during 1M-context sparse attention!

### 2.3 Inter-GPU Communication: PCIe P2P / NCCL / Single-Process Multi-GPU (Replace RoCEv2!)
- On DGX Spark, each node is 1 GPU connected over ConnectX-7 200GbE/400GbE RoCEv2 (`src/comm/ds41j_comm.cpp`, `ds41j_worker.cpp`).
- On **2× / 4× RTX PRO** inside a single workstation/server:
  - **DO NOT use RoCEv2!** All 2 or 4 GPUs are in the **same host process** (or multi-process with `cudaIpcMemHandle_t` / NCCL).
  - **Fastest path on 2×/4× RTX PRO (PCIe Gen5 x16 P2P or NVSwitch):**
    - Replace `DirectComm` backend (`include/ds41j_comm.h`) with a **Single-Process Multi-GPU CUDA P2P / NCCL** implementation (`ds41j_comm_pcie.cu` / `ds41j_comm_nccl.cu`) keeping the exact same `DirectComm` method signatures (`allreduce_bf16_inplace`, `allreduce_f32_inplace`, `allgather_bf16`, `bcast_bf16_from_r0`, `bcast_ctrl`)!
    - For small decode payloads (`M=1..16`, `10 KiB–160 KiB`), a custom **zero-sync-overhead CUDA P2P IPC pull/push kernel** (using `cudaDeviceEnablePeerAccess` + flag-synchronized pull over PCIe P2P, or `cudaHostAllocMapped` host-staged fallback if IOMMU/ACS blocks P2P) achieves **`~3–6 µs` AllReduce latency** vs `~15–25 µs` in NCCL, AND **CAN safely run inside CUDA Graphs** (unlike GB10 RoCE)!
    - For large prefill payloads (`> 1 MiB`), use **NCCL** (`ncclAllReduce`) or P2P ring/reduce-scatter to saturate full PCIe Gen5 bidirectional bandwidth (`~50+ GB/s`).
    - **CRITICAL 0-ULP Rule**: Keep deterministic fixed-order reduction `rank0 + rank1 (+ rank2 + rank3)` in FP32 so greedy decoding and prefix-cache verification are **bit-identical** across ranks!

### 2.4 Engram (`203 GB`) Storage on RTX PRO Workstations
- On DGX Spark (128 GB UMA), Engram MUST stay on NVMe disk (`O_DIRECT` + `io_uring`, `src/engram/ds41j_engram.cpp`) and NEVER be loaded into RAM.
- On RTX PRO workstations (typically **256 GB – 1 TB+ DDR5 host RAM**!):
  - **Keep NVMe `io_uring` as default / fallback** (works on any host RAM size, e.g., 128 GB host).
  - **Add optional `--engram-ram` / auto host-RAM pinning mode** when host has `>= 256 GiB` free RAM: `mmap` + `mlock` (or direct host buffer) of the 203 GB Engram tables eliminates NVMe latency completely (`~5 µs` DRAM gather vs `~120 µs` NVMe `io_uring`)!
  - Note: Only **Rank 0** reads Engram (`engram_lookup_rows`), projects `engram_wkv`, and broadcasts `bcast_bf16_from_r0` (only `M * 5120 * 2` bytes = 10 KiB/tok!) to Ranks `1..TP-1`.

---

## 3. Exact `TP=4` Sharding Proof for `JANGHT3.0` (`ds41j_pack` + `ds41j_engine`)

Currently `engines/ds41j` supports `world_size ∈ {1, 2}`. Extending to **`world_size = 4`** (`4× RTX PRO`) is mathematically **exact and divisor-clean** for every single tensor in DeepSeek-V4.1-Flash-1214! Verify each dimension below:

| Component | Full Shape | `TP=1` | `TP=2` | `TP=4` | Notes |
|---|---|---:|---:|---:|---|
| `embed`, `head` (`affine6`/`8`) | `[129280, 5120]` | `129280` | `64640` | **`32320`** | `129280 / 4 = 32320` (exact!). Vocab-parallel `AllGather` logits (or local argmax + gather). |
| `wq_a` (MXFP8) | `[1280, 5120]` | rep | rep | rep | Replicated (`6.5 MB/L`). |
| `wq_b` (MXFP8) | `[32768, 1280]` | `32768` | `16384` | **`8192`** | `64` Q heads → **`16` Q heads/rank**! `16` is EXACT match for `16`-head `mma.m16n8k16` CSA2 tile! |
| `wkv` (MXFP8) | `[512, 5120]` | rep | rep | rep | MQA (`1` KV head), replicated (`2.6 MB/L`). |
| `attn_sink` | `[64]` | `64` | `32` | **`16`** | Exact per-head slice. |
| `wo_a` (MXFP8, 8 groups) | `[8, 1024, 4096]` | `8` grps | `4` grps | **`2` grps** | `8 / 4 = 2` groups (`[2048, 4096]` per rank), exact! |
| `wo_b` (MXFP8) | `[5120, 8192]` | `8192` | `4096` | **`2048`** | Row-parallel (`K=2048`, multiple of 32 for MXFP8 & 128 for cuBLASLt swizzle!), 1 AllReduce per attn. |
| `shared_w1/w3` (MXFP8) | `[2304, 5120]` | `2304` | `1152` | **`576`** | `2304 / 4 = 576`, exact multiple of 32 (`576 = 18 × 32`)! |
| `shared_w2` (MXFP8) | `[5120, 2304]` | `2304` | `1152` | **`576`** | `K=576` multiple of 32! (Pad `128×4` swizzle N/K cleanly inside `swizzle_scales_128x4`.) |
| `exp_gate/up` (JANGT/JANGH) | `[384, 2304, 5120]` | `N=2304` | `N=1152` | **`N=576`** | Column-parallel! `K=5120` unchanged → ZERO trellis halo / H128 boundary issue! |
| `exp_down` (JANGT H128) | `[384, 5120, 2304]` | `K=2304` | `K=1152` | **`K=576`** | **WATCH OUT!! SEE §3.1 BELOW!!** `576 % 128 != 0`!! |
| `exp_down` (JANGH H32) | `[384, 5120, 2304]` | `K=2304` | `K=1152` | **`K=576`** | `576 = 18 × 32` — **EXACT multiple of H32!** Zero issue! |
| `dspark.layers[0..2]` | `128` exp, `I=2304` | `2304` | `1152` | **`576`** | Same rule as main MoE! |
| `dspark.markov_{embed,head}` | `[129280, 256]` | `129280` | `64640` | **`32320`** | Exact vocab slice! |

### 3.1 CRITICAL `TP=4` JANGT `exp_down` Sharding Catch (`576 % 128 = 64`!)
**READ THIS CAREFULLY — THIS WILL SAVE YOU HOURS OF DEBUGGING!**
- On `DeepSeek-V4.1-Flash-1214`, `moe_intermediate_size = 2304 = 18 × 128`.
- For `TP=1` (`2304 = 18 × 128`) and `TP=2` (`1152 = 9 × 128`), `K_local` is an exact multiple of the JANGT `H128` Hadamard block size (`128`), so column-slicing `exp_down` along `K` is exact!
- For **`TP=4`**, `2304 / 4 = 576 = 4.5 × 128` — **NOT a multiple of 128**! If you naively split `2304` evenly into `[576, 576, 576, 576]`, the middle `H128` Hadamard block (`cols 512..639` and `cols 1664..1791`) gets cut in half across two GPUs, breaking the `H128` orthogonal transform on `exp_down`!
- **Two 100%-Exact Solutions for `TP=4` `exp_down` (pick Solution A — zero overhead!):**
  - **Solution A (Recommended — Uneven `H128`-Aligned Split `[640, 512, 640, 512]` or `[640, 640, 512, 512]`):**
    - `2304 = 18 × 128 = (5 + 5 + 4 + 4) × 128 = 640 + 640 + 512 + 512`!
    - Split `exp_gate`, `exp_up`, and `exp_down` along the intermediate dimension as:
      - Rank 0: `I_0 = 640` (`[0, 640)`)
      - Rank 1: `I_1 = 640` (`[640, 1280)`)
      - Rank 2: `I_2 = 512` (`[1280, 1792)`)
      - Rank 3: `I_3 = 512` (`[1792, 2304)`)
    - Every single rank's `K_local` is an **exact multiple of BOTH `H128` (JANGT) AND `H32` (JANGH)**!
    - Zero cross-GPU Hadamard comm, zero accuracy loss, exact 0-ULP equivalence to `TP=1`! (For JANGT `exp_down` bit-packing, remember the 12-bit trellis state tail halo at the slice boundary: `ds41j_pack.cpp` already handles exact `K_start`-bit extraction + 1-word halo for `TP=2` — generalize `slice_jangt_k(k_start, k_len)` to arbitrary `H128`-aligned `[k_start, k_start + k_len)`!)
  - **Solution B (EP=4 Expert-Parallelism for Routed MoE while Attention stays TP=4):**
    - Each of the 4 GPUs holds `384 / 4 = 96` complete experts (`I = 2304` unsharded!).
    - Zero `exp_down` splitting at all, AND every expert `exp_gate/up/down` has full `2304` width (higher Tensor Core utilization on prefill and 4× fewer active experts per GPU on decode!). Requires 1 tiny AllReduce of routed MoE output (same 1 AllReduce as TP=4 — zero extra comms since `x_ffn` is already replicated after Attention AllReduce!!).
    - **Wait — think about Solution B!** Because `x_ffn` is ALREADY replicated across all 4 GPUs after the Attention AllReduce, **EP=4 for routed MoE (`96` complete experts per GPU, each rank runs only the subset of `top-6` routes belonging to `[rank*96 .. (rank+1)*96)`, then sums via the EXACT SAME single `allreduce_bf16_inplace` at the end of FFN alongside `shared_w2`) requires ZERO extra communications, ZERO `H128` splitting, ZERO trellis halo, AND works identically for EVERY expert scheme (JANGT, JANGH, MXFP8)!**
    - Highly recommend implementing **Solution B (Attention TP=4 + Shared FFN TP=4 + Routed MoE EP=4)** OR **Solution A (`[640, 640, 512, 512]`)** — benchmark both on `4× RTX PRO`! (Note: on `B=1` decode, EP=4 has minor load imbalance per token across 6 routes vs TP=4's guaranteed 4-way split on all 6 experts, so Solution A gives better `B=1` single-stream latency while Solution B shines on `B >= 4` / prefill!)

---

## 4. Reusable Codebase Map in `engines/ds41j/`

Everything in `engines/ds41j/` is cleanly separated so RTX PRO can reuse ~90% verbatim:

| File | Reuse on RTX PRO? | What to Adapt for RTX PRO |
|---|---|---|
| `include/ds41j_config.h` | **100% verbatim** | Exact 1214 constants, JANGT v1 bit patterns, JANGH v2 cubic levels. |
| `include/ds41j_pack.h` | **95% verbatim** | Allow `world_size` ∈ `{1, 2, 4}` and per-rank `moe_inter_local` (`512`/`640`) if using Solution A, or `expert_offset/expert_count` if EP=4. |
| `src/packer/ds41j_pack.cpp` | **90% verbatim** | Generalize `world_size` from `{1, 2}` → `{1, 2, 4}` (exact sharding table in §3). |
| `src/weights/ds41j_loader.cpp` | **85% verbatim** | Add RTX PRO VRAM-overflow policy for `1× JANGHT1.4` & `2× JANGHT3.0` (keep `Vision`/`embed`/`engram_wkv` in pinned host RAM when `vram_free < slab_bytes`). |
| `src/kernels/ds41j_janght_moe.cu` | **95% verbatim** | Compile for `sm_120a`; tune block sizes for 188 SMs (`M=1..16` decode + FP8 TC prefill). |
| `src/kernels/ds41j_affine_head.cu` | **100% verbatim** | Already coalesced SMEM-staged, scales linearly to 188 SMs / 1.8 TB/s. |
| `src/kernels/ds41j_mxfp8.cu` | **90% verbatim** | Tune small-N GEMV split-K & multi-CTA `k_mhc_pre_and_norm` for 188 SMs. |
| `src/kernels/ds41j_attn_csa2.cu` | **90% verbatim** | Already Blackwell `mma.m16n8k16.bf16` MQA-shared-KV + TC indexer; add Split-K over 512 sparse tokens for `M <= 8` decode on 188 SMs. |
| `src/kernels/ds41j_vision.cu` | **100% verbatim** | Native 32-layer 1214 ViT + 3×3 aligner (zero clash with DSpark). |
| `src/engram/ds41j_engram.cpp` | **95% verbatim** | Keep NVMe `io_uring`; add optional `--engram-ram` (`mmap`/`mlock`) for 256+ GB host workstations. |
| `src/comm/ds41j_comm.cpp` & `_kernels.cu` | **Replace backend** | Add `ds41j_comm_pcie.cu` (single-process multi-GPU CUDA P2P IPC + NCCL bulk) behind `DirectComm` interface. |
| `src/model/ds41j_engine.cu` & `ds41j_dspark.cu` | **95% verbatim** | Enable full CUDA Graphs across `M=1..16` decode/verify + DSpark (safe with PCIe P2P!). |
| `serve/` (Rust OpenAI/Anthropic/Vision/DSML server) | **100% verbatim** | Clean-room Rust HTTP server (`janght-serve`) on `tokio` + `tokenizers` + `image`, using `include/janght_capi.h`. |

---

## 5. Non-Negotiable Invariants & Verification Checklist

Before declaring any RTX PRO target (`1× JANGHT1.4`, `2× JANGHT3.0`, `4× JANGHT3.0`, `4× Ergo/Kimi`) done:
1. **0-ULP DSpark Parity:** Greedy output with `DS41J_DISABLE_SPEC=1` (Pure AR) MUST be **100% token-identical** to `DS41J_DISABLE_SPEC=0` (Adaptive DSpark + SAM). Never hard-cap draft depth.
2. **0-ULP Prefix Cache Parity:** Cold prefill vs exact hit vs **odd/unaligned partial hits** (e.g., `137`, `1025`, `4097` tokens testing 2:1 carry boundary) MUST be token-identical.
3. **Zero Clash (DSpark + VL + DFlash2):**
   - DeepSeek-1214 uses **DSpark** + native **1214 Vision** (`image_patch_hash` mixed into prefix cache key so identical text with different images NEVER collides!).
   - Ergo uses **DSpark**; Kimi-K3.1 uses **DFlash2** (`engines/kimi/`). Keep model runtimes cleanly dispatched by model family.
4. **~900 MB KV Cache at 1M Context:** Verify live KV pool RAM (`890 B/tok` → `~905–960 MiB` at `1,048,576` tokens) and live NIAH retrieval up to 1M context.
5. **No Artificial Load Guards:** Emit warnings only if VRAM/RAM looks tight; never refuse to load.
6. **Measurement Discipline:** ≥3 probes per config, discard warmup, report medians, fail-closed harnesses.
