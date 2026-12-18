# janght-cuda

Unified, frontier-speed CUDA & Blackwell inference runtime for **JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8`) quantized models on **NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)** and **NVIDIA DGX Spark (`GB10`, `sm_121a`)**.

## Supported Hardware & Models

| Topology | Model | Engine | Transport / Speculative / Context |
|---|---|---|---|
| **4× RTX PRO 6000** (`TP=4, DCP=4`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + fused AR+mHC, Blackwell TC DSpark + `COPY=32` SAM, Native 1214 VL, **1M Context (`901.6 MiB` cluster / `225.4 MiB/GPU`)**, 0 HostMapped |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + cold-first tiered HostMapped (`5/40` MoE layers), 1M Context (`450.8 MiB/GPU`), VL + DSpark |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Staged PCIe Gen5 P2P (**100% VRAM fit**, `45.6 GiB` free/GPU), 1M Context (`450.8 MiB/GPU`), VL + DSpark |
| **1× RTX PRO 6000** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Single GPU + cold-first tiered HostMapped (`2/40` MoE layers), 1M Context (`901.6 MiB`), VL + DSpark |
| **1× DGX Spark** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Adaptive DSpark + SAM, Native 1214 VL, 1M Context (~900 MB KV), SSD `io_uring` Engram |
| **2× DGX Spark** (`TP=2`, RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Auto-detected dual-rail ConnectX-7 200GbE/400GbE RoCEv2, Adaptive DSpark + SAM, Native 1214 VL, 1M Context |
| **4× DGX Spark** (`TP=4`, RoCEv2) | `dealignai/Ergo-UNCENSORED-JANGHT3.0` / `Kimi-K3.1-Pro-CYBER-JANGT` | `engines/ergo`, `engines/kimi` | Adaptive DSpark (Ergo) / Adaptive DFlash2 (Kimi) |

## Verified RTX PRO 6000 Blackwell (`sm_120a`) Performance (Waves 1–4)

Measured on **RTX PRO 6000 Blackwell Max-Q Workstation Edition (`250 W` TDP cap, PCIe Gen5 switchless root complex)** with full 1M KV pool (`901.6 MiB` cluster total) and Native 1214 Vision active — zero hardcoded thermal/power throttling (standard 600 W RTX PRO 6000 cards automatically sustain higher SM clocks under `B=8..16` and prefill). All 4 profiles verified **0-ULP bit-exact** (`failures=0`), **0 register spills** across `sm_120a` & `sm_121a`, and **0 `compute-sanitizer` memcheck errors**.

| Profile | VRAM + HostMapped / GPU | Pure AR (`B=1`) | Authentic DSpark (`Prose / Code / JSON / Reasoning / SAM`) | Cold Prefill (`8K / 32K / 131K`) | `32K` Warm TTFT | Long-Ctx Decode (`32K / 131K / 1M`) | Continuous Batching (`B=4 / 8 / 16`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`4x-3.0`** | `44.8–55.5 GiB` + `0.00 GiB` | **`150.0 tok/s`** | **`236.2 / 259.1 / 311.0 / 303.5 / 1,139.4`** tok/s | **`10,081 / 9,251 / 9,390`** tok/s *(1M: `5,149` pp)* | **`61.9 ms`** (`60.8×`) | **`362.2 / 255.5 / 338.7`** tok/s | **`500.3 / 607.9 / 868.8`** tok/s |
| **`2x-3.0`** | `91.1 GiB` + `7.0–7.3 GiB` | **`96.6 tok/s`** | **`119.7 / 146.0 / 159.5 / 127.8 / 487.7`** tok/s | `4,296 / 4,134 / 4,144` tok/s | `206.6 ms` (`38.9×`) | `178.5 / 233.2` tok/s | `220.8 / 270.8 / 392.1` tok/s |
| **`2x-1.4`** | `48.3–48.6 GiB` + `0.00 GiB` | **`124.6 tok/s`** | **`176.8 / 235.0 / 269.5 / 210.9 / 870.4`** tok/s | **`7,217 / 6,780 / 4,933`** tok/s | **`77.9 ms`** (`63.6×`) | **`245.2 / 269.5`** tok/s | **`330.4 / 469.9 / 690.4`** tok/s |
| **`1x-1.4`** | `90.9 GiB` + `3.6 GiB` | **`76.4 tok/s`** | **`94.4 / 121.8 / 150.3 / 106.3 / 412.9`** tok/s | `3,096 / 3,026 / 2,964` tok/s | `174.5 ms` (`62.2×`) | `189.7 / 219.7` tok/s | `249.0 / 259.4 / 389.1` tok/s |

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

# 4. Start OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) + Native 1214 VL server
#    Supports --profile auto|4x-3.0|2x-3.0|2x-1.4|1x-1.4, --port, --api-key, --model-name, --vision
./janght-rtxpro start --profile auto --port 8080 --vision --api-key my-secret-key
./janght-rtxpro status
./janght-rtxpro logs 50
./janght-rtxpro restart   # replays saved start flags cleanly
./janght-rtxpro stop

# 5. Run full 0-ULP parity, DSpark+SAM, Prefix Cache, Long-Context, Batching & VL suite
./janght-rtxpro bench --profile 4x-3.0 --mode all --probes 3 --vision --test-1m
```

## Architecture Highlights (`engines/ds41j`)

- **Zero-Spill Blackwell `sm_120a` / `sm_121a` Megakernels**:
  - **Dense MXFP8 QMMA.SF (`ds41j_mxfp8.cu`)**: Native `mma.sync.aligned.m16n8k32.e4m3` + hardware `QMMA.SF` (`kind::mxf8f6f4.block_scale`) with fused QKV+RoPE, fused `shared_w1+w3+SwiGLU`, and grouped `wo_a` (`0-ULP M=1 == M=6..16`).
  - **Blackwell FP16 Tensor-Core JANGT/JANGH MoE (`ds41j_janght_moe.cu`)**: `mma.sync.aligned.m16n8k16.f32.f16.f16.f32` unified decode/verify kernels (`pair_swiglu_tc`, `down_tc`) with 2×-MLP 128-word SMEM ring streaming, 256-thread parallel expert grouping, `H128`-exact `[640, 640, 512, 512]` `TP=4` sharding, and zero-stack warp-parallel router (`1.2 µs`).
  - **Double-Buffered `cp.async` mHC + Fused P2P AR+mHC (`ds41j_attn_csa2.cu`, `ds41j_comm_pcie.cu`)**: Single-kernel PCIe P2P `AllReduce + mHC post-combine + next collapse + RMSNorm + linear MXFP8` (eliminates 77 launches & global round-trips/step) plus zero-stack double-buffered `cp.async.cg` prefill mHC (`10,081 tok/s` @ 8K).
- **426-TFLOPS Native Blackwell MXFP4 Indexer + Zero-Duplication 1M Context (`901.6 MiB` Cluster KV)**: `mma.m16n8k64` FP4xFP4 indexer with Higham-certified 64-page centroid pruning (`0/512` diffs), online in-SMEM Top-512, 10.8× faster warp-parallel bitonic Top-K merge (`3.64 µs`), and `ldmatrix` + `ldmatrix.trans` + Hardware FP4x2 L2-pinned Split-KV Sparse FlashAttention (`338.7 tok/s` decode at `1,048,000` tokens!). Pages are striped `DCP=TP` with zero duplication (`225.4 MiB/GPU` on 4×, `450.8 MiB/GPU` on 2×, `901.6 MiB` on 1×).
- **Frontier DSpark + `COPY=32` Skeleton SAM (`ds41j_dspark.cu`, `ds41j_engine.cu`)**: Blackwell BF16 Tensor-Core `k_dspark_bidir_swa_attn_tc` with fused interleaved Inverse-RoPE & direct linear MXFP8 epilogue, fused P2P AR+mHC inside DSpark, L2-resident 100% exact full-vocab BF16 Markov-256 running in a zero-intermediate-sync GPU loop via `allgather_bytes_gpu`, match-length-gated `COPY=32` verbatim SAM (`1,139 tok/s`), and Dinkelbach Online-EMA Adaptive-K.
- **Zero-Duplication Prefix Caching (`ParkedSlotPrefixManager`)**: In-place `adopt_slot` (0 bytes copied on strict continuations), automatic strict-prefix subsumption eviction, deterministic cross-rank LRU KV eviction, exact odd-token 2:1 carry + SWA ring checkpoints (`60.8×` faster 32K multi-turn TTFT), and VL image content-hash isolation wired through OpenAI & Anthropic usage metrics.
- **Sector-Coalesced NVMe `io_uring` Engram (203 GB)**: 16-worker raw Linux `io_uring` (`QD=512`, `O_DIRECT`) with ascending-LBA sector coalescing, flat open-addressed dedup, and cross-chunk prefetching with zero VRAM/RAM copy.

## Directory Layout

```text
janght-cuda/
├── janght-rtxpro            # Top-level unified 1x/2x/4x RTX PRO 6000 Blackwell CLI
├── docs/
│   └── RTX_PRO_HANDOFF.md   # Architecture notes for RTX PRO Blackwell sm_120a port
├── engines/
│   ├── ds41j/               # Unified DeepSeek-V4.1-Flash-1214 JANGHT CUDA/C++/Rust engine (RTX PRO + Spark)
│   │   ├── front/           # Rust ds41-serve (OpenAI SSE, Anthropic /v1/messages, VL, Bearer/x-api-key auth)
│   │   └── scripts/janght-rtxpro
│   ├── ergo/                # Ergo-UNCENSORED-JANGHT3.0 4x DGX Spark runtime (DSpark)
│   └── kimi/                # Kimi-K3.1-Pro-CYBER-JANGT 4x DGX Spark runtime (DFlash2)
├── bin/                     # Prebuilt platform binaries (populated on release build)
└── scripts/                 # Cluster discovery & unified launcher scripts
```

## License

MIT License. Includes MIT-licensed HTTP/tokenizer frontend and C ABI components derived from `ds41-fast` (Christopher Owen). See [`LICENSE`](LICENSE).
