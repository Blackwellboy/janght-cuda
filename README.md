# janght-cuda

Unified, peak-speed CUDA & Blackwell inference runtime for **JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8`) quantized models on **NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)** and **NVIDIA DGX Spark (`GB10`, `sm_121a`)**.

## Supported Hardware & Models

| Topology | Model | Engine | Transport / Speculative / Context |
|---|---|---|---|
| **4× RTX PRO 6000** (`TP=4, DCP=4`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P, Adaptive DSpark + SAM, Native 1214 VL, **1M Context (`901.6 MiB` cluster / `225.4 MiB/GPU`)**, 0 HostMapped |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + cold-first tiered HostMapped (`5/40` MoE layers), 1M Context (`450.8 MiB/GPU`), VL + DSpark |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Staged PCIe Gen5 P2P (**100% VRAM fit**, `41.5 GiB` free/GPU), 1M Context (`450.8 MiB/GPU`), VL + DSpark |
| **1× RTX PRO 6000** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Single GPU + cold-first tiered HostMapped (`2/40` MoE layers), 1M Context (`901.6 MiB`), VL + DSpark |
| **1× DGX Spark** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Adaptive DSpark + SAM, Native 1214 VL, 1M Context (~900 MB KV), SSD `io_uring` Engram |
| **2× DGX Spark** (`TP=2`, RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Auto-detected dual-rail ConnectX-7 200GbE/400GbE RoCEv2, Adaptive DSpark + SAM, Native 1214 VL, 1M Context |
| **4× DGX Spark** (`TP=4`, RoCEv2) | `dealignai/Ergo-UNCENSORED-JANGHT3.0` / `Kimi-K3.1-Pro-CYBER-JANGT` | `engines/ergo`, `engines/kimi` | Adaptive DSpark (Ergo) / Adaptive DFlash2 (Kimi) |

## Verified RTX PRO 6000 Blackwell (`sm_120a`) Performance

Measured on **RTX PRO 6000 Blackwell Max-Q Workstation Edition (`250 W` TDP cap, PCIe Gen5 switchless root complex)** with full 1M KV pool (`901.6 MiB` cluster total) and Native 1214 Vision active — zero hardcoded thermal/power throttling (standard 600 W RTX PRO 6000 cards sustain even higher SM clocks under `B=8..16` and prefill). All configs verified **0-ULP bit-exact** (`failures=0`) across Greedy/Philox DSpark, CUDA Graphs ON vs OFF, Prefix Cache, Continuous Batching (`B=2/4/16`), and Vision.

| Profile | VRAM + HostMapped / GPU | Pure AR (`B=1`) | Authentic DSpark (`Prose / Code / JSON / SAM`) | Cold Prefill (`8K / 32K / 131K`) | `32K` Warm TTFT | Continuous Batching (`B=4 / 8 / 16`) |
|---|---|---:|---|---:|---:|---:|
| **`4x-3.0`** | `44.8–55.5 GiB` + `0.00 GiB` | **`145.1 tok/s`** | **`225.7 / 242.9 / 290.8 / 809.3`** tok/s | **`9,701 / 9,111 / 9,291`** tok/s *(1M: `5,291` pp · `284.7` dec)* | **`61.1 ms`** (`62.5×`) | **`432 (465) / 579 (602) / 768 (777)`** tok/s |
| **`2x-3.0`** | `91.1 GiB` + `7.0–7.3 GiB` | `95.2 tok/s` | `99.1 / 137.7 / 147.8 / 360.2` tok/s | `4,263 / 4,106 / 4,153` tok/s | `206.4 ms` (`38.9×`) | `194 / 263 / 348` tok/s |
| **`2x-1.4`** | `48.3–48.6 GiB` + `0.00 GiB` | **`120.8 tok/s`** | **`154.8 / 190.6 / 232.5 / 560.4`** tok/s | `6,987 / 6,781 / 4,977` tok/s | **`77.5 ms`** (`65.2×`) | **`388 / 420 / 590`** tok/s |
| **`1x-1.4`** | `90.9 GiB` + `3.6 GiB` | `77.8 tok/s` | `96.7 / 116.8 / 126.3 / 318.1` tok/s | `3,111 / 3,032 / 2,984` tok/s | `174.9 ms` (`61.8×`) | `217 / 240 / 309` tok/s |

## Quickstart (`1× / 2× / 4×` RTX PRO 6000)

```bash
cd engines/ds41j

# 1. Build CUDA sm_120a runtime (libds41j.so, ds41j_pack, ds41j_bench) + Rust ds41-serve
./scripts/janght-rtxpro build

# 2. Pack HuggingFace weights (choose --tp 1, 2, or 4)
./scripts/janght-rtxpro pack \
  --model /srv/models/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0 \
  --out   /srv/models/janght-packs/janght30-tp4 \
  --tp    4

# 3. Start OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) server with 1M KV & Vision
./scripts/janght-rtxpro start --profile 4x-3.0 --vision --bind 0.0.0.0:8080
./scripts/janght-rtxpro status --port 8080
./scripts/janght-rtxpro stop

# 4. Run full 0-ULP parity, DSpark, Prefix Cache, Long-Context, Batching & VL benchmark suite
./scripts/janght-rtxpro bench --profile 4x-3.0 --vision --probes 3 --test-1m
```

Available profiles: `4x-3.0`, `2x-3.0`, `2x-1.4`, `1x-1.4`. Override `--cuda-arch 121a` for DGX Spark.

## Architecture Highlights (`engines/ds41j`)

- **Zero-Spill Blackwell Megakernels (`sm_120a` / `sm_121a`)**: Native `mma.m16n8k32.e4m3` MXFP8 decode/verify with fused QKV+RoPE and SwiGLU; zero-FP64 32-row/CTA SMEM-staged coalesced JANGT (12-bit Viterbi trellis `H128`) & JANGH (OddCubicV2 `H32`) MoE kernels with 256-thread parallel deterministic expert grouping and `H128`-exact `[640, 640, 512, 512]` `TP=4` sharding.
- **426-TFLOPS Native Blackwell MXFP4 Indexer + Zero-Duplication 1M Context (`901.6 MiB` Cluster KV)**: `mma.m16n8k64` FP4xFP4 indexer with Higham-certified 64-page centroid pruning (`0/512` diffs) + online in-SMEM Top-512; `ldmatrix` + `ldmatrix.trans` + Hardware FP4x2 L2-pinned Sparse FlashAttention with fused Inverse-RoPE + FP8-QDQ epilogue and Split-KV decode. Pages are striped `DCP=TP` across GPUs with zero duplication (`225.4 MiB/GPU` on 4×, `450.8 MiB/GPU` on 2×, `901.6 MiB` on 1×).
- **Single-Process Staged PCIe Gen5 P2P Collectives + 11-Segment Multi-GPU CUDA Graphs**: GPU-only staged P2P (`3.67 µs` TP=2 / `6.66 µs` TP=4, fixed-order FP32, 100% CUDA-Graph safe) + `51–52 GB/s` bulk DMA RS+AG alongside RoCEv2 (`ibverbs`) for DGX Spark.
- **Zero-Duplication Prefix Caching (`ParkedSlotPrefixManager`)**: In-place `adopt_slot` (zero bytes copied on strict continuations), automatic strict-prefix subsumption eviction, deterministic cross-rank LRU KV eviction, exact odd-token 2:1 carry + SWA ring checkpoints, and VL image content-hash isolation wired through OpenAI & Anthropic usage metrics.
- **MoE-Roofline Continuous Batching + DSpark Diet**: Adaptive Dinkelbach Online-EMA DSpark (`INT8` Markov-256 + local P2P prefetch + draft-time Engram prefetch) + Skeleton SAM for `B=1..4` (`M <= 16` single-tile MMA) seamlessly switching to zero-overhead Pure AR at `B >= 5` to avoid 384-expert saturation.
- **Zero-RAM-Copy Disk-Resident Engram (203 GB)**: Raw Linux `io_uring` + `O_DIRECT` (`STATX_DIOALIGN`) streaming active 24×256-dim rows directly from NVMe with zero VRAM/RAM copy.

## Directory Layout

```text
janght-cuda/
├── docs/
│   └── RTX_PRO_HANDOFF.md   # Architecture notes for RTX PRO Blackwell sm_120a port
├── engines/
│   ├── ds41j/               # Unified DeepSeek-V4.1-Flash-1214 JANGHT CUDA/C++/Rust engine (RTX PRO + Spark)
│   │   └── scripts/janght-rtxpro
│   ├── ergo/                # Ergo-UNCENSORED-JANGHT3.0 4x DGX Spark runtime (DSpark)
│   └── kimi/                # Kimi-K3.1-Pro-CYBER-JANGT 4x DGX Spark runtime (DFlash2)
├── bin/                     # Prebuilt platform binaries (populated on release build)
└── scripts/                 # Cluster discovery & unified launcher scripts
```

## License

MIT License. Includes MIT-licensed HTTP/tokenizer frontend and C ABI components derived from `ds41-fast` (Christopher Owen). See [`LICENSE`](LICENSE).
