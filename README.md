# janght-cuda

Unified, peak-speed CUDA & Blackwell inference runtime for **JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8`) quantized models on **NVIDIA DGX Spark (`GB10`, `sm_121a`)** and upcoming **NVIDIA RTX PRO Blackwell (`sm_120a`)**.

## Supported Hardware & Models

| Topology | Model | Engine | Speculative / Multimodal |
|---|---|---|---|
| **1× DGX Spark** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Adaptive DSpark + SAM, Native 1214 Vision (VL), 1M Context (~900 MB KV), SSD `io_uring` Engram |
| **2× DGX Spark** (`TP=2`, 200GbE/400GbE RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Auto-detected dual-rail ConnectX-7 RoCEv2, Adaptive DSpark + SAM, Native 1214 Vision (VL), 1M Context (~900 MB KV), SSD `io_uring` Engram |
| **4× DGX Spark** (`TP=4`, 200GbE RoCEv2) | `dealignai/Ergo-UNCENSORED-JANGHT3.0` | `engines/ergo` | Adaptive DSpark |
| **4× DGX Spark** (`TP=4`, 200GbE RoCEv2) | `dealignai/Kimi-K3.1-Pro-CYBER-JANGT` | `engines/kimi` | Adaptive DFlash2 |
| **1× / 2× / 4× RTX PRO Blackwell** *(planned)* | `JANGHT1.4` (`1×`), `JANGHT3.0` (`2×`/`4×`), Ergo & Kimi (`4×`) | `engines/ds41j` + PCIe P2P | See [`docs/RTX_PRO_HANDOFF.md`](docs/RTX_PRO_HANDOFF.md) |

## Architecture Highlights (`engines/ds41j`)

- **Fused Blackwell JANGHT Kernels (`sm_121a` / `sm_120a`)**: Zero-barrier fused `H128` Hadamard + 12-bit Viterbi trellis decode (`JANGT` 1.0–3.0 bpw) and `H32` OddCubicV2 (`JANGH` 2–4 bit) with FP8 `mma.m16n8k32.e4m3` Tensor Core prefill and register-cached bit unpacking.
- **Blackwell Tensor Core CSA2 Sparse Attention & 1M Context (~900 MB KV Cache)**: MQA-shared-KV `mma.m16n8k16.bf16` sparse flash attention (64× lower DRAM traffic) + multi-query Tensor Core FP4 indexer over 2:1 compressed FP4 KV (`890 B/tok`, ~905–960 MiB at 1,048,576 tokens).
- **260 GB/s Coalesced Affine6/Affine8 LM Head**: SMEM-staged `x` and 32-lane coalesced warp loads hitting GB10 LPDDR5X hardware roofline.
- **Zero-RAM-Copy Disk-Resident Engram (203 GB)**: Raw Linux `io_uring` + `O_DIRECT` (`STATX_DIOALIGN`) streaming only the active 24×256-dim rows per token directly from NVMe — zero Engram footprint in unified RAM.
- **0-ULP Multi-Turn Agentic Prefix Caching**: Refcounted compressed FP4 KV pages + SWA ring checkpoints + odd-token 2:1 carry snapshots + image content hashes (zero Vision / DSpark collision).
- **Zero-Clash Speculative Decoding**: DeepSeek-1214 & Ergo use native DSpark; Kimi-K3.1 uses native DFlash2 — dispatched cleanly per model with bit-exact 0-ULP rollback on partial speculative acceptance.
- **Fast `O_DIRECT` Packed Loading & Auto-Detected 2× Spark RoCEv2**: Single 4 KiB-aligned rank pack (`rank{0,1}.ds41j`) loaded via parallel `O_DIRECT` `pread` directly into a single 256B-aligned `cudaMalloc` slab, with automatic ConnectX-7 200GbE/400GbE link detection.

## Directory Layout

```text
janght-cuda/
├── docs/
│   └── RTX_PRO_HANDOFF.md   # Temporary handoff for 1x/2x/4x RTX PRO Blackwell support
├── engines/
│   ├── ds41j/               # DeepSeek-V4.1-Flash-1214 JANGHT CUDA/C++/Rust engine (1x & 2x Spark)
│   ├── ergo/                # Ergo-UNCENSORED-JANGHT3.0 4x DGX Spark runtime (DSpark)
│   └── kimi/                # Kimi-K3.1-Pro-CYBER-JANGT 4x DGX Spark runtime (DFlash2)
├── bin/                     # Prebuilt platform binaries (populated on release build)
└── scripts/                 # Cluster discovery & unified launcher scripts
```

## License

MIT License. Includes MIT-licensed HTTP/tokenizer frontend and C ABI components derived from `ds41-fast` (Christopher Owen). See [`LICENSE`](LICENSE).
