# janght-cuda

Unified, frontier-speed CUDA & Blackwell inference runtime for **JANGHT** (`JANGT` Hadamard-Trellis + `JANGH` OddCubicV2 + `MXFP8`) quantized models on **NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)**.

## Supported Hardware & Models

| Topology | Model | Engine | Transport / Speculative / Context |
|---|---|---|---|
| **1× DGX Spark** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Single GB10 UMA (`12.0 s` load, `13.1 GiB` free), Certified INT4+FP8/FP16 Hybrid Decode, Adaptive Iterative DSpark + Baker-Renaming SAM + HFD-1214 Lite, Native 1214 VL, **1M Context (`901.6–905.8 MiB` paged FP4 KV)**, NVMe `io_uring` Engram |
| **2× DGX Spark** (`TP=2`, RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` / `JANGHT1.4` | `engines/ds41j` | Auto-detected & auto-paired dual-rail ConnectX-7 200GbE/400GbE RoCEv2 (`6.6–12.3 s` load), Adaptive Iterative DSpark + Y-Tree + SAM + HFD-1214 Lite, Native 1214 VL, **1M Context (`901.6–905.8 MiB` paged FP4 KV)**, Rank-0 NVMe `io_uring` + RoCE Engram |
| **4× DGX Spark** (`TP=4`, Switchless 2-Hop RoCEv2) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED` *(Native `MXFP4` + `MXFP8` + `BF16`)* | `engines/ds41j` | Clean-room auto-paired 4-node switchless dual-rail ConnectX-7 2-hop RoCEv2 ring (`800 Gbps`/node, `13.9 us` Graph AR), native Blackwell `MXFP4` MoE TC + `FP8` prefill AG + 16K/32K chunks (`12.5 s` load, `17.2 GiB` free/rank), Adaptive DSpark + SAM, Native 1214 VL, **1M Context (`901.6 MiB` paged FP4 KV)**, Rank-0 NVMe `io_uring` + RoCE Engram |
| **4× DGX Spark** (`TP=4`, RoCEv2) | `dealignai/Ergo-UNCENSORED-JANGHT3.0` / `Kimi-K3.1-Pro-CYBER-JANGT` | `engines/ergo`, `engines/kimi` | `ergospark` (512B INT4-g32 TC + Top-256 LM Head + Ref-Counted Agentic Cache 2.0 + 8/8-warp FP8 Attn + `K ≤ 24` DSpark + 1M Anchor-Tracked Baker `SkeletonSam`) / `k3spark` (Zero-Prep `W8A16-BF16` TC + Top-256 LM Head + Fused GLU/FP8-wire Prefill + GPU D2D Agentic Cache 2.0 + `K ≤ 8` DFlash2 + 1M Anchor-Tracked Baker `SkeletonSam`) |
| **4× DGX Spark** (`TP=4, DCP=4`, Switchless 2-Hop RoCEv2) | `RadixArk/GLM-5.4-NVFP4` *(106-eff-layer GlmLoop MoE + Dual-Bank SWA-128 + DSA IndexShare)* | `engines/glm54` | Switchless 4×200GbE ConnectX-7 RoCEv2 (`14.2 s` O_DIRECT load), zero-duplication `DCP=TP=4` exact BF16 KV+Idx sharding (`0.79 GiB/Spark` @ 32K, `5.87 GiB/Spark` @ 256K, `ΔNLL=0.000000`), Ulysses-4 64-head Sparse FP8 FlashMLA + 4× Query-Sharded 2Q Indexer + Block-32 MXFP8 `q_b`/`o_proj` + `256×64` NVFP4 W4A4 TC MoE (`2 CTAs/SM`) + fused MoE `i32` RoCE AR, Native TP=4 `DFlash2`, exact `1.8–2.2 ms` Replay |
| **1× / 2× / 4× DGX Spark** (`TP=1/2/4`, RoCEv2) | `dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-{JANG_6M, JANG_4M, JANGH2}` & `JANG_2D-CRACK` | `engines/muse` | Zero-spill dual-arch (`sm_120a;sm_121a`) Blackwell INT8 DP4A + 202.9 TFLOPS FP8 prefill + Zero-Bubble PIPE-4 MXFP8 `RS4+AG4` (800Gbps `TP=4` / 400GbE `TP=2`), Blackwell TC `GQA-16/8/4` + exact 0-ULP Top-2 Tree Fork CTAs, bundled `DFlash2` (`128/128` & `256/256` 0-ULP parity on `T=0` & `T=1.0`), distributed CUDA Graphs, `30K` NIAH PASS, OpenAI/Anthropic + ATEM tool SSE |
| **1× / 2× / 4× DGX Spark** (`TP=1/2/4`, Single UMA / Dual-Rail / Switchless 2-Hop RoCEv2) | `lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`, `dealignai/Hy4.1-flash-UNCENSORED-{JANGH2, JANG_4M}` *(42L Hybrid MLA 12 DSA + 30 SWA-512 + 512E LatentMoE + RAM/SSD Engram + DFly2.1)* | `engines/hy41` | Clean-room dual-arch (`sm_120a;sm_121a`, 0 warnings / 0 spills) runtime: Block-32 MXFP8 + 0-ULP Certified INT8-g32 LM Head, **`86.88 GiB`** NVFP4 / **`44.38 GiB`** `JANGH2` `TP=1` UMA weight reclamation, bank-free transposed `float4` SMEM + 16-weight/step 2b/3b JANGH & Affine4 MoE, zero-memset deterministic prefill, 1-Graph RAM Engram (`TP=4`) + `[0,1,-1,-1]` `TP=2` RAM Engram, DP-Prefill + Unabsorbed BF16 SWA + `2 CTAs/SM` FP8 FlashMLA, DP4A `DFly2.1` + SAM (0-ULP exact), OpenAI/Responses/Anthropic SSE |
| **1× / 2× DGX Spark** (`TP=1/2`, Single UMA / Dual-Rail RoCEv2) | `dealignai/Ling-3.3-flash-UNCENSORED-{JANGT1.5, JANGHT3.0}` + `inclusionAI/Ling-3.3-flash-dspark` *(72L Hybrid 63 KDA + 9 CSA-MLA + 256E JANGT/JANGH MoE + DSpark)* | `engines/ling33` | Clean-room `sm_121a` (0 warnings / 0 spills / 0 odd-UR `LDGSTS` / 0 local-mem ops across 162 kernels): fused conv1d + BF16 TC WY/UT KDA + zero-journal verify, 16-warp `ldmatrix.trans` + paired-dense FlashMLA, exact radix CSA top-512, register-ALU `BM=64/128` L2-pinned FP8 TC JANGT/JANGH MoE + deterministic fixed-step long prefill, 2-stream overlapped dual-rail RoCEv2 AR + GPU-direct RDMA argmax + single-graph dynamic ring slot, DSpark+SAM (`0-ULP`), OpenAI/Responses/Anthropic/JSON-FSM SSE |
| **4× RTX PRO 6000** (`TP=4, DCP=4`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + 1-shot AR+mHC + CE-overlapped prefill, Blackwell TC DSpark + `COPY=32` SAM, Native 1214 VL, **1M Context (`903.0 MiB` cluster / `225.7 MiB/GPU`)**, 0 HostMapped |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0` | `engines/ds41j` | Staged PCIe Gen5 P2P + cold-first tiered HostMapped (`5/40` MoE layers), 1M Context (`450.4 MiB/GPU`), VL + DSpark |
| **2× RTX PRO 6000** (`TP=2, DCP=2`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Staged PCIe Gen5 P2P (**100% VRAM fit**, `45.6 GiB` free/GPU), 1M Context (`451.5 MiB/GPU`), VL + DSpark |
| **1× RTX PRO 6000** (`TP=1`) | `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` | `engines/ds41j` | Single GPU + cold-first tiered HostMapped (`2/40` MoE layers), 1M Context (`900.9 MiB`), VL + DSpark |

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured end-to-end via live `janght-serve` HTTP streaming (`DS41J_PROFILE=0`, 3-run medians after warmup) on **NVIDIA DGX Spark (`GB10`, 48 SMs, 273 GB/s LPDDR5X UMA, 121 GiB)** with full 1M KV pool (`905.8 MiB` paged FP4 = `906 B/tok`), SSD-resident NVMe `io_uring` Engram (`O_DIRECT` 512 B aligned), and **100% 0-ULP greedy exact parity** (`AR full == AR certified == Speculative == Batch4`). On `2×` Spark, dual-rail ConnectX-7 200GbE RoCEv2 links are auto-paired at startup with `--verbs` omitted.

### Decode, Cold Prefill & Concurrent Batching (`1×`, `2×` & `4×` DGX Spark)

| Profile | Load / Free RAM | Pure AR (`B=1`) | DSpark+SAM Decode (`Prose / Code / JSON / Reason / SAM`) | Cold Prefill (`8K / 32K / 131K`) | `32K` Warm TTFT / Multi-Turn HTTP | Continuous Batching |
|---|---|---:|---|---:|---|---|
| **`4x-native`** (`4×` Spark, 2-Hop RoCEv2, Native `MXFP4`/`MXFP8`/`BF16`) | `8.8–12.5 s` / `7.4–17.2 GiB` | **`65.35 tok/s`** *(peak `66.83`)* | **`101.3 / 110.1 / 123.7 / 100.5 / 273.9`** tok/s *(32K: `115.9–127.3`)* | **`9,149 / 14,430 / 16,660`** pp/s *(Chunk 1 `15,191`; MXFP8 RS4 + packed FP4 `dec20_39`, coalesced MoE scales)* | **`14.2 ms`** Replay (`151.8×`, `10/10` 0-ULP) · **`153.0 ms`** +64t (`16.2×`) · Live `~30K`: **`129.4+ tok/s`** | `B=2/4/8/16/32`: **`135.3 / 178.2 / 260.8 / 343.0 / 435.1`** tok/s *(peak `345.1`, Synth `349.3`)* |
| **`2x-1.4`** (`2×` Spark, RoCEv2, `JANGHT1.4`) | `6.29–7.96 s` / `54.4–60.7 GiB` | **`61.79 tok/s`** | **`89.8 / 110.0 / 127.4 / 105.1 / 311.3`** tok/s *(32K: `140.4`)* | **`6,641 / 9,075`** pp/s *(8K / 32K)* | **`158.6 ms`** (`25.5×`) | `B=2/4/8/16/32`: **`156.9 / 191.8 / 267.2 / 336.1 / 441.2`** tok/s *(Synth `394.6`)* |
| **`2x-3.0`** (`2×` Spark, RoCEv2, `JANGHT3.0`, live HTTP) | `12.34 s` / `10.51 GiB` | **`45.03 tok/s`** | **`61.3 / 102.4–108.8 / 100.9–155.3`** tok/s *(peak `160.4`)* | **`3,683 / 3,979 / 4,081`** pp/s *(16K/32K/64K)* | **`185.0 ms`** (`40.1×`) | `B=2/3/4`: **`93.5 / 108.9 / 120.4`** tok/s |
| **`1x-1.4`** (`1×` Spark, UMA, `JANGHT1.4`) | `12.03–12.27 s` / `10.3–13.1 GiB` | **`37.73 tok/s`** *(HTTP `32.2`)* | **`52.0 / 58.8 / 92.4 / 63.2 / 220.3`** tok/s *(32K: `86.7`, HTTP JSON `122.7`)* | **`3,963 / 4,813`** pp/s *(8K / 32K)* | **`219.6–258.4 ms`** (`37.9×`) | `B=2/4/8/16/32`: **`88.8 / 113.7 / 164.0 / 217.7 / 276.4`** tok/s |

> **Non-lossy 0-ULP verification:** Every configuration above is verified **100% 0-ULP bit-exact** (`ALL PASS (failures=0)` across AR greedy, CUDA Graphs ON vs OFF, DSpark+SAM, all 10 odd/unaligned/32K/COW/pool prefix-cache tests, and batched `B=1..32`), with **0 compiler warnings & 0 register spills** across `sm_120a` and `sm_121a` (`libds41j.so`) and all 6 routed experts active.

### Long-Context Scaling to `1,000,000+` Tokens, NIAH & 0-ULP Prefix Caching (`1×` & `2×` DGX Spark)

All odd/unaligned prefix boundaries (`~137`, `~317`, `~1025`, `~4097` tokens), `cache_prompt: false`, `prompt_cache_key` isolation, and 10-turn agentic zero-duplication (`99.3–99.4%` cached across turns 2–10) verified **0-ULP bit-exact** (`cold_md5 == hit_md5`) on both `1×` and `2×` DGX Spark. Full `1,048,576`-token paged FP4 KV pool uses **`905.8 MiB`** (`906 B/tok`).

| Context Length (Tokens) | `2×` Spark Cold Prefill | `2×` Spark Warm Turn-2 TTFT | `1×` Spark Cold Prefill | `1×` Spark Warm Turn-2 TTFT | NIAH Needle |
|---:|---:|---:|---:|---:|:---:|
| **`14,800`** (~16K) | **`3,682.8 pp/s`** (`4.02 s`) | **`179.3 ms`** (`22.4×`) | **`2,487.3 pp/s`** (`5.95 s`) | **`213.3 ms`** (`27.9×`) | **PASS** |
| **`29,546`** (~32K) | **`3,979.1 pp/s`** (`7.43 s`) | **`185.0 ms`** (`40.1×`) | **`2,666.6 pp/s`** (`11.08 s`) | **`219.6 ms`** (`50.5×`) | **PASS** |
| **`59,037`** (~64K) | **`4,081.1 pp/s`** (`14.47 s`) | **`205.3 ms`** (`70.5×`) | **`2,747.2 pp/s`** (`21.49 s`) | **`229.4 ms`** (`93.7×`) | **PASS** |
| **`235,984`** (~256K) | **`3,797.4 pp/s`** (`62.14 s`) | **`270.1 ms`** (`230.1×`) | **`2,591.9 pp/s`** (`91.05 s`) | **`298.3 ms`** (`305.3×`) | **PASS** |
| **`471,914`** (~512K) | **`3,371.5 pp/s`** (`139.97 s`) | **`384.3 ms`** (`364.2×`) | **`2,375.0 pp/s`** (`198.70 s`) | **`335.7 ms`** (`591.8×`) | **PASS** |
| **`900,057`** (~900K) | **`2,790.5 pp/s`** (`322.54 s`) | **`561.1 ms`** (`574.8×`) | **`2,058.4 pp/s`** (`437.26 s`) | **`523.8 ms`** (`834.7×`) | **PASS** |
| **`1,026,057`** (>1M) | **`2,662.5 pp/s`** (`385.38 s`) | **`602.5 ms`** (`639.7×`) | — | — | **PASS** |

### `4×` DGX Spark (`TP=4`, RoCEv2) — Ergo & Kimi Verified Live HTTP & Engine Performance

Both `4×` Spark runtimes ship prebuilt in [`engines/ergo/bin/ergo_rank`](engines/ergo/bin/ergo_rank) and [`engines/kimi/bin/k3gb10_rank`](engines/kimi/bin/k3gb10_rank) with **100% greedy-exact speculative parity**, full `1M` context, prefix caching, Vision (`MoonViT-V2` on Kimi), and OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) APIs:

| Model (`4×` DGX Spark) | Pure AR (`B=1` Engine / HTTP) | Speculative & Long-Horizon Decode (Live HTTP) | Cold Prefill (`2K / 16K / 38K–47K`) | Harsh Agentic (`B=4` Shared Prefix / Rollback / 38K–47K Refactor) | Details |
|---|---:|---|---:|---|---|
| **`Ergo-UNCENSORED-JANGHT3.0`** | **`27.2`** / **`25.9–26.0 tok/s`** | Prose **`32.1–37.8`** · Reason **`42.7–47.7`** · Code/JSON **`52.0–66.0`** · `46.9K` Refactor **`71.0`** (`110.6` short) tok/s | **`2,051`** (`16K`) / **`1,850 tok/s`** (`46.9K`) | `B=4` `22.9K` TTFT **`0.25–0.83 s`** (**`10.2×` wall**, `59.2` E2E) · `20K` Rollback **`259 ms`** (**`60×`**) · `46.9K` Refactor **`343 ms`** (**`74×`**) · **`46.9K` Parity `True`** | [`engines/ergo/README.md`](engines/ergo/README.md) |
| **`Kimi-K3.1-Pro-CYBER-JANGT`** | **`15.98`** / **`15.18 tok/s`** | Prose **`23.2–31.2`** (`38K`: **`+40%`**) · Reason **`26.15`** · JSON **`34.59`** · `38K` Refactor **`47.7`** (`50.1` short) tok/s | **`641.8`** (`2K`) / **`553.9`** (`16K`) / **`528.6 tok/s`** (`38K`) | `B=4` `18.6K` TTFT **`0.52–2.11 s`** (**`1.84×` wall**, `46.1` sum) · `20K` Rollback **`524 ms`** (**`29×`**) · `38K` Refactor **`731 ms`** (**`59×`**) · **`38K` Parity `True`** | [`engines/kimi/README.md`](engines/kimi/README.md) |
| **`RadixArk/GLM-5.4-NVFP4` + `DFlash2`** *(Wave G6d.5)* | **`23.35–23.40 tok/s`** *(short AR, lossless `1.287170` 1K NLL vs `1.2887` BF16)* · **`16.95 tok/s`** *(4K)* | Native TP=4 `Inferact/GLM-5.4-DFlash2` (`INT6-G32` + fused `conv1+add+rmsnorm` + split-8 top16 + 2-digit BPE counter SAM + silicon-calibrated `choose_verify_k` + in-graph GPU argmax AG + 100% 0-ULP `PARITY_PROSE_128=PASS`): Live HTTP SSE Easy Code **`92.3 tok/s`** · Engine Boilerplate **`87.78 tok/s`** *(Replay **`89.0`**, `95.6%` acc)* · Math **`47.45 tok/s`** *(Replay **`49.1`**, `85.5%` acc)* · Code/HumanEval **`46.03–47.30 tok/s`** *(Replay **`47.9–48.9`**)* · Chat/Raw Prose **`44.49–49.69 tok/s`** *(Replay **`45.6–49.7`**)*, native `<think>` & `<tool_call>` JSON, `DCP=4` exact `ΔNLL=0.000000` (`0.16 / 0.25 / 0.43 / 0.79 GiB/Spark` @ 4K/8K/16K/32K) | **`1,235–1,243`** (`4K`, DCP **`1,232.7`**) / **`1,163.0`** (`8K`, DCP **`1,149.0`**) / **`1,114.2`** (`16K`, DCP **`1,094.0`**) / **`1,080.2 tok/s`** (`32K`, DCP **`1,044.7`**) *(Ulysses-4 64H FP8 MLA + 2Q Indexer + Block-32 MXFP8 + `256×64` MoE + Fused `i32` AR)* | `32K` exact 0-ULP Replay TTFT **`2.03 ms`** (**`15,461×`** speedup, `DCP=4`) · `16K` Replay **`2.19 ms`** (**`6,826×`**) · `8K` Replay **`1.75 ms`** (**`4,071×`**) · `4K` Replay **`1.90 ms`** (**`1,752×`**) | [`engines/glm54/README.md`](engines/glm54/README.md) |
| **`Muse-Glimmer-1.5-30B`** *(`JANG_6M / 4M / H2 / 2D`, `1× / 2× / 4×` Spark)* | `4×`: **`26.2 / 31.2 / 37.5 / 38.3 tok/s`** · `2×`: `15.4–26.1` · `1×`: `9.1–17.5` | Bundled `DFlash2` + Exact 0-ULP Top-2 Tree Fork CTAs (`128/128` & `256/256` 0-ULP on `T=0` & `T=1.0`): **`4×` Spark** `JANG_6M` **`150.8 tok/s`** (`5.77×`, HTTP SSE `64.3`, Prose `54.4`, Code `61.4`) · `JANG_4M` **`160.2 tok/s`** (`5.14×`) · `JANGH2` **`158.2 tok/s`** (`T=1.0` **`124.9`**, Code **`116.5`**) · **`2×` Spark** `JANG_4M` **`118.9`**, `JANGH2` `T=1.0` **`111.2`**, `JANG_6M` **`82.3 tok/s`** · **`1×` Spark** `JANGH2` **`76.7`**, `JANG_6M` **`67.2 tok/s`** | **`4×`**: **`4,822–5,092`** (`2K`) / **`5,726–5,828`** (`8K`) / **`5,347–5,372 tok/s`** (`32K`) · **`2×`**: **`3,925–4,037`** (`8K`) / **`3,575–3,631 tok/s`** (`32K`) · **`1×`**: **`2,113–2,227 tok/s`** (`8K`) | `4×` `30K` NIAH **`6.54–6.56 s`** (`69.7–92.6 tok/s`, **EXACT PASS** all 3) · `2×` `30K` NIAH **`8.38–8.47 s`** (**EXACT PASS**) · Prefix `2048+1`: `417 → 33.2 ms` (`12.6×`) | [`engines/muse/README.md`](engines/muse/README.md) |
| **`lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`** *(`1× / 2× / 4×` Spark, `sm_120a;sm_121a`)* | `4×`: **`57.26–58.18 tok/s`** *(1-Graph RAM Engram)* · `2×`: **`36.71–37.31 tok/s`** · `1×`: **`21.50–21.93 tok/s`** *(`86.88 GiB` RAM, `18.7 GiB` free)* | Inline Zero-KV DP4A `DFly2.1+SAM` (`K=7, conf=0.55`, **0-ULP EXACT PASS** on Prose/Code/Struct): **`4×`** Prose **`82.76`** · Code **`100.68`** · Struct **`160.54`** (`105.6` 32K NIAH) · **`2×`** Prose **`53.73`** · Code **`62.88`** · Struct **`87.92`** · **`1×`** Prose **`30.11`** · Code **`33.94`** · Struct **`36.07 tok/s`** | **`4×`**: **`7,631`** (`4K`) / **`8,200`** (`8K`) / **`8,159`** (`16K`) / **`8,027 tok/s`** (`32K`) · **`2×`**: **`4,283`** (`4K`) / **`4,546`** (`8K`) / **`4,516`** (`16K`) / **`4,454 tok/s`** (`32K`) · **`1×`**: **`2,218`** (`4K`) / **`2,352`** (`8K`) / **`2,351`** (`16K`) / **`2,298 tok/s`** (`32K`) | `4×` `32K` Replay **`0.047 s`** (`32K` NIAH **PASS**, `8,295 tok/s`) · `2×` `32K` Replay **`0.065 s`** (`32K` NIAH **PASS**, `4,570 tok/s`) · `1×` `32K` Replay **`0.107 s`** (`4K–16K`: **`0.097–0.099 s`**, `32K` NIAH **PASS**, `2,427 tok/s`) · Live HTTP+SSE **PASS** (`1×/2×/4×`) | [`engines/hy41/README.md`](engines/hy41/README.md) |
| **`dealignai/Hy4.1-flash-UNCENSORED-{JANGH2, JANG_4M}`** *(`1× / 2×` Spark, `sm_121a`)* | `1× JANGH2`: **`24.57 tok/s`** *(`44.38 GiB` RAM, `27.6 GiB` free)* · `1× JANG_4M`: **`21.42 tok/s`** · `2× JANG_4M`: **`35.87 tok/s`** | `DFly2.1+SAM` (**0-ULP EXACT PASS**): **`1× JANGH2`** Prose **`36.72`** · Code **`37.24`** · Struct **`61.86`** (`47.43` 32K NIAH) · **`1× JANG_4M`** Prose **`30.02`** · Code **`31.81`** · Struct **`49.36`** · **`2× JANG_4M`** Prose **`49.37`** · Code **`52.03`** · Struct **`96.05 tok/s`** | **`1× JANGH2`**: **`2,142 / 2,235 / 2,203 / 2,165 tok/s`** (`4K/8K/16K/32K`) · **`1× JANG_4M`**: **`1,711 tok/s`** (`16K`) · **`2× JANG_4M`**: **`3,118 tok/s`** (`8K`) | `1× JANGH2` Replay **`0.081–0.090 s`** (`4K–32K`) · `32K` NIAH **PASS** on all 3 topologies (`1× JANGH2`, `1× JANG_4M`, `2× JANG_4M`) | [`engines/hy41/README.md`](engines/hy41/README.md) |
| **`dealignai/Ling-3.3-flash-UNCENSORED-{JANGT1.5, JANGHT3.0}`** *(`1× / 2×` Spark, `sm_121a`)* | `2× JANGHT3.0`: **`18.24 tok/s`** · `1× JANGT1.5`: **`10.93 tok/s`** | Clean upstream `inclusionAI/Ling-3.3-flash-dspark` + SAM (**`ΔNLL=0.000000`**, **0-ULP `mismatch=0`**): **`2× JANGHT3.0`** Prose **`31.14–33.17`** · Code **`38.76–41.96`** (`33.80` live SSE) · Long-Ctx **`42.22–52.38`** · Multi-Turn **`53.62`** (`acc=5.05`) · **`1× JANGT1.5`** Prose **`16.87–18.59`** · Code **`21.01–21.58`** · Multi-Turn **`31.60 tok/s`** | **`2× JANGHT3.0`**: **`1,649 / 1,696 / 1,717 / 1,703 tok/s`** (`4K/8K/16K/32K`, 100% deterministic!) · **`1× JANGT1.5`**: **`799.0 tok/s`** (`32K`) | `2×` Replay **`161.3 ms`** (`16K`, `59.1×`) / **`222.0 ms`** (`32K`, `86.7×`) · `32K` NIAH **PASS** (`1×` & `2×` live HTTP `1,608.5 tok/s` E2E) · Full Agent APIs **PASS** | [`engines/ling33/README.md`](engines/ling33/README.md) |

## Verified RTX PRO 6000 Blackwell (`sm_120a`) Performance (Waves 1–5 + Unified API)

Measured on **RTX PRO 6000 Blackwell Max-Q Workstation Edition (`250 W` TDP cap, PCIe Gen5 switchless root complex)** with full 1M KV pool (`900.9–903.0 MiB` cluster total) and Native 1214 Vision active — zero hardcoded thermal/power throttling (standard 600 W RTX PRO 6000 Workstation/Server cards automatically sustain higher SM clocks under `B=8..32` and heavy prefill). All 4 profiles verified **0-ULP bit-exact** (`failures=0`), **0 register spills** across `sm_120a` & `sm_121a`, and **0 `compute-sanitizer` memcheck errors**.

| Profile | VRAM + HostMapped / GPU | Pure AR (`B=1`) | DSpark+SAM (`Prose / Code / JSON / Reason / SAM`) | Cold Prefill (`8K / 32K / 131K`) | `32K` Warm TTFT | Long-Ctx Decode (`32K / 131K / 1M`) | Continuous Batching (`B=4 / 8 / 16 / 32`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`4x-3.0`** | `44.8–55.5 GiB` + `0.00 GiB` | **`165.5 tok/s`** | **`587.6` (synth) · `267.3 / 281.7 / 335.4 / 282.1 / 1,194.0`** tok/s | **`20,390 / 23,187 / 24,924`** tok/s *(1M: `12,852` pp)* | **`59.4 ms`** (`25.2×`) *(HTTP: `23.1 ms`, `61.2×`)* | **`460.4 / 231.4 / 358.0`** tok/s | **`503.0 / 866.4 / 927.9 / 1,319.6`** tok/s |
| **`2x-3.0`** | `91.1 GiB` + `7.0–7.3 GiB` | **`98.8 tok/s`** | `140.2` (synth) · `114.9 / 152.8 / 159.1 / 143.0 / 481.8` tok/s | **`8,551 / 10,458 / 10,793`** tok/s | `205.5 ms` (`16.0×`) | `206.2 / 239.9` tok/s | `226.8 / 302.4` (`B=4/8`) tok/s |
| **`2x-1.4`** | `48.3–48.6 GiB` + `0.00 GiB` | **`130.9 tok/s`** | **`471.7` (synth) · `209.6 / 217.4 / 288.9 / 200.3 / 876.2`** tok/s | **`13,302 / 15,091 / 15,468`** tok/s | **`77.2 ms`** (`29.4×`) | **`276.5 / 311.5`** tok/s | **`403.6 / 561.6 / 634.4 / 936.3`** tok/s |
| **`1x-1.4`** | `90.9 GiB` + `3.6 GiB` | **`78.0 tok/s`** | `265.7` (synth) · `100.2 / 136.3 / 137.7 / 101.1 / 401.7` tok/s | **`5,596 / 6,496 / 6,546`** tok/s | **`175.3 ms`** (`29.5×`) | `130.5 / 225.0` tok/s | `251.8 / 241.9` (`B=4/8`) tok/s |

### Live Production HTTP Server (`janght-serve`, `4x-3.0` + Full API & Distributed GPU Sampling)

| Live HTTP Benchmark (`janght-serve`, real BPE + SSE) | Result |
|---|---|
| **Pure Code 1024 (`T=0.0` greedy)** | **`313.4 tok/s`** (`TTFT = 47.2 ms`) |
| **Pure Code 1024 (`T=0.6, top_p=0.95` distributed GPU radix)** | **`315.8 tok/s`** (`TTFT = 48.6 ms` — **0% sampling overhead!**) |
| **Reasoning 1024 (`thinking: {type: enabled}`)** | **`286.2 tok/s`** (`TTFT = 65.2 ms`) |
| **Cold Prefill `~4K / ~8K / ~16K / ~32K` (HTTP+BPE+SSE)** | **`13,275 / 17,934 / 21,719 / 24,109 tok/s`** (`321.7 / 475.4 / 784.5 / 1,412.9 ms`) |
| **Warm Prefix Hit `~32K` (Turn 2, auto shared-prefix breakpoint)** | **`34,050 / 34,063` cached (`99.96%`), `TTFT = 23.1 ms` (`61.2×` faster!)** |

## Quickstart

Use the unified top-level **`./janght`** CLI (auto-detects **DGX Spark `GB10 sm_121a`** vs **RTX PRO 6000 `sm_120a`** with identical subcommands `discover`, `install`, `pack`, `start`, `restart`, `stop`, `status`, `logs`, `bench`, identical `--engram`/`--engram-dir`, `--bind`/`--listen`/`--port`, `--max-slots`/`--max-conc`, `--kv-tokens`, `--ram-prefix-gib`, `--vision`/`--vision-pack`, `--api-key`, `--model-name`, and graceful `SIGTERM` + `CtrlOp::Shutdown` teardown), or invoke `./janght-spark` / `./janght-rtxpro` directly.

### `1× / 2× / 4×` DGX Spark (`GB10 sm_121a`)

Prebuilt `aarch64` DGX Spark binaries are included in `bin/dgx-spark/` (or rebuild from source via `./janght-spark install`). ConnectX-7 200GbE/400GbE RoCEv2 peer rails are auto-detected and auto-paired at startup:

```bash
# 1. Probe GB10 GPU, UMA RAM, ConnectX-7 RoCEv2 peer pairing, packs & bundled engines
./janght-spark discover

# 2. (Optional) Build from source for sm_121a (or pass --cuda-arch "120a;121a" for dual-arch)
./janght-spark install

# 3. Pack HuggingFace weights once (--tp 1 for JANGHT1.4 on 1x Spark, --tp 2 for JANGHT3.0 on 2x Spark,
#    or --tp 4 / --profile 4x-native for native MXFP4/MXFP8/BF16 DeepSeek-V4.1-Flash-1214 on 4x Spark)
./janght-spark pack --model /path/to/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0 --out ~/models/janght-packs/1214-janght30-tp2 --tp 2
# ./janght-spark pack --profile 4x-native --model /path/to/DeepSeek-V4.1-Flash-1214-UNCENSORED --out ~/models/ds41-native-tp4

# 4. Start unified server (auto-selects 2x-3.0 when a CX7 peer is paired, or 1x-1.4 standalone;
#    also supports --profile 4x-native, --profile 4x-ergo, and --profile 4x-kimi)
./janght-spark start --profile auto --port 8080 --engram-dir ~/models/engram
# ./janght-spark start --profile 4x-native --peers 10.10.100.1:29620,10.10.100.2:29620,10.10.100.3:29620,10.10.100.4:29620 --engram-dir ~/models/engram --vision
./janght-spark status
./janght-spark logs 50
./janght-spark restart
./janght-spark stop
```

### `1× / 2× / 4×` RTX PRO 6000 Blackwell (`sm_120a`)

```bash
# 1. Probe RTX PRO 6000 GPUs, PCIe P2P topology, packs & 1214 Engram (auto-recommends profile)
./janght-rtxpro discover

# 2. Build CUDA sm_120a runtime (libds41j.so, ds41j_pack, ds41j_bench) + Rust janght-serve
./janght-rtxpro install

# 3. Pack HuggingFace weights (one-time setup; --profile or explicit --model/--out/--tp)
./janght-rtxpro pack --profile 4x-3.0

# 4. Start OpenAI (/v1/chat/completions, /v1/responses) + Anthropic (/v1/messages, /anthropic/v1/messages) + Native 1214 VL server
./janght-rtxpro start --profile auto --port 8080 --vision --api-key my-secret-key
./janght-rtxpro status
./janght-rtxpro logs 50
./janght-rtxpro restart
./janght-rtxpro stop

# 5. Run full 0-ULP parity, DSpark+SAM, Sampling, Prefix Cache, Long-Context, Batching & VL suite
./janght-rtxpro bench --profile 4x-3.0 --mode all --probes 3 --vision --test-1m --max-slots 32
```

## Architecture Highlights (`engines/ds41j`)

- **DGX Spark GB10 UMA Frontier Stack (`sm_121a`, strictly guarded by `is_uma` / `sms <= 64`)**:
  - **Auto-Paired Dual-Rail ConnectX-7 RoCEv2 (`TP=2` & Clean-Room Switchless `TP=4` 2-Hop Ring)**: Automatic `/24` subnet HCA pairing (`DirectComm` + `scripts/discover_sparks.sh`), GPU-driven ring AllReduce (`<= 16 KiB` TP2 / `<= 128 KiB` TP4 single-rail low-latency -> `13.9 us` 4-node Graph AR; relay-first `P=4` dual-rail pipelined bulk `AllGather`/`ReduceScatter` across 4×200GbE = `800 Gbps`/node), RDMA 2-hop control mailbox (`~30 us` DSpark prep), startup full-embed replication (0 embed AllReduce), `TP=2/4` row-sharded `engram_wkv`, 4× query-sharded prefill indexer, FP8 pre-AllGather `FFN AG` (`2×` lower RoCEv2 wire traffic), and 11-segment CUDA-Graph capture over RoCEv2.
  - **Bandwidth-Optimal UMA Decode & Native Blackwell `MXFP4` MoE**: Native `MXFP4` routed expert decode (`246.7 GB/s` M=1; contiguous 2,304 B weight + 144 B scale warp-burst `k_mxfp4_down_tc_bn64_k576_l1` hitting **`220–233 GB/s`** at `M=41` with 4-CTA/SM `GRP_MAX=16` up to `M<=64`) & XOR-swizzled `ldmatrix` TC prefill with fused 0-ULP BF16→MXFP8 SwiGLU epilogue (`ds41j_janght_moe.cu`), INT4-g32 dense decode shadow (`ds41j_spark_i4.cu`), Union-Mask single-pass Certified INT4/INT8 LM Head (`M>=17` on 1×, `M>=9` on 2×, `100%` 0-ULP greedy parity), register-shaved 128-reg 0-spill 4-CTA/SM grouped Blackwell JANGT/JANGH MoE (`k_jangh_down_grouped`, `M <= 48`), and `8.5–9.1 GB/s` single-slab UMA weight load (`12.0–12.5 s`).
  - **Frontier Adaptive Speculative Decoding**: Single-pass graphed `B=1..32` batched DSpark (`DS41J_DSPARK_B32_SINGLE=1`) with single-pass INT8 Tensor Core 2-bit shortlist head (`k_dspark_head_i2_tc`, `mma.m16n8k32.s8.s8` reading `d_head_i2_` once across `M=9..96`), iterative multi-block Platt-calibrated `mtp_2_confidence_head` renewal planner (`B=1` + `B=2..32` knapsack), Zero-Duplicate Y-Tree fork inside CUDA Graphs, Baker-renaming & diff-verified Skeleton SAM with in-kernel contradiction-gated 2/3/4-gram soft prior, and exact quantized Cauchy-Schwarz HFD-1214 Lite — zero hard draft-depth caps.
- **Cold Prefill Turbo (`16.7K pp/s` @ 131K / `14.4–15.2K` @ 32K / `9.15K` @ 8K on `4×` Native, `9.07K` on `2×-1.4`, `4.81K` on `1×-1.4`, `4.08K` on `2×-3.0`; `24.9K` on `4×` RTX PRO, `15.5K` on `2×-1.4`, `10.8K` on `2×-3.0`, `6.5K` on `1×`)**:
  - Exact 0-ULP Causal Decoder Pyramid (`Layers 20..39`) + **Decoder Row-Sharding (`L20..L36`) with MXFP8 `reduce_scatter_bf16_fp8` + Packed MXFP4+Router FFN AG**, arbitrary-root 2-hop RoCEv2 scatter (`scatter_bytes_from_rank`), **800Gbps RoCE bulk host control broadcast (`tp4_bcast_host_r0`, offloading 16 KiB JSON FSM bitmasks & 32K–1M prompt token arrays off TCP)**, **Early-L1 + L14 Engram H2D+RoCE scatter overlap** behind L0/L13 MoE (`wait_before_combine` guarded), event-based `sync_stream_or_event` sync, 4-byte coalesced MoE scale stores, templated zero-local-mem MoE router & zero-stack FP64 `sincos_exact_nostack` (**0 warnings, 0 spills, 0 odd-UR `LDGSTS` verified by [`scripts/audit_blackwell_sass.py`](scripts/audit_blackwell_sass.py)**), fused FP8-QDQ `128×4` swizzled FlashAttention epilogue, FP8 `mma.m16n8k32` `k_jangt_pf_e4m3_tc` (`BM=64/128`), 2-half Copy-Engine overlapped Encoder on PCIe P2P, and chained cross-chunk NVMe `io_uring` Engram prefetching (`O_DIRECT` 512 B aligned, 15 s poll timeout + `IORING_OP_ASYNC_CANCEL`, flat FP8 LRU cache).
- **Production Branching Prefix Cache (`ParkedPrefixPool`, `0-ULP` across ALL `M >= 2`)**:
  - Canonical `REDUCTION_SCHEME_NONE` prefill path across all `M` (`!exact_batch_mode()`) guarantees 0-ULP bit-exact parity even on short (`M <= 16`) follow-up suffixes at arbitrary odd/unaligned boundaries.
  - Zero-duplication `900.9–905.8 MiB` 1M paged FP4 KV pool (`906 B/tok`), in-place `adopt_slot` + in-flight `SlotState::Decode` COW sharing, **Exact 100% Prompt Replay (`10 KiB` `final_norm_h` + DSpark SWA snapshot -> `14.2 ms` `32K` Replay TTFT = `151.8×` faster, 10/10 0-ULP bit-exact!)**, decoupled 128-entry `ParkedPrefixPool`, numerical-fault KV quarantine on non-finite logits/hidden states, explicit `cache_breakpoint` + O(N) zero-double-BPE automatic shared-prefix breakpoints (`602.5 ms` warm TTFT @ `1,026,057` tokens on `2×` Spark = `639.7×` faster; `23.1 ms` @ `32K` on `4×` RTX PRO = `61.2×` faster), `bypass_cache` (`cache_prompt: false`), optional Host RAM L2 spill/restore (`DS41J_RAM_PREFIX_GIB`), and VL image content-hash isolation.
- **Unified Production Agent APIs Across All 5 Engines (`ds41j`, `hy41`, `ling33`, `glm54`, `muse`)**:
  - **Endpoints:** `POST /v1/chat/completions`, stateful **`POST /v1/responses` + `GET /v1/responses/{id}` + `DELETE /v1/responses/{id}`** (`previous_response_id` multi-turn history stitching, `instructions`, `store`, bounded LRU eviction, tools + reasoning with accurate `reasoning_tokens`), `POST /v1/messages` & `/anthropic/v1/messages` (with exact `stop_sequence` reporting & `/count_tokens`), `POST /v1/completions` (including `echo: true, logprobs: 1, max_tokens: 0` full OpenAI `tokens`/`token_logprobs`/`text_offset` schema), `POST /tokenize`, `GET`/`HEAD` `/v1/models`, `/v1/models/{id}`, `/health`, `/metrics`, CORS preflight, zero-leak DSML tool-markup suppression when `tools` is absent (`52/52` Rust tests PASS), and `--api-key` constant-time auth.
  - **Compiled JSON Schema FSM + 256-Slot FNV-1a Bitmask LRU:** Zero-dependency structured-output constraint engine supporting `response_format` (`json_object` & full `json_schema` including nested objects, arrays, enums, `anyOf`, numeric/string bounds) and `/v1/responses` `text.format`, with automatic post-`</think>` / post-reasoning activation so models can think freely before emitting schema-guaranteed JSON.
  - **`O(N)` `SpecialTokenTrie` & 4 ms Zero-Overhead Smooth SSE Token Pacer:** Linear-time trie special-token scanning eliminates quadratic BPE DoS on adversarial prompts, while the adaptive 4 ms SSE token pacer smooths bursty speculative / staggered-prefill delivery with zero overhead when no prefill is queued.
  - **Exact Distributed GPU Sampling (`ds41j_affine_head.cu`):** Exact distributed GPU `top_k -> top_p -> min_p` (4-pass 256-bin IEEE-754 float radix across `TP=1/2/4`, 0 spills, rank-invariant tie-break) + exact HF `repetition_penalty` + OpenAI `presence_penalty` / `frequency_penalty` with **zero decode slowdown**.
  - Full `thinking: {type: disabled|enabled|adaptive}`, `reasoning.effort` / `output_config.effort` / `chat_template_kwargs.{enable_thinking,reasoning_effort}`, `stream_options.include_usage`, dynamic `max_model_len - prompt_len` token cap, `prompt_cache_key`, `cache_prompt: false`, Anthropic `cache_control` + `cache_creation/read_input_tokens`, DSML/ATEM tool-call parsing, and trailing assistant prefill (`prefix: true`).
  - Unified graceful shutdown (`SIGINT`/`SIGTERM` HTTP drain -> engine close -> `CtrlOp::Shutdown` broadcast to both PCIe P2P and RoCEv2 worker ranks; both `ds41j_worker` and `janght-serve --worker` supported).

## Directory Layout

```text
janght-cuda/
├── janght                   # Top-level auto-detecting unified CLI (routes Spark GB10 vs RTX PRO 6000)
├── janght-spark             # Unified 1x/2x/4x DGX Spark (GB10 sm_121a) CLI
├── janght-rtxpro            # Unified 1x/2x/4x RTX PRO 6000 Blackwell (sm_120a) CLI
├── NOTICE.md                # Third-party notices & historical provenance
├── bin/
│   └── dgx-spark/           # Prebuilt aarch64 binaries (libds41j.so, janght-serve, ds41j_worker, ds41j_pack, libglm54.so, glm54_serve, glm54_worker, glm54_pack)
├── docs/
│   └── RTX_PRO_HANDOFF.md   # Architecture notes for RTX PRO Blackwell sm_120a port
├── engines/
│   ├── ds41j/               # Unified DeepSeek-V4.1-Flash-1214 JANGHT CUDA/C++/Rust engine (Spark + RTX PRO)
│   │   ├── include/         # Clean-room janght_capi.h C ABI + internal CUDA engine headers
│   │   ├── serve/           # Clean-room Rust janght-serve (OpenAI /v1/chat/completions + stateful /v1/responses, JSON FSM, Anthropic, VL, auth)
│   │   └── scripts/         # janght-spark & janght-rtxpro launchers
│   ├── ergo/                # Ergo-UNCENSORED-JANGHT3.0 4x DGX Spark runtime (DSpark)
│   ├── glm54/               # RadixArk/GLM-5.4-NVFP4 4x DGX Spark runtime (GlmLoop + DCP=4 + DSA + NVFP4 MoE + DFlash2)
│   ├── hy41/                # Hy4.1-flash NVFP4 / JANGH2 / JANG_4M 1x/2x/4x DGX Spark runtime (Hybrid MLA + LatentMoE + DFly2.1 + prebuilt bin/dgx-spark/)
│   ├── kimi/                # Kimi-K3.1-Pro-CYBER-JANGT 4x DGX Spark runtime (DFlash2)
│   ├── ling33/              # Ling-3.3-flash JANGT1.5 / JANGHT3.0 1x/2x DGX Spark runtime (63 KDA + 9 CSA-MLA + 256E JANGT/JANGH MoE + DSpark)
│   └── muse/                # Muse-Glimmer-1.5-30B 1x/2x/4x DGX Spark runtime (All JANG Quants + DFlash2 + PIPE-4 MXFP8 + prebuilt bin/dgx-spark/)
└── scripts/
    ├── audit_blackwell_sass.py # Blackwell sm_120a/sm_121a SASS verifier (0 odd-UR LDGSTS, local-mem audit)
    └── discover_sparks.sh      # ConnectX-7 200GbE/400GbE RoCEv2 peer & HCA auto-pairing probe
```

## Running the frontend tests (no GPU needed)

The `janght-serve` HTTP/tokenizer/API tests run against a clean-room CPU mock of the `janght_capi.h` engine ABI:

```bash
make -C engines/ds41j/tests/mock          # builds engines/ds41j/build/libjanght_mock.{so,dylib}
cd engines/ds41j/serve && cargo test --release --locked
```

CI runs the same steps on Linux x86_64, Linux arm64 and macOS (`.github/workflows/frontend-tests.yml`).

## Community Contributors

Big thanks to the community contributors whose PRs have been verified on DGX Spark hardware and merged into `janght-cuda` (see [`NOTICE.md`](NOTICE.md) for full details):

- **[@ilonalumina](https://github.com/ilonalumina)** ([Issue #33](https://github.com/jjang-ai/janght-cuda/issues/33) / [PR #34](https://github.com/jjang-ai/janght-cuda/pull/34)) — 2D axial RoPE pairing fix in `ds41j_vision.cu`, restoring exact OCR and fine spatial detail in native 1214 Vision inference.
- **[@Blackwellboy](https://github.com/Blackwellboy)** ([PRs #13–#32](https://github.com/jjang-ai/janght-cuda/pulls?q=is%3Apr+author%3ABlackwellboy+is%3Amerged), **PRs #35–#66**, **PRs #68–#102**, & **PRs #103–#239**) — 210+-PR reliability, parity, API, and optimization series across `ds41j`, `hy41`, `ling33`, `glm54`, and `muse`:
  - **PRs #13–#32:** short-prompt decode-path MoE, 8192 prefill chunks, 1-token prompt-cache parity fix, 160-checkpoint UMA cap, TCP spin-poll & RDMA control mailbox, 8-block fused-exchange mHC combine, 2× Spark RoCE row-sharded prefill, L2 dense weight prefetch, side-stream attention/drafter overlap & expert rotation, drafter chain early-stop, measured verify-row pricing, CopyJudge adaptive lookup trust & chain knobs, Y-tree free-slot preservation, seeded `temperature > 0` speculation for 1–8 users, single-exchange `top_k`/`top_p`/`min_p` sampling, and opt-in own-row expert trimming.
  - **PRs #35–#54** *(adapted onto clean-room `janght-serve` & `ds41j` and verified on `4×` DGX Spark)*: `DS41_DEFAULT_TOP_P`/`DS41_DEFAULT_TOP_K` defaults (#35), arm64 CUDA 13.0 `spark-build.yml` CI (#36), `DS41J_EXACT_TURNS` exact multi-turn replay (#37), `DS41J_CKPT_MAX` + `SkeletonSam::release()` + donor-to-pool demotion + `DS41_MIN_FREE_MIB` floor & `/metrics` memory gauges (#38), `/metrics` prompt computed/cached & prefill seconds (#39), `drop_thinking` / `DS41_DROP_THINKING` & `encoding_golden.py` (#40), image-grid key in `hash_f32_patches` (#41), cuBLASLt refusal fallbacks + `ds41j_mxfp8_layout.h` + `test_woa_fallback_layout` (#42), 4× Spark multi-node designs & features — RoCE TP=4 (#43, #44), single-exchange 4× `top_k`/`top_p`/`min_p` (#45), `Tp4Guard` bounded startup/transfers/shutdown (#46), row-sharded prefill / DP-Heads / 16K odd-tail splitting / boundary-only window-KV / DP-Shared (#47–#51), expanded 4× startup consensus check (#52), `DS41_COMPLETION_TAIL` repeat-prompt auto breakpoint & 1-point trim (#53), and `DS41J_ANSWER_TURNS` decode interleaving (#54).
  - **PRs #55–#66** *(verified on CPU, Rust `35/35`, and `1×`/`2×`/`4×` DGX Spark silicon with 0 spills & 0-ULP parity)*: 4×/2× DSpark startup consensus vote (#55), non-finite router top-k score guard across all 4 CUDA selectors (#56), Engram startup validation, short-read retry & zero-overhead piggybacked `JANGHT_ERR_ENGRAM` batch rejection (#57), single prompt-endpoint checkpoint capture on 1-token/EOS/cancel finish (#58), nested DSML tool-call markup preservation & UTF-8 boundary crash fix in `janght-serve` (#59), per-Spark own-row local Engram fetching (`DS41J_ENGRAM_OWN`, up to `+15.9%` cold prefill when every Spark holds local Engram tables) (#60), per-worker `io_uring` partial-ring fallback & per-rank `io_uring` startup diagnostics + `test_engram_rings.py` (#61), early-scatter Layer-14 Engram read-failure stop guard (#62), `pidfd`-verified `janght-spark` process/worker lifecycle management (`spark_pid.py`, per-launch worker records, startup rollback) + 2-Spark final `tcp_barrier()` error check (#63), opt-in `DS41J_PF_ALIGN` (16..2048 power-of-2 tail alignment + `test_prefill_pieces.py`, up to `+30%` on non-2048-aligned HTTP prompts) (#64), `DS41_COMPLETION_TAIL=0` default in `janght-serve` fixing unaligned `/v1/completions` cold-prefill splits (`+21–45%`) (#65), and 16 GiB free-memory threshold for 16,384-token prefill chunks on 4× DGX Spark (`+13%` at 81K with per-Spark Engram tables) (#66).
  - **PRs #68–#102** *(33 PRs audited, adapted, and verified across `ds41j`, `hy41`, `glm54`, and `muse` on CPU + `4×` DGX Spark)*:
    - **`ds41j` & `janght-serve` (19 PRs):** Engram n-gram stop at `kImageTokenId` (#69), WebP vision input (#70), real decoder QKV gather row widths (#72), full BF16 routed-down scratch sizing (#74), idle loop fix after cancel (#75), free vision tensors on rejected submit (#76), reject JANGT `jt_ocol > 8` (#77), `spark_pid.py` `(deleted)` suffix strip (#79), parallel tool result ordering (#82), `ds41j_pack` `--out == --model` tokenizer guard (#87), `/v1/responses` `function_call_output` content-block arrays (#88), `block_in_place` vision decode & recv (#89), cut-prompt light-cone prefix reuse guard (#90), `/v1/responses` incomplete status, clock-seeded IDs, 413 drain, `O(N)` headers & CORS (#92), restored-chat ring sync, ctx/BF16-down/draft-stack guards (#93), `janght-spark`/`janght-rtxpro` option forwarding, `/proc/pid/exe` checks & path quoting (#94), graceful KV-pool-full refusal with adopted-slot restoration (#98), alternating `TP=2` startup RDMA receive slots (#99), and missing `__syncthreads()` on skipped `k_merge_split_topk_512` split (#102).
    - **`hy41` (8 PRs):** exact `temperature > 0` speculative residual redraw (#68), >512-token SWA multi-row ring fix (#78), `--max-seq` prompt limit guard (#80), full JSON request parser (#81), SWA overwritten-prefix reuse guard (#83), thinking/finish-reason/UTF-8/BPE/`--host localhost` hardening (#96), sparse attention barrier, atomic pack headers & launcher flags (#97), and client disconnect / 30 s socket timeout engine release (#100).
    - **`glm54` (5 PRs):** malformed-request infinite-loop fix (#85), HTTP error on refused engine requests (#86), streamed tool calls, prefix reuse, request fields & atomic packs (#91), client disconnect / 30 s socket timeout + `SIGTERM` wakeup (#101), and missing skip-tile `__syncthreads()` barriers across all 4 sparse MLA prefill kernels + `bench_batch` buffer fix (#102).
    - **`muse` (2 PRs):** stop cleanly at KV context limit (#84), and lost-backend error reporting, null/optional tool args, stop strings & streaming usage (#95).
  - **PRs #103–#239** *(130+ PRs audited, adapted, and verified across `ds41j`, `hy41`, `ling33`, `glm54`, and `muse` on CPU + real DGX Spark silicon)*:
    - **`ling33` (27 PRs):** whole UTF-8 & exact stop strings (#190), exact BPE split rules (#191), tool calls on all 3 chat routes (#192), atomic pack publishing & `--replace-dspark` `flock` safety (#193, #225), launcher PID ownership & safe pre-restart validation (#194, #200, #213), missing-tensor pack guard (#195), 2-Spark startup sync (#203), EOS-at-limit `finish_reason` (#211), chunked HTTP request body decoding (#212), `generation_config.json` defaults (#217), UMA `/proc/meminfo` `MemAvailable` multi-turn prefix checkpoints (#218), deterministic CSA top-512 & fixed-step MoE long prefill (#219), `POLLRDHUP` peer-loss fail-fast (#220), 30 s stalled-client socket timeouts (#221), `/v1/completions` list/ID prompts (#222), cut-off tool calls returned as text (#223), FP16 rounding carry fix (#224), `skeleton_sam_match` newest-word copy fix (+6.7% file copying, #227), full-context utilization (#230), `--conf-stop` sampled draft broadcast (#235), rail-failure link consensus & 0-rail graph guard (#236), drafter SWA-2048 ring race fix & checkpoint save/restore (#237), sampled SAM suffix copying + drafter `top_k` (`33.6 → 45.2 tok/s` on 2× Spark, #238), and long system-prompt checkpointing (`3.76 s → 0.17 s`) + repeated greedy prompt logit reuse (`1.32 s → 0.01 s`, #239).
    - **`hy41` (19+ PRs):** `--host localhost` bind & clean stop (#103), peer-loss watch (#105), response IDs/schemas/events/disconnects (#107, #112, #172–#174), DFly2.1 + JSON schema (#118), status & stray-connection guards (#175, #176), exact BPE/tool-history/sampled-SAM (#186–#188), pack format validation (#202), deterministic long prefill (#204), multi-chunk prefill cancel & half-closed stream probe (#209, #210), 746 MiB NVFP4 `d_pair_out` reclamation (#215), 16-weight/step vectorized 3-bit JANGH decode (#216), and full tool calling (`tools`, `tool_choice`, `parallel_tool_calls`, XML+JSON calls across Chat/Responses/Messages, #232).
    - **`ds41j`, `glm54`, & `muse` (85+ PRs):** `ds41j` startup embed consensus, 4-Spark ring overwrite guard, queued-client disconnect skip, worker-exit teardown wait, short cached-suffix parity, 16-bit TP=2 prefill exchange (`122/170 → 169/170` continued-reply consistency & `6,132/6,132` exact token losses), and shared output-head capability vote (`#104, #111, #114, #117, #182, #201, #207, #214, #223, #228, #229, #233, #234`), `glm54` exact BPE/templates, `max_completion_tokens`, required tools, empty chat validation & `test_skip_barriers` fix (`#103, #109, #113, #117, #189, #196, #205, #231`), and `muse` tool calls in `/v1/responses`, `tool_choice: "none"`, `--local --tp` validation, cut-off tool calls, and exact draft-vs-AR split-KV parity (`#103, #110, #116, #169–#171, #177–#180, #183–#185, #206, #223, #226`).

## License & Attribution

MIT License. See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

**Historical provenance note:** Earlier revisions of `janght-cuda` previously used the MIT-licensed `ds41-serve` Rust HTTP/API frontend (`engines/ds41j/front/`) and `ds41_fast.h` C ABI header from [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) by Zbigniew Majewski (`@knapcio`, `Copyright (c) 2026 ds41-fast contributors`). **0% of model inference itself** (all C++/CUDA kernels, JANGHT/MXFP8 quantization, Blackwell attention/MoE, DSpark+SAM speculative decoding, 1M paged FP4 KV cache, NVMe `io_uring` Engram, Vision ViT kernels, ConnectX-7 RoCEv2 / PCIe P2P tensor parallelism, and the `ergo`/`kimi` engines) **was ever dependent on `knapcio/ds41-fast`**. An earlier version of our `LICENSE` and `README.md` erroneously attributed `ds41-fast` to Christopher Owen — that misattribution has been corrected (no code in `janght-cuda` originated from Christopher Owen). All `ds41-fast` components have since been completely removed and replaced by our clean-room `janght-serve` (`engines/ds41j/serve/`) and `janght_capi.h` (`engines/ds41j/include/janght_capi.h`), so `janght-cuda` no longer uses any code from `knapcio/ds41-fast`.
