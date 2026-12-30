# Third-Party Notices & Historical Provenance

## Historical Provenance — `knapcio/ds41-fast` (No Longer Used)

Earlier revisions of `janght-cuda` **previously used** the MIT-licensed Rust
HTTP/tokenizer frontend (`ds41-serve` under `engines/ds41j/front/`, plus
prebuilt `bin/dgx-spark/ds41-serve`) and C ABI header
(`engines/ds41j/include/ds41_fast.h`) from:

- **Project:** [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)
- **Author:** Zbigniew Majewski (`@knapcio`)
- **Copyright:** `Copyright (c) 2026 ds41-fast contributors`
- **License:** MIT License

An earlier notice in `LICENSE` and `README.md` erroneously credited `ds41-fast`
to Christopher Owen. That was a mistake — `ds41-fast` is the work of Zbigniew
Majewski (`@knapcio`), and no code in `janght-cuda` came from Christopher Owen.

**Current status:** `janght-cuda` **no longer uses any code from
`knapcio/ds41-fast`**. All `ds41-fast` files (`engines/ds41j/front/`,
`engines/ds41j/include/ds41_fast.h`, `engines/ds41j/tests/mock/ds41_mock.c`,
and `bin/dgx-spark/ds41-serve`) have been completely removed and replaced with
our clean-room implementation:

- `engines/ds41j/include/janght_capi.h` — clean-room C ABI (`JANGHT_CAPI_VERSION 1`)
- `engines/ds41j/serve/` (`janght-serve`) — clean-room Rust OpenAI / Responses /
  Anthropic / Vision HTTP server built on standard open-source crates
- `engines/ds41j/tests/mock/janght_mock.c` — clean-room CPU mock engine for CI

**Zero inference dependency:** **0% of model inference was ever dependent on
`knapcio/ds41-fast`.** The entire C++/CUDA inference engine
(`engines/ds41j/src/`, `engines/ds41j/include/ds41j_*.h` — including all JANGHT
and MXFP8 quantization kernels, Blackwell MoE/attention kernels, DSpark+SAM
speculative decoding, 1M paged FP4 KV cache, NVMe `io_uring` Engram, Vision ViT
kernels, and ConnectX-7 RoCEv2 / PCIe P2P tensor parallelism), as well as
`engines/ergo/` and `engines/kimi/`, were 100% independently written for
`janght-cuda` and never used or derived from `ds41-fast`. Only the outer
HTTP/API/tokenizer frontend (`ds41-serve`) and its C ABI header (`ds41_fast.h`)
had previously been taken from `knapcio/ds41-fast`, and those have now been
completely removed and replaced clean-room.

---

## Community Contributors & Attribution

We gratefully credit the following community contributors whose work has been
reviewed, verified on hardware, and merged into `janght-cuda`:

- **Ilona Lumina / QP (`@ilonalumina`)** — [Issue #33](https://github.com/jjang-ai/janght-cuda/issues/33) /
  [PR #34](https://github.com/jjang-ai/janght-cuda/pull/34): Diagnosed and fixed
  the 2D axial RoPE dimension pairing bug in `engines/ds41j/src/kernels/ds41j_vision.cu`
  (`(d, d + 32)` half-split matching DeepSeek-V4.1's reference `vision.py`),
  restoring verbatim OCR and fine spatial detail in native 1214 Vision inference.
- **`@Blackwellboy`** *(co-authored with Claude Opus / Claude Code)* —
  [PRs #13–#32](https://github.com/jjang-ai/janght-cuda/pulls?q=is%3Apr+author%3ABlackwellboy+is%3Amerged),
  **PRs #35–#66**, **PRs #68–#102**, and **PRs #103–#239** (210+ PRs reviewed,
  adapted, and verified across `ds41j`, `hy41`, `ling33`, `glm54`, and `muse` on
  real DGX Spark silicon):
  - **PRs #13–#32:** short-prompt decode-path MoE (#13), 8192-token 2× Spark
    prefill chunks (#14), 1-token prompt-cache parity fix (#15), Spark UMA
    160-checkpoint pool cap (#16), TCP control spin-poll (#17), RDMA decode-step
    control mailbox (#18), 8-block fused-exchange mHC combine (#19), 2× Spark
    RoCE row-sharded prefill (#20), L2 dense weight prefetch (#21), side-stream
    attention/drafter overlap (#22), side-stream expert input rotation (#23),
    drafter main-chain early stop (#24), measured single-user verify-row pricing
    (#25), CopyJudge adaptive lookup trust (#26) and chain tuning knobs (#27),
    Y-tree free-slot preservation (#28), deterministic seeded speculation at
    `temperature > 0` for 1–8 users (#29, #31), single-exchange 2× Spark
    `top_k`/`top_p`/`min_p` sampling (#30), and opt-in own-row expert trimming
    (#32).
  - **PRs #35–#54:** `DS41_DEFAULT_TOP_P`/`DS41_DEFAULT_TOP_K` server defaults
    (#35), arm64 CUDA 13.0 `spark-build.yml` CI workflow (#36), `DS41J_EXACT_TURNS`
    exact multi-turn replay (#37), `DS41J_CKPT_MAX` global checkpoint cap +
    `SkeletonSam::release()` + donor-to-pool demotion + `DS41_MIN_FREE_MIB`
    memory floor & `/metrics` memory gauges (#38), `/metrics` prompt computed /
    cached tokens & prefill seconds (#39), `drop_thinking` / `DS41_DROP_THINKING`
    prompt option & `encoding_golden.py` (#40), image-grid dimensions & non-zero
    guard in `hash_f32_patches` (#41), cuBLASLt refusal fallbacks +
    `ds41j_mxfp8_layout.h` + `test_woa_fallback_layout.cpp` (#42), 4× DGX Spark
    multi-node architecture & prefill designs — RoCEv2 TP=4 (#43, #44), single-
    exchange 4× `top_k`/`top_p`/`min_p` sampling (#45), `Tp4Guard` bounded
    startup/transfers/shutdown (#46), row-sharded prefill (#47), all-head
    data-parallel encoder attention (#48), 16K prefill pieces, pre-sized router
    scratch & odd-tail piece splitting (#49), boundary-only window-KV tail (#50),
    whole shared expert on own rows (#51), expanded 4× startup settings
    consensus check (#52), `DS41_COMPLETION_TAIL` repeat-prompt auto cache
    breakpoint & 1-point trim (#53), and `DS41J_ANSWER_TURNS` decode
    interleaving during long prefill (#54).
  - **PRs #55–#66:** 4×/2× DSpark startup consensus vote (#55), non-finite router
    top-k guard (#56), Engram startup validation & short-read retry (#57),
    prompt-endpoint checkpoint capture (#58), nested DSML tool markup & UTF-8
    boundary fix (#59), per-Spark own-row local Engram (`DS41J_ENGRAM_OWN`) (#60),
    `io_uring` partial-ring fallback & diagnostics (#61), Layer-14 Engram
    read-failure guard (#62), `pidfd`-verified `janght-spark` lifecycle (`spark_pid.py`)
    (#63), opt-in `DS41J_PF_ALIGN` tail alignment (#64), `DS41_COMPLETION_TAIL=0`
    default (#65), and 16 GiB free-RAM threshold for 16K prefill chunks (#66).
  - **PRs #68–#102:** 33 reliability, API, parity, barrier, and concurrency PRs across
    `ds41j`/`janght-serve` (#69, #70, #72, #74, #75, #76, #77, #79, #82, #87,
    #88, #89, #90, #92, #93, #94, #98, #99, #102), `hy41` (#68, #78, #80, #81, #83,
    #96, #97, #100), `glm54` (#85, #86, #91, #101, #102), and `muse` (#84, #95).
  - **PRs #103–#239:** 130+ reliability, determinism, parity, kernel, packer,
    launcher, tool-calling, and Production Agent API PRs across `ling33`
    (#190–#195, #200, #203, #211–#213, #217–#225, #227, #230, #235–#239), `hy41`
    (#103, #105, #107, #112, #118, #172–#176, #186–#188, #202, #204, #209, #210,
    #215, #216, #232), `ds41j`/`janght-serve` (#104, #108, #111, #114, #115,
    #117, #182, #201, #207, #214, #223, #228, #229, #233, #234), `glm54` (#103,
    #109, #113, #117, #189, #196, #205, #231), and `muse` (#103, #110, #116,
    #169–#171, #177–#180, #183–#185, #206, #223, #226).

---

## Model & Quantization Creators

- **`dealignai`** — JANGHT / JANGT / JANGH / JANG quantized checkpoints
  (`DeepSeek-V4.1-Flash-1214-UNCENSORED-*`, `Ergo-UNCENSORED-JANGHT3.0`,
  `Kimi-K3.1-Pro-CYBER-JANGT`, `Muse-Glimmer-1.5-30B-UNCENSORED-*`,
  `Hy4.1-flash-UNCENSORED-{JANGH2,JANG_4M}`, `Ling-3.3-flash-UNCENSORED-{JANGT1.5,JANGHT3.0}`).
- **`lyber-ai`** — `lyber-ai/Hy4.1-Flash-Cyber-NVFP4` and `lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4` (based on `tencent/Hy4.1-flash`).
- **`inclusionAI`** — `inclusionAI/Ling-3.3-flash` and `inclusionAI/Ling-3.3-flash-dspark`.
- **`RadixArk` & `Inferact`** — `RadixArk/GLM-5.4-NVFP4` and `Inferact/GLM-5.4-DFlash2`.

---

## Specifications & Model Formats

- **DeepSeek-V4.1-1214 Chat / DSML Encoding & Vision Preprocessing Specifications**
  - Source: DeepSeek AI official `encoding/encoding.py` and `inference/image_processor.py`
  - License: MIT License
  - Used as the public format specification for `engines/ds41j/serve/src/template.rs`,
    `dsml.rs`, and `vision.rs`.

---

## Open-Source Dependencies (`engines/ds41j/serve/Cargo.toml`)

`janght-serve` builds on the following open-source Rust crates (all MIT / Apache-2.0
/ ISC / BSD permissive licenses; see `engines/ds41j/serve/Cargo.lock` for exact
pinned versions):

- `tokio` (MIT) — asynchronous runtime and TCP/Unix socket I/O
- `httparse` (MIT / Apache-2.0) — HTTP/1.1 request parser
- `serde` & `serde_json` (MIT / Apache-2.0) — JSON serialization/deserialization
- `tokenizers` (Apache-2.0) — HuggingFace fast BPE tokenizer with pure-Rust `fancy-regex`
- `image` (MIT / Apache-2.0) — pure-Rust PNG and JPEG image decoding
- `base64` (MIT / Apache-2.0) — RFC 4648 base64 decoding
- `libloading` (ISC) — dynamic shared-library (`libds41j.so`) loading
- `rayon` (MIT / Apache-2.0) — parallel long-prompt literal tokenization
- `rand` (MIT / Apache-2.0) — default request seed generation
- `libc` (MIT / Apache-2.0) — POSIX signal handling and non-blocking socket EOF checks

---

## Open-Source Dependencies (`engines/hy41/include/third_party/`)

- **`stb_image.h` (`v2.34`)** — Sean Barrett & contributors (Public Domain / MIT dual-license):
  zero-dependency C/C++ PNG/JPEG/BMP/GIF/TGA/PNM image decoder used by `engines/hy41/src/server/hy41_image.cpp` for native Hy4.1 Vision-Language (`VL`) inference.
