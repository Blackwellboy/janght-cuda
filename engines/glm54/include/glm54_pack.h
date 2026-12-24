#pragma once

#include "glm54_config.h"

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace glm54 {

// ============================================================================
// rank{r}.glm54 Binary Pack Format (4 KiB O_DIRECT aligned)
//
// Zero-overhead binary slab designed for 8-thread O_DIRECT streaming into a
// single 256B-aligned cudaMalloc allocation on DGX Spark GB10 UMA (0 bytes of
// Linux page cache overhead!).
// ============================================================================

inline constexpr char     kPackMagic[8]   = {'G', 'L', 'M', '5', '4', 'P', 'K', '1'};
inline constexpr uint32_t kPackVersion    = 1u;
inline constexpr size_t   kPackAlign      = 4096ULL;

inline constexpr uint32_t kPackFlagHasMtp     = (1u << 0);
inline constexpr uint32_t kPackFlagMtpNvfp4   = (1u << 1); // MTP L78 routed experts packed to NVFP4 (saves 3.23 GiB/rank, 0-ULP target!)
inline constexpr uint32_t kPackFlagHasVision  = (1u << 2); // Rank 0 embeds model.visual.* weights
inline constexpr uint32_t kPackFlagDFlash2    = (1u << 3); // Sidecar Inferact/GLM-5.4-DFlash2 TP-sharded drafter pack

enum TensorDtype : uint32_t {
    kDtypeBF16   = 0,
    kDtypeFP32   = 1,
    kDtypeU8     = 2, // NVFP4 packed E2M1 nibbles (lo = even k, hi = odd k)
    kDtypeFP8E4M3 = 3, // NVFP4 block-16 scales (ue4m3 / E4M3FN non-negative)
};

struct alignas(64) PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t flags;
    uint32_t num_entries;
    uint32_t pad0;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint8_t  model_hash[32];
    uint8_t  reserved[4096 - 8 - 24 - 24 - 32];
};
static_assert(sizeof(PackHeader) == 4096, "PackHeader must be 4096 bytes");

struct PackEntry {
    char     name[112];
    uint64_t offset;      // relative to file start (always 4096B aligned)
    uint64_t nbytes;      // exact payload bytes
    uint32_t dtype;       // TensorDtype
    uint32_t ndim;
    uint32_t shape[4];
};
static_assert(sizeof(PackEntry) == 152, "PackEntry size check");

// ============================================================================
// Device Weight View Structs (populated by LoadedRankWeights::load_from_pack)
// ============================================================================

inline constexpr int kFp8GroupSize = 64; // 96x finer than per-row -> near-0 NLL delta!

struct Fp8Weight {
    const uint8_t*  w    = nullptr; // 0(FP8-G64): [N,K] u8 | 1(INT6-G32): [N,3*(K/64)] u4 | 2(NVFP4-G16): [N,K/2] u8 | 3(INT8-G32): [N,K] s8
    const uint16_t* s    = nullptr; // 0(FP8-G64): [N,K/64] bf16 | 1(INT6-G32): [N,K/32] bf16 | 2(NVFP4-G16): [N,K/16] ue4m3 | 3(INT8-G32): [N,K/32] bf16
    const float*    s2   = nullptr; // 2(NVFP4-G16) only: [N] FP32 per-row global scale
    uint8_t         quant_mode = 0; // 0 = FP8-G64, 1 = Contiguous INT6-G32, 2 = NVFP4-G16, 3 = Exact INT8-G32
    bool            transposed = false; // true for w_uk stored as [H, 512, 192]
    bool valid()   const noexcept { return w != nullptr && s != nullptr; }
    bool is_int6() const noexcept { return quant_mode == 1; }
    bool is_nvfp4()const noexcept { return quant_mode == 2; }
    bool is_int8() const noexcept { return quant_mode == 3; }
};

struct AttnWeights {
    const void* qkv_a_w   = nullptr; // [qkv_a_count, 6144] BF16 (TP row-sharded fused [q_a; kv_a])
    const void* q_a_norm  = nullptr; // [2048] BF16
    const void* kv_a_norm = nullptr; // [512] BF16
    const void* q_b_w     = nullptr; // [heads_count * 256, 2048] BF16 (TP head-sharded)
    const void* w_uk      = nullptr; // [heads_count, 192, 512] BF16 (absorbed K projection)
    const void* w_uv      = nullptr; // [heads_count, 256, 512] BF16 (absorbed V projection)
    const void* o_proj_w  = nullptr; // [6144, heads_count * 256] BF16 (TP col-sharded)

    // Optional streaming per-row FP8 E4M3FN projections (--fp8-attn -> 2x faster, saves ~5 GiB/rank!)
    Fp8Weight   qkv_a_fp8{};
    Fp8Weight   q_b_fp8{};
    Fp8Weight   w_uk_fp8{};
    Fp8Weight   w_uv_fp8{};
    Fp8Weight   o_proj_fp8{};

    // Full DSA Indexer weights (non-null ONLY when is_full_indexer_layer(layer))
    bool        has_indexer = false;
    const void* idx_wq_b    = nullptr; // [4096, 2048] BF16
    const void* idx_wk      = nullptr; // [128, 6144] BF16
    const float* idx_kn_w   = nullptr; // [128] FP32
    const float* idx_kn_b   = nullptr; // [128] FP32
    const void* idx_wproj   = nullptr; // [32, 6144] BF16
    Fp8Weight   idx_wk_fp8{};
};

struct DenseMlpWeights {
    const void* gate_up_w = nullptr; // [2 * dense_i_count, 6144] BF16 (row-sharded [gate; up])
    const void* down_w    = nullptr; // [6144, dense_i_count] BF16 (col-sharded)
    Fp8Weight   gate_up_fp8{};
    Fp8Weight   down_fp8{};
};

struct MoeLayerWeights {
    // Router (replicated, FP32 logits per config.moe_router_dtype="float32")
    const void*  router_w    = nullptr; // [256, 6144] BF16
    const float* router_bias = nullptr; // [256] FP32 (e_score_correction_bias)
    Fp8Weight    router_fp8{};

    // Shared expert (TP sharded, BF16 or optional per-row FP8 E4M3FN)
    const void*  sh_gate_up_w = nullptr; // [2 * moe_i_count, 6144] BF16 ([gate; up])
    const void*  sh_down_w    = nullptr; // [6144, moe_i_count] BF16
    Fp8Weight    sh_gate_up_fp8{};
    Fp8Weight    sh_down_fp8{};

    // 256 Routed Experts (TP sharded, NVFP4 W4A4 group_size=16)
    bool           routed_is_bf16 = false; // true ONLY if MTP layer packed with --mtp-bf16
    const uint8_t* exp_gate_w     = nullptr; // [256, moe_i_count, 3072] U8 (E2M1)
    const uint8_t* exp_gate_s     = nullptr; // [256, moe_i_count, 384]  U8 (F8_E4M3)
    const uint8_t* exp_up_w       = nullptr; // [256, moe_i_count, 3072] U8
    const uint8_t* exp_up_s       = nullptr; // [256, moe_i_count, 384]  U8
    const uint8_t* exp_dn_w       = nullptr; // [256, 6144, moe_i_count/2] U8 (256B/row on TP=4!)
    const uint8_t* exp_dn_s       = nullptr; // [256, 6144, moe_i_count/16] U8 (32B/row on TP=4!)
    const float*   exp_scales2    = nullptr; // [256, 6] FP32: {gate_ws2, gate_ins, up_ws2, up_ins, dn_ws2, dn_ins}

    // Optional BF16 routed experts (only used for MTP L78 when --mtp-bf16)
    const void*    exp_gate_bf16  = nullptr; // [256, moe_i_count, 6144] BF16
    const void*    exp_up_bf16    = nullptr; // [256, moe_i_count, 6144] BF16
    const void*    exp_dn_bf16    = nullptr; // [256, 6144, moe_i_count] BF16
};

struct LayerWeights {
    const void*     in_norm   = nullptr; // [6144] BF16
    const void*     post_norm = nullptr; // [6144] BF16
    AttnWeights     attn{};
    bool            is_dense  = false;
    DenseMlpWeights dense{};
    MoeLayerWeights moe{};
};

struct MtpWeights {
    bool        valid      = false;
    bool        is_nvfp4   = true;
    const void* enorm      = nullptr; // [6144] BF16
    const void* hnorm      = nullptr; // [6144] BF16
    const void* eh_proj_w  = nullptr; // [eh_count, 12288] BF16 (TP row-sharded!)
    const void* shared_norm = nullptr; // [6144] BF16 (shared_head.norm, if present; else falls back to final_norm)
    LayerWeights layer{};
};

struct VisionBlockWeights {
    const void* norm1   = nullptr; // [1024] BF16
    const void* qkv_w   = nullptr; // [3072, 1024] BF16
    const void* qkv_b   = nullptr; // [3072] BF16
    const void* q_norm  = nullptr; // [64] BF16
    const void* k_norm  = nullptr; // [64] BF16
    const void* proj_w  = nullptr; // [1024, 1024] BF16
    const void* proj_b  = nullptr; // [1024] BF16
    const void* norm2   = nullptr; // [1024] BF16
    const void* gate_w  = nullptr; // [4096, 1024] BF16
    const void* gate_b  = nullptr; // [4096] BF16
    const void* up_w    = nullptr; // [4096, 1024] BF16
    const void* up_b    = nullptr; // [4096] BF16
    const void* down_w  = nullptr; // [1024, 4096] BF16
    const void* down_b  = nullptr; // [1024] BF16
};

struct VisionWeights {
    bool        valid        = false;
    const void* patch_w      = nullptr; // [1024, 3*2*14*14] BF16
    const void* patch_b      = nullptr; // [1024] BF16
    VisionBlockWeights blocks[kVisDepth]{};
    const void* post_norm    = nullptr; // [1024] BF16
    const void* ds_w         = nullptr; // [6144, 1024*2*2] BF16 (downsample Conv2d)
    const void* ds_b         = nullptr; // [6144] BF16
    const void* m_proj_w     = nullptr; // [6144, 6144] BF16
    const void* m_norm_w     = nullptr; // [6144] BF16
    const void* m_norm_b     = nullptr; // [6144] BF16 (LayerNorm or RMSNorm — matched from checkpoint!)
    bool        m_norm_has_bias = false;
    const void* m_gate_w     = nullptr; // [10240, 6144] BF16
    const void* m_up_w       = nullptr; // [10240, 6144] BF16
    const void* m_down_w     = nullptr; // [6144, 10240] BF16
};

struct LoadedRankWeights {
    int      device_id   = 0;
    TpLayout tp{};
    uint32_t flags       = 0;
    uint8_t  model_hash[32]{};

    // Single contiguous 256B-aligned GPU weight slab (loaded via O_DIRECT -> 0 OS page cache!)
    void*    d_slab       = nullptr;
    size_t   d_slab_bytes = 0;

    // Optional separate GPU slab for Vision (Rank 0 only)
    void*    d_vis_slab       = nullptr;
    size_t   d_vis_slab_bytes = 0;

    // Global weights
    const void*  embed_w       = nullptr; // [vocab_count, 6144] BF16
    const void*  final_norm    = nullptr; // [6144] BF16
    const void*  lm_head_w     = nullptr; // [vocab_count, 6144] BF16
    Fp8Weight    lm_head_fp8{};
    const void*  loop_gate_w[kLoopCycles]{}; // [6144] BF16
    float        loop_gate_b[kLoopCycles]{}; // scalar FP32 bias (also copied to GPU if needed)
    const float* d_loop_gate_b = nullptr;    // [2] FP32 on device

    LayerWeights  layers[kNumPhysicalLayers]{};
    MtpWeights    mtp{};
    VisionWeights vision{};

    LoadedRankWeights() = default;
    ~LoadedRankWeights();
    LoadedRankWeights(const LoadedRankWeights&) = delete;
    LoadedRankWeights& operator=(const LoadedRankWeights&) = delete;

    bool load_from_pack(
        const std::string& pack_path,
        bool load_vision,
        bool load_mtp,
        std::string* err = nullptr,
        int dev_id = 0,
        bool fp8_linear = false);

    void destroy();
};

// ============================================================================
// Sidecar Inferact/GLM-5.4-DFlash2 TP=1/2/4 Drafter Constants & Weights
// ============================================================================
inline constexpr int   kDf2NumLayers     = 5;
inline constexpr int   kDf2NumTaps       = 5;       // aux_hidden_state_layer_ids = [82, 88, 94, 100, 106]
inline constexpr int   kDf2BlockSize     = 8;       // 1 anchor + 7 masked draft tokens
inline constexpr int   kDf2MaskTokenId   = 154856;
inline constexpr int   kDf2QHeads        = 96;      // 24/rank @ TP=4
inline constexpr int   kDf2KvHeads       = 12;      // 3/rank  @ TP=4
inline constexpr int   kDf2HeadDim       = 64;
inline constexpr int   kDf2InterSize     = 12288;   // 3072/rank @ TP=4
inline constexpr int   kDf2ConvTaps      = 2;
inline constexpr int   kDf2ConvGroup     = 16;
inline constexpr int   kDf2ConvProjDim   = 2 * kDf2ConvTaps * (kHiddenSize / kDf2ConvGroup); // 1536
inline constexpr int   kDf2SelRank       = 256;
inline constexpr int   kDf2SelTopK       = 16;
inline constexpr int   kDf2SlidingWindow = 2048;
inline constexpr float kDf2RopeTheta     = 8000000.0f;
inline constexpr float kDf2RmsEps        = 1e-5f;

struct DFlash2LayerWeights {
    const void* in_norm        = nullptr; // [6144] BF16
    const void* post_norm      = nullptr; // [6144] BF16
    const void* attn_conv_base = nullptr; // [2, 2, 6144] BF16
    const void* mlp_conv_base  = nullptr; // [2, 2, 6144] BF16
    const void* q_norm         = nullptr; // [64] BF16
    const void* k_norm         = nullptr; // [64] BF16

    Fp8Weight   attn_conv_proj{};         // [1536, 6144] INT6-G32 (replicated)
    Fp8Weight   mlp_conv_proj{};          // [1536, 6144] INT6-G32 (replicated)
    Fp8Weight   q_proj{};                 // [q_out_loc, 6144] INT6-G32 (TP row-sharded)
    Fp8Weight   kv_proj{};                // [2 * kv_out_loc, 6144] INT6-G32 (TP row-sharded [K; V])
    Fp8Weight   o_proj{};                 // [6144, q_out_loc] INT6-G32 (TP col-sharded)
    Fp8Weight   gate_up{};                // [2 * inter_loc, 6144] INT6-G32 (TP row-sharded [gate; up])
    Fp8Weight   down{};                   // [6144, inter_loc] INT6-G32 (TP col-sharded)
};

struct DFlash2RankWeights {
    int    device_id   = 0;
    int    rank        = 0;
    int    world_size  = 1;
    int    fc_out_loc  = kHiddenSize;   // 1536 @ TP=4
    int    q_heads_loc = kDf2QHeads;    // 24 @ TP=4
    int    kv_heads_loc= kDf2KvHeads;   // 3 @ TP=4
    int    q_out_loc   = kDf2QHeads * kDf2HeadDim;  // 1536 @ TP=4
    int    kv_out_loc  = kDf2KvHeads * kDf2HeadDim; // 192 @ TP=4
    int    inter_loc   = kDf2InterSize; // 3072 @ TP=4
    bool   valid       = false;

    void*  d_slab       = nullptr;
    size_t d_slab_bytes = 0;

    Fp8Weight   fc{};                       // [fc_out_loc, 5 * 6144] INT6-G32 (TP row-sharded)
    const void* hidden_norm = nullptr;      // [6144] BF16
    const void* final_norm  = nullptr;      // [6144] BF16
    const void* sel_proj_w  = nullptr;      // [256, 6144] BF16
    const void* sel_pred_cb = nullptr;      // [154880, 256] BF16
    const void* sel_succ_cb = nullptr;      // [154880, 256] BF16
    DFlash2LayerWeights layers[kDf2NumLayers]{};

    DFlash2RankWeights() = default;
    ~DFlash2RankWeights();
    DFlash2RankWeights(const DFlash2RankWeights&) = delete;
    DFlash2RankWeights& operator=(const DFlash2RankWeights&) = delete;

    bool load_from_pack(const std::string& pack_path, int expected_rank, int expected_world,
                        std::string* err = nullptr, int dev_id = 0);
    void destroy();
};

} // namespace glm54
