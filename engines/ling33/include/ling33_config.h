#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ling33 {

// ============================================================================
// Exact Architectural Constants for Ling-3.3-flash (JANGT1.5 TP=1 & JANGHT3.0 TP=2)
// Reference: inclusionAI/Ling-3.3-flash (BailingMoeV3VL / bailing_hybrid)
//            dealignai/Ling-3.3-flash-UNCENSORED-JANGT1.5 & JANGHT3.0 + DSpark
// ============================================================================

inline constexpr int   kNumLayers          = 72;
inline constexpr int   kFirstKDense        = 4;       // Layers 0..3 dense, 4..71 MoE
inline constexpr int   kNumMoeLayers       = kNumLayers - kFirstKDense; // 68
inline constexpr int   kNumMlaLayers       = 9;       // 7, 15, 23, 31, 39, 47, 55, 63, 71
inline constexpr int   kNumKdaLayers       = 63;      // all remaining layers
inline constexpr int   kHidden             = 4096;
inline constexpr int   kDenseInter         = 10240;
inline constexpr int   kVocab              = 157184;
inline constexpr float kRmsNormEps         = 1e-6f;
inline constexpr float kRopeTheta          = 20000000.0f;

// Special token IDs (verified from tokenizer.json)
inline constexpr int32_t kPadTokId         = 156892; // <|endoftext|>
inline constexpr int32_t kClsTokId         = 156893; // [CLS]
inline constexpr int32_t kMaskTokId        = 156894; // [gMASK] (DSpark mask token)
inline constexpr int32_t kEosTokId         = 156895; // <|role_end|>
inline constexpr int32_t kToolCallOpenId   = 156896; // <tool_call>
inline constexpr int32_t kToolCallCloseId  = 156897; // </tool_call>
inline constexpr int32_t kThinkOpenId      = 156903; // <think>
inline constexpr int32_t kThinkCloseId     = 156904; // </think>

inline constexpr bool is_stop_token(int32_t id) noexcept {
    return id == kEosTokId || id == kPadTokId;
}

// Hybrid Attention Geometry
inline constexpr int   kNumHeads           = 64;
inline constexpr int   kKdaHeadDim         = 128;     // 64 * 128 = 8192
inline constexpr int   kKdaConvKernel      = 4;
inline constexpr float kKdaLowerBound      = -5.0f;

// Sparse CSA-MLA Geometry (9 layers: 7, 15, 23, 31, 39, 47, 55, 63, 71)
inline constexpr int   kQLoraRank          = 1536;
inline constexpr int   kKvLoraRank         = 512;
inline constexpr int   kQkNopeDim          = 128;
inline constexpr int   kQkRopeDim          = 64;
inline constexpr int   kQkHeadDim          = kQkNopeDim + kQkRopeDim; // 192
inline constexpr int   kVHeadDim           = 128;
inline constexpr float kMlaSoftmaxScale    = 0.07216878364870322f;    // 1 / sqrt(192)

// BailingCSAIndexer Geometry
inline constexpr int   kIdxNumHeads        = 32;
inline constexpr int   kIdxHeadDim         = 128;
inline constexpr int   kIdxCompressRatio   = 4;
inline constexpr int   kIdxBudgetBlocks    = 512;  // 2048 / 4
inline constexpr int   kIdxTopKTokens      = 2048; // 512 * 4

// MoE Geometry (Layers 4..71)
inline constexpr int   kNumRoutedExperts   = 512;
inline constexpr int   kTopK               = 8;
inline constexpr int   kNumGroups          = 8;
inline constexpr int   kTopKGroups         = 4;
inline constexpr int   kMoeInter           = 1280; // 10*128 (TP=1), 5*128=640 (TP=2)
inline constexpr float kRoutedScale        = 2.5f;

// Exact per-layer SwiGLU limit (0.0 for L0..63, 10.0 for L64..71)
inline constexpr float swiglu_limit_for_layer(int layer) noexcept {
    return (layer >= 64) ? 10.0f : 0.0f;
}

inline constexpr bool is_mla_layer(int layer) noexcept {
    return (layer >= 0) && ((layer & 7) == 7);
}
inline constexpr int mla_index_of_layer(int layer) noexcept {
    return is_mla_layer(layer) ? (layer >> 3) : -1;
}
inline constexpr int kda_index_of_layer(int layer) noexcept {
    return is_mla_layer(layer) ? -1 : (layer - (layer >> 3));
}

// Bundled DSpark (LingV3ForCausalLMDSparkMLA) Constants
inline constexpr int   kDsparkLayers       = 3;
inline constexpr int   kDsparkTapLayers[3] = {55, 63, 71};
inline constexpr int   kDsparkBlockSize    = 5;    // 1 anchor + 4 mask tokens (sample_from_anchor=true -> 5 predictions!)
inline constexpr int   kDsparkMaxDraft     = 5;    // all 5 query positions predict draft[0..4] + bonus = up to 6 tok/step!
inline constexpr int   kDsparkSwaWindow    = 2048;
inline constexpr int   kDsparkExperts      = 128;
inline constexpr int   kDsparkTopK         = 4;
inline constexpr int   kDsparkMarkovRank   = 256;

// ============================================================================
// Exact JANGT v1 (v2_halfbits, 12-bit state, H128) & JANGH v2 (OddCubicV2, H32)
// ============================================================================
inline constexpr uint32_t kJangtMask       = 0x8fff8fffu;
inline constexpr uint32_t kJangtOrb        = 0x30003000u;

struct JangtRateInfo {
    uint32_t bits_x2;     // 2 (1.0b), 3 (1.5b), 4 (2.0b), 5 (2.5b), 6 (3.0b)
    uint32_t step_bits;   // bits per 4 states (8 weights): 8, 12, 16, 20, 24
    uint32_t sh1, sh2, sh3;
    uint32_t mult;
    uint32_t mu0_bits;
    uint32_t mu1_bits;
    uint32_t inv_sd0_bits;
    uint32_t inv_sd1_bits;
};

inline constexpr JangtRateInfo kJangtRates[5] = {
    // bits_x2=2 (1.0 bpw): B_even=2, B_odd=2
    {2u,  8u, 2u,  4u,  6u,  590428815u,  975997952u,  973625856u, 1066498029u, 1066470590u},
    // bits_x2=3 (1.5 bpw): B_odd=2, B_even=4 -> off(0)=0, off(1)=2, off(2)=6, off(3)=8
    {3u, 12u, 2u,  6u,  8u, 2124823417u, 3104522240u,  972209152u, 1066498020u, 1066437080u},
    // bits_x2=4 (2.0 bpw): B_even=4, B_odd=4
    {4u, 16u, 4u,  8u, 12u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    // bits_x2=5 (2.5 bpw): B_odd=4, B_even=6 -> off(0)=0, off(1)=4, off(2)=10, off(3)=14
    {5u, 20u, 4u, 10u, 14u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    // bits_x2=6 (3.0 bpw): B_even=6, B_odd=6
    {6u, 24u, 6u, 12u, 18u,  668265263u, 3089367040u,  983143936u, 1066498020u, 1066489146u},
};

inline constexpr int jangt_rate_idx(uint32_t bits_x2) noexcept {
    return (bits_x2 >= 2u && bits_x2 <= 6u) ? static_cast<int>(bits_x2 - 2u) : -1;
}

inline constexpr uint32_t jangt_words_for_k(uint32_t k, uint32_t bits_x2) noexcept {
    const uint32_t t_last = (k / 2u) - 1u;
    const uint32_t off = t_last * bits_x2 - ((bits_x2 & 1u) ? (t_last & 1u) : 0u);
    return ((off + 12u + 31u) / 32u) + 1u;
}

// Exact JANGH v2 (OddCubicV2, H32) constants
inline constexpr double kJanghAlpha[5] = {
    0.0, 0.0,
    0.8929999999999999,   // 2-bit
    0.47124999999999995,  // 3-bit
    0.2405                // 4-bit
};
inline constexpr double kJanghBeta[5] = {
    0.0, 0.0,
    0.05065,              // 2-bit
    0.011599999999999997, // 3-bit
    0.002100000000000002  // 4-bit
};

// ============================================================================
// Pack Binary Format (4096B aligned O_DIRECT `rank{r}.ling33`)
// ============================================================================
inline constexpr uint64_t kPackMagic        = 0x3333474E494C4A47ULL; // "GJLING33"
// In-place draft update. Only the patcher may open this for recovery.
inline constexpr uint64_t kPackUpdating = kPackMagic ^ 1ULL;
inline constexpr uint32_t kPackVersion      = 1u;
inline constexpr size_t   kPackAlign        = 4096ULL;
inline constexpr uint32_t kPackMaxTensors   = 6144u;

enum TensorDtype : uint32_t {
    kDtypeBF16  = 0,
    kDtypeF32   = 1,
    kDtypeU8    = 2,
    kDtypeI32   = 3,
    kDtypeF16   = 4,
    kDtypeU32   = 5,
};

enum MoeProjKind : uint8_t {
    kMoeJangt = 0, // JANGT v1 (v2_halfbits, H128): jt_packed, jt_scale, jt_su, [jt_cs], [jt_ocol, jt_wout]
    kMoeJangh = 1, // JANGH v2 (OddCubicV2, H32):   tq2_packed, tq2_scales
};

struct MoeProjMeta {
    uint8_t  kind;     // MoeProjKind
    uint8_t  bits_x2;  // JANGT: 2..6 (1.0..3.0 bpw); JANGH: 4, 6, 8 (2, 3, 4 bpw)
    uint8_t  ocol_w;   // JANGT outlier cols (0..8); 0 for JANGH
    uint8_t  has_cs;   // 1 if jt_cs [E, K] present
};
static_assert(sizeof(MoeProjMeta) == 4, "MoeProjMeta fixed");

struct PackTensorDesc {
    char     name[96];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
};
static_assert(sizeof(PackTensorDesc) == 136, "PackTensorDesc fixed");

struct PackHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t tp_rank;
    uint32_t tp_world;
    uint32_t has_dspark;
    uint32_t num_tensors;
    uint32_t reserved;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t total_file_bytes;
    uint8_t  pad[4096 - 56];
};
static_assert(sizeof(PackHeader) == 4096, "PackHeader must be 4096 bytes");

} // namespace ling33
