#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace glm54 {

[[noreturn]] inline void die(const char* fmt, ...) {
    std::fprintf(stderr, "glm54 FATAL: ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt ? fmt : "(null)", ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::abort();
}

#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
#ifndef CUDA_CHECK
#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "glm54 CUDA error %d (%s) at %s:%d: %s\n",       \
                         (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__,     \
                         #expr);                                                  \
            std::fflush(stderr);                                                  \
            std::abort();                                                         \
        }                                                                         \
    } while (0)
#endif
#endif

// ============================================================================
// GLM-5.4 (GlmLoopForConditionalGeneration — RadixArk/GLM-5.4-NVFP4)
// Exact Architectural Constants verified against config.json & modeling_glm_loop.py
// ============================================================================

inline constexpr int kVocabSize            = 154880;
inline constexpr int kHiddenSize           = 6144;
inline constexpr int kDenseInterSize       = 12288;  // layers 0..2
inline constexpr int kMoeInterSize         = 2048;   // routed & shared experts (layers 3..77 + MTP 78)
inline constexpr int kFirstKDense          = 3;

// Looped Transformer structure (78 physical layers -> 106 effective passes)
inline constexpr int kNumPhysicalLayers    = 78;
inline constexpr int kLoopPreludeLayers    = 26;     // layers 0..25  (cache 0..25)
inline constexpr int kLoopCoreLayers       = 28;     // layers 26..53 (cycle 0: cache 26..53, cycle 1: SWA-128)
inline constexpr int kLoopCycles           = 2;
inline constexpr int kLoopCodaLayers       = 24;     // layers 54..77 (cache 82..105 -> stored at logical KV bank 54..77!)
inline constexpr int kEffectiveNumLayers   = kLoopPreludeLayers + kLoopCycles * kLoopCoreLayers + kLoopCodaLayers; // 106
inline constexpr int kLoopSwaWindow        = 128;    // Cycle-1 local sliding window width
inline constexpr int kLoopSwaCap           = 4096;   // Ring capacity (>= max_chunk(2048) + 128 so NEITHER prefill NOR speculative verify ever overwrites live SWA-128 slots!)
inline constexpr int kMtpLayerIdx          = 78;     // Built-in NextN/MTP speculative layer

// MoE configuration (layers 3..77 + MTP 78)
inline constexpr int   kNumRoutedExperts   = 256;
inline constexpr int   kNumExpertsPerTok   = 8;
inline constexpr int   kNumSharedExperts   = 1;
inline constexpr float kRoutedScaleFactor  = 2.5f;
inline constexpr float kRmsNormEps         = 1e-5f;
inline constexpr float kLoopGateRmsEps     = 1.1920928955078125e-7f; // PyTorch F.rms_norm(bf16, eps=None) == FLT_EPSILON
inline constexpr float kIndexerLnEps       = 1e-6f;

// MLA + DSA IndexShare configuration
inline constexpr int   kNumHeads           = 64;
inline constexpr int   kQLoraRank          = 2048;
inline constexpr int   kKvLoraRank         = 512;
inline constexpr int   kQkNopeHeadDim      = 192;
inline constexpr int   kQkRopeHeadDim      = 64;
inline constexpr int   kQkHeadDim          = kQkNopeHeadDim + kQkRopeHeadDim; // 256
inline constexpr int   kVHeadDim           = 256;
inline constexpr int   kKvCompDim          = kKvLoraRank + kQkRopeHeadDim;    // 576
inline constexpr int   kQKvFusedDim        = kQLoraRank + kKvCompDim;         // 2624 (divisible by 4 -> 656/rank!)
inline constexpr float kAttnScale          = 0.0625f;                         // 1 / sqrt(256)

// Indexer (21 full layers in main model: L < 3 || (L % 4) == 2; plus MTP layer 78)
inline constexpr int   kIndexNumHeads      = 32;
inline constexpr int   kIndexHeadDim       = 128;
inline constexpr int   kIndexTopK          = 2048;
inline constexpr int   kNumFullIndexers    = 21; // 0,1,2, 6,10,14,18,22, 26,30,34,38,42,46,50, 54,58,62,66,70,74
inline constexpr float kIndexScale         = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float kIndexWeightScale   = 0.1767766952966369f;   // 1 / sqrt(32)

// RoPE / MRoPE
inline constexpr float kRopeTheta          = 8000000.0f;
inline constexpr int   kMropeSection[3]    = {8, 12, 12}; // sum = 32 = kQkRopeHeadDim / 2
inline constexpr int   kMaxPositionEmb     = 1048576;

// NVFP4 (ModelOpt group_size = 16, FP8 E4M3FN block scales + FP32 global scale_2)
inline constexpr int   kNvfp4GroupSize     = 16;

// Special token IDs (config.json)
inline constexpr int32_t kEosTokenIds[3]   = {154820, 154827, 154829};
inline constexpr int32_t kPadTokenId       = 154820;
inline constexpr int32_t kImageStartId     = 154830;
inline constexpr int32_t kImageEndId       = 154831;
inline constexpr int32_t kImageTokenId     = 154854;

// Vision encoder (GlmLoopVisionModel — Rank 0 only)
inline constexpr int   kVisDepth           = 24;
inline constexpr int   kVisHiddenSize      = 1024;
inline constexpr int   kVisInterSize       = 4096;
inline constexpr int   kVisNumHeads        = 16;
inline constexpr int   kVisHeadDim         = 64;
inline constexpr int   kVisPatchSize       = 14;
inline constexpr int   kVisTemporalPatch   = 2;
inline constexpr int   kVisSpatialMerge    = 2;
inline constexpr int   kVisOutHidden       = 6144;
inline constexpr int   kVisProjInter       = 10240;
inline constexpr float kVisRmsEps          = 1e-5f;
inline constexpr float kVisRopeTheta       = 10000.0f;

// Helper predicates (host + device safe)
inline constexpr bool is_dense_layer(int layer) noexcept {
    return layer >= 0 && layer < kFirstKDense;
}

inline constexpr bool is_full_indexer_layer(int layer) noexcept {
    if (layer == kMtpLayerIdx) return true;
    return (layer >= 0 && layer < kNumPhysicalLayers) && (layer < 3 || (layer % 4) == 2);
}

// Compact indexer bank index [0..20] for main physical layers (or -1 if shared)
inline constexpr int indexer_bank_id(int layer) noexcept {
    if (layer < 0 || layer >= kNumPhysicalLayers) return -1;
    if (layer < 3) return layer;
    if ((layer % 4) != 2) return -1;
    return 3 + (layer - 6) / 4;
}

inline constexpr bool is_eos_token(int32_t tok) noexcept {
    return tok == kEosTokenIds[0] || tok == kEosTokenIds[1] || tok == kEosTokenIds[2];
}

// TP sharding slices (exact uniform divisibility for world_size in {1, 2, 4})
struct TpLayout {
    int rank = 0;
    int world_size = 1;

    int vocab_start = 0;
    int vocab_count = kVocabSize;        // TP=4: 38720

    int heads_start = 0;
    int heads_count = kNumHeads;         // TP=4: 16

    int qkv_a_start = 0;
    int qkv_a_count = kQKvFusedDim;      // TP=4: 656 (row-sharded fused [q_a(2048); kv_a(576)])

    int dense_i_start = 0;
    int dense_i_count = kDenseInterSize; // TP=4: 3072

    int moe_i_start = 0;
    int moe_i_count = kMoeInterSize;     // TP=4: 512 (exact 256B NVFP4 down row alignment!)

    int eh_start = 0;
    int eh_count = kHiddenSize;          // TP=4: 1536 (MTP eh_proj row-sharded)

    static TpLayout make(int r, int ws) noexcept {
        TpLayout t{};
        t.rank = r;
        t.world_size = ws;
        t.vocab_count   = kVocabSize / ws;
        t.vocab_start   = r * t.vocab_count;
        t.heads_count   = kNumHeads / ws;
        t.heads_start   = r * t.heads_count;
        t.qkv_a_count   = kQKvFusedDim / ws;
        t.qkv_a_start   = r * t.qkv_a_count;
        t.dense_i_count = kDenseInterSize / ws;
        t.dense_i_start = r * t.dense_i_count;
        t.moe_i_count   = kMoeInterSize / ws;
        t.moe_i_start   = r * t.moe_i_count;
        t.eh_count      = kHiddenSize / ws;
        t.eh_start      = r * t.eh_count;
        return t;
    }
};

} // namespace glm54
