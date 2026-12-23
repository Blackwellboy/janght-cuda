#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>

#if defined(__CUDACC__) || defined(DS41J_WITH_CUDA)
#include <cuda_runtime.h>
#endif

namespace ds41j {

// ============================================================================
// Exact DeepSeek-V4.1-Flash-1214 JANGHT constants (TP in {1, 2, 4})
// ============================================================================

inline constexpr int kNumLayers            = 40;
inline constexpr int kNumEncoderLayers     = 20;
inline constexpr int kNumDecoderLayers     = 20;
inline constexpr int kVocabSize            = 129280;
inline constexpr int kHiddenSize           = 5120;
inline constexpr int kMaxCtx               = 1048576;

// Attention & CSA2 sparse attention
inline constexpr int kNumHeads             = 64;
inline constexpr int kHeadDim              = 512;
inline constexpr int kQkRopeHeadDim        = 64;
inline constexpr int kQLoraRank            = 1280;
inline constexpr int kOLoraRank            = 1024;
inline constexpr int kOGroups              = 8;
inline constexpr int kSwaWindow            = 128;
inline constexpr float kSwiGluLimit        = 10.0f;
inline constexpr float kRmsNormEps         = 1e-20f;
inline constexpr float kRopeTheta          = 10000.0f;
inline constexpr float kCompressRopeTheta  = 160000.0f;
inline constexpr float kYarnFactor         = 16.0f;
inline constexpr float kYarnBetaFast       = 32.0f;
inline constexpr float kYarnBetaSlow       = 1.0f;
inline constexpr int   kYarnOrigMaxPos     = 65536;

// Shared KV sources & 2:1 compression -> 890 B/tok (~905 MiB @ 1M tokens)
inline constexpr int kNumKvSources         = 4;
inline constexpr int kKvSourceLayers[4]    = {2, 8, 14, 20};
inline constexpr int kKvCompressRatios[4]  = {2, 2, 2, 1};
inline constexpr int kLayerCompressRatio[kNumLayers] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};
// Compressed KV entry: 256B FP4 e2m1 + 32B FP8 e4m3 scales (block=16) = 288B
// Index key entry:      64B FP4 e2m1 +  4B UE8M0 scales    (block=32) =  68B
// Total per token = (3/2 + 1) * (288 + 68) = 890 bytes -> 890 MiB @ 1M tokens!
inline constexpr int kKvEntryBytes         = 288;
inline constexpr int kIndexKeyBytes        = 68;
inline constexpr int kKvBytesPerTok        = 890;
inline constexpr int kKvPageTokens         = 64;   // 64 compressed entries per page

inline constexpr int kNumIndexSources      = 8;
inline constexpr int kIndexSourceLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int kIndexHeads           = 32;
inline constexpr int kIndexHeadDim         = 128;
inline constexpr int kIndexTopK            = 512;
inline constexpr int kCandidateSourceLayer = 20;
inline constexpr int kCandidateTopKBlocks  = 2048;
inline constexpr int kCandidateBlockSize   = 8;

// mHC hyper-connections
inline constexpr int   kHcMult             = 4;
inline constexpr int   kHcSinkhornIters    = 20;
inline constexpr float kHcEps              = 1e-6f;

// MoE (384 routed JANGT/JANGH experts + 1 shared MXFP8 expert)
inline constexpr int   kNumRoutedExperts   = 384;
inline constexpr int   kTopK               = 6;
inline constexpr int   kMoeInterSize       = 2304;
inline constexpr float kRoutedScale        = 1.5f;

// Exact H128 + H32 + MXFP8(128x4) + u32-word aligned intermediate dimension sharding
// for TP in {1, 2, 4}:
//   TP=1: [0, 2304)
//   TP=2: [0, 1152), [1152, 2304)
//   TP=4: [0, 640), [640, 1280), [1280, 1792), [1792, 2304)  (5+5+4+4 = 18 * H128!)
inline constexpr void moe_inter_slice(int rank, int world_size, int& k_start, int& k_len) noexcept {
    if (world_size == 1) {
        k_start = 0;
        k_len   = kMoeInterSize;
    } else if (world_size == 2) {
        k_len   = kMoeInterSize / 2;
        k_start = rank * k_len;
    } else if (world_size == 4) {
        constexpr int kStarts[4] = {0, 640, 1280, 1792};
        constexpr int kLens[4]   = {640, 640, 512, 512};
        k_start = (rank >= 0 && rank < 4) ? kStarts[rank] : 0;
        k_len   = (rank >= 0 && rank < 4) ? kLens[rank]   : 0;
    } else {
        k_start = 0;
        k_len   = 0;
    }
}

#if defined(__CUDACC__) || defined(DS41J_WITH_CUDA)
inline int current_device_sm_count() noexcept {
    static int cached[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 48;
    if (cached[dev] <= 0) {
        int sms = 48;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached[dev] = sms;
        } else {
            cached[dev] = 48;
        }
    }
    return cached[dev];
}
#endif

// Engram SSD-resident conditional memory
inline constexpr int kNumEngramLayers      = 2;
inline constexpr int kEngramLayers[2]      = {1, 14};
inline constexpr int kEngramMaxNgram       = 4;
inline constexpr int kEngramHeads          = 8;
inline constexpr int kEngramRowsPerTok     = 24;   // 3 ngram orders * 8 heads
inline constexpr int kEngramHeadDim        = 256;
inline constexpr int kEngramInDim          = 6144; // 24 * 256
inline constexpr int kEngramKvOutDim       = 25600;// (4 + 1) * 5120
inline constexpr int kEngramPadTokenId     = 2;
inline constexpr int kEngramCompVocab      = 99092;

// DSpark native 3-layer block-diffusion speculative drafter
inline constexpr int kDsparkLayers         = 3;
inline constexpr int kDsparkExperts        = 128;
inline constexpr int kDsparkTopK           = 3;
inline constexpr int kDsparkBlock          = 5;
inline constexpr int kDsparkTapLayers[3]   = {37, 38, 39};
inline constexpr int kDsparkNoiseTokenId   = 128799; // exact DeepSeek-V4.1-Flash-1214 DSpark noise token ID
inline constexpr int kDsparkMarkovRank     = 256;
inline constexpr int kMaxVerifyRows        = 256; // Wave 4B: Supports B=1..32 Batched DSpark (up to 256 verify rows: K=5..10 on B=8/16/32!)
inline constexpr int kMaxBatchSlots        = 32;
inline constexpr int kMaxDraftPerSlot      = 32;

// Vision (1214 native 32-layer ViT + 3x3 aligner)
inline constexpr int   kVisionLayers       = 32;
inline constexpr int   kVisionHidden       = 1024;
inline constexpr int   kVisionHeads        = 16;
inline constexpr int   kVisionHeadDim      = 64;
inline constexpr int   kVisionInter        = 2816;
inline constexpr int   kVisionPatchSize    = 14;
inline constexpr int   kVisionPatchDim     = 588;
inline constexpr int   kVisionDownsample   = 3;
inline constexpr int   kVisionAlignerIn    = 9216;
inline constexpr float kVisionEps          = 1e-6f;
inline constexpr float kVisionRopeTheta    = 10000.0f;
inline constexpr int   kImageTokenId       = 129264;

// Special tokens
inline constexpr int kBosTokenId           = 0;
inline constexpr int kEosTokenId           = 1;
inline constexpr int kPadTokenId           = 2;

// ============================================================================
// Exact JANGT v1 (v2_halfbits, 12-bit state, H128) constants
// ============================================================================
inline constexpr uint32_t kJangtMask       = 0x8fff8fffu;
inline constexpr uint32_t kJangtOrb        = 0x30003000u;

struct JangtRateInfo {
    uint32_t bits_x2;     // 2, 3, 4, 5, 6
    uint32_t step_bits;   // bits per 4 states (8 weights): 8, 12, 16, 20, 24
    uint32_t sh1, sh2, sh3;
    uint32_t mult;
    uint32_t mu0_bits;
    uint32_t mu1_bits;
    uint32_t inv_sd0_bits;
    uint32_t inv_sd1_bits;
};

// Exact pinned NumPy f32 bit patterns from JANGT v1 contract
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

inline constexpr int jangt_rate_idx(uint32_t bits_x2) {
    return (bits_x2 >= 2u && bits_x2 <= 6u) ? static_cast<int>(bits_x2 - 2u) : -1;
}

inline constexpr uint32_t jangt_words_for_k(uint32_t k, uint32_t bits_x2) {
    const uint32_t t_last = (k / 2u) - 1u;
    const uint32_t off = t_last * bits_x2 - ((bits_x2 & 1u) ? (t_last & 1u) : 0u);
    return ((off + 12u + 31u) / 32u) + 1u;
}

// ============================================================================
// Exact JANGH v2 (OddCubicV2, H32) constants
// ============================================================================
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

inline void fill_jangh_levels(int bits, float* out) {
    const int n = 1 << bits;
    const double half = 0.5 * static_cast<double>(n - 1);
    const double alpha = (bits >= 2 && bits <= 4) ? kJanghAlpha[bits] : 0.0;
    const double beta  = (bits >= 2 && bits <= 4) ? kJanghBeta[bits]  : 0.0;
    for (int q = 0; q < n; ++q) {
        const double u = static_cast<double>(q) - half;
        out[q] = static_cast<float>(u * (alpha + beta * u * u));
    }
}

// ============================================================================
// Error / diagnostic helpers
// ============================================================================
[[noreturn]] inline void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "[ds41j FATAL] ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::fflush(stderr);
    std::abort();
}

#if defined(__CUDACC__) || defined(DS41J_WITH_CUDA)
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err_ = (call);                                           \
        if (err_ != cudaSuccess) {                                           \
            ::ds41j::die("%s:%d: CUDA error (%d): %s in %s",                 \
                         __FILE__, __LINE__, (int)err_,                      \
                         cudaGetErrorString(err_), #call);                   \
        }                                                                    \
    } while (0)
#endif

} // namespace ds41j
