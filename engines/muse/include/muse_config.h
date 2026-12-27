#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(MUSE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define MUSE_CUDA_CHECK(call)                                                                 \
    do {                                                                                      \
        cudaError_t _e = (call);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "[musej] CUDA error %s (%d) at %s:%d\n",                     \
                         cudaGetErrorString(_e), static_cast<int>(_e), __FILE__, __LINE__);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)
#endif

namespace muse {

// Quantization storage kinds supported natively per tensor (auto-detected from safetensors):
enum class QuantKind : uint8_t {
    None      = 0,
    Affine    = 1, // JANG / MLX affine: u32 packed LSB-first [N, K*bits/32] + bf16/f16 scales/biases [N, K/gs]
    Jangh     = 2, // JANGH v2 (tq2): u32 packed LSB-first [N, K*bits/32] + f16 row_scale [N] + H32 Odd-Cubic v2
    Bf16      = 3, // Dense BF16 [N, K]
    F16       = 4, // Dense F16  [N, K]
};

enum class ScalarDType : uint8_t {
    BF16 = 0,
    F16  = 1,
    F32  = 2,
};

// GPU-resident quantized or dense linear projection descriptor.
// Supports arbitrary per-tensor bit widths (2, 3, 4, 5, 6, 8) and group sizes (32, 64, 128),
// so JANG_6M (6/8), JANG_4M (4/6/8), JANGH2 (2-bit H32 + 6/8 affine), JANG_2D (2/3/4 affine),
// and BF16 all run seamlessly through the same zero-branch hot path.
struct LinearWeight {
    QuantKind   kind       = QuantKind::None;
    int         N          = 0;   // local output rows (sharded on col-parallel linears)
    int         K          = 0;   // local input cols  (sharded on row-parallel linears)
    int         bits       = 0;   // 2, 3, 4, 5, 6, 8 (or 16 for BF16/F16)
    int         group_size = 64;  // 32, 64, 128 for Affine; 32 for Jangh H32
    int         row_words  = 0;   // u32 words per row in `d_weight` (K * bits / 32)
    int         sb_stride  = 0;   // groups per row in `d_scales`/`d_biases` (K / group_size)
    ScalarDType sb_dtype   = ScalarDType::BF16; // dtype of scales/biases (BF16 or F16)
    bool        hadamard32 = false; // true for JANGH H32 transform

    void*       d_weight   = nullptr; // u32* (Affine/Jangh) or bf16*/f16* (Dense)
    void*       d_scales   = nullptr; // bf16*/f16* [N, sb_stride] (Affine) or f16* [N] (Jangh)
    void*       d_biases   = nullptr; // bf16*/f16* [N, sb_stride] (Affine only)
    // Pre-computed zero-centered bias b_tilde = bias + (1 << (bits-1)) * scale (FP16/BF16 or F32)
    // Folded once at load time so INT8 Tensor Core & DP4A inner loops never add z*scale!
    void*       d_zbias    = nullptr; // bf16* [N, sb_stride] (Affine only)
    // Optional pre-synced full-row FP8 E4M3 scale (max_ranks(row_amax) / 448.0f) for row-parallel
    // weights (o_proj / down_proj) -> eliminates Pass 1 in dequant AND ensures TP=1 == TP=2 == TP=4!
    float*      d_fp8_row_sw = nullptr;

    size_t      gpu_bytes  = 0;
};

// Exact pinned JANGH v2 Odd-Cubic codebook levels (matching trex-core/src/quant.rs & trex-ref/src/jangh.rs):
//   level[i] = f32(u * (alpha + beta * u * u)), u = i - (2^bits - 1) / 2.0
inline void fill_jangh_odd_cubic_levels(int bits, float* out_levels, int8_t* out_i8 = nullptr, float* out_i8_scale = nullptr) {
    double alpha = 0.0, beta = 0.0;
    switch (bits) {
        case 2: alpha = 0.8929999999999999;  beta = 0.05065; break;
        case 3: alpha = 0.47124999999999995; beta = 0.011599999999999997; break;
        case 4: alpha = 0.2405;              beta = 0.002100000000000002; break;
        case 6: alpha = 0.10413533834586466; beta = 0.0; break;
        case 8: alpha = 0.030780075187969925;beta = 0.0; break;
        default: std::fprintf(stderr, "[musej] Unsupported JANGH bit width %d\n", bits); std::abort();
    }
    const int count = 1 << bits;
    double max_abs = 0.0;
    for (int i = 0; i < count; ++i) {
        const double u = static_cast<double>(i) - 0.5 * static_cast<double>(count - 1);
        const float lv = static_cast<float>(u * (alpha + beta * u * u));
        out_levels[i] = lv;
        if (std::fabs(static_cast<double>(lv)) > max_abs) max_abs = std::fabs(static_cast<double>(lv));
    }
    if (out_i8 && out_i8_scale) {
        const float sc = static_cast<float>(max_abs / 127.0);
        *out_i8_scale = sc;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < count; ++i) {
            int q = static_cast<int>(std::lrint(out_levels[i] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_i8[i] = static_cast<int8_t>(q);
        }
    }
}

struct MuseModelConfig {
    std::string model_type       = "muse_glimmer";
    std::string weight_prefix    = "language_model.model.";
    std::string lm_head_name     = "language_model.lm_head";
    std::string quant_profile    = "unknown";
    int   num_layers             = 52;
    int   hidden_size            = 6656;
    int   intermediate_size      = 19968;
    int   num_attention_heads    = 32;
    int   num_key_value_heads    = 2;
    int   head_dim               = 128;
    int   vocab_size             = 202048;
    int   max_position_embeddings= 1048576;
    int   sliding_window         = 2048;
    int   bos_token_id           = 200000;
    int   pad_token_id           = 200018;
    std::vector<int> eos_token_ids = {200001, 200008};

    float rms_norm_eps           = 1e-5f;
    float post_norm_eps          = 1e-8f;
    float qk_scale_factor        = 3.87f;
    float output_multiplier      = 0.19611613513818404f;
    float final_logit_softcapping= 20.0f;
    bool  tie_word_embeddings    = false;
    bool  zero_centered_layer_norms = true;
    bool  zero_centered_final_norm  = true;

    std::vector<bool>   is_sliding;      // [num_layers]
    std::vector<double> layer_rope_theta;// [num_layers] (0.0 => NoPE)
};

struct DFlash2Config {
    bool  present                = false;
    std::string dir_path;
    int   num_layers             = 5;
    int   hidden_size            = 6656;
    int   intermediate_size      = 19968;
    int   num_attention_heads    = 32;
    int   num_key_value_heads    = 8;
    int   head_dim               = 128;
    int   vocab_size             = 202048;
    int   sliding_window         = 2048;
    float rms_norm_eps           = 1e-5f;
    double rope_theta            = 500000.0;
    bool  is_causal              = false;

    int   block_size             = 16;
    int   mask_token_id          = 201818;
    int   conv_kernel_size       = 2;
    int   conv_group_size        = 16;
    int   selector_rank          = 256;
    int   selector_top_k         = 16;
    float input_embedding_scale  = 1.0f;
    float output_multiplier      = 1.0f;
    float final_logit_softcapping= 0.0f; // 0 = disabled
    bool  softcap_after_corr     = false;
    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};
};

// Layer GPU weights for one Muse-Glimmer transformer block (local TP shard)
struct MuseLayerWeights {
    void* d_in_norm       = nullptr; // bf16 [hidden] (1 + w already folded if zero-centered!)
    void* d_post_attn_norm= nullptr; // bf16 [hidden]
    void* d_pre_ff_norm   = nullptr; // bf16 [hidden]
    void* d_post_ff_norm  = nullptr; // bf16 [hidden]
    void* d_q_norm        = nullptr; // optional bf16 [head_dim] (nullptr => weightless)
    void* d_k_norm        = nullptr; // optional bf16 [head_dim] (nullptr => weightless)

    LinearWeight q_proj;             // [q_out_loc, hidden]
    LinearWeight k_proj;             // [kv_out_loc, hidden]
    LinearWeight v_proj;             // [kv_out_loc, hidden]
    LinearWeight agate_proj;         // [q_out_loc, hidden]  (self_attn.gate_proj)
    LinearWeight o_proj;             // [hidden, q_out_loc]
    LinearWeight gate_proj;          // [inter_loc, hidden]
    LinearWeight up_proj;            // [inter_loc, hidden]
    LinearWeight down_proj;          // [hidden, inter_loc]

    bool   is_sliding = true;
    double rope_theta = 500000.0;
    float* d_inv_freq = nullptr;     // f32 [head_dim/2] (nullptr if NoPE)
};

struct MuseWeights {
    MuseModelConfig cfg;
    int rank       = 0;
    int world_size = 1;

    // Local TP geometry
    int q_heads_loc  = 32;
    int kv_heads_loc = 2;
    int q_out_loc    = 4096;
    int kv_out_loc   = 256;
    int inter_loc    = 19968;
    int vocab_off    = 0;
    int vocab_loc    = 202048;
    bool vocab_block16 = false;      // true => local row `i` maps to global `((i>>4)*world_size + rank)*16 + (i&15)`

    LinearWeight embed_tokens;       // replicated [vocab, hidden] (0 embed AllReduce!)
    LinearWeight lm_head;            // vocab-sharded [vocab_loc, hidden]
    void*        d_final_norm = nullptr; // bf16 [hidden]
    std::vector<MuseLayerWeights> layers;

    size_t total_gpu_bytes = 0;

    void destroy();
};

// DFlash2 drafter layer weights (local TP shard!)
struct DFlash2LayerWeights {
    void* d_in_norm       = nullptr; // bf16 [hidden]
    void* d_post_attn_norm= nullptr; // bf16 [hidden]
    void* d_q_norm        = nullptr; // bf16 [head_dim]
    void* d_k_norm        = nullptr; // bf16 [head_dim]

    void* d_attn_conv_base= nullptr; // bf16 [2, taps, hidden]
    LinearWeight attn_conv_proj;     // [2*taps*(hidden/group), hidden] (replicated)
    void* d_mlp_conv_base = nullptr; // bf16 [2, taps, hidden]
    LinearWeight mlp_conv_proj;      // [2*taps*(hidden/group), hidden] (replicated)

    LinearWeight q_proj;             // [q_out_loc, hidden]
    LinearWeight k_proj;             // [kv_out_loc, hidden]
    LinearWeight v_proj;             // [kv_out_loc, hidden]
    LinearWeight o_proj;             // [hidden, q_out_loc]
    LinearWeight gate_proj;          // [inter_loc, hidden]
    LinearWeight up_proj;            // [inter_loc, hidden]
    LinearWeight down_proj;          // [hidden, inter_loc]
};

struct DFlash2Weights {
    DFlash2Config cfg;
    int rank       = 0;
    int world_size = 1;
    int q_heads_loc  = 32;
    int kv_heads_loc = 8;
    int q_out_loc    = 4096;
    int kv_out_loc   = 1024;
    int inter_loc    = 19968;
    int fc_k_off     = 0;            // RowParallel K-slice offset into [num_taps * hidden]
    int fc_k_loc     = 0;            // RowParallel K-slice width (equals num_taps*hidden when TP=1)

    LinearWeight fc;                 // [hidden, num_taps * hidden] (replicated)
    void* d_hidden_norm = nullptr;   // bf16 [hidden]
    void* d_final_norm  = nullptr;   // bf16 [hidden]
    float* d_inv_freq   = nullptr;   // f32 [head_dim/2]

    // Candidate selector + Markov codebooks
    bool has_selector = false;
    LinearWeight sel_hidden_proj;    // [rank, hidden] (replicated)
    void* d_pred_cb     = nullptr;   // bf16 [vocab, rank] (replicated)
    void* d_succ_cb     = nullptr;   // bf16 [vocab, rank] (replicated)

    std::vector<DFlash2LayerWeights> layers;
    size_t total_gpu_bytes = 0;

    void destroy();
};

} // namespace muse
