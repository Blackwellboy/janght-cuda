#pragma once

#include "ling33_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ling33 {

// ============================================================================
// Runtime Quantized Shadow Views (MXFP8 Block-32, Certified INT8-g32, INT4-g32)
// ============================================================================
struct Mxfp8Linear {
    uint8_t* data   = nullptr; // [N, K] FP8 E4M3
    uint8_t* scales = nullptr; // [N, K/32] UE8M0
    int N = 0;
    int K = 0;
};

struct Q8Linear {
    int8_t*  q  = nullptr;     // [N, K] INT8 symmetric per-32
    uint16_t* s = nullptr;     // [N, K/32] FP16 scale
    int N = 0;
    int K = 0;
};

struct Q4Linear {
    uint32_t* q = nullptr;     // [N, K/8] packed 4-bit signed-centered (q+8)
    uint16_t* s = nullptr;     // [N, K/32] FP16 scale
    int N = 0;
    int K = 0;
};

// ============================================================================
// MoE Projection Device Descriptor (JANGT v1 H128 OR JANGH v2 H32)
// ============================================================================
struct MoeProjWeights {
    MoeProjMeta meta{};        // kind, bits_x2, ocol_w, has_cs
    int         E = 0;         // 512 (backbone) or 128 (DSpark)
    int         N = 0;         // output rows per expert
    int         K = 0;         // input cols per expert
    int         words_per_row = 0;

    uint32_t*   packed = nullptr; // JANGT: [E, N, words_per_row] U32; JANGH: [E, N, (K/32)*bits] U32
    float*      scale  = nullptr; // JANGT: [E, N] F32 (nullptr for JANGH)
    uint16_t*   scale_f16 = nullptr; // JANGH: [E, N] F16 tq2_scales (nullptr for JANGT)
    float*      su     = nullptr; // JANGT: [K] F32 (+1/-1 signs shared across experts); nullptr for JANGH
    float*      cs     = nullptr; // JANGT optional: [E, K] F32 channel scales
    int32_t*    ocol   = nullptr; // JANGT optional: [E, ocol_w] I32 outlier col indices (-1 if masked out on TP rank)
    uint16_t*   wout   = nullptr; // JANGT optional: [E, N, ocol_w] F16 outlier values
};

// ============================================================================
// Per-Layer Device Weights (72 Backbone Layers: 63 KDA + 9 CSA-MLA; 4 Dense + 68 MoE)
// ============================================================================
struct KdaLayerWeights {
    // Fused input projection [q_loc | k_loc | v_loc | f_loc | g_loc | b_loc]
    // K = 4096, N = 5*dim_loc + h_loc  (TP=1: 41024, TP=2: 20512)
    uint16_t* qkvfgb_bf16 = nullptr;
    Mxfp8Linear qkvfgb_fp8{};

    // Depthwise Conv1d weights [dim_loc, 4] BF16 (dim_loc = 8192/TP)
    uint16_t* q_conv_w    = nullptr;
    uint16_t* k_conv_w    = nullptr;
    uint16_t* v_conv_w    = nullptr;

    // Decay parameters: A_log [h_loc] FP32, dt_bias [dim_loc] FP32
    float*    a_log       = nullptr;
    float*    dt_bias     = nullptr;

    // Output gated RMSNorm [128] FP32/BF16 & output proj [4096, dim_loc]
    uint16_t* o_norm_w    = nullptr;
    uint16_t* o_proj_bf16 = nullptr;
    Mxfp8Linear o_proj_fp8{};
};

struct MlaLayerWeights {
    // Fused [q_a_proj (1536) | kv_a_proj_with_mqa (576) | g_proj (64/TP)]
    // K = 4096, N = 1536 + 576 + h_loc (TP=1: 2176, TP=2: 2144)
    uint16_t*   qkvg_bf16  = nullptr;
    Mxfp8Linear qkvg_fp8{};

    uint16_t*   q_a_norm   = nullptr; // [1536] BF16
    uint16_t*   kv_a_norm  = nullptr; // [512] BF16

    // q_b_proj [h_loc * 192, 1536]
    uint16_t*   q_b_bf16   = nullptr;
    Mxfp8Linear q_b_fp8{};

    // Lossless BF16 kv_b_proj split for absorbed MLA:
    //   w_kc [h_loc, 128, 512] BF16 (for Q_nope -> latent)
    //   w_vc [h_loc, 128, 512] BF16 (for latent -> V_out)
    uint16_t*   w_kc       = nullptr;
    uint16_t*   w_vc       = nullptr;

    // Output proj dense [4096, h_loc * 128]
    uint16_t*   dense_bf16 = nullptr;
    Mxfp8Linear dense_fp8{};

    // BailingCSAIndexer (replicated across ranks, tiny: 32H x 128)
    uint16_t*   idx_wq_b_bf16    = nullptr; // [4096, 1536]
    Mxfp8Linear idx_wq_b_fp8{};
    uint16_t*   idx_wk_bf16      = nullptr; // [128, 4096]
    uint16_t*   idx_wk_gate_bf16 = nullptr; // [128, 4096]
    uint16_t*   idx_wk_gate_ape  = nullptr; // [4, 128] BF16
    uint16_t*   idx_k_norm_w     = nullptr; // [128] BF16 (LayerNorm weight)
    uint16_t*   idx_k_norm_b     = nullptr; // [128] BF16 (LayerNorm bias)
    uint16_t*   idx_weights_proj = nullptr; // [32, 4096] BF16
};

struct LayerWeights {
    int  layer_idx = 0;
    bool is_mla    = false;
    bool is_moe    = false;

    uint16_t* input_norm     = nullptr; // [4096] BF16
    uint16_t* post_attn_norm = nullptr; // [4096] BF16

    KdaLayerWeights kda{};
    MlaLayerWeights mla{};

    // Dense MLP (layers 0..3) OR Shared Expert (layers 4..71)
    // Fused [gate | up]: [2 * dense_loc, 4096] for L0..3, [2 * moe_loc, 4096] for L4..71
    uint16_t*   mlp_gu_bf16 = nullptr;
    Mxfp8Linear mlp_gu_fp8{};
    uint16_t*   mlp_dn_bf16 = nullptr;
    Mxfp8Linear mlp_dn_fp8{};

    // Routed MoE (layers 4..71)
    uint16_t*      router_w    = nullptr; // [512, 4096] BF16 (FP32 GEMV in router)
    float*         router_bias = nullptr; // [512] FP32 (expert_bias)
    MoeProjWeights exp_gate{};            // [512, moe_loc, 4096]
    MoeProjWeights exp_up{};              // [512, moe_loc, 4096]
    MoeProjWeights exp_down{};            // [512, 4096, moe_loc]
};

// ============================================================================
// Bundled DSpark (LingV3ForCausalLMDSparkMLA) Device Weights
// ============================================================================
struct DsparkLayerWeights {
    uint16_t*   input_norm     = nullptr; // [4096] BF16
    uint16_t*   post_attn_norm = nullptr; // [4096] BF16

    // MLA (64H, q_lora=1536, kv_lora=512, head-wise sigmoid g_proj)
    uint16_t*   qkvg_bf16      = nullptr; // [2176/2144, 4096]
    Mxfp8Linear qkvg_fp8{};
    uint16_t*   q_a_norm       = nullptr; // [1536]
    uint16_t*   kv_a_norm      = nullptr; // [512]
    uint16_t*   q_b_bf16       = nullptr; // [h_loc*192, 1536]
    Mxfp8Linear q_b_fp8{};
    uint16_t*   w_kc           = nullptr; // [h_loc, 128, 512]
    uint16_t*   w_vc           = nullptr; // [h_loc, 128, 512]
    uint16_t*   dense_bf16     = nullptr; // [4096, h_loc*128]
    Mxfp8Linear dense_fp8{};

    // 128E top-4 JANGT MoE + 1 Shared Expert
    uint16_t*      router_w    = nullptr; // [128, 4096] BF16
    float*         router_bias = nullptr; // [128] FP32
    MoeProjWeights exp_gate{};            // [128, moe_loc, 4096]
    MoeProjWeights exp_up{};              // [128, moe_loc, 4096]
    MoeProjWeights exp_down{};            // [128, 4096, moe_loc]

    uint16_t*   sh_gu_bf16     = nullptr; // [2 * moe_loc, 4096]
    Mxfp8Linear sh_gu_fp8{};
    uint16_t*   sh_dn_bf16     = nullptr; // [4096, moe_loc]
    Mxfp8Linear sh_dn_fp8{};
};

struct DsparkWeights {
    bool      loaded        = false;
    uint16_t* target_proj   = nullptr; // [4096, 12288] BF16
    Mxfp8Linear target_proj_fp8{};
    uint16_t* target_norm   = nullptr; // [4096] BF16
    uint16_t* final_norm    = nullptr; // [4096] BF16
    uint16_t* markov_w1     = nullptr; // [157184, 256] BF16 (replicated)
    uint16_t* markov_w2     = nullptr; // [vocab_loc, 256] BF16 (sharded along vocab)
    uint16_t* conf_proj     = nullptr; // [4352] BF16 (row 0 of [1, 4352])
    float     conf_bias     = 0.0f;    // scalar bias
    DsparkLayerWeights layers[kDsparkLayers]{};
};

// ============================================================================
// Top-Level Device Weight Container
// ============================================================================
struct ModelWeights {
    int  tp_rank       = 0;
    int  tp_world      = 1;
    int  h_loc         = kNumHeads;       // 64 / TP
    int  kda_dim_loc   = kNumHeads * kKdaHeadDim; // 8192 / TP
    int  dense_loc     = kDenseInter;     // 10240 / TP
    int  moe_loc       = kMoeInter;       // 1280 / TP
    int  vocab_start   = 0;
    int  vocab_loc     = kVocab;          // 157184 / TP

    // Device slabs
    void*  d_pack_slab   = nullptr;
    size_t pack_bytes    = 0;
    void*  d_shadow_slab = nullptr;
    size_t shadow_bytes  = 0;

    // Embeddings, Final Norm, LM Head
    uint16_t* embed_tokens = nullptr; // [157184, 4096] BF16
    uint16_t* final_norm   = nullptr; // [4096] BF16
    uint16_t* lm_head_bf16 = nullptr; // [vocab_loc, 4096] BF16
    Q8Linear  lm_head_q8{};           // 0-ULP Certified INT8-g32 shadow (always ON)

    LayerWeights  layers[kNumLayers]{};
    DsparkWeights dspark{};

    // Load packed rank file directly into GPU memory (O_DIRECT parallel reader)
    bool load_pack(const std::string& pack_dir, int tp_rank, int tp_world,
                   bool quiet, std::string* err = nullptr);

    // Build MXFP8 linear shadows + INT8-g32 LM Head on GPU (reclaiming temp BF16 if requested)
    bool build_runtime_shadows(bool reclaim_bf16_linears, std::string* err = nullptr);

    void destroy();
    ~ModelWeights() { destroy(); }
};

} // namespace ling33
