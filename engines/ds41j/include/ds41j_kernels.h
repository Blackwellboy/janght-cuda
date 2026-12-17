#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace ds41j::kernels {

// ============================================================================
// 1. Blackwell MXFP8 Dense Linear (cuBLASLt VEC32_UE8M0 prefill + LDG.256 verify)
// ============================================================================
struct MxFp8Workspace {
    cublasLtHandle_t lt_handle = nullptr;
    void*    d_cublas_ws = nullptr;
    size_t   cublas_ws_bytes = 64ULL * 1024ULL * 1024ULL;
    uint8_t* d_x_fp8 = nullptr;             // [max_M, max_K] FP8 E4M3
    uint8_t* d_x_sc_swz = nullptr;          // [max_M_pad, max_K/32_pad] 128x4 swizzled UE8M0
    size_t   max_M = 0;
    size_t   max_K = 0;

    bool init(size_t max_m, size_t max_k);
    void destroy();
};

// Swizzle row-major [N, K/32] UE8M0 scales into Blackwell cuBLASLt 128x4 block-scale layout
size_t mxfp8_swizzled_scale_bytes(int N, int K);
void   mxfp8_swizzle_scales_gpu(const uint8_t* d_raw, uint8_t* d_swz, int N, int K, cudaStream_t s);

// Quantize BF16 [M, K] -> FP8 E4M3 + 128x4 swizzled UE8M0 (exact IEEE pow2 ceil(amax/448))
void mxfp8_quantize_act(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swz,
                        int M, int K, cudaStream_t s);

// Unified MXFP8 linear: Y [M, N] BF16 = X [M, K] BF16 * W^T (W in MxFp8Linear).
// Automatically selects:
//  - M <= 16: Blackwell LDG.256 + L2::evict_first + BN=8, KS=4 streaming GEMV (~240-285 GB/s!)
//  - M >  16: Blackwell cuBLASLt VEC32_UE8M0 Tensor Core GEMM (~155-172 TFLOPS!)
void mxfp8_linear(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s,
    bool x_already_quantized = false
);

// Grouped MXFP8 linear for wo_a: [G, M, 4096] -> [G, M, 1024] (G = 8/TP)
// Input attn_out is [M, G*4096] BF16, output is [M, G*1024] BF16.
void mxfp8_grouped_woa(
    MxFp8Workspace& ws,
    const __nv_bfloat16* attn_out,          // [M, G * 4096]
    const MxFp8Linear& wo_a,                // [G * 1024, 4096]
    __nv_bfloat16* o_mid,                   // [M, G * 1024]
    int M, int G,
    cudaStream_t s
);

// ============================================================================
// 2. Fused Blackwell sm_121a JANGHT MoE Kernels & Megakernels
//    (JANGT jt1/1.5/2/2.5/3 + JANGH jh2/3/4, TP=1 I=2304 & TP=2 I=1152)
// ============================================================================
struct MoeWorkspace {
    int max_M = 0;
    int I_rank = 0;                         // 2304 (TP=1) or 1152 (TP=2)
    int E_max = 384;
    int topk_max = 6;

    // Router outputs
    int32_t* d_topk_ids = nullptr;          // [max_M, 6]
    float*   d_topk_wts = nullptr;          // [max_M, 6]

    // Decode/Verify expert grouping (M <= 16, routes <= 96)
    int32_t* d_grp_exp   = nullptr;         // [96]
    int32_t* d_grp_cnt   = nullptr;         // [96]
    int32_t* d_grp_slots = nullptr;         // [96 * 16]
    int32_t* d_num_grps  = nullptr;         // [1]

    // Rotated activations for decode/verify
    __half2* d_x_rot_h2  = nullptr;         // [max_M, 5120/2] (shared su for gate+up)
    float*   d_x_rot_sc  = nullptr;         // [max_M]
    float*   d_x_rot_sum = nullptr;         // [max_M] (for factored trellis mean!)
    __half2* d_mid_rot_h2 = nullptr;        // [max_M * 6, I_rank/2] (fused SwiGLU + H128/H32 output!)
    float*   d_mid_rot_sc = nullptr;        // [max_M * 6]
    float*   d_mid_rot_sum = nullptr;       // [max_M * 6]
    __nv_bfloat16* d_mid_raw = nullptr;     // [max_M * 6, I_rank] (only needed if down has outliers or prefill)
    __nv_bfloat16* d_down_slot = nullptr;   // [max_M * 6, 5120] (for deterministic ascending-ID combine)

    // Prefill FP8 activation & sorted-route tile staging (M > 16)
    uint8_t* d_pf_x_fp8  = nullptr;         // [max_M, 5120]
    float*   d_pf_x_sc   = nullptr;         // [max_M]
    uint8_t* d_pf_mid_fp8 = nullptr;        // [max_M * 6, I_rank]
    float*   d_pf_mid_sc  = nullptr;        // [max_M * 6]
    int32_t* d_exp_counts = nullptr;        // [384]
    int32_t* d_exp_offs   = nullptr;        // [385]
    int32_t* d_sorted_slots = nullptr;      // [max_M * 6] (token * topk + k)
    int32_t* d_tile_meta  = nullptr;        // [max_tiles * 4] (e, start, count, n_block)
    int32_t* d_num_tiles  = nullptr;        // [1]
    int32_t* d_tile_ctr   = nullptr;        // [1]

    // Shared expert scratch
    __nv_bfloat16* d_sh_g = nullptr;        // [max_M, I_rank]
    __nv_bfloat16* d_sh_u = nullptr;        // [max_M, I_rank]
    __nv_bfloat16* d_sh_out = nullptr;      // [max_M, 5120]

    bool init(int max_m, int i_rank);
    void destroy();
};

// Exact DeepSeek-V4.1-Flash-1214 router: BF16 gate GEMV/GEMM + sqrtsoftplus + bias/bias_vl + canonical ascending-index top-k + norm * 1.5
void moe_router_1214(
    const __nv_bfloat16* x,                 // [M, 5120]
    const __nv_bfloat16* gate_w,            // [E, 5120]
    const float* gate_bias,                 // [E]
    const float* gate_bias_vl,              // [E] (nullable)
    const uint8_t* row_image_mask,          // [M] (nullable)
    int32_t* out_ids,                       // [M, topk]
    float*   out_wts,                       // [M, topk]
    int M, int E, int topk, float routed_scale,
    cudaStream_t s
);

// Full routed JANGHT MoE forward (auto-dispatches M=1 lean megakernel, M=2..16 grouped TC megakernel,
// or M>16 Blackwell FP8 m16n8k32.e4m3 TC prefill!).
// Adds routed expert output into `y_out [M, 5120]` (or writes if add_to_y == false).
void janght_moe_routed_forward(
    MoeWorkspace& ws,
    const __nv_bfloat16* x,                 // [M, 5120]
    const int32_t* topk_ids,                // [M, topk]
    const float*   topk_wts,                // [M, topk]
    const ExpertProjWeights& gate,          // JANGT [E, I_rank, K=5120]
    const ExpertProjWeights& up,            // JANGT [E, I_rank, K=5120]
    const ExpertProjWeights& down,          // JANGT or JANGH [E, N=5120, K=I_rank]
    __nv_bfloat16* y_out,                   // [M, 5120]
    int M, int topk, float swiglu_limit,
    bool add_to_y,
    cudaStream_t s
);

// Standalone fused SwiGLU (limit=10.0) for shared expert: out = silu(min(g, lim)) * clamp(u, -lim, lim)
void swiglu_limit_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out,
                       int M, int I, float limit, cudaStream_t s);

// ============================================================================
// 3. mHC, RMSNorm, YaRN RoPE, CSA2 890B/tok KV Cache, Indexer, FlashAttn
// ============================================================================
void mhc_expand_embed(const __nv_bfloat16* emb, __nv_bfloat16* h4, float* pre_mix, int M, cudaStream_t s);

// Compute mHC (pre, post, comb) from h4 [M, 4, 5120] + hc_fn [24, 20480] + scale [3] + base [24],
// and collapse `x_in = rms_norm(sum_s prev_pre[s] * h4[s], norm_w)`.
void mhc_pre_and_norm(
    const __nv_bfloat16* h4,
    const float* prev_pre,
    const HcWeights& hc,
    const __nv_bfloat16* norm_w,
    float* out_pre,                         // [M, 4]
    float* out_post,                        // [M, 4]
    float* out_comb,                        // [M, 16]
    __nv_bfloat16* out_x,                   // [M, 5120]
    int M,
    cudaStream_t s
);

// Update 4-stream residual: h4_out[s] = post[s] * branch + sum_j comb[s, j] * h4_in[j]
void mhc_post_combine(
    const __nv_bfloat16* h4_in,
    const __nv_bfloat16* branch,
    const float* post,
    const float* comb,
    __nv_bfloat16* h4_out,
    int M,
    cudaStream_t s
);

void mhc_collapse_norm(
    const __nv_bfloat16* h4,
    const float* pre_mix,
    const __nv_bfloat16* final_norm_w,
    __nv_bfloat16* out_x,
    int M,
    cudaStream_t s,
    __nv_bfloat16* out_x_pre = nullptr
);

void rms_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   int M, int D, float eps, cudaStream_t s);

// Precompute ordinary (theta=10000) and YaRN compressed (theta=160000, factor=16) cos/sin tables [max_pos, 32]
void rope_build_tables(float* d_ord_cos, float* d_ord_sin, float* d_yarn_cos, float* d_yarn_sin,
                       int max_pos, cudaStream_t s);

// In-place trailing-64 RoPE on [M, n_heads, head_dim] BF16 at positions `d_pos[M]`
void rope_apply_inplace(__nv_bfloat16* x, const int32_t* d_pos,
                        const float* cos_tab, const float* sin_tab,
                        int M, int n_heads, int head_dim, cudaStream_t s,
                        bool inverse = false);

// In-place FP8 E4M3 block-32 activation quant-dequant (for kv_win matching official 1214!)
void act_quant_dequant_fp8_inplace(__nv_bfloat16* x, int M, int D, cudaStream_t s);

// Engram gate + residual add on h4 [M, 4, 5120] (matches golden_teacher_1214.py bit-for-bit!)
void engram_gate_add_h4(
    __nv_bfloat16* h4,
    const __nv_bfloat16* kv_25600,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    const uint8_t* row_image_mask,          // nullable: 1 => skip Engram on image token
    int M,
    cudaStream_t s
);

// ============================================================================
// 4. Affine6 / Affine8 (g64) Embed, Multi-Row LM Head, Philox4x32 Gumbel-Max
// ============================================================================
void affine_embed_lookup(
    const AffineLinear& emb,                // [V_local, 5120]
    const int32_t* d_token_ids,             // [M]
    __nv_bfloat16* d_out,                   // [M, 5120]
    int M, int vocab_offset,
    cudaStream_t s
);

// Multi-row cpb4 Blackwell affine6/8 GEMV/GEMM: out_logits [M, N] F32
void affine_lm_head(
    const AffineLinear& head,               // [V_local, 5120]
    const __nv_bfloat16* x,                 // [M, 5120]
    float* out_logits,                      // [M, V_local] F32
    int M,
    cudaStream_t s
);

// Exact FP64 Philox4x32 Gumbel-Max / greedy local shard reduction:
// Produces per-row best (local_score_or_gumbel, global_token_id, logsumexp) so TP=2 merges in 16 bytes!
struct ShardSampleCand {
    double score;                           // Gumbel-perturbed logit (or raw logit at T==0)
    int32_t token_id;
    float   max_logit;
};

void sample_local_shard(
    const float* d_logits,                  // [M, V_local]
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,                // [M]
    const uint64_t* d_steps,                // [M]
    const float* d_temps,                   // [M]
    const float* d_top_ps,                  // [M]
    const int32_t* d_top_ks,                // [M]
    ShardSampleCand* d_out,                 // [M]
    cudaStream_t s
);

// Generic BF16 linear (for small control projections: compressor wkv/wgate, indexer wk/weights_proj, vision patch)
void bf16_linear(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,                 // [M, K]
    const __nv_bfloat16* w,                 // [N, K]
    __nv_bfloat16* y,                       // [M, N]
    int M, int N, int K,
    cudaStream_t s,
    const __nv_bfloat16* bias = nullptr
);

// Generic affine6/8 dequantize to BF16 (used for vision blocks / aligner on demand)
void affine_dequant_to_bf16(
    const AffineLinear& w,
    __nv_bfloat16* out_bf16,
    cudaStream_t s
);

} // namespace ds41j::kernels
