#pragma once

#include "hy41_config.h"
#include "hy41_weights.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hy41::kernels {

#if defined(__CUDACC__) || defined(HY41_WITH_CUDA)

// Device-side per-step metadata for Distributed CUDA Graph capture/replay (M=1 AR & M=2..8 Verify)
struct GraphStepMeta {
    int32_t prev_len;   // physical KV seq_len before this step
    int32_t dsa_gc;     // DSA group_count before this step
    int32_t dsa_tl;     // DSA tail_len (0..3) before this step
    int32_t dsa_tbase;  // DSA tail_base_pos (valid when dsa_tl > 0)
    int32_t rope_pos;   // prev_len + mrope_delta (1D RoPE position; equals prev_len for pure text!)
    int32_t rope_delta; // mrope_delta (0 for pure text!)
};

// Device-side per-draft metadata for 1-Shot Distributed DFly2.1 CUDA Graph!
struct DflyGraphMeta {
    int32_t anchor_pos; // state_.seq_len at draft anchor
    int32_t ctx_len;    // dsa.len (identical across all 5 target DSA layers [25,29,33,37,41])
    int32_t ctx_k;      // active ctx keys (last_topk_k if sparse else ctx_len)
    int32_t use_sparse; // 1 if dsa.last_topk_k > 0 else 0
    int32_t total_k;    // ctx_k + W (total KV slots for FlashMLA)
};

// ============================================================================
// 1. Core Ops: Embeddings, RMSNorm, iHC (Super-iHC), Engram, M-RoPE, Router, SwiGLU
// ============================================================================

void launch_embed_broadcast_hc(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    __nv_bfloat16* d_hc_out, int M, int hidden, cudaStream_t stream);

// Wave H5 VL embed: uses d_vis_embeds[d_vis_idx[m]] when d_vis_idx[m] >= 0, else d_embed[d_ids[m]]
void launch_embed_broadcast_hc_vl(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_vis_embeds, const int32_t* d_vis_idx,
    __nv_bfloat16* d_hc_out, int M, int hidden, cudaStream_t stream);

void launch_embed_rows(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    __nv_bfloat16* d_out, int M, int hidden, cudaStream_t stream);

void launch_rms_norm(
    const __nv_bfloat16* d_in, const __nv_bfloat16* d_w,
    __nv_bfloat16* d_out, int M, int dim, float eps, cudaStream_t stream);

void launch_add_rms_norm(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
    const __nv_bfloat16* d_w, __nv_bfloat16* d_out,
    int M, int dim, float eps, cudaStream_t stream);

void launch_add_bf16(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
    __nv_bfloat16* d_out, size_t n, cudaStream_t stream);

// iHC Pre-reduce + RMSNorm: collapses [M, 4, hidden] -> normed [M, hidden], writes post_gates [M, 4] (if gates==8).
void launch_ihc_pre_norm(
    const __nv_bfloat16* d_hc_in,
    const float* d_fn, const float* d_base, const float* d_scale,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_normed_out,
    float* d_post_gates, // nullable when gates==4 (hc_head)
    float* d_scratch,    // [M * 9 * 64] F32
    int M, int dim, int gates,
    float rms_eps, float gate_eps, float magnitude, float norm_eps,
    cudaStream_t stream,
    const __nv_bfloat16* d_fn_bf16 = nullptr,
    int32_t* d_done_cnt = nullptr);

// Standalone iHC Post-expand: hc_out[m, c, d] = hc_in[m, c, d] + post[m, c] * branch[m, d]
void launch_ihc_post(
    const __nv_bfloat16* d_hc_in, const __nv_bfloat16* d_branch,
    const float* d_post_gates, __nv_bfloat16* d_hc_out,
    int M, int dim, cudaStream_t stream);

// Cross-sublayer Super-iHC: fuses old post_expand -> hc_out + next pre_reduce + next RMSNorm!
void launch_super_ihc_post_pre_norm(
    const __nv_bfloat16* d_hc_in, const __nv_bfloat16* d_branch,
    const float* d_old_post,
    const float* d_next_fn, const float* d_next_base, const float* d_next_scale,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_hc_out,
    __nv_bfloat16* d_normed_out,
    float* d_new_post,   // nullable when next_gates==4 (hc_head)
    float* d_scratch,    // [M * 9 * 64] F32
    int M, int dim, int next_gates,
    float rms_eps, float gate_eps, float magnitude, float norm_eps,
    cudaStream_t stream,
    const __nv_bfloat16* d_next_fn_bf16 = nullptr,
    int32_t* d_done_cnt = nullptr);

// Engram K-sharded [M, 5*3072] bias add + split into val[M, 3072] and keys[M, 4*3072]
void launch_engram_vk_bias_split(
    const __nv_bfloat16* d_vk,
    const __nv_bfloat16* d_val_b,
    const __nv_bfloat16* d_key_b,
    __nv_bfloat16* d_val_out,
    __nv_bfloat16* d_keys_out,
    int M, int dim, cudaStream_t stream);

// Engram per-head RMSNorm [M, 16, 96] -> [M, 1536] (eps = FLT_EPSILON)
void launch_engram_head_norm(
    const __nv_bfloat16* d_raw, const __nv_bfloat16* d_head_w,
    __nv_bfloat16* d_out, int M, cudaStream_t stream);

// Engram 4-stream signed-sqrt gated residual add: hc_in -> hc_out [M, 4, 3072]
void launch_engram_gate_add(
    const __nv_bfloat16* d_hc_in,
    const __nv_bfloat16* d_val,          // [M, 3072]
    const __nv_bfloat16* d_keys,         // [M, 4, 3072]
    const __nv_bfloat16* d_pre_gamma,    // [3072]
    const __nv_bfloat16* d_norm_key_w,   // [4, 3072]
    const __nv_bfloat16* d_norm_query_w, // [4, 3072]
    const __nv_bfloat16* d_per_hc_scales,// [4, 3072]
    const uint8_t*       d_valid_mask,   // [M]
    __nv_bfloat16*       d_hc_out,       // [M, 4, 3072]
    int M, int dim, cudaStream_t stream);

// Unclamped SwiGLU on fused [M, 2*inter] -> [M, inter] (Dense L0, Shared Expert, DFly2.1)
void launch_swiglu_fused(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_out,
    int M, int inter, cudaStream_t stream);

// Clamped SwiGLU (limit=10.0) on fused [M, 2*inter] -> [M, inter]
void launch_clamped_swiglu(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_out,
    int M, int inter, float limit, cudaStream_t stream);

// Sigmoid elementwise gate multiply: attn_out *= sigmoid(gate_out)
void launch_sigmoid_mul_inplace(
    __nv_bfloat16* d_x, const __nv_bfloat16* d_gate, size_t n, cudaStream_t stream);

// Exact FP32 Sigmoid + bias Top-16 Router with pre-bias L1 renorm * routed_scaling_factor
void launch_moe_router_topk16(
    const __nv_bfloat16* d_x,       // [M, 3072]
    const __nv_bfloat16* d_router_w,// [512, 3072]
    const float*         d_bias,    // [512]
    int32_t*             d_ids,     // [M, 16]
    float*               d_weights, // [M, 16]
    int M, float scale_factor,
    cublasHandle_t cublas, float* d_logits_scratch, // [M, 512] F32
    cudaStream_t stream);

// Vocab-sharded local argmax -> (max_val, global_tok_id), 16B-aligned for 1-launch fused ring_allgather_small!
struct alignas(16) ArgmaxPair { float val; int32_t id; int32_t _pad0; int32_t _pad1; };
void launch_local_argmax_f32(
    const float* d_logits, // [M, vocab_loc]
    ArgmaxPair*  d_out,    // [M]
    int M, int vocab_loc, int vocab_off, cudaStream_t stream);

// ============================================================================
// 2. BF16 GEMV (M=1..16 Coalesced Streaming) + cuBLAS BF16 TC GEMM (M>16)
// ============================================================================

// General BF16 linear: Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N])
void launch_bf16_linear(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    const __nv_bfloat16* d_bias, // nullable
    __nv_bfloat16*       d_y,
    int M, int N, int K,
    cublasHandle_t cublas,
    cudaStream_t stream);

// BF16 linear with FP32 output (for lm_head: Y_f32[M, N] = X[M, K] @ W[N, K]^T)
void launch_bf16_linear_f32_out(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    float*               d_y_f32,
    int M, int N, int K,
    cublasHandle_t cublas,
    cudaStream_t stream);

// Accumulate scaled BF16 linear into existing FP32 buffer: Y_f32[1, N] += scale * (X[1, K] @ W[N, K]^T)
void launch_bf16_gemv_f32_accum(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    float*               d_y_f32,
    const __nv_bfloat16* d_scale_ptr, // device scalar BF16 (slot_scale[slot])
    int N, int K, cudaStream_t stream);

// Fused Q/KV/Gate split + Q_a/KV_a norms + Q_b prep helpers:
// Splits qkvl [M, 1600 + H_loc*256] -> q_c [M, 1024] (RMSNormed), c_kv [M, 512] (RMSNormed),
// k_pe [M, 64] (interleaved RoPE applied!), and gate [M, H_loc*256].
void launch_split_qkvl_norm_rope(
    const __nv_bfloat16* d_qkvl,
    const __nv_bfloat16* d_qa_norm_w,
    const __nv_bfloat16* d_kva_norm_w,
    const float*         d_inv_freq,
    __nv_bfloat16*       d_q_c,
    __nv_bfloat16*       d_c_kv,
    __nv_bfloat16*       d_k_pe,
    __nv_bfloat16*       d_gate,
    int M, int H_loc, int pos_offset, float eps,
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    bool per_row_pos = false,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

// Batched Head Matmul for Absorbed MLA:
// 1. q_b [M, H, 256] -> split + RoPE on q_pe[M, H, 64] + q_abs[M, H, 512] = q_nope @ W_UK[H, 512, 192]^T
void launch_mla_q_absorb_rope(
    const __nv_bfloat16* d_q_b,      // [M, H, 256]
    const __nv_bfloat16* d_w_uk,     // [H, 512, 192]
    const float*         d_inv_freq, // [32]
    __nv_bfloat16*       d_q_abs,    // [M, H, 512]
    __nv_bfloat16*       d_q_pe,     // [M, H, 64]
    int M, int H, int pos_offset,
    cublasHandle_t cublas,
    __nv_bfloat16* d_q_nope_tmp,     // [H, M, 192] scratch (for M>16 cuBLAS)
    __nv_bfloat16* d_q_abs_tmp,      // [H, M, 512] scratch (for M>16 cuBLAS)
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    bool per_row_pos = false,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

// 2. out_lat [M, H, 512] -> attn_out [M, H, 256] = (out_lat @ W_UV[H, 256, 512]^T) * sigmoid(gate[M, H, 256])
void launch_mla_v_unembed_gate(
    const __nv_bfloat16* d_out_lat,  // [M, H, 512]
    const __nv_bfloat16* d_w_uv,     // [H, 256, 512]
    const __nv_bfloat16* d_gate,     // [M, gate_stride] (default H*256)
    __nv_bfloat16*       d_attn_out, // [M, H, 256]
    int M, int H,
    cublasHandle_t cublas,
    __nv_bfloat16* d_lat_tmp,        // [H, M, 512] scratch
    __nv_bfloat16* d_out_tmp,        // [H, M, 256] scratch
    cudaStream_t stream,
    int gate_stride = 0);

// ============================================================================
// 2B. Blackwell Block-32 OCP MXFP8 (UE8M0) Linear Engine + Certified INT8/INT4 LM Head
// ============================================================================

struct MxFp8Workspace {
    cublasLtHandle_t lt            = nullptr;
    void*            d_lt_ws       = nullptr;
    size_t           lt_ws_bytes   = 0;
    uint8_t*         d_act_fp8     = nullptr;
    uint8_t*         d_act_sc_swz  = nullptr;
    size_t           act_fp8_bytes = 0;
    // Small-M (M=1..16) linear activation staging for native Blackwell QMMA.SF (~264 KiB)
    uint8_t*         d_sm_act_fp8  = nullptr;
    uint8_t*         d_sm_act_sc   = nullptr;
};

struct CertLmScratch {
    static constexpr int kMaxCands = 4096;
    int8_t*     d_x_i8      = nullptr; // [16, 3072]
    float*      d_x_sc      = nullptr; // [16, 96]
    int32_t*    d_x_sum     = nullptr; // [16, 96] biased-8 sum for Certified INT4-g32 TC LM head
    float*      d_x_l2      = nullptr; // [16, 8]
    float*      d_dx_l2     = nullptr; // [16, 8]
    float*      d_lb        = nullptr; // [16]
    ArgmaxPair* d_approx_am = nullptr; // [16]
    int32_t*    d_cand_ids  = nullptr; // [16, kMaxCands]
    int32_t*    d_cand_cnt  = nullptr; // [16]
};

// Wave 6B Ultra-Fast DP4A INT4-g32 Drafter Activation Scratch (M <= 8, K <= widest INT4 input of this rank)
struct Int4ActScratch {
    int8_t*  d_x_i8  = nullptr; // [8, K]
    float*   d_x_sc  = nullptr; // [8, K / 32]
    int32_t* d_x_sum = nullptr; // [8, K / 32] sum of 32 int8s per group (for biased-8 DP4A!)
};

void quantize_bf16_to_int4g32_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_w_i4, void* d_s_i4,
    int N, int K, cudaStream_t stream);

void quantize_bf16_submatrix_to_int4g32_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_w_i4, void* d_s_i4,
    int n_off, int n_loc, int K_full, int k_off, int k_loc, cudaStream_t stream);

void launch_int4g32_linear(
    const __nv_bfloat16* d_x,
    const Int4G32Weight& w_i4,
    __nv_bfloat16*       d_y,
    Int4ActScratch&      sc,
    int M, int N, int K, cudaStream_t stream);

void launch_int4g32_linear_f32_out(
    const __nv_bfloat16* d_x,
    const Int4G32Weight& w_i4,
    float*               d_y_f32,
    Int4ActScratch&      sc,
    int M, int N, int K, cudaStream_t stream);

// Fused DFly2.1 Logit-Correction Step: out_mid[inter_loc] = SwiGLU(h_part[2*inter_loc] + norm(emb) @ W_e_i4^T)
void launch_int4g32_lc_add_swiglu(
    const __nv_bfloat16* d_x_emb_normed, // [1, 3072]
    const Int4G32Weight& w_e_i4,         // [2*inter_loc, 3072]
    const __nv_bfloat16* d_h_part,       // [2*inter_loc]
    __nv_bfloat16*       d_gu_tmp,       // [2*inter_loc]
    __nv_bfloat16*       d_mid_out,      // [inter_loc]
    Int4ActScratch&      sc,
    int inter_loc, int K, cudaStream_t stream);

// Scaled INT4-g32 GEMV F32 Accumulate: y_f32[N] += (*d_scale_ptr) * (x[K] @ W_i4[N, K]^T)
void launch_int4g32_gemv_f32_accum(
    const __nv_bfloat16* d_x,
    const Int4G32Weight& w_i4,
    float*               d_y_f32,
    const __nv_bfloat16* d_scale_ptr,
    Int4ActScratch&      sc,
    int N, int K, cudaStream_t stream);

// Batched INT8-g32 DP4A draft LM head reusing existing CertI8LmHead (0 extra RAM, full BF16 acceptance!)
void launch_cert_i8_lm_head_logits(
    const __nv_bfloat16* d_x,
    const CertI8LmHead&  cert_w,
    float*               d_logits_out,
    Int4ActScratch&      sc,
    int M, int vocab_loc, cudaStream_t stream);

// Scaled MXFP8 GEMV F32 Accumulate for DFly2.1 lc_out_mx (4 MB, full BF16 draft acceptance!)
void launch_mxfp8_gemv_f32_accum(
    const __nv_bfloat16* d_x,
    const MxFp8Weight&   w_mx,
    float*               d_y_f32,
    const __nv_bfloat16* d_scale_ptr,
    int N, int K, cudaStream_t stream);

size_t mxfp8_swz_scale_bytes(int N, int K) noexcept;

void quantize_bf16_to_mxfp8_weight_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_fp8, uint8_t* d_sc_raw, uint8_t* d_sc_swz,
    int N, int K, cudaStream_t stream);

void quantize_bf16_kslice_to_mxfp8_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_fp8, uint8_t* d_sc_raw,
    int N, int K_full, int k_off, int k_loc, cudaStream_t stream);

// Wave 6C DP-Prefill weight assembly helpers (build 128x4 swizzled scales + stitch column/gate-up MXFP8 shards!)
void swizzle_mxfp8_scales_gpu(
    const uint8_t* d_sc_raw, uint8_t* d_sc_swz, int N, int K, cudaStream_t stream);

void stitch_col_mxfp8_gpu(
    const uint8_t* d_src_ranks_fp8, const uint8_t* d_src_ranks_sc,
    uint8_t* d_dst_fp8, uint8_t* d_dst_sc_raw,
    int N, int K_loc, int world, cudaStream_t stream);

void stitch_gate_up_mxfp8_gpu(
    const uint8_t* d_src_ranks_fp8, const uint8_t* d_src_ranks_sc,
    uint8_t* d_dst_fp8, uint8_t* d_dst_sc_raw,
    int inter_loc, int K, int world, cudaStream_t stream);

// Transpose [H, R, D] BF16 -> [H*D, R] MXFP8 (for SWA unabsorbed K_nope = c_kv @ W_uk_T^T!)
void transpose_heads_bf16_to_mxfp8_gpu(
    const __nv_bfloat16* d_src_hrd,
    uint8_t* d_fp8, uint8_t* d_sc_raw, uint8_t* d_sc_swz,
    int H, int R, int D, cudaStream_t stream);

void launch_mxfp8_linear_kslice_small(
    const __nv_bfloat16* d_x_full,
    int x_stride_k, int k_off,
    const MxFp8Weight& w_mx,
    __nv_bfloat16* d_y,
    int M, int N, int K_loc, cudaStream_t stream);

void prewarm_cublaslt_mxfp8(
    MxFp8Workspace& ws,
    const ModelWeights& weights,
    __nv_bfloat16* d_tmp_out,
    size_t tmp_out_bytes,
    cudaStream_t stream,
    int32_t* io_algo_indices = nullptr,
    int max_algo_indices = 0,
    int* out_count = nullptr,
    bool tune_here = true);

void build_f32_to_bf16_gpu(
    const float* d_src, __nv_bfloat16* d_dst, size_t n, cudaStream_t stream);

void launch_mxfp8_quantize_act(
    const __nv_bfloat16* d_x, MxFp8Workspace& ws, int M, int K, cudaStream_t stream);

void launch_mxfp8_linear(
    const __nv_bfloat16* d_x,
    const MxFp8Weight&   w_mx,
    const __nv_bfloat16* d_w_bf16_fallback,
    const __nv_bfloat16* d_bias,
    __nv_bfloat16*       d_y,
    int M, int N, int K,
    MxFp8Workspace& ws,
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool act_already_quantized = false);

void launch_mxfp8_linear_f32_out(
    const __nv_bfloat16* d_x,
    const MxFp8Weight&   w_mx,
    const __nv_bfloat16* d_w_bf16_fallback,
    float*               d_y_f32,
    int M, int N, int K,
    MxFp8Workspace& ws,
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool act_already_quantized = false);

void launch_mla_q_absorb_rope_mxfp8(
    const __nv_bfloat16* d_q_b,
    const MxFp8Weight&   w_uk_mx,
    const __nv_bfloat16* d_w_uk_bf16,
    const float*         d_inv_freq,
    __nv_bfloat16*       d_q_abs,
    __nv_bfloat16*       d_q_pe,
    int M, int H, int pos_offset,
    cublasHandle_t cublas,
    __nv_bfloat16* d_q_nope_tmp,
    __nv_bfloat16* d_q_abs_tmp,
    cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    bool per_row_pos = false,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

void launch_mla_v_unembed_gate_mxfp8(
    const __nv_bfloat16* d_out_lat,
    const MxFp8Weight&   w_uv_mx,
    const __nv_bfloat16* d_w_uv_bf16,
    const __nv_bfloat16* d_gate,
    __nv_bfloat16*       d_attn_out,
    int M, int H,
    cublasHandle_t cublas,
    __nv_bfloat16* d_lat_tmp,
    __nv_bfloat16* d_out_tmp,
    cudaStream_t stream,
    int gate_stride = 0);

void build_cert_i8_lm_head_gpu(
    const __nv_bfloat16* d_w_bf16,
    int8_t* d_w_i8, void* d_s_i8, void* d_err_l2, void* d_w_l2,
    int N, int K, cudaStream_t stream);

void launch_cert_i8_lm_head_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w_bf16,
    const CertI8LmHead&  cert_w,
    float*               d_approx_logits,
    ArgmaxPair*          d_argmax_loc,
    CertLmScratch&       sc,
    int M, int vocab_loc, int vocab_off,
    cudaStream_t stream);

// 100% 0-ULP Certified INT4-g32 m16n8k32.s8.s8 Blackwell TC Target & Draft LM Head (2x less DRAM!)
void build_cert_i4_lm_head_gpu(
    const __nv_bfloat16* d_w_bf16,
    uint32_t* d_w_i4, void* d_s_i4, void* d_err_l2, void* d_w_l2,
    int N, int K, cudaStream_t stream);

void launch_cert_i4_lm_head_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w_bf16,
    const CertI4LmHead&  cert_w,
    float*               d_approx_logits,
    ArgmaxPair*          d_argmax_loc,
    CertLmScratch&       sc,
    int M, int vocab_loc, int vocab_off,
    cudaStream_t stream);

void launch_cert_i4_lm_head_logits(
    const __nv_bfloat16* d_x,
    const CertI4LmHead&  cert_w,
    float*               d_logits_out,
    Int4ActScratch&      sc,
    int M, int vocab_loc, cudaStream_t stream);

// Exact FP32 Router Top-16 from precomputed FP32 logits (for MXFP8 router!)
void launch_moe_router_topk16_from_logits(
    const float* d_logits, const float* d_bias,
    int32_t* d_ids, float* d_weights,
    int M, float scale_factor, cudaStream_t stream);

// ============================================================================
// 3. Compressed Indexer + Sparse/SWA Absorbed FlashMLA (with Learnable Sinks)
// ============================================================================

// FP32 4-token Gated IndexPool + RMSNorm + trailing interleaved RoPE at pos = base_pos + grp*4
void launch_index_pool_r4(
    const __nv_bfloat16* d_tok_keys,  // [groups * 4, 128]
    const float*         d_val_w,     // [128, 128]
    const float*         d_gate_w,    // [128, 128]
    const float*         d_ape,       // [4, 128]
    const float*         d_key_norm_w,// [128]
    const float*         d_inv_freq,  // [32]
    __nv_bfloat16*       d_grp_out,   // [groups, 128]
    int groups, int base_pos, float eps, cudaStream_t stream,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

// Wave H4: Per-slot metadata uploaded once per continuous-batching step (100% CUDA-Graph safe!)
struct alignas(16) BatchStepMeta {
    int32_t slot_ids[16];       // physical slot id in [0..max_batch-1]
    int32_t slot_pos[16];       // current token position for each row b in [0..B-1]
    int32_t slot_dsa_gc[16];    // DSA group_count BEFORE this step
    int32_t slot_dsa_tl[16];    // DSA tail_len BEFORE this step (0..3)
    int32_t slot_dsa_tbase[16]; // DSA tail_base_pos BEFORE this step
    int32_t slot_topk[16];      // 2048 if (slot_pos[b]+1 > 2048 && new_gc > 0) else 0
};

// In-place interleaved RoPE on Indexer Q [M, 16, 128] (trailing 64 dims)
void launch_indexer_q_rope(
    __nv_bfloat16* d_q, const float* d_inv_freq,
    int M, int pos_offset, cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    bool per_row_pos = false,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

// Compressed Indexer ReLU-MQA Scoring + Top-511 Historical Groups + Expand to 2048 Token IDs
void launch_indexer_score_topk_expand(
    const __nv_bfloat16* d_ix_q,      // [M, 16, 128]
    const __nv_bfloat16* d_ix_w,      // [M, 16]
    const __nv_bfloat16* d_grp_keys,  // [g_total, 128]
    float*               d_scores,    // [M, g_total] F32 scratch
    int32_t*             d_tok_ids,   // [M, out_topk] output token indices (-1 masked)
    int M, int prev_len, int g_total, int hist_k,
    cudaStream_t stream);

// CUDA-Graph-safe long-context (>2048) Compressed Indexer Scoring + Top-511 + Expand (reads prev_len & g_total from d_meta!)
void launch_indexer_score_topk_expand_meta(
    const __nv_bfloat16* d_ix_q,      // [M, 16, 128]
    const __nv_bfloat16* d_ix_w,      // [M, 16]
    const __nv_bfloat16* d_grp_keys,  // [max_groups, 128]
    float*               d_scores,    // [M, max_groups] F32 scratch
    int32_t*             d_tok_ids,   // [M, (hist_k+1)*4] output token indices
    const GraphStepMeta* d_meta,
    int M, int hist_k,
    cudaStream_t stream);

// 100% device-side DSA tail concat + optional rollback copy + conditional 4:1 IndexPool (CUDA-Graph safe!)
void launch_dsa_tail_and_pool_meta(
    const __nv_bfloat16* d_ix_ktok,        // [M, 128]
    __nv_bfloat16*       d_tail_keys,      // [4, 128] (in/out)
    __nv_bfloat16*       d_ix_kfull,       // [M + 4, 128] scratch
    __nv_bfloat16*       d_saved_tok_keys, // [16, 128] nullable
    const float*         d_val_w,
    const float*         d_gate_w,
    const float*         d_ape,
    const float*         d_key_norm_w,
    const float*         d_inv_freq,
    __nv_bfloat16*       d_grp_keys,       // [max_groups, 128]
    const GraphStepMeta* d_meta,
    int M, float eps, cudaStream_t stream);

// Wave H4: Batched multi-slot DSA tail append + conditional 4:1 IndexPool (1 CTA per slot, CUDA-Graph safe!)
void launch_dsa_tail_and_pool_batched(
    const __nv_bfloat16* d_ix_ktok,        // [B, 128]
    __nv_bfloat16*       d_tail_keys_pool, // [max_slots * 4, 128]
    const float*         d_val_w,
    const float*         d_gate_w,
    const float*         d_ape,
    const float*         d_key_norm_w,
    const float*         d_inv_freq,
    __nv_bfloat16*       d_grp_keys_pool,  // [max_slots * grp_stride, 128]
    const BatchStepMeta* d_bmeta,
    int B, int grp_stride, float eps, cudaStream_t stream);

// Wave H4: Batched multi-slot Compressed Indexer Scoring + Top-511 + Expand (CUDA-Graph safe!)
void launch_indexer_score_topk_batched(
    const __nv_bfloat16* d_ix_q,          // [B, 16, 128]
    const __nv_bfloat16* d_ix_w,          // [B, 16]
    const __nv_bfloat16* d_grp_keys_pool, // [max_slots * grp_stride, 128]
    float*               d_scores,        // [B, grp_stride] F32 scratch
    int32_t*             d_tok_ids,       // [B, kIdxCandidateTopK] output token indices
    const BatchStepMeta* d_bmeta,
    int B, int grp_stride,
    cudaStream_t stream);

// Wave H4: Scatter [B, hidden] BF16 post-norm hidden rows into per-slot pool [max_slots, hidden] (CUDA-Graph safe!)
void launch_scatter_slot_hidden(
    const __nv_bfloat16* d_src,      // [B, hidden]
    __nv_bfloat16*       d_dst_pool, // [max_slots, hidden]
    const int32_t*       d_slot_ids, // [B]
    int B, int hidden, cudaStream_t stream);

// Absorbed FlashMLA with Learnable Sinks:
// Supports BOTH:
//  - Dense/SWA mode (`d_sparse_ids == nullptr`): attends to [max(0, q_pos - window + 1) .. q_pos]
//    with optional circular ring wrap (`ring_cap > 0` for SWA, `ring_cap == 0` for DSA dense)
//  - Sparse mode (`d_sparse_ids != nullptr`): attends to `d_sparse_ids[m, 0..topk)`!
void launch_absorbed_flash_mla(
    const __nv_bfloat16* d_q_abs,      // [M, H, 512]
    const __nv_bfloat16* d_q_pe,       // [M, H, 64]
    const __nv_bfloat16* d_c_kv_cache, // [cache_cap, 512]
    const __nv_bfloat16* d_k_pe_cache, // [cache_cap, 64]
    const __nv_bfloat16* d_sinks,      // [H]
    const int32_t*       d_sparse_ids, // [M, topk] or nullptr
    __nv_bfloat16*       d_out_lat,    // [M, H, 512]
    float*               d_split_scratch, // split-K scratch for M=1..16 decode/verify
    int M, int H, int prev_len, int topk, int window, int ring_cap,
    float scale, cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const int32_t* d_topk_ptr = nullptr,
    const int32_t* d_slot_ids = nullptr,
    int kv_slot_stride = 0);

// Append [M, 512] & [M, 64] into KV cache (linear when ring_cap==0, modulo ring_cap when ring_cap>0)
void launch_kv_append(
    const __nv_bfloat16* d_c_kv_cur, const __nv_bfloat16* d_k_pe_cur,
    __nv_bfloat16* d_c_kv_cache, __nv_bfloat16* d_k_pe_cache,
    int M, int prev_len, int ring_cap, cudaStream_t stream,
    const int32_t* d_pos_ptr = nullptr,
    const int32_t* d_slot_ids = nullptr,
    int kv_slot_stride = 0);

// Wave 6C: Dual-scale E4M3 FP8 KV quantization + Blackwell FP8 m16n8k32 Absorbed FlashMLA Prefill!
void launch_quant_kv_bf16_to_fp8(
    const __nv_bfloat16* d_c_kv_cache, // [cap, 512]
    const __nv_bfloat16* d_k_pe_cache, // [cap, 64]
    uint8_t*             d_kv_f8,      // [n_rows, 576] E4M3
    float2*              d_kv_sc,      // [n_rows] (sc_nope, sc_rope)
    int n_rows, int start_pos, int ring_cap, cudaStream_t stream);

void launch_quant_packed_kv_bf16_to_fp8(
    const __nv_bfloat16* d_packed_kv,  // [n_rows, 576] contiguous [c_kv(512), k_pe(64)]
    uint8_t*             d_kv_f8,      // [n_rows, 576] E4M3
    float2*              d_kv_sc,      // [n_rows]
    int n_rows, cudaStream_t stream);

void launch_absorbed_flash_mla_fp8(
    const __nv_bfloat16* d_q_abs,      // [H, M, 512]
    const __nv_bfloat16* d_q_pe,       // [H, M, 64]
    const uint8_t*       d_kv_f8,      // [kv_rows, 576] E4M3
    const float2*        d_kv_sc,      // [kv_rows]
    const __nv_bfloat16* d_sinks,      // [H]
    const int32_t*       d_sparse_ids, // [M, topk] or nullptr
    __nv_bfloat16*       d_out_lat,    // [H, M, 512]
    int M, int H, int prev_len, int kv_rows, int topk, int window,
    float scale, cudaStream_t stream);

// Wave 6C DP-Prefill SWA & DSA KV pack/unpack helpers
void launch_pack_swa_kv(
    const __nv_bfloat16* d_c_kv, const __nv_bfloat16* d_k_pe,
    __nv_bfloat16* d_packed_576, int M, cudaStream_t stream);

void launch_gather_swa_ring_to_packed(
    const __nv_bfloat16* d_c_kv_ring, const __nv_bfloat16* d_k_pe_ring,
    __nv_bfloat16* d_packed_576, int start_pos, int count, int ring_cap, cudaStream_t stream);

void launch_scatter_packed_to_swa_ring(
    const __nv_bfloat16* d_packed_576,
    __nv_bfloat16* d_c_kv_ring, __nv_bfloat16* d_k_pe_ring,
    int start_pos, int count, int ring_cap, cudaStream_t stream);

void launch_pack_dsa_kv_ktok(
    const __nv_bfloat16* d_c_kv, const __nv_bfloat16* d_k_pe, const __nv_bfloat16* d_ix_ktok,
    __nv_bfloat16* d_packed_704, int M, cudaStream_t stream);

void launch_unpack_dsa_kv_ktok(
    const __nv_bfloat16* d_packed_704, // [M_valid, 704]
    __nv_bfloat16* d_c_kv_cache, __nv_bfloat16* d_k_pe_cache, __nv_bfloat16* d_ix_ktok_all,
    int M_valid, int prev_len, cudaStream_t stream);

// Wave 6C.2: Unabsorbed SWA Prefill helpers (7.5x faster than Absorbed SWA, 100% lossless BF16 FA!)
void launch_unpack_swa_kv_split(
    const __nv_bfloat16* d_packed_576, // [kv_rows, 576]
    __nv_bfloat16* d_c_kv_out,         // [kv_rows, 512]
    __nv_bfloat16* d_k_pe_out,         // [kv_rows, 64]
    int kv_rows, cudaStream_t stream);

void launch_rope_qb_inplace(
    __nv_bfloat16* d_q_b,      // [M, H, 256] (RoPE applied in-place to trailing 64 dims!)
    const float*   d_inv_freq, // [32]
    int M, int H, int pos_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos = nullptr,
    int mrope_stride = 0);

void launch_swa_unabsorbed_fa_bf16(
    const __nv_bfloat16* d_q,        // [M, H_q_total, 256] (q_nope[192] + q_pe_rope[64])
    const __nv_bfloat16* d_k_nope,   // [kv_rows, H, 192]
    const __nv_bfloat16* d_k_pe,     // [kv_rows, 64] (shared across all H heads!)
    const __nv_bfloat16* d_v,        // [kv_rows, H, 256]
    const __nv_bfloat16* d_sinks,    // [H_q_total]
    const __nv_bfloat16* d_gate,     // [M, gate_stride] (default H_q_total*256)
    __nv_bfloat16*       d_attn_out, // [M, H_q_total, 256] (fused * sigmoid(gate)!)
    int M, int H, int q_start_in_kv, int kv_rows, int window,
    float scale, cudaStream_t stream,
    int gate_stride = 0,
    int h_offset = 0,
    int H_q_total = 0);

// ============================================================================
// 4. Blackwell NVFP4 LatentMoE (Exact W4A16 M=1..16 + W4A4 TC m16n8k64 Prefill)
// ============================================================================

struct Nvfp4MoeScratch {
    __nv_bfloat16* d_mid          = nullptr; // [M_max * 16, inter_loc]
    int32_t*       d_exp_counts   = nullptr; // [512]
    int32_t*       d_exp_offsets  = nullptr; // [513]
    int32_t*       d_sorted_pairs = nullptr; // [M_max * 16] (tok*16 + k)
    int32_t*       d_active_exps  = nullptr; // [512]
    int32_t*       d_num_active   = nullptr; // [1]
    // W4A4 prefill quantized activation buffers
    uint8_t*       d_act_fp4      = nullptr; // [M_max * 16, max(1536, inter_loc)/2]
    uint8_t*       d_act_sf       = nullptr; // [M_max * 16, max(1536, inter_loc)/16]
    float*         d_act_row_s2   = nullptr; // [M_max * 16]
    float*         d_out_f32      = nullptr; // [M_max, 1536]
    float*         d_pair_out     = nullptr; // [pair_out_cap * 16, 1536] deterministic zero-atomic down reduce
    int            pair_out_cap   = 256;
    bool           out_f32_prezeroed = false; // true when d_out_f32 is dedicated (not aliased) and zeroed on consume!
};

void launch_nvfp4_latent_moe(
    const __nv_bfloat16* d_latent_in, // [M, 1536]
    const int32_t*       d_route_ids, // [M, 16]
    const float*         d_route_w,   // [M, 16]
    const uint8_t*       d_gu_w,      // [512, 2*inter_loc, 768]
    const uint8_t*       d_gu_s,      // [512, 2*inter_loc, 96]
    const float*         d_g_s2,      // [512]
    const float*         d_u_s2,      // [512]
    const uint8_t*       d_dn_w,      // [512, 1536, inter_loc/2]
    const uint8_t*       d_dn_s,      // [512, 1536, inter_loc/16]
    const float*         d_dn_s2,     // [512]
    __nv_bfloat16*       d_latent_out,// [M, 1536]
    Nvfp4MoeScratch&     sc,
    int M, int inter_loc, float swiglu_limit,
    cudaStream_t stream);

// Wave 6C DP-Prefill Quantized NVFP4 MoE Activation Pack (976 B/tok = 3.2x less wire!) + Unpack + Pre-Quantized TC MoE!
inline constexpr size_t kMoeAgPackBytes = 976ULL; // 768 fp4 + 96 sf + 4 s2 + 32 u16 ids + 64 f32 w + 12 pad

void launch_pack_moe_ag_nvfp4(
    const __nv_bfloat16* d_latent_in_loc, // [M_loc, 1536]
    const int32_t*       d_route_ids_loc, // [M_loc, 16]
    const float*         d_route_w_loc,   // [M_loc, 16]
    uint8_t*             d_pack_out,      // [M_loc, 976]
    int M_loc, int valid_loc, cudaStream_t stream);

void launch_unpack_moe_ag_nvfp4(
    const uint8_t* d_pack_all, // [M_pad, 976]
    uint8_t*       d_act_fp4,  // [M_pad, 768]
    uint8_t*       d_act_sf,   // [M_pad, 96]
    float*         d_act_s2,   // [M_pad]
    int32_t*       d_route_ids,// [M_pad, 16]
    float*         d_route_w,  // [M_pad, 16]
    int M_pad, cudaStream_t stream);

void launch_nvfp4_latent_moe_prequant(
    const int32_t*       d_route_ids,
    const float*         d_route_w,
    const uint8_t*       d_gu_w,
    const uint8_t*       d_gu_s,
    const float*         d_g_s2,
    const float*         d_u_s2,
    const uint8_t*       d_dn_w,
    const uint8_t*       d_dn_s,
    const float*         d_dn_s2,
    __nv_bfloat16*       d_latent_out,
    Nvfp4MoeScratch&     sc,
    int M, int inter_loc, float swiglu_limit,
    cudaStream_t stream);

// ============================================================================
// 4B. Blackwell JANG_4M (Affine 4b/6b) & JANGH2 (OddCubicV2+H32 2b/3b) LatentMoE
//     - M=1:     Exact-activation 2-launch streaming GEMV (0 atomics, 0% idle!)
//     - M=2..16: Expert-grouped exact-activation verify (100% 0-ULP == M=1!)
//     - M>16:    Blackwell sm_121a INT8 m16n8k32.s8 TC (JANG_4M) &
//                FP8 m16n8k32.e4m3 TC (JANGH2) extreme cold prefill!
// ============================================================================

struct JangMoeScratch {
    // Shared with Nvfp4MoeScratch (routed grouping + d_mid + d_out_f32 + d_pair_out), plus:
    int8_t*        d_xq        = nullptr; // [max_m * 16, max(1536, inter_loc)] INT8 or FP8 activations
    float*         d_dx        = nullptr; // [max_m * 16, max(48, inter_loc/32)] per-group scale (or row scale)
    float*         d_sx        = nullptr; // [max_m * 16, max(48, inter_loc/32)] per-group sum (affine bias!)
    __nv_bfloat16* d_h32_rot   = nullptr; // [max_m * 16, max(1536, inter_loc)] H32-rotated exact BF16 (M<=16 JANGH)
    int32_t*       d_tile_meta = nullptr; // [max_tiles * 4] work-stealing tile descriptors (e, tok0, cnt, n_tile)
    int32_t*       d_tile_cnt  = nullptr; // [1]
    int32_t*       d_tile_ctr  = nullptr; // [1]
    size_t         max_tiles   = 0;
};

// DP-Prefill MoE AllGather pack for JANG_4M / JANGH2:
// Packs [1536*2B BF16 latent (3072B) | 32B u16 route_ids | 64B f32 route_w | 16B pad] = 3184 B/tok (lossless BF16!)
inline constexpr size_t kMoeAgPackBf16Bytes = 3184ULL;

void launch_pack_moe_ag_bf16(
    const __nv_bfloat16* d_latent_in_loc, // [M_loc, 1536]
    const int32_t*       d_route_ids_loc, // [M_loc, 16]
    const float*         d_route_w_loc,   // [M_loc, 16]
    uint8_t*             d_pack_out,      // [M_loc, 3184]
    int M_loc, int valid_loc, cudaStream_t stream);

void launch_unpack_moe_ag_bf16(
    const uint8_t* d_pack_all,    // [M_pad, 3184]
    __nv_bfloat16* d_latent_all,  // [M_pad, 1536]
    int32_t*       d_route_ids,   // [M_pad, 16]
    float*         d_route_w,     // [M_pad, 16]
    int M_pad, cudaStream_t stream);

void launch_jang_latent_moe(
    const __nv_bfloat16* d_latent_in,  // [M, 1536]
    const int32_t*       d_route_ids,  // [M, 16]
    const float*         d_route_w,    // [M, 16]
    ExpertQuantKind      gu_kind,
    const uint32_t*      d_gu_u32,
    const uint16_t*      d_gu_sb,      // BF16 scales (affine) or F16 scales (JANGH)
    const uint16_t*      d_gu_bias,    // BF16 biases (affine) or nullptr (JANGH)
    ExpertQuantKind      dn_kind,
    const uint32_t*      d_dn_u32,
    const uint16_t*      d_dn_sb,
    const uint16_t*      d_dn_bias,
    __nv_bfloat16*       d_latent_out, // [M, 1536]
    Nvfp4MoeScratch&     nv_sc,
    JangMoeScratch&      j_sc,
    int M, int inter_loc, float swiglu_limit,
    cudaStream_t stream);

// ============================================================================
// 5. DFly2.1 Helpers (MTP fuse012, KV/Index share gather, Logit Correction, Confidence)
// ============================================================================

void launch_dfly_mtp_fuse(
    __nv_bfloat16*       d_h,          // [W, 3072] (modified in-place on slot 0, and 1/2 if fuse012)
    const __nv_bfloat16* d_eh_out,     // [3, 3072] or [1, 3072]
    const __nv_bfloat16* d_gate,       // [3072]
    const __nv_bfloat16* d_gate1,      // [3072] nullable
    const __nv_bfloat16* d_gate2,      // [3072] nullable
    int W, int hidden, bool fuse012, cudaStream_t stream);

void launch_dfly_cat_norms(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_wa,
    const __nv_bfloat16* d_b, const __nv_bfloat16* d_wb,
    __nv_bfloat16*       d_cat_out, // [rows, 2*hidden]
    int rows, int hidden, float eps, cudaStream_t stream);

void launch_dfly_gather_kv_and_ids(
    const __nv_bfloat16* d_src_kv,  const __nv_bfloat16* d_src_pe,
    const int32_t*       d_ctx_ids, // [ctx_k] or nullptr (dense 0..ctx_len-1)
    const __nv_bfloat16* d_blk_kv,  const __nv_bfloat16* d_blk_pe,
    __nv_bfloat16*       d_dst_kv,  __nv_bfloat16*       d_dst_pe,
    int32_t*             d_out_ids, // [W, ctx_k + W]
    int ctx_len, int ctx_k, int W, bool sparse, cudaStream_t stream);

// CUDA-Graph-safe DFly2.1 KV gather reading ctx_len / ctx_k / use_sparse from d_meta!
void launch_dfly_gather_kv_and_ids_meta(
    const __nv_bfloat16* d_src_kv,  const __nv_bfloat16* d_src_pe,
    const int32_t*       d_ctx_ids,
    const __nv_bfloat16* d_blk_kv,  const __nv_bfloat16* d_blk_pe,
    __nv_bfloat16*       d_dst_kv,  __nv_bfloat16*       d_dst_pe,
    int32_t*             d_out_ids,
    const DflyGraphMeta* d_meta, int W, cudaStream_t stream);

void launch_dfly_confidence_scalar(
    const __nv_bfloat16* d_h_slot,   // [3072]
    const __nv_bfloat16* d_lc_feat,  // [128]
    const __nv_bfloat16* d_conf_w,   // [3200]
    const __nv_bfloat16* d_conf_b,   // [1]
    float*               d_out_prob, // [1]
    cudaStream_t stream);

// Unpack 1-shot batched ring_allgather_raw [world, rows, vocab_loc] -> [rows, world * vocab_loc]
void launch_deinterleave_logits(
    const float* d_src_all, float* d_dst_all,
    int world, int rows, int vocab_loc, cudaStream_t stream);

// Batched 12-CTA DSA Indexer rollback (replaces 12-37 D2D memcpys + pool launches + host sync!)
struct RollbackDsaLayerDesc {
    const __nv_bfloat16* saved_tok_keys;  // [20, 128]
    __nv_bfloat16*       grp_keys_dst;    // &d_grp_keys[saved_grp_count * 128]
    __nv_bfloat16*       tail_keys_dst;   // [4, 128]
    const int32_t*       topk_src;        // &d_saved_topk_rows[(retained-1)*topk] or d_prev_topk_row or nullptr
    int32_t*             topk_dst;        // d_last_topk_row
    const float*         key_val_w;       // [128, 128]
    const float*         key_gate_w;      // [128, 128]
    const float*         intra_ape;       // [4, 128]
    const float*         key_norm_w;      // [128]
    int32_t              n_new;
    int32_t              usable;
    int32_t              rem;
    int32_t              base_pos;
    int32_t              topk_copy_len;
};

void launch_rollback_dsa_batched(
    const RollbackDsaLayerDesc* d_descs,
    int                         num_dsa_layers,
    const float*                d_inv_freq,
    const __nv_bfloat16*        d_hidden_src,     // &d_post_norm_hidden[(retained-1)*kHidden]
    __nv_bfloat16*              d_last_post_norm, // [kHidden]
    float                       eps,
    cudaStream_t                stream);

// Precompute FP16 row L2 norms (rounded UP) for exact Cauchy-Schwarz pruned DFly2.1 lc_out!
void build_mxfp8_row_l2_fp16_gpu(
    const MxFp8Weight& w_mx, void* d_row_l2_fp16, cudaStream_t stream);

void build_bf16_row_l2_fp16_gpu(
    const __nv_bfloat16* d_w_bf16, void* d_row_l2_fp16, int N, int K, cudaStream_t stream);

// Exact Cauchy-Schwarz pruned DFly2.1 lc_out + local argmax (21x less DRAM, 0 host syncs, CUDA-Graph safe!)
void launch_dfly_lc_pruned_argmax_mxfp8(
    const __nv_bfloat16* d_lc_feat,       // [128]
    const MxFp8Weight&   w_mx,            // [vocab_loc, 128]
    const void*          d_row_l2_fp16,   // FP16 [vocab_loc]
    const float*         d_base_logits,   // [vocab_loc]
    const __nv_bfloat16* d_scale_ptr,     // device scalar BF16
    ArgmaxPair*          d_am_loc,        // [1] output
    ArgmaxPair*          d_cta_scratch,   // [512] scratch
    float*               d_bound_scratch, // [4] scratch
    int vocab_loc, int vocab_off, cudaStream_t stream);

void launch_dfly_lc_pruned_argmax_bf16(
    const __nv_bfloat16* d_lc_feat,
    const __nv_bfloat16* d_w_bf16,
    const void*          d_row_l2_fp16,
    const float*         d_base_logits,
    const __nv_bfloat16* d_scale_ptr,
    ArgmaxPair*          d_am_loc,
    ArgmaxPair*          d_cta_scratch,
    float*               d_bound_scratch,
    int vocab_loc, int vocab_off, cudaStream_t stream);

void launch_dfly_argmax_to_tok(
    const ArgmaxPair*    d_pairs,          // [world_size]
    int                  world_size,
    int32_t*             d_prev_tok,       // [1]
    int32_t*             d_draft_out_slot, // [1]
    cudaStream_t stream);

#endif

} // namespace hy41::kernels
