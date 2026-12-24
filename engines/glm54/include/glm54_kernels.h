#pragma once

#include "glm54_config.h"
#include "glm54_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace glm54::kernels {

// ============================================================================
// BF16 Linear / GEMV / GEMM & Core Elementwise Ops (glm54_bf16_gemm.cu)
// ============================================================================

struct GemmHandle {
    cublasLtHandle_t lt = nullptr;
    void*            d_workspace = nullptr;
    size_t           workspace_bytes = 0;
    // Scratch for Blackwell FP8 W8A8 TC prefill & FP8->BF16 small head dequant
    uint8_t*         d_fp8_x = nullptr;       // [1024 * 6144] = 6 MiB
    float*           d_fp8_x_scale = nullptr; // [1024] FP32
    float*           d_fp8_out_f32 = nullptr; // [1024 * 6144] = 24 MiB
    __nv_bfloat16*   d_fp8_w_tmp = nullptr;   // [16 * 256 * 512] = 4 MiB (for w_uk/w_uv prefill)
    __half*          d_x_fp16 = nullptr;      // [24 * 6144] = 288 KiB pre-converted FP16 activations for NVFP4 decode!

    bool init(size_t ws_bytes = 32ULL << 20);
    void destroy();
};

// On-GPU streaming per-64-group quantization: BF16 [N, K] -> FP8 E4M3FN [N, K] + BF16 scale [N, K/64]
void quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint16_t* d_dst_s,
    int N, int K,
    cudaStream_t stream);

// On-GPU streaming 3D transpose + per-64-group quantization: BF16 [H, M_in, N_out] -> FP8 [H, N_out, M_in] + BF16 scale [H * N_out, M_in/64]
void quantize_bf16_to_fp8_3d_transpose(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint16_t* d_dst_s,
    int H, int M_in, int N_out,
    cudaStream_t stream);

// On-GPU streaming BF16 -> Contiguous Row-Packed Group-32 Signed INT6:
//   d_dst_w [N, 3*(K/64)] uint4 (48B per 64w: lo0[ng], lo1[ng], hi[ng] contiguous per row -> 250 GB/s!)
//   d_dst_s [N, K/32] BF16 (2 Group-32 scales per 64w -> strictly higher cosine than FP8 E4M3FN!)
void quantize_bf16_to_int6_rowwise(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint16_t* d_dst_s,
    int N, int K,
    cudaStream_t stream);

// On-GPU streaming 3D transpose + Contiguous Group-32 Signed INT6: BF16 [H, M_in, N_out] -> [H, N_out, M_in]
void quantize_bf16_to_int6_3d_transpose(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint16_t* d_dst_s,
    int H, int M_in, int N_out,
    cudaStream_t stream);

// On-GPU streaming BF16 -> NVFP4-G16 (E2M1 [N, K/2] + UE4M3 [N, K/16] + FP32 row scale [N], 258 GB/s!)
void quantize_bf16_to_nvfp4_linear(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint8_t* d_dst_s,
    float* d_dst_s2,
    int N, int K,
    cudaStream_t stream);

// On-GPU streaming 3D transpose + NVFP4-G16: BF16 [H, M_in, N_out] -> [H * N_out, M_in/2] + s + s2
void quantize_bf16_to_nvfp4_3d_transpose(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint8_t* d_dst_s,
    float* d_dst_s2,
    int H, int M_in, int N_out,
    cudaStream_t stream);

// On-GPU streaming BF16 -> Exact Signed INT8-G32 ([N, K] int8_t + [N, K/32] BF16 scale, cos=0.99999!)
void quantize_bf16_to_int8_rowwise(
    const __nv_bfloat16* d_src,
    uint8_t* d_dst_w,
    uint16_t* d_dst_s,
    int N, int K,
    cudaStream_t stream);

// Pre-warm cuBLASLt heuristics/JIT plans for prefill shapes (eliminates first-request JIT stall!)
void prewarm_lt_plans(
    GemmHandle& gh,
    int qkv_a_n, int q_b_n, int moe_i, int dense_i,
    cudaStream_t stream);

// High-throughput FP8/INT6 -> exact FP32 output (M > 16 dequant + cuBLASLt BF16->FP32 TC!)
void fp8_linear_f32_out(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const Fp8Weight& w,
    float* d_y,
    int M, int N, int K,
    cudaStream_t stream);

// Y[M, N] = X[M, K] @ (W_fp8[N, K] * s[N])^T
// Uses coalesced 16-elem/lane W8A16 GEMV for M <= 16 (CUDA-Graph safe, 0 activation loss!)
// and Blackwell FP8 W8A8 Tensor Core cuBLASLt for M > 16!
// When `x_fp16_in_gh` is true, `gh.d_x_fp16` already holds FP16(d_x) [M, K] (skips BF16->FP16 conversion!).
void fp8_linear(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const Fp8Weight& w,
    __nv_bfloat16* d_y,
    int M, int N, int K,
    cudaStream_t stream,
    bool x_fp16_in_gh = false,
    bool allow_fp8_tc = true);

// FP8 Absorbed MLA Q/O projections (2x less weight BW than BF16!)
// When `d_pos_1d_mrope != nullptr`, also fuses 1D interleaved RoPE onto q_rot[192..255] in-place (0 extra launch!)
void mla_q_absorb_fp8(
    GemmHandle& gh,
    __nv_bfloat16* d_q_nope,
    int stride_q_head,
    const Fp8Weight& w_uk,
    __nv_bfloat16* d_q_abs,
    int M, int H,
    cudaStream_t stream,
    const int32_t* d_pos_1d_mrope = nullptr);

void mla_o_project_fp8(
    GemmHandle& gh,
    const __nv_bfloat16* d_o_lat,
    const Fp8Weight& w_uv,
    __nv_bfloat16* d_o_out,
    int M, int H,
    cudaStream_t stream,
    __half* d_o_out_fp16 = nullptr);

// Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N], optional accumulate into Y)
// Uses fast coalesced warp-burst GEMV for M <= 8 and cuBLASLt BF16 TC for M > 8.
void bf16_linear(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,    // [M, K]
    const __nv_bfloat16* d_w,    // [N, K]
    __nv_bfloat16* d_y,          // [M, N]
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* d_bias = nullptr,
    bool accumulate = false);

// High-throughput BF16 Tensor Core GEMM with exact FP32 output (used for M > 16 MoE router!)
void bf16_linear_f32_out(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,    // [M, K] BF16
    const __nv_bfloat16* d_w,    // [N, K] BF16
    float* d_y,                  // [M, N] FP32
    int M, int N, int K,
    cudaStream_t stream);

// Batched per-head GEMM for Absorbed MLA:
//   q_abs[M, H, 512] = q_nope[M, H, 192] @ W_UK[H, 192, 512]
// When `d_pos_1d_mrope != nullptr`, also fuses 1D interleaved RoPE onto q_rot[192..255] in-place!
void mla_q_absorb(
    GemmHandle& gh,
    __nv_bfloat16* d_q_nope,       // [M, H, 192] (strided in [M, H, 256] via stride_q!)
    int stride_q_head,             // 256 (full qk_head_dim)
    const __nv_bfloat16* d_w_uk,   // [H, 192, 512]
    __nv_bfloat16* d_q_abs,        // [M, H, 512]
    int M, int H,
    cudaStream_t stream,
    const int32_t* d_pos_1d_mrope = nullptr);

// Batched per-head GEMM for Absorbed MLA Output:
//   o_out[M, H, 256] = o_lat[M, H, 512] @ W_UV[H, 256, 512]^T
void mla_o_project(
    GemmHandle& gh,
    const __nv_bfloat16* d_o_lat,  // [M, H, 512]
    const __nv_bfloat16* d_w_uv,   // [H, 256, 512]
    __nv_bfloat16* d_o_out,        // [M, H, 256]
    int M, int H,
    cudaStream_t stream);

// RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x^2) + eps) * w[d] (w may be nullptr!)
void rms_norm_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    __nv_bfloat16* d_out,
    int M, int D, float eps,
    cudaStream_t stream);

// Fused residual add + RMSNorm: h[m,d] += branch[m,d]; out[m,d] = rmsnorm(h[m,d], w, eps)
void add_rms_norm_bf16(
    __nv_bfloat16* d_h,
    const __nv_bfloat16* d_branch,
    const __nv_bfloat16* d_w,
    __nv_bfloat16* d_out,
    int M, int D, float eps,
    cudaStream_t stream);

// Residual add in-place: a[i] += b[i]
void add_bf16_inplace(__nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n, cudaStream_t stream);

// Fused SwiGLU on paired [gate(N); up(N)] output: out[m, n] = silu(gu[m, n]) * gu[m, N + n]
void swiglu_paired_bf16(
    const __nv_bfloat16* d_gu, // [M, 2*N]
    __nv_bfloat16* d_out,      // [M, N]
    int M, int N,
    cudaStream_t stream);

// Vocab-sharded embedding lookup (writes 0 for tokens outside [vocab_start, vocab_start+vocab_count),
// caller AllReduces across TP=4!)
void embed_lookup_sharded(
    const int32_t* d_tokens,
    const __nv_bfloat16* d_embed_w,
    __nv_bfloat16* d_out,
    int M, int vocab_start, int vocab_count,
    cudaStream_t stream);

// MTP concat: out[m, 0..6143] = rmsnorm(e[m], enorm), out[m, 6144..12287] = rmsnorm(h[m], hnorm)
void mtp_norm_concat_bf16(
    const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_hidden,
    const __nv_bfloat16* d_enorm,
    const __nv_bfloat16* d_hnorm,
    __nv_bfloat16* d_out_12288,
    int M, float eps,
    cudaStream_t stream);

// Local greedy argmax per row over sharded logits [M, vocab_count] -> (val, global_id)
void argmax_rows_bf16(
    const __nv_bfloat16* d_logits,
    float* d_out_val,
    int32_t* d_out_idx,
    int M, int vocab_count, int vocab_start,
    cudaStream_t stream);

// Fast single-launch transpose [W, M, C] -> [M, W * C] after TP AllGather (CUDA-Graph safe!)
void transpose_wmc_to_mwc_bf16(
    const __nv_bfloat16* d_src,
    __nv_bfloat16* d_dst,
    int W, int M, int C,
    cudaStream_t stream);

// ============================================================================
// Looped Transformer, MRoPE, DSA IndexShare & Dual-Bank MLA (glm54_mla_loop.cu)
// ============================================================================

// Pre-cycle Loop Damp Gate:
//   gate_in = F.rms_norm(cycle_in, (6144,), eps=FLT_EPSILON)
//   beta[m] = sigmoid(dot(gate_in[m], w_gate) + bias)
void loop_damp_gate_compute(
    const __nv_bfloat16* d_cycle_in,
    const __nv_bfloat16* d_gate_w,
    const float* d_gate_b, // scalar device pointer
    float* d_beta,         // [M] FP32
    int M,
    cudaStream_t stream);

// Post-cycle Loop Damp Blend:
//   h[m, d] = cycle_in[m, d] + beta[m] * (h[m, d] - cycle_in[m, d])
void loop_damp_blend(
    __nv_bfloat16* d_h,
    const __nv_bfloat16* d_cycle_in,
    const float* d_beta,
    int M, int D,
    cudaStream_t stream);

// Split fused [M, 2624] -> q_resid = rmsnorm(q_a[0..2047]), kv_lat = rmsnorm(kv_a[2048..2559]), k_rot = kv_a[2560..2623]
// AND apply interleaved 3D MRoPE to k_rot[M, 64] & store [kv_lat(512), k_rot(64)] into cache at slot_pos[m]!
// pos_thw: [3 * M] int32 (T[0..M-1], H[0..M-1], W[0..M-1]), or nullptr to use 1D pos_1d[m] for all 3 axes.
void mla_qkv_norm_rope_cache(
    const __nv_bfloat16* d_qkv_a,    // [M, 2624]
    const __nv_bfloat16* d_q_norm,   // [2048]
    const __nv_bfloat16* d_kv_norm,  // [512]
    __nv_bfloat16* d_q_resid,        // [M, 2048]
    __nv_bfloat16* d_kv_cache_bank,  // [cache_cap, 576] BF16
    const int32_t* d_pos_1d,         // [M] RoPE position
    const int32_t* d_pos_thw,        // optional [3, M] MRoPE positions (nullptr -> 1D text)
    int M, int cache_cap, bool is_ring_swa,
    cudaStream_t stream,
    int dcp_rank = 0, int dcp_world = 1,
    const int32_t* d_kv_slot = nullptr,
    __nv_bfloat16* d_swa_linear = nullptr,
    int swa_linear_base = -1);

// Copy persistent Cycle-1 SWA-128 ring entries [swa_base .. pos0 - 1] into linear scratch [0 .. pos0 - swa_base - 1]!
void copy_swa_ring_to_linear(
    const __nv_bfloat16* d_swa_ring,
    __nv_bfloat16* d_swa_linear,
    int swa_base, int n_prev,
    cudaStream_t stream);

// Apply interleaved 3D MRoPE in-place to q_rot slice (offset 192..255 of each head) in q_b [M, H, 256]
void mla_q_mrope_inplace(
    __nv_bfloat16* d_q_full,         // [M, H, 256]
    const int32_t* d_pos_1d,
    const int32_t* d_pos_thw,
    int M, int H,
    cudaStream_t stream);

// Indexer K pipeline: k_raw[M, 128] -> FP32 LayerNorm(128, 1e-6) -> interleaved MRoPE on [0..63]
// -> 128-pt orthonormal Hadamard -> store to d_idx_k_cache[pos[m], 128]!
void indexer_k_norm_rope_hadamard_store(
    const __nv_bfloat16* d_k_raw,    // [M, 128]
    const float* d_kn_w,             // [128] FP32
    const float* d_kn_b,             // [128] FP32
    __nv_bfloat16* d_idx_k_cache,    // [cache_cap, 128] BF16
    const int32_t* d_pos_1d,
    const int32_t* d_pos_thw,
    int M, int cache_cap,
    cudaStream_t stream,
    int dcp_rank = 0, int dcp_world = 1,
    const int32_t* d_kv_slot = nullptr);

// Indexer Q pipeline: q_raw[M, 32, 128] -> interleaved MRoPE on [0..63] -> 128-pt orthonormal Hadamard (in-place!)
void indexer_q_rope_hadamard_inplace(
    __nv_bfloat16* d_q_idx,          // [M, 32, 128]
    const int32_t* d_pos_1d,
    const int32_t* d_pos_thw,
    int M,
    cudaStream_t stream);

// Indexer scoring + exact causal Top-K (K <= 2048):
//   scores[m, t] = sum_{h=0..31} (w_proj[m,h] / sqrt(32)) * ReLU(dot(q_idx[m,h], k_cache[t]) / sqrt(128))
//   Selects top `k_out = min(2048, seq_len)` causal positions `<= d_pos_1d[m]` into d_topk[m, 0..k_out-1]
//   (padded with -1 if q_pos+1 < k_out).
void indexer_score_and_topk(
    const __nv_bfloat16* d_q_idx,       // [M, 32, 128]
    const __nv_bfloat16* d_k_cache,     // [total_kv, 128]
    const __nv_bfloat16* d_w_proj_raw,  // [M, 32] (output of weights_proj(h))
    const int32_t* d_pos_1d,            // [M] causal position of each query
    float* d_scores_scratch,            // [M, score_stride] FP32 scratch
    int32_t* d_topk_out,                // [M, 2048] int32
    int M, int total_kv,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr = nullptr,
    int score_stride = 0,
    const int32_t* d_kv_slot = nullptr,
    const int32_t* d_tree_parent = nullptr);

void mla_init_attrs();

void mla_absorbed_attention(
    const __nv_bfloat16* d_q_abs,       // [M, H, 512]
    const __nv_bfloat16* d_q_full,      // [M, H, 256] (reads rope slice [192..255])
    const __nv_bfloat16* d_kv_bank0,    // [cache_cap, 576]
    const __nv_bfloat16* d_kv_swa,      // optional [128, 576] ring OR linear [swa_len, 576] (Cycle 1 only)
    const int32_t* d_topk,              // optional [M, 2048] int32 (nullptr => dense causal 0..q_pos)
    const int32_t* d_pos_1d,            // [M] causal position
    __nv_bfloat16* d_o_lat,             // [M, H, 512]
    float* d_split_scratch,             // split-KV scratch: [M * H * max_splits * (512 + 2)] FP32
    int M, int H, int total_kv, int topk_len, int max_splits,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr = nullptr,
    int fixed_splits = 0,
    const int32_t* d_kv_slot = nullptr,
    const int32_t* d_tree_parent = nullptr,
    void* d_kv_fp8_scratch = nullptr,
    size_t kv_fp8_scratch_bytes = 0,
    int swa_linear_base = -1,
    int swa_linear_len = 0);

// Wave G6d.4c: Ulysses-4 64-Head Sparse FP8 FlashMLA helpers (4x less KV gather at 8K..32K+!)
inline constexpr size_t kUlyssesQPackBytes = 592ULL; // 512 nope E4M3 + 64 rope E4M3 + float2{nsc,rsc} + 8B pad (37x16B)

void mla_ulysses_quant_pack_q_fp8(
    const __nv_bfloat16* d_q_abs,       // [M, 16, 512]
    const __nv_bfloat16* d_q_full,      // [M, 16, 256]
    uint8_t* d_q_pack_4r,               // [4 dest_ranks, M/4, 16, 592 B]
    int M,
    cudaStream_t stream);

void mla_sparse_64h_fp8_ulysses(
    const uint8_t* d_q_recv_4r,         // [4 src_head_ranks, M_q, 16, 592 B]
    const __nv_bfloat16* d_kv_bank0,    // [total_kv, 576] BF16
    const __nv_bfloat16* d_kv_swa,      // optional [swa_linear_len, 576] linear BF16
    const int32_t* d_topk,              // [M, 2048]
    const int32_t* d_pos_1d,            // [M]
    uint8_t* d_o_send_mxfp8_4r,         // [4 dst_head_ranks, M_q*16*512 + M_q*16*16] Block-32 MXFP8!
    __nv_bfloat16* d_o_lat_direct,      // optional [M, 16, 512] BF16 (direct write for hr == my_rank!)
    int my_rank,
    void* d_kv_fp8_scratch,
    size_t kv_fp8_scratch_bytes,
    int M_q, int m_offset, int total_kv, int topk_len,
    int swa_linear_base, int swa_linear_len,
    cudaStream_t stream);

// Wave G6c.2+G6c.9b: 0.005 ms exact KV + SWA-128 + Indexer K + DFlash2-taps span copy on Speculative Tree Branch hit!
void copy_kv_tree_slot(
    __nv_bfloat16* d_kv_main,
    __nv_bfloat16* d_kv_swa,
    __nv_bfloat16* d_idx_k,
    __nv_bfloat16* d_df2_taps,
    int n_kv_banks, int n_swa_banks, int n_idx_banks,
    int local_ctx, int local_swa_cap,
    int src_kv_pos, int dst_kv_pos,
    int src_tap_row, int dst_tap_row,
    cudaStream_t stream,
    int n_slots = 1);

// ============================================================================
// Wave G2.9d Zero-Duplication DCP=TP=4 Distributed Indexer & FlashMLA Kernels
// ============================================================================
inline constexpr int kDcpOutStrideF32 = 516; // 512 FP32 normalized O + 1 FP32 lse + 3 pad (2064B = 129x16B, 0-ULP exact!)
inline constexpr int kDcpGatherMaxKv  = 32768;

// Uninterleave Ring-KV AllGather [4 ranks, n_loc, cols] BF16 -> [total_rows, cols] BF16 (slot j*4+r)
void dcp_uninterleave_bf16(
    const __nv_bfloat16* d_src_all,
    __nv_bfloat16* d_dst,
    int n_loc, int total_rows, int cols,
    cudaStream_t stream);

// Pack local Q [M, H_loc, 512] (nope) + [M, H_loc, 256] (rope at +192) -> [M, H_loc, 576]
void dcp_pack_q_576(
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_full,
    __nv_bfloat16* d_q_576,
    int M, int H_loc,
    cudaStream_t stream);

// DCP=4 Local Indexer Scoring over 1/4 local K shard (global_kpos = kt_loc * 4 + dcp_rank)
void indexer_scores_tc_dcp(
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_k_cache_loc,
    const __nv_bfloat16* d_w_proj_raw,
    const int32_t* d_pos_1d,
    float* d_scores_loc,
    int M, int total_kv, int dcp_rank,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr = nullptr,
    int score_stride = 0);

// DCP=4 Exact Global Top-2048 Radix Passes (4 passes over [M, 256] uint32 histograms!)
void indexer_dcp_radix_init(uint32_t* d_prefix, int32_t* d_rem, int M, cudaStream_t stream);
void indexer_dcp_hist_pass(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, uint32_t* d_hist,
    int M, int total_kv, int dcp_rank, int pass,
    cudaStream_t stream, const int32_t* d_total_kv_ptr = nullptr, int score_stride = 0);
void indexer_dcp_hist_advance(
    const uint32_t* d_hist_global, uint32_t* d_prefix, int32_t* d_rem,
    int M, int pass, cudaStream_t stream);
void indexer_dcp_count_gt_eq(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, uint32_t* d_gt_eq_loc, // [M, 2] {gt, eq}
    int M, int total_kv, int dcp_rank,
    cudaStream_t stream, const int32_t* d_total_kv_ptr = nullptr, int score_stride = 0);
void indexer_dcp_compact_local(
    const float* d_scores_loc, const int32_t* d_pos_1d,
    const uint32_t* d_prefix, const uint32_t* d_gt_eq_all, // [4, M, 2]
    int32_t* d_local_topk, int32_t* d_local_cnt,
    int M, int total_kv, int dcp_rank,
    cudaStream_t stream, const int32_t* d_total_kv_ptr = nullptr, int score_stride = 0);

// DCP=4 Local 64-Head FlashMLA over 1/4 local KV shard -> [4 dest_ranks, M * 16, 516] FP32 (exact O_norm + lse!)
void mla_absorbed_attention_dcp(
    const __nv_bfloat16* d_q_all_576,      // [4, M, 16, 576] (straight out of allgather_bf16!)
    const __nv_bfloat16* d_kv_bank0_loc,   // [local_ctx, 576]
    const __nv_bfloat16* d_kv_swa_loc,     // optional [kLoopSwaCap/4, 576]
    const int32_t* d_local_topk,           // optional [M, 2048] local slot indices (nullptr => dense!)
    const int32_t* d_local_topk_cnt,       // optional [M] local key counts
    const int32_t* d_pos_1d,               // [M]
    float* d_o_lse_all,                    // [4, M, 16, 516] FP32
    float* d_split_scratch,                // [M * 64 * max_splits * 514] FP32
    int M, int total_kv, int max_splits, int dcp_rank,
    cudaStream_t stream,
    const int32_t* d_total_kv_ptr = nullptr,
    int fixed_splits = 0);

// ============================================================================
// Blackwell sm_121a NVFP4 MoE Kernels (glm54_nvfp4_moe.cu)
// ============================================================================

// Exact FP32 Sigmoid Top-8 Router (GlmLoopTopkRouter):
//   logits = x.float() @ router_w.float().T
//   scores = sigmoid(logits)
//   topk = topk(scores + bias, 8)
//   weights = (scores[topk] / (sum + 1e-20f)) * 2.5f
void moe_router_topk_f32(
    const __nv_bfloat16* d_x,           // [M, 6144]
    const __nv_bfloat16* d_router_w,    // [256, 6144]
    const float* d_router_bias,         // [256] FP32
    int32_t* d_topk_ids,                // [M, 8]
    float* d_topk_weights,              // [M, 8]
    int M,
    cudaStream_t stream);

// Scratch workspace pointers for NVFP4 MoE forward pass
struct MoeScratch {
    int32_t*       d_topk_ids     = nullptr; // [M_max, 8]
    float*         d_topk_w       = nullptr; // [M_max, 8]
    __nv_bfloat16* d_inter_bf16   = nullptr; // [M_max * 8, moe_i_count] BF16
    uint8_t*       d_x_fp4        = nullptr; // [M_max, 3072] E2M1
    uint8_t*       d_x_sf         = nullptr; // [M_max, 384]  ue4m3
    float*         d_x_gs         = nullptr; // [M_max] FP32 global scale
    uint8_t*       d_inter_fp4    = nullptr; // [M_max * 8, moe_i_count/2] E2M1
    uint8_t*       d_inter_sf     = nullptr; // [M_max * 8, moe_i_count/16] ue4m3
    float*         d_inter_gs     = nullptr; // [M_max * 8] FP32
    float*         d_out_f32      = nullptr; // [M_max, 256] FP32 router logits scratch
    __nv_bfloat16* d_pair_bf16    = nullptr; // [M_max * 8, 6144] BF16 zero-atomic pair buffer!
    // Grouped dispatch metadata (for M > 8 Blackwell NVFP4 TC)
    int32_t*       d_exp_counts   = nullptr; // [256]
    int32_t*       d_exp_offsets  = nullptr; // [257]
    int32_t*       d_sorted_pairs = nullptr; // [M_max * 8] (tok_idx << 3) | k_slot
    int32_t*       d_active_exps  = nullptr; // [256]
    int32_t*       d_num_active   = nullptr; // [1]
    int32_t*       d_rt_done      = nullptr; // [1] zero-init atomic CTA barrier for fused router+topk
    // Shared expert scratch
    __nv_bfloat16* d_sh_gu        = nullptr; // [M_max, 2 * moe_i_count]
    __nv_bfloat16* d_sh_inter     = nullptr; // [M_max, moe_i_count]
};

// Full MoE forward (Router + 8 Routed NVFP4/BF16 Experts + Shared Expert -> d_out [M, 6144] BF16)
// Uses W4A16 exact-activation coalesced burst for M <= 8 (or W4A4 Blackwell m16n8k64 TC if force_w4a4),
// and Blackwell native NVFP4 m16n8k64 TC grouped GEMM for M > 8!
void moe_forward(
    GemmHandle& gh,
    const MoeLayerWeights& w,
    const __nv_bfloat16* d_x,  // [M, 6144]
    __nv_bfloat16* d_out,      // [M, 6144] (TP partial sum; caller AllReduces!)
    MoeScratch& sc,
    int M, int moe_i_count,
    bool force_w4a4,
    cudaStream_t stream,
    bool x_fp16_in_gh = false,
    bool allow_fp8_tc = true,
    bool defer_i32_reduce = false,
    bool* out_i32_deferred = nullptr);

// Standalone unit-test entry points for exact PyTorch parity verification
void quant_bf16_to_nvfp4_rows(
    const __nv_bfloat16* d_x, uint8_t* d_q, uint8_t* d_sf, float* d_gs,
    int M, int K, float fixed_gs, cudaStream_t stream);

// ============================================================================
// Vision Encoder (GlmLoopVisionModel — Rank 0, glm54_vision.cu)
// ============================================================================

void vision_forward(
    GemmHandle& gh,
    const VisionWeights& vw,
    const __nv_bfloat16* d_patches, // [num_patches, 1176] BF16 (already ordered into 2x2 merge blocks)
    const int32_t* d_grid_thw,      // [num_images, 3] host pointer (T, H, W)
    int num_images,
    __nv_bfloat16* d_out_embeds,    // [total_merged_tokens, 6144] BF16
    cudaStream_t stream);

} // namespace glm54::kernels
