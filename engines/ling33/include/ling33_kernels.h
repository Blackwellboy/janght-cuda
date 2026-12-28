#pragma once

#include "ling33_config.h"
#include "ling33_weights.h"

#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>

namespace ling33::kernels {

#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)

// ============================================================================
// Scratch Buffers for MoE, KDA Prefill, and CSA-MLA
// ============================================================================
struct MoeScratch {
    int max_tokens = 0;
    int max_pairs  = 0;
    int max_tiles  = 0;

    // Routing + Grouping
    float*   d_router_logits  = nullptr; // [max_tokens, 512] FP32 router logits
    int32_t* d_route_ids      = nullptr; // [M, top_k]
    float*   d_route_w        = nullptr; // [M, top_k]
    int32_t* d_exp_counts     = nullptr; // [512]
    int32_t* d_exp_offsets    = nullptr; // [513]
    int32_t* d_sorted_pairs   = nullptr; // [max_pairs]
    int32_t* d_inv_sorted_pos = nullptr; // [max_pairs] route -> sorted_pos (deterministic combine!)
    int32_t* d_active_exps    = nullptr; // [512]
    int32_t* d_num_active     = nullptr; // [1]

    // Decode/Verify expert grouping (M <= 16, routes <= 128, GRP_MAX = 16)
    int32_t* d_grp_exp        = nullptr; // [256]
    int32_t* d_grp_cnt        = nullptr; // [256]
    int32_t* d_grp_slots      = nullptr; // [256 * 16]
    int32_t* d_num_grps       = nullptr; // [4]
    int32_t* d_grp_ctr        = nullptr; // [4]

    // Work-stealing 3-bucket tiles for M > 16 prefill
    int32_t* d_tile_meta      = nullptr; // [max_tiles * 4]
    int32_t* d_num_tiles      = nullptr; // [8]: [0..2]=counts, [3..5]=base offsets
    int32_t* d_tile_ctr       = nullptr; // [4]: [0..2]=bucket counters

    // Decode/Verify pre-rotated FP16x2 activations & factored bias (M <= 16, ~3.4 MiB L2-resident!)
    uint32_t*      d_xg_h2    = nullptr; // [128, 2048] packed __half2
    float*         d_xg_sc    = nullptr; // [128]
    float*         d_xg_bias  = nullptr; // [128]
    uint32_t*      d_xu_h2    = nullptr; // [128, 2048] packed __half2
    float*         d_xu_sc    = nullptr; // [128]
    float*         d_xu_bias  = nullptr; // [128]
    uint32_t*      d_xd_h2    = nullptr; // [128, moe_loc/2] packed __half2
    float*         d_xd_sc    = nullptr; // [128]
    float*         d_xd_bias  = nullptr; // [128]
    __nv_bfloat16* d_slot_bf16= nullptr; // [128, 4096] decode/verify Down slot output

    // Prefill intermediate activations & MXFP8 scratch (reused cleanly across Gate+Up & Down!)
    __nv_bfloat16* d_mid        = nullptr; // [max_pairs, moe_loc]
    uint8_t*       d_x_fp8      = nullptr; // Gate+Up: [2, max_pairs, 4096]; Down: x_fp8 + slot_out
    uint8_t*       d_x_mxfp8_sc = nullptr; // [2, max_pairs, 4096/32] UE8M0 scales
    bool           owns_pf_arena = true;

    static size_t pf_arena_bytes(int max_m, int moe_loc);
    bool alloc(int max_m, int moe_loc, uint8_t* ext_pf_arena = nullptr);
    void destroy();
    ~MoeScratch() { destroy(); }
};

struct KdaPrefillScratch {
    int max_tokens = 0;
    int h_loc      = 0;

    // FP32 Ozaki BF16-HiLo Tensor-Core Chunkwise Parallel WY/UT buffers (BT = 16):
    // Eliminates the 63-layer BF16 state-truncation cliff (~510x lower error vs BF16 TC, 0 spills!)
    float* d_w       = nullptr; // [h_loc, M_pad, 128] FP32
    float* d_u       = nullptr; // [h_loc, M_pad, 128] FP32 (reused in-place for O_raw)
    float* d_q_dec   = nullptr; // [h_loc, M_pad, 128] FP32
    float* d_k_end   = nullptr; // [h_loc, M_pad, 128] FP32
    float* d_g_last  = nullptr; // [h_loc, max_chunks, 128] FP32
    float* d_attn    = nullptr; // [h_loc, max_chunks, 16, 16] FP32
    bool   owns_arena = true;

    static size_t arena_bytes(int max_m, int h_loc);
    bool alloc(int max_m, int h_loc, uint8_t* ext_arena = nullptr);
    void destroy();
    ~KdaPrefillScratch() { destroy(); }
};

struct MlaScratch {
    int max_tokens = 0;
    int h_loc      = 0;
    int max_ctx    = 0;

    __nv_bfloat16* d_qkvg     = nullptr; // [M, 1536 + 576 + h_loc]
    __nv_bfloat16* d_q_norm   = nullptr; // [M, 1536]
    __nv_bfloat16* d_q_full   = nullptr; // [M, h_loc, 192]
    __nv_bfloat16* d_q_abs    = nullptr; // [M, h_loc, 512]
    __nv_bfloat16* d_q_rope   = nullptr; // [M, h_loc, 64]
    __nv_bfloat16* d_o_lat    = nullptr; // [M, h_loc, 512]
    __nv_bfloat16* d_o_proj   = nullptr; // [M, h_loc, 128]
    // Indexer buffers
    __nv_bfloat16* d_idx_q    = nullptr; // [M, 32, 128]
    __nv_bfloat16* d_idx_k_tok= nullptr; // [M, 128]
    __nv_bfloat16* d_idx_kg   = nullptr; // [M, 128]
    float*         d_idx_w    = nullptr; // [M, 32]
    float*         d_idx_scores = nullptr; // [M, max_blocks]
    __nv_bfloat16* d_idx_gemm = nullptr; // [32 MiB] cuBLAS TC block-scoring scratch
    size_t         idx_gemm_elems = 0;
    int32_t*       d_topk_blk = nullptr; // [M, 512]
    // Split-K FlashMLA decode buffers (M <= 16)
    float*         d_split_m  = nullptr; // [16, h_loc, 32]
    float*         d_split_l  = nullptr; // [16, h_loc, 32]
    float*         d_split_o  = nullptr; // [16, h_loc, 32, 512]
    bool           owns_pf_arena = true;

    static size_t pf_arena_bytes(int max_m, int h_loc, int max_ctx);
    bool alloc(int max_m, int h_loc, int max_ctx, uint8_t* ext_pf_arena = nullptr);
    void destroy();
    ~MlaScratch() { destroy(); }
};

// ============================================================================
// 1. Core Ops (ling33_core_ops.cu)
// ============================================================================
void launch_embed_lookup(
    const uint16_t* d_embed, const int32_t* d_tok_ids,
    __nv_bfloat16* d_out, int M, int hidden, cudaStream_t stream);

void launch_rmsnorm(
    const __nv_bfloat16* d_in, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream);

void launch_residual_add_rmsnorm(
    __nv_bfloat16* d_residual, const __nv_bfloat16* d_delta,
    const __nv_bfloat16* d_extra, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream);

void launch_clamped_swiglu_split(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_mid,
    int M, int inter, float limit, cudaStream_t stream);

void launch_add_inplace(
    __nv_bfloat16* d_dst, const __nv_bfloat16* d_src,
    size_t n, cudaStream_t stream);

// Exact BailingMoeV3Gate: FP32 sigmoid + expert_bias + group_limited_topk (8G/4G/top-8)
// Uses INT8 TC shadow when provided for M<=16, 64-CTA BF16 GEMV otherwise, and cuBLAS BF16 TC for M>16!
void launch_moe_router(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_x, const uint16_t* d_w, const float* d_bias,
    float* d_router_logits,
    int32_t* d_route_ids, float* d_route_w,
    int M, int E, int top_k, int n_groups, int topk_groups,
    float routed_scale, cudaStream_t stream,
    const int8_t* d_w_i8 = nullptr, const float* d_s_i8 = nullptr);

// Argmax over sharded vocab logits [M, vocab_loc] -> global (max_val, max_id)
void launch_argmax_f32_local(
    const float* d_logits, float* d_max_val, int32_t* d_max_id,
    int M, int vocab_loc, int vocab_start, cudaStream_t stream);

// ============================================================================
// 2. MXFP8 Linear + Certified INT8-g32 LM Head (ling33_mxfp8.cu)
// ============================================================================
void quantize_bf16_to_mxfp8_gpu(
    const uint16_t* d_w_bf16, Mxfp8Linear& dst, cudaStream_t stream);

void quantize_bf16_to_q8_gpu(
    const uint16_t* d_w_bf16, Q8Linear& dst, cudaStream_t stream);

struct Mxfp8Workspace {
    cublasHandle_t   cublas   = nullptr;
    cublasLtHandle_t cublaslt = nullptr;
    void*            d_ws     = nullptr;
    size_t           ws_bytes = 0;
    uint8_t*         d_act_fp8 = nullptr; // [max_m, max_k]
    uint8_t*         d_act_sc  = nullptr; // [max_m, max_k/32]
    bool init(int max_m, int max_k);
    void destroy();
    ~Mxfp8Workspace() { destroy(); }
};

// Y [M, N] = X [M, K] @ W^T [N, K] (MXFP8 GEMV for M<=16, cuBLASLt/FP8 TC GEMM for M>16)
void launch_mxfp8_linear(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_x,
    const Mxfp8Linear&   w,
    const uint16_t*      d_w_bf16_opt,
    __nv_bfloat16*       d_y,
    int M, cudaStream_t stream);

int  mxfp8_autotune_shape_idx(
    Mxfp8Workspace& ws, const Mxfp8Linear& w,
    __nv_bfloat16* c_scratch, int tune_m, cudaStream_t stream);
void mxfp8_install_shape_algo(Mxfp8Workspace& ws, int N, int K, int algo_idx);

// Certified INT8-g32 LM Head: logits [M, vocab_loc] FP32
void launch_q8_lm_head(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream);

// ============================================================================
// 2B. Wave 3 Blackwell Spark INT4-g32 Decode Shadow, 0-ULP Certified LM Head,
//     Pre-Swizzled INT8 TC MoE Router & Exact Cauchy-Schwarz Markov
//     (ling33_spark_i4.cu)
// ============================================================================
void build_int4_g32_from_mxfp8_gpu(
    const Mxfp8Linear& src, int row_off, Int4Linear& dst, cudaStream_t stream);

void build_cert_lm_head_i4_gpu(
    const Q8Linear& w_q8, cudaStream_t stream);

void build_router_i8_shadow_gpu(
    const uint16_t* d_router_w_bf16, int8_t* d_out_w_i8, float* d_out_s_i8,
    int E, int K, cudaStream_t stream);

void build_markov_w2_l2_gpu(
    const uint16_t* d_markov_w2, float* d_out_l2, int vocab_loc, cudaStream_t stream);

// Unified Blackwell m16n8k32.s8.s8 INT4-g32 TC (M = 1..16, 0-ULP M-invariant!)
// Writes [M, w.N] into d_y[m * out_ld + out_col0] (out_ld==0 -> w.N).
void launch_int4_g32_linear(
    const __nv_bfloat16* d_x, const Int4Linear& w,
    __nv_bfloat16* d_y, int M, cudaStream_t stream,
    int out_ld = 0, int out_col0 = 0, bool reuse_quantized_x = false);

// KDA-safe fused qkvfgb decode projection (M = 1..16):
// Uses INT4-g32 for q/k/v/g (and optionally f) and EXACT MXFP8 for b (and f when !f_in_int4)!
void launch_kda_qkvfgb_decode(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_x,
    const KdaLayerWeights& kda,
    __nv_bfloat16* d_y,
    int M, int dim_loc, int h_loc, cudaStream_t stream);

// 100% 0-ULP Certified INT4-g32 Shortlist LM Head (greedy M = 1..16, bit-identical argmax to Q8-g32!)
// Writes exact Q8 logits for all argmax candidates (and approx INT4 logits for pruned rows).
void launch_q8_lm_head_certified_greedy(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream);

// Fast INT4-g32 TC LM Head for DSpark proposal (B = 5; verified 0-ULP by target!)
void launch_i4_lm_head_approx(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream);

// Pre-swizzled INT8 TC MoE router logits (M = 1..16, E in {128, 512})
void launch_moe_router_logits_i8(
    const __nv_bfloat16* d_x,
    const int8_t* d_w_i8, const float* d_s_i8,
    float* d_router_logits, int M, int E, cudaStream_t stream);

// BF16 batched GEMM wrapper via cuBLASLt (used for absorbed MLA w_kc/w_vc & small exact projections)
void launch_bf16_gemm(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_a, // [M, K]
    const __nv_bfloat16* d_b, // [N, K] (transposed)
    __nv_bfloat16*       d_c, // [M, N]
    int M, int N, int K, bool accum, cudaStream_t stream);

// ============================================================================
// 3. Kimi Delta Attention (ling33_kda.cu)
//    - M == 1..16: SMEM-resident [128, 128] FP32 state (1 DRAM load + 1 store!)
//      + per-token conv/SSM journal snapshots for 0-ULP DSpark rollback!
//    - M > 16: Chunkwise Parallel WY/UT Tensor Core Prefill (BT=64), 100% lossless!
// ============================================================================
void launch_kda_step_smem(
    const __nv_bfloat16* d_qkvfgb,    // [M, 5*dim_loc + h_loc]
    const uint16_t*      d_q_conv_w,  // [dim_loc, 4]
    const uint16_t*      d_k_conv_w,  // [dim_loc, 4]
    const uint16_t*      d_v_conv_w,  // [dim_loc, 4]
    const float*         d_a_log,     // [h_loc]
    const float*         d_dt_bias,   // [dim_loc] FP32
    const uint16_t*      d_o_norm_w,  // [128]
    __nv_bfloat16*       d_conv_q,    // [dim_loc, 3] rolling state (updated in-place)
    __nv_bfloat16*       d_conv_k,    // [dim_loc, 3]
    __nv_bfloat16*       d_conv_v,    // [dim_loc, 3]
    float*               d_ssm_state, // [h_loc, 128, 128] FP32 (updated in-place)
    // Optional zero-journal verify outputs for M > 1 DSpark verify (nullptr = in-place update!)
    // When d_j_ssm != nullptr: reads d_ssm_state/d_conv_* READ-ONLY, writes ONLY final M-th state
    // to d_j_ssm/d_j_conv_* (6x less DRAM!) and saves qkvfgb into d_j_qkv_save for exact O(retained) replay!
    __nv_bfloat16*       d_j_conv_q,  // [dim_loc, 3] final conv backup (when recording)
    __nv_bfloat16*       d_j_conv_k,  // [dim_loc, 3]
    __nv_bfloat16*       d_j_conv_v,  // [dim_loc, 3]
    float*               d_j_ssm,     // [h_loc, 128, 128] final SSM backup (when recording)
    __nv_bfloat16*       d_out,       // [M, dim_loc] (nullptr = state-only exact replay!)
    int M, int h_loc, cudaStream_t stream,
    __nv_bfloat16*       d_j_qkv_save = nullptr);

void launch_kda_prefill_chunked(
    const __nv_bfloat16* d_qkvfgb,
    const uint16_t*      d_q_conv_w,
    const uint16_t*      d_k_conv_w,
    const uint16_t*      d_v_conv_w,
    const float*         d_a_log,
    const float*         d_dt_bias,
    const uint16_t*      d_o_norm_w,
    __nv_bfloat16*       d_conv_q,
    __nv_bfloat16*       d_conv_k,
    __nv_bfloat16*       d_conv_v,
    float*               d_ssm_state,
    __nv_bfloat16*       d_out,
    KdaPrefillScratch&   sc,
    int M, int h_loc, cudaStream_t stream);

// Multi-slot continuous-batching decode metadata (CUDA-Graph safe POD, uploaded per step!)
struct alignas(16) BatchDecodeMeta {
    int32_t slot[16];     // active slot index [0..max_batch-1] for batch item b
    int32_t pos[16];      // exact token position for batch item b
    int32_t max_blks[16]; // max CSA indexer blocks for slot[b]
    int32_t pad[16];
};

struct alignas(16) MlaBatchTable {
    __nv_bfloat16* kv_cache[16];
    __nv_bfloat16* idx_k[16];
    __nv_bfloat16* k_buf[16];
    __nv_bfloat16* kg_buf[16];
};

// Batched M=1-per-slot KDA step (Grid (h_loc, B), 0-ULP identical to single-slot M=1!)
void launch_kda_step_smem_batched(
    const __nv_bfloat16*   d_qkvfgb,         // [B, 5*dim_loc + h_loc]
    const uint16_t*        d_q_conv_w,       // [dim_loc, 4]
    const uint16_t*        d_k_conv_w,       // [dim_loc, 4]
    const uint16_t*        d_v_conv_w,       // [dim_loc, 4]
    const float*           d_a_log,          // [h_loc]
    const float*           d_dt_bias,        // [dim_loc]
    const uint16_t*        d_o_norm_w,       // [128]
    __nv_bfloat16*         d_s0_conv_q,      // slot 0 layer ptr (ping-pong safe!)
    __nv_bfloat16*         d_s0_conv_k,
    __nv_bfloat16*         d_s0_conv_v,
    float*                 d_s0_ssm,
    __nv_bfloat16*         d_ex_conv_q,      // slots 1..B-1 layer base (stride = conv_slot_stride)
    __nv_bfloat16*         d_ex_conv_k,
    __nv_bfloat16*         d_ex_conv_v,
    float*                 d_ex_ssm,
    size_t                 conv_slot_stride, // elements between consecutive extra slots
    size_t                 ssm_slot_stride,  // floats between consecutive extra slots
    const BatchDecodeMeta* d_batch,
    __nv_bfloat16*         d_out,            // [B, dim_loc]
    int B, int h_loc, cudaStream_t stream);

// ============================================================================
// 4. Sparse CSA-MLA + BailingCSAIndexer + Absorbed FlashMLA (ling33_mla_csa.cu)
//    (Also powers DSpark's 3-layer SWA-2048 non-causal MLA!)
// ============================================================================
void launch_mla_kv_write_rope_batched(
    const __nv_bfloat16*   d_qkvg,
    const uint16_t*        d_q_a_norm,
    const uint16_t*        d_kv_a_norm,
    __nv_bfloat16*         d_q_norm_out,
    const MlaBatchTable*   d_tbl,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream);

void launch_mla_q_rope_absorb_batched(
    cublasHandle_t         cublas,
    const __nv_bfloat16*   d_q_full,
    const uint16_t*        d_w_kc,
    __nv_bfloat16*         d_q_abs,
    __nv_bfloat16*         d_q_rope,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream);

void launch_csa_indexer_batched(
    __nv_bfloat16*         d_idx_q,
    const __nv_bfloat16*   d_idx_k_tok,
    const __nv_bfloat16*   d_idx_kg,
    const uint16_t*        d_idx_ape,
    const uint16_t*        d_k_norm_w,
    const uint16_t*        d_k_norm_b,
    const float*           d_idx_w,
    const MlaBatchTable*   d_tbl,
    float*                 d_idx_scores,
    int32_t*               d_topk_blk,
    const BatchDecodeMeta* d_batch,
    int B, int max_blocks_stride, cudaStream_t stream);

void launch_flash_mla_absorbed_batched(
    const __nv_bfloat16*   d_q_abs,
    const __nv_bfloat16*   d_q_rope,
    const MlaBatchTable*   d_tbl,
    const int32_t*         d_topk_blk,
    __nv_bfloat16*         d_o_lat,
    MlaScratch&            sc,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream);

void launch_mla_kv_write_rope(
    const __nv_bfloat16* d_qkvg,       // [M, 1536 + 576 + h_loc]
    const uint16_t*      d_q_a_norm,   // [1536]
    const uint16_t*      d_kv_a_norm,  // [512]
    __nv_bfloat16*       d_q_norm_out, // [M, 1536]
    __nv_bfloat16*       d_kv_cache,   // [max_ctx, 576] (512 latent + 64 RoPE K)
    const int32_t*       d_pos_dev,    // scalar device pos0 (CUDA-Graph safe!)
    int pos0_host,                     // used if d_pos_dev == nullptr
    int M, int h_loc, int kv_ring_mod, // 0 for linear cache, 2048 for DSpark SWA ring
    cudaStream_t stream);

void launch_mla_q_rope_absorb(
    cublasHandle_t       cublas,
    const __nv_bfloat16* d_q_full,     // [M, h_loc, 192]
    const uint16_t*      d_w_kc,       // [h_loc, 128, 512]
    __nv_bfloat16*       d_q_abs,      // [M, h_loc, 512]
    __nv_bfloat16*       d_q_rope,     // [M, h_loc, 64]
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int h_loc, cudaStream_t stream);

// BailingCSAIndexer: append block-compressed K [n_blk, 128] & score/select top-512 blocks
void launch_csa_indexer_update_and_topk(
    cublasHandle_t       cublas,
    __nv_bfloat16*       d_idx_q,        // [M, 32, 128] (RoPE applied in-place on M > 16!)
    const __nv_bfloat16* d_idx_k_tok,    // [M, 128]
    const __nv_bfloat16* d_idx_kg,       // [M, 128]
    const uint16_t*      d_idx_ape,      // [4, 128]
    const uint16_t*      d_k_norm_w,     // [128]
    const uint16_t*      d_k_norm_b,     // [128]
    const float*         d_idx_w,        // [M, 32]
    __nv_bfloat16*       d_k_tok_buf,    // [4, 128] partial block staging
    __nv_bfloat16*       d_kg_tok_buf,   // [4, 128] partial block staging
    __nv_bfloat16*       d_j_k_buf,      // optional [6, 4, 128] rollback journal
    __nv_bfloat16*       d_j_kg_buf,     // optional [6, 4, 128] rollback journal
    __nv_bfloat16*       d_idx_k_cache,  // [max_blocks, 128]
    float*               d_idx_scores,   // [M, max_blocks]
    __nv_bfloat16*       d_idx_gemm,     // TC block-scoring scratch
    size_t               idx_gemm_elems,
    int32_t*             d_topk_blk,     // [M, 512]
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int max_blocks, cudaStream_t stream);

// Absorbed FlashMLA Attention (dense if total_len <= 2048 or d_topk_blk == nullptr,
// else sparse over top-512 blocks of size 4 + current trailing tail!)
void launch_flash_mla_absorbed(
    const __nv_bfloat16* d_q_abs,      // [M, h_loc, 512]
    const __nv_bfloat16* d_q_rope,     // [M, h_loc, 64]
    const __nv_bfloat16* d_kv_cache,   // [max_ctx, 576]
    const int32_t*       d_topk_blk,   // [M, 512] or nullptr for dense/SWA
    __nv_bfloat16*       d_o_lat,      // [M, h_loc, 512]
    MlaScratch&          sc,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int h_loc,
    int swa_window,                    // 0 = full/sparse causal; 2048 = DSpark SWA bidirectional block
    bool non_causal_block,             // true for DSpark 5-token bidirectional block
    cudaStream_t stream);

// Project absorbed output d_o_lat [M, h_loc, 512] @ w_vc^T -> d_o_proj [M, h_loc, 128]
// and fuse head-wise sigmoid gate from d_qkvg[..., 1536+576 : ]!
void launch_mla_v_absorb_and_gate(
    cublasHandle_t       cublas,
    const __nv_bfloat16* d_o_lat,      // [M, h_loc, 512]
    const uint16_t*      d_w_vc,       // [h_loc, 128, 512]
    const __nv_bfloat16* d_qkvg,       // [M, 1536 + 576 + h_loc]
    __nv_bfloat16*       d_o_proj,     // [M, h_loc, 128]
    int M, int h_loc, cudaStream_t stream);

// ============================================================================
// 5. JANGT v1 (H128, 1.0..3.0 bpw) & JANGH v2 (H32, 2..4 bpw) MoE Kernels
//    (ling33_janght_moe.cu) — supports 512E top-8 backbone AND 128E top-4 DSpark!
// ============================================================================
void launch_ling33_moe(
    const __nv_bfloat16*  d_x,         // [M, 4096]
    const int32_t*        d_route_ids, // [M, top_k]
    const float*          d_route_w,   // [M, top_k]
    const MoeProjWeights& w_gate,
    const MoeProjWeights& w_up,
    const MoeProjWeights& w_down,
    __nv_bfloat16*        d_out,       // [M, 4096]
    MoeScratch&           sc,
    int M, int top_k, float swiglu_limit,
    cudaStream_t stream);

// ============================================================================
// 6. DSpark Markov + Confidence Head Ops (in ling33_core_ops.cu)
// ============================================================================
void launch_dspark_target_fuse_norm(
    Mxfp8Workspace&      ws,
    const __nv_bfloat16* d_h55,
    const __nv_bfloat16* d_h63,
    const __nv_bfloat16* d_h71,
    const Mxfp8Linear&   w_target_proj,
    const uint16_t*      d_target_proj_bf16,
    const uint16_t*      d_target_norm,
    __nv_bfloat16*       d_concat_tmp, // [M, 12288]
    __nv_bfloat16*       d_out,        // [M, 4096]
    int M, cudaStream_t stream);

// Add VanillaMarkov residual: logits[m, v] += markov_w1[prev_tok[m]] . markov_w2[v]
void launch_dspark_markov_add(
    float*               d_logits,     // [M, vocab_loc]
    const int32_t*       d_prev_toks,  // [M]
    const uint16_t*      d_markov_w1,  // [157184, 256]
    const uint16_t*      d_markov_w2,  // [vocab_loc, 256]
    int M, int vocab_loc, cudaStream_t stream);

// Zero-Sync Fused VanillaMarkov + Argmax step (TP=1 & TP=2!):
// If d_out_pair != nullptr: writes 8-byte {float val, int32_t id} for GPU-direct TP=2 ring reduction!
// Otherwise writes winning int32_t token directly into d_next_tok[0].
void launch_dspark_markov_argmax_fused(
    const float*         d_base_logits, // [vocab_loc]
    const int32_t*       d_prev_tok,    // [1] device ptr
    const uint16_t*      d_markov_w1,   // [157184, 256]
    const uint16_t*      d_markov_w2,   // [vocab_loc, 256]
    float*               d_part_val,    // [192]
    int32_t*             d_part_id,     // [192]
    int32_t*             d_next_tok,    // [1] device ptr (used if d_out_pair == nullptr)
    int vocab_loc, int vocab_start, cudaStream_t stream,
    void*                d_out_pair = nullptr,
    const float*         d_markov_w2_l2 = nullptr);

// DSparkConfidenceHead: sigmoid(dot(pre_norm_h, conf_proj[:4096]) + dot(markov_emb, conf_proj[4096:]) + conf_bias)
void launch_dspark_confidence(
    const __nv_bfloat16* d_pre_norm_h, // [M, 4096]
    const int32_t*       d_prev_toks,  // [M]
    const uint16_t*      d_markov_w1,  // [157184, 256]
    const uint16_t*      d_conf_proj,  // [4352]
    float                conf_bias,
    float*               d_conf_out,   // [M]
    int M, cudaStream_t stream);

#endif // __CUDACC__ || LING33_WITH_CUDA

} // namespace ling33::kernels
