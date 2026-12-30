// ============================================================================
// hy41_dfly2.cu — Wave 6B Ultra-Fast INT4-g32 + 1-Shot CUDA-Graphed DFly2.1
//                 Zero-KV Speculative Drafter for Hy4.1-flash (TP=1/2/4)
//
// Features:
//  - Zero extra KV cache: shares target DSA layers [25, 29, 33, 37, 41]
//    latent (c_kv, k_pe) AND last_topk_row sparse indices -> O(2048) to 1M ctx!
//  - Wave 6B DP4A INT4-g32 shadows (3.56x less DRAM!) for eh_proj, all 5 MLA
//    layers, dedicated INT4-g32 draft lm_head (52 MB on TP=4!), AND split +
//    TP-sharded Logit Correction (lc_gu_h precomputed ONCE for all W slots +
//    2.65 MB/step lc_gu_e = 23x less lc_gu DRAM!) -> cuts draft 5.23 -> ~1.2 ms!
//  - 1-Shot Distributed CUDA Graph of the ENTIRE DFly2.1 trunk (embed + fuse012
//    + 5 MLA layers + final_norm + batched lm_head_i4 + batched lc_gu_h)!
//  - 100% 0-ULP target-verified (every proposed token verified by target model!)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_engine.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hy41 {
namespace {

#define HY41_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[hy41_dfly2] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

} // namespace

struct Hy41Engine::DflyWorkspace {
    int32_t*       d_blk_ids     = nullptr; // [8]
    int32_t*       h_blk_ids     = nullptr; // pinned [8]
    __nv_bfloat16* d_h           = nullptr; // [8, 3072]
    __nv_bfloat16* d_normed      = nullptr; // [8, 3072]
    __nv_bfloat16* d_cat2        = nullptr; // [3, 6144]
    __nv_bfloat16* d_anchor_rep  = nullptr; // [3, 3072]
    __nv_bfloat16* d_eh_out      = nullptr; // [3, 3072]

    // Attention
    __nv_bfloat16* d_qkvl        = nullptr; // [8, 1600 + H_loc*256]
    __nv_bfloat16* d_q_c         = nullptr; // [8, 1024]
    __nv_bfloat16* d_blk_kv      = nullptr; // [8, 512]
    __nv_bfloat16* d_blk_pe      = nullptr; // [8, 64]
    __nv_bfloat16* d_gate        = nullptr; // [8, H_loc*256]
    __nv_bfloat16* d_q_b         = nullptr; // [8, H_loc*256]
    __nv_bfloat16* d_q_abs       = nullptr; // [8, H_loc*512]
    __nv_bfloat16* d_q_pe        = nullptr; // [8, H_loc*64]
    __nv_bfloat16* d_all_kv      = nullptr; // [2048 + 8, 512]
    __nv_bfloat16* d_all_pe      = nullptr; // [2048 + 8, 64]
    int32_t*       d_dfly_ids    = nullptr; // [8, 2048 + 8]
    __nv_bfloat16* d_out_lat     = nullptr; // [8, H_loc*512]
    __nv_bfloat16* d_attn_out    = nullptr; // [8, H_loc*256]
    __nv_bfloat16* d_branch      = nullptr; // [8, 3072]
    __nv_bfloat16* d_branch_loc  = nullptr; // [8, 3072]
    float*         d_mla_split   = nullptr; // [8 * H_loc * 16 * 514]

    // MLP
    __nv_bfloat16* d_mlp_gu      = nullptr; // [8, 2 * inter_loc]
    __nv_bfloat16* d_mlp_mid     = nullptr; // [8, inter_loc]

    // Batched base_logits [7, vocab_loc] + Split Logit Correction + Confidence Head
    float*         d_base_logits = nullptr; // [7, vocab_loc]
    float*         d_full_logits = nullptr; // [kVocab]
    int32_t*       d_prev_tok    = nullptr; // [1]
    __nv_bfloat16* d_prev_emb    = nullptr; // [1, 3072]
    __nv_bfloat16* d_prev_emb_n  = nullptr; // [1, 3072] RMSNorm(prev_emb)
    __nv_bfloat16* d_lc_h_normed = nullptr; // [7, 3072] RMSNorm(h_slot[0..W-1])
    __nv_bfloat16* d_lc_h_part   = nullptr; // [7, 2 * lc_inter_loc] precomputed ONCE per draft!
    __nv_bfloat16* d_lc_gu       = nullptr; // [1, 2 * 3072]
    __nv_bfloat16* d_lc_mid      = nullptr; // [1, 3072]
    __nv_bfloat16* d_lc_feat     = nullptr; // [1, 128]
    float*               d_conf_prob   = nullptr; // [1]
    float*               d_conf_out    = nullptr; // [kDflyMaxDraft]
    kernels::ArgmaxPair* d_am_loc      = nullptr; // [1]
    kernels::ArgmaxPair* d_am_all      = nullptr; // [4]
    kernels::ArgmaxPair* h_am_all      = nullptr; // pinned [4]
    kernels::ArgmaxPair* d_lc_cta_am   = nullptr; // [512] Cauchy-Schwarz pruned lc_out CTA scratch
    float*               d_lc_bound    = nullptr; // [4]   Cauchy-Schwarz pruned lc_out bound scratch
    int32_t*             d_draft_out   = nullptr; // [8]
    int32_t*             h_draft_out   = nullptr; // pinned [8]
    float*               h_conf        = nullptr; // pinned [1]
    float*               h_conf_out    = nullptr; // pinned [kDflyMaxDraft]
    float*               h_full_logits = nullptr; // pinned [kVocab] (temperature > 0 fast D2H)

    // Wave 6B DP4A INT4-g32 Scratch & 1-Shot Distributed Monolithic DFly2.1 CUDA Graph!
    kernels::Int4ActScratch i4_sc;
    kernels::DflyGraphMeta* d_meta = nullptr;
    kernels::DflyGraphMeta* h_meta = nullptr; // pinned [1]
    struct TrunkGraph {
        int             W        = 0;
        bool            use_i4   = false;
        bool            full_lc  = false;
        cudaGraphExec_t exec     = nullptr;
        uint64_t        ring_ops = 0;
    };
    std::vector<TrunkGraph> trunk_graphs;
};

bool Hy41Engine::dfly2_init(std::string* err) {
    dfly2_destroy();
    dfly_ws_ = new DflyWorkspace();
    const int H_loc = kDflyHeads / cfg_.world_size;
    const int inter_loc = kDflyInter / cfg_.world_size;
    const int max_kv = kIdxCandidateTopK + kDflyBlockSize;

    auto alloc = [](auto*& p, size_t cnt) { HY41_CUDA_CHECK(cudaMalloc(&p, cnt * sizeof(*p))); };
    alloc(dfly_ws_->d_blk_ids, kDflyBlockSize);
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_blk_ids, kDflyBlockSize * sizeof(int32_t), cudaHostAllocDefault));
    alloc(dfly_ws_->d_h, kDflyBlockSize * kHidden);
    alloc(dfly_ws_->d_normed, kDflyBlockSize * kHidden);
    alloc(dfly_ws_->d_cat2, 3 * 2 * kHidden);
    alloc(dfly_ws_->d_anchor_rep, 3 * kHidden);
    alloc(dfly_ws_->d_eh_out, 3 * kHidden);

    alloc(dfly_ws_->d_qkvl, kDflyBlockSize * (kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim));
    alloc(dfly_ws_->d_q_c, kDflyBlockSize * kQLoraRank);
    alloc(dfly_ws_->d_blk_kv, kDflyBlockSize * kKvLoraRank);
    alloc(dfly_ws_->d_blk_pe, kDflyBlockSize * kQkRopeDim);
    alloc(dfly_ws_->d_gate, kDflyBlockSize * H_loc * kVHeadDim);
    alloc(dfly_ws_->d_q_b, kDflyBlockSize * H_loc * kQkHeadDim);
    alloc(dfly_ws_->d_q_abs, kDflyBlockSize * H_loc * kKvLoraRank);
    alloc(dfly_ws_->d_q_pe, kDflyBlockSize * H_loc * kQkRopeDim);
    alloc(dfly_ws_->d_all_kv, static_cast<size_t>(max_kv) * kKvLoraRank);
    alloc(dfly_ws_->d_all_pe, static_cast<size_t>(max_kv) * kQkRopeDim);
    alloc(dfly_ws_->d_dfly_ids, static_cast<size_t>(kDflyBlockSize) * max_kv);
    alloc(dfly_ws_->d_out_lat, kDflyBlockSize * H_loc * kKvLoraRank);
    alloc(dfly_ws_->d_attn_out, kDflyBlockSize * H_loc * kVHeadDim);
    alloc(dfly_ws_->d_branch, kDflyBlockSize * kHidden);
    alloc(dfly_ws_->d_branch_loc, kDflyBlockSize * kHidden);
    alloc(dfly_ws_->d_mla_split, static_cast<size_t>(kDflyBlockSize) * H_loc * 16 * 514);

    alloc(dfly_ws_->d_mlp_gu, kDflyBlockSize * 2 * inter_loc);
    alloc(dfly_ws_->d_mlp_mid, kDflyBlockSize * inter_loc);

    alloc(dfly_ws_->d_base_logits, static_cast<size_t>(kDflyMaxDraft) * weights_.vocab_loc());
    alloc(dfly_ws_->d_full_logits, kVocab);
    alloc(dfly_ws_->d_prev_tok, 1);
    alloc(dfly_ws_->d_prev_emb, kHidden);
    alloc(dfly_ws_->d_prev_emb_n, kHidden);
    alloc(dfly_ws_->d_lc_h_normed, kDflyMaxDraft * kHidden);
    alloc(dfly_ws_->d_lc_h_part, kDflyMaxDraft * 2 * kDflyLcInter);
    alloc(dfly_ws_->d_lc_gu, 2 * kDflyLcInter);
    alloc(dfly_ws_->d_lc_mid, kDflyLcInter);
    alloc(dfly_ws_->d_lc_feat, kDflyLcRank);
    alloc(dfly_ws_->d_conf_prob, 1);
    alloc(dfly_ws_->d_conf_out, kDflyMaxDraft);
    alloc(dfly_ws_->d_am_loc, 1);
    alloc(dfly_ws_->d_am_all, 4);
    alloc(dfly_ws_->d_lc_cta_am, 512);
    alloc(dfly_ws_->d_lc_bound, 4);
    alloc(dfly_ws_->d_draft_out, kDflyBlockSize);
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_am_all, 4 * sizeof(kernels::ArgmaxPair), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_draft_out, kDflyBlockSize * sizeof(int32_t), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_conf, sizeof(float), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_conf_out, kDflyMaxDraft * sizeof(float), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_full_logits, static_cast<size_t>(kVocab) * sizeof(float), cudaHostAllocDefault));

    // The widest input of an INT4 layer: on one Spark the drafter's MLP (9216) and o_proj (8192) are wider than 2 * kHidden.
    const int i4_width = std::max({2 * kHidden, inter_loc, H_loc * kVHeadDim});
    alloc(dfly_ws_->i4_sc.d_x_i8,  kDflyBlockSize * i4_width);
    alloc(dfly_ws_->i4_sc.d_x_sc,  kDflyBlockSize * (i4_width >> 5));
    alloc(dfly_ws_->i4_sc.d_x_sum, kDflyBlockSize * (i4_width >> 5));
    alloc(dfly_ws_->d_meta, 1);
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_meta, sizeof(kernels::DflyGraphMeta), cudaHostAllocDefault));
    (void)err;
    return true;
}

void Hy41Engine::dfly2_destroy() {
    if (!dfly_ws_) return;
    for (auto& g : dfly_ws_->trunk_graphs) {
        if (g.exec) { cudaGraphExecDestroy(g.exec); g.exec = nullptr; }
    }
    dfly_ws_->trunk_graphs.clear();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(dfly_ws_->d_blk_ids); cf(dfly_ws_->d_h); cf(dfly_ws_->d_normed);
    cf(dfly_ws_->d_cat2); cf(dfly_ws_->d_anchor_rep); cf(dfly_ws_->d_eh_out);
    cf(dfly_ws_->d_qkvl); cf(dfly_ws_->d_q_c); cf(dfly_ws_->d_blk_kv); cf(dfly_ws_->d_blk_pe);
    cf(dfly_ws_->d_gate); cf(dfly_ws_->d_q_b); cf(dfly_ws_->d_q_abs); cf(dfly_ws_->d_q_pe);
    cf(dfly_ws_->d_all_kv); cf(dfly_ws_->d_all_pe); cf(dfly_ws_->d_dfly_ids);
    cf(dfly_ws_->d_out_lat); cf(dfly_ws_->d_attn_out); cf(dfly_ws_->d_branch); cf(dfly_ws_->d_branch_loc);
    cf(dfly_ws_->d_mla_split); cf(dfly_ws_->d_mlp_gu); cf(dfly_ws_->d_mlp_mid);
    cf(dfly_ws_->d_base_logits); cf(dfly_ws_->d_full_logits); cf(dfly_ws_->d_prev_tok);
    cf(dfly_ws_->d_prev_emb); cf(dfly_ws_->d_prev_emb_n); cf(dfly_ws_->d_lc_h_normed); cf(dfly_ws_->d_lc_h_part);
    cf(dfly_ws_->d_lc_gu); cf(dfly_ws_->d_lc_mid); cf(dfly_ws_->d_lc_feat);
    cf(dfly_ws_->d_conf_prob); cf(dfly_ws_->d_conf_out);
    cf(dfly_ws_->d_am_loc); cf(dfly_ws_->d_am_all);
    cf(dfly_ws_->d_lc_cta_am); cf(dfly_ws_->d_lc_bound); cf(dfly_ws_->d_draft_out);
    cf(dfly_ws_->i4_sc.d_x_i8); cf(dfly_ws_->i4_sc.d_x_sc); cf(dfly_ws_->i4_sc.d_x_sum);
    cf(dfly_ws_->d_meta);
    if (dfly_ws_->h_blk_ids)     { cudaFreeHost(dfly_ws_->h_blk_ids);     dfly_ws_->h_blk_ids = nullptr; }
    if (dfly_ws_->h_am_all)      { cudaFreeHost(dfly_ws_->h_am_all);      dfly_ws_->h_am_all = nullptr; }
    if (dfly_ws_->h_draft_out)   { cudaFreeHost(dfly_ws_->h_draft_out);   dfly_ws_->h_draft_out = nullptr; }
    if (dfly_ws_->h_conf)        { cudaFreeHost(dfly_ws_->h_conf);        dfly_ws_->h_conf = nullptr; }
    if (dfly_ws_->h_conf_out)    { cudaFreeHost(dfly_ws_->h_conf_out);    dfly_ws_->h_conf_out = nullptr; }
    if (dfly_ws_->h_full_logits) { cudaFreeHost(dfly_ws_->h_full_logits); dfly_ws_->h_full_logits = nullptr; }
    if (dfly_ws_->h_meta)        { cudaFreeHost(dfly_ws_->h_meta);        dfly_ws_->h_meta = nullptr; }
    delete dfly_ws_;
    dfly_ws_ = nullptr;
}

bool Hy41Engine::dfly2_propose(
    int32_t anchor_tok,
    const __nv_bfloat16* d_target_post_norm_hidden,
    int draft_k,
    float temperature, float top_p, uint64_t& rng_state,
    std::vector<int32_t>& out_draft_toks,
    std::vector<float>* out_draft_probs)
{
    if (!dfly_ws_ || !weights_.dfly.present) return false;
    draft_k = std::max(1, std::min(draft_k, kDflyMaxDraft));
    const int W = draft_k;
    const auto t0 = std::chrono::steady_clock::now();
    const DflyWeights& DF = weights_.dfly;

    const bool use_i4 = DF.eh_proj_i4.valid() && DF.layers[0].qkvl_i4.valid();
    const bool use_lc_split = use_i4 && DF.lc_gu_h_i4.valid() && DF.lc_gu_e_i4.valid() && DF.lc_dn_i4.valid() && (DF.lc_out_mx.valid() || DF.lc_out_i4.valid());

    const int anchor_pos = state_.seq_len + state_.mrope_delta;
    const DsaLayerState& dsa0 = state_.dsa[dsa_index_of_layer(kDflyTargetLayers[0])];
    const int ctx_len = dsa0.len;
    const bool use_sparse = (ctx_len > 0 && dsa0.last_topk_k > 0);
    const int ctx_k = use_sparse ? dsa0.last_topk_k : ctx_len;

    // 1. Update pinned block IDs + DFlyGraphMeta (24 bytes async H2D!)
    dfly_ws_->h_blk_ids[0] = anchor_tok;
    for (int i = 1; i < W; ++i) dfly_ws_->h_blk_ids[i] = kDflyMaskTokId;
    dfly_ws_->h_meta->anchor_pos = anchor_pos;
    dfly_ws_->h_meta->ctx_len    = ctx_len;
    dfly_ws_->h_meta->ctx_k      = ctx_k;
    dfly_ws_->h_meta->use_sparse = use_sparse ? 1 : 0;
    dfly_ws_->h_meta->total_k    = ctx_k + W;
    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_blk_ids, dfly_ws_->h_blk_ids, W * 4, cudaMemcpyHostToDevice, stream_));
    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_meta, dfly_ws_->h_meta, sizeof(kernels::DflyGraphMeta), cudaMemcpyHostToDevice, stream_));

    auto run_dfly_trunk = [&](bool graphed) {
        const int32_t* d_pos_p   = graphed ? &dfly_ws_->d_meta->anchor_pos : nullptr;
        const int32_t* d_ctx_k_p = graphed ? &dfly_ws_->d_meta->ctx_k      : nullptr;
        const int32_t* d_topk_p  = graphed ? &dfly_ws_->d_meta->total_k    : nullptr;

        kernels::launch_embed_rows(
            dfly_ws_->d_blk_ids, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
            dfly_ws_->d_h, W, kHidden, stream_);

        const int fuse_rows = (cfg_.dfly_fuse012 && DF.gate1 && DF.gate2) ? std::min(W, 3) : 1;
        for (int r = 0; r < fuse_rows; ++r) {
            HY41_CUDA_CHECK(cudaMemcpyAsync(
                dfly_ws_->d_anchor_rep + static_cast<size_t>(r) * kHidden,
                d_target_post_norm_hidden, kHidden * 2, cudaMemcpyDeviceToDevice, stream_));
        }
        kernels::launch_dfly_cat_norms(
            dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DF.enorm),
            dfly_ws_->d_anchor_rep, reinterpret_cast<const __nv_bfloat16*>(DF.hnorm),
            dfly_ws_->d_cat2, fuse_rows, kHidden, kRmsNormEps, stream_);
        if (use_i4) {
            kernels::launch_int4g32_linear(
                dfly_ws_->d_cat2, DF.eh_proj_i4, dfly_ws_->d_eh_out,
                dfly_ws_->i4_sc, fuse_rows, kHidden, 2 * kHidden, stream_);
        } else {
            kernels::launch_bf16_linear(
                dfly_ws_->d_cat2, reinterpret_cast<const __nv_bfloat16*>(DF.eh_proj_w), nullptr,
                dfly_ws_->d_eh_out, fuse_rows, kHidden, 2 * kHidden, cublas_, stream_);
        }
        kernels::launch_dfly_mtp_fuse(
            dfly_ws_->d_h, dfly_ws_->d_eh_out,
            reinterpret_cast<const __nv_bfloat16*>(DF.gate),
            reinterpret_cast<const __nv_bfloat16*>(DF.gate1),
            reinterpret_cast<const __nv_bfloat16*>(DF.gate2),
            W, kHidden, fuse_rows == 3, stream_);

        // 5 Dense MLA layers sharing target DSA caches [25, 29, 33, 37, 41]
        for (int li = 0; li < kDflyNumLayers; ++li) {
            const DflyLayerWeights& DL = DF.layers[li];
            const int tgt_layer = kDflyTargetLayers[li];
            const DsaLayerState& dsa = state_.dsa[dsa_index_of_layer(tgt_layer)];
            const int H_loc = DL.heads_loc;

            kernels::launch_rms_norm(
                dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DL.input_norm),
                dfly_ws_->d_normed, W, kHidden, kRmsNormEps, stream_);

            const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim;
            if (use_i4) {
                kernels::launch_int4g32_linear(
                    dfly_ws_->d_normed, DL.qkvl_i4, dfly_ws_->d_qkvl,
                    dfly_ws_->i4_sc, W, qkvl_n, kHidden, stream_);
            } else {
                kernels::launch_bf16_linear(
                    dfly_ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(DL.qkvl_w), nullptr,
                    dfly_ws_->d_qkvl, W, qkvl_n, kHidden, cublas_, stream_);
            }
            kernels::launch_split_qkvl_norm_rope(
                dfly_ws_->d_qkvl,
                reinterpret_cast<const __nv_bfloat16*>(DL.q_a_norm_w),
                reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_norm_w),
                d_inv_freq_dsa_,
                dfly_ws_->d_q_c, dfly_ws_->d_blk_kv, dfly_ws_->d_blk_pe, dfly_ws_->d_gate,
                W, H_loc, anchor_pos, kRmsNormEps, stream_, d_pos_p);
            if (use_i4) {
                kernels::launch_int4g32_linear(
                    dfly_ws_->d_q_c, DL.q_b_i4, dfly_ws_->d_q_b,
                    dfly_ws_->i4_sc, W, H_loc * kQkHeadDim, kQLoraRank, stream_);
            } else {
                kernels::launch_bf16_linear(
                    dfly_ws_->d_q_c, reinterpret_cast<const __nv_bfloat16*>(DL.q_b_w), nullptr,
                    dfly_ws_->d_q_b, W, H_loc * kQkHeadDim, kQLoraRank, cublas_, stream_);
            }
            kernels::launch_mla_q_absorb_rope_mxfp8(
                dfly_ws_->d_q_b, DL.w_uk_mx, reinterpret_cast<const __nv_bfloat16*>(DL.w_uk),
                d_inv_freq_dsa_, dfly_ws_->d_q_abs, dfly_ws_->d_q_pe,
                W, H_loc, anchor_pos, cublas_, nullptr, nullptr, stream_, d_pos_p);

            if (graphed) {
                kernels::launch_dfly_gather_kv_and_ids_meta(
                    dsa.d_c_kv, dsa.d_k_pe, dsa.d_last_topk_row,
                    dfly_ws_->d_blk_kv, dfly_ws_->d_blk_pe,
                    dfly_ws_->d_all_kv, dfly_ws_->d_all_pe, dfly_ws_->d_dfly_ids,
                    dfly_ws_->d_meta, W, stream_);
            } else {
                kernels::launch_dfly_gather_kv_and_ids(
                    dsa.d_c_kv, dsa.d_k_pe, use_sparse ? dsa.d_last_topk_row : nullptr,
                    dfly_ws_->d_blk_kv, dfly_ws_->d_blk_pe,
                    dfly_ws_->d_all_kv, dfly_ws_->d_all_pe, dfly_ws_->d_dfly_ids,
                    ctx_len, ctx_k, W, use_sparse, stream_);
            }

            kernels::launch_absorbed_flash_mla(
                dfly_ws_->d_q_abs, dfly_ws_->d_q_pe,
                dfly_ws_->d_all_kv, dfly_ws_->d_all_pe,
                reinterpret_cast<const __nv_bfloat16*>(DL.sinks),
                dfly_ws_->d_dfly_ids, dfly_ws_->d_out_lat, dfly_ws_->d_mla_split,
                W, H_loc, ctx_k, ctx_k + W, 0, 0, kMlaSoftmaxScale, stream_, d_ctx_k_p, d_topk_p);

            kernels::launch_mla_v_unembed_gate_mxfp8(
                dfly_ws_->d_out_lat, DL.w_uv_mx, reinterpret_cast<const __nv_bfloat16*>(DL.w_uv), dfly_ws_->d_gate,
                dfly_ws_->d_attn_out, W, H_loc, cublas_, nullptr, nullptr, stream_);
            if (use_i4) {
                kernels::launch_int4g32_linear(
                    dfly_ws_->d_attn_out, DL.o_proj_i4, dfly_ws_->d_branch_loc,
                    dfly_ws_->i4_sc, W, kHidden, H_loc * kVHeadDim, stream_);
            } else {
                kernels::launch_bf16_linear(
                    dfly_ws_->d_attn_out, reinterpret_cast<const __nv_bfloat16*>(DL.o_proj_w), nullptr,
                    dfly_ws_->d_branch_loc, W, kHidden, H_loc * kVHeadDim, cublas_, stream_);
            }

            comm_.allreduce_post_norm_bf16(
                dfly_ws_->d_branch_loc, nullptr,
                reinterpret_cast<const __nv_bfloat16*>(DL.post_proj_norm),
                dfly_ws_->d_branch, W, kHidden, kRmsNormEps, stream_);
            kernels::launch_add_bf16(dfly_ws_->d_h, dfly_ws_->d_branch, dfly_ws_->d_h, static_cast<size_t>(W) * kHidden, stream_);

            kernels::launch_rms_norm(
                dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DL.post_attn_norm),
                dfly_ws_->d_normed, W, kHidden, kRmsNormEps, stream_);
            if (use_i4) {
                kernels::launch_int4g32_linear(
                    dfly_ws_->d_normed, DL.mlp_gu_i4, dfly_ws_->d_mlp_gu,
                    dfly_ws_->i4_sc, W, 2 * DL.inter_loc, kHidden, stream_);
                kernels::launch_swiglu_fused(dfly_ws_->d_mlp_gu, dfly_ws_->d_mlp_mid, W, DL.inter_loc, stream_);
                kernels::launch_int4g32_linear(
                    dfly_ws_->d_mlp_mid, DL.mlp_dn_i4, dfly_ws_->d_branch,
                    dfly_ws_->i4_sc, W, kHidden, DL.inter_loc, stream_);
            } else {
                kernels::launch_bf16_linear(
                    dfly_ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(DL.mlp_gu_w), nullptr,
                    dfly_ws_->d_mlp_gu, W, 2 * DL.inter_loc, kHidden, cublas_, stream_);
                kernels::launch_swiglu_fused(dfly_ws_->d_mlp_gu, dfly_ws_->d_mlp_mid, W, DL.inter_loc, stream_);
                kernels::launch_bf16_linear(
                    dfly_ws_->d_mlp_mid, reinterpret_cast<const __nv_bfloat16*>(DL.mlp_dn_w), nullptr,
                    dfly_ws_->d_branch, W, kHidden, DL.inter_loc, cublas_, stream_);
            }
            comm_.allreduce_bf16_inplace(dfly_ws_->d_branch, static_cast<size_t>(W) * kHidden, stream_);
            kernels::launch_add_bf16(dfly_ws_->d_h, dfly_ws_->d_branch, dfly_ws_->d_h, static_cast<size_t>(W) * kHidden, stream_);
        }

        // Final RMSNorm over slots [0..W-1]
        kernels::launch_rms_norm(
            dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DF.final_norm),
            dfly_ws_->d_h, W, kHidden, kRmsNormEps, stream_);

        // 1-SHOT BATCHED Draft LM Head across ALL W slots:
        // If dedicated INT4-g32 draft lm_head is enabled (2x less DRAM than INT8!), prefer it;
        // else Certified INT4 / INT8 / BF16! (100% 0-ULP target-verified either way!)
        if (use_i4 && DF.lm_head_i4.valid()) {
            kernels::launch_int4g32_linear_f32_out(
                dfly_ws_->d_h, DF.lm_head_i4, dfly_ws_->d_base_logits,
                dfly_ws_->i4_sc, W, weights_.vocab_loc(), kHidden, stream_);
        } else if (weights_.cert_lm_head_i4.valid()) {
            kernels::launch_cert_i4_lm_head_logits(
                dfly_ws_->d_h, weights_.cert_lm_head_i4, dfly_ws_->d_base_logits,
                dfly_ws_->i4_sc, W, weights_.vocab_loc(), stream_);
        } else if (weights_.cert_lm_head.valid()) {
            kernels::launch_cert_i8_lm_head_logits(
                dfly_ws_->d_h, weights_.cert_lm_head, dfly_ws_->d_base_logits,
                dfly_ws_->i4_sc, W, weights_.vocab_loc(), stream_);
        } else {
            kernels::launch_bf16_linear_f32_out(
                dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                dfly_ws_->d_base_logits, W, weights_.vocab_loc(), kHidden, cublas_, stream_);
        }

        // Precompute Logit-Correction H-half ONCE for ALL W slots (2.65 MB vs 75.5 MB x 7 = 28x less!)
        if (use_lc_split) {
            kernels::launch_rms_norm(
                dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DF.lc_hidden_norm),
                dfly_ws_->d_lc_h_normed, W, kHidden, kRmsNormEps, stream_);
            kernels::launch_int4g32_linear(
                dfly_ws_->d_lc_h_normed, DF.lc_gu_h_i4, dfly_ws_->d_lc_h_part,
                dfly_ws_->i4_sc, W, 2 * DF.lc_inter_loc, kHidden, stream_);
        }
    };

    const bool greedy = (temperature <= 1e-6f);
    const bool has_lc = use_lc_split || (DF.lc_gu_w && DF.lc_dn_w && DF.lc_out_w);
    static const bool env_prune = []() {
        const char* e = std::getenv("HY41_DFLY_PRUNE");
        return !(e && std::atoi(e) == 0);
    }();
    static const bool env_mono = []() {
        const char* e = std::getenv("HY41_DFLY_MONO");
        return !(e && std::atoi(e) == 0);
    }();
    const bool use_pruned_lc = env_prune && has_lc && (DF.lc_out_row_l2 != nullptr) &&
                               (DF.lc_out_mx.valid() || (!use_lc_split && DF.lc_out_w != nullptr));

    auto get_cum_stop = [&]() -> float {
        if (cfg_.dfly_conf_stop <= 0.0f) return 0.0f;
        if (const char* e = std::getenv("HY41_DFLY_CUM_STOP")) {
            return std::max(0.0f, std::strtof(e, nullptr));
        }
        return (cfg_.world_size == 1) ? 0.38f : 0.30f;
    };
    const float conf_stop = cfg_.dfly_conf_stop;
    const float cum_stop  = get_cum_stop();

    auto run_lc_feat = [&](int step, const __nv_bfloat16* h_slot, const int32_t* d_tok_in) {
        kernels::launch_embed_rows(
            d_tok_in, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
            dfly_ws_->d_prev_emb, 1, kHidden, stream_);
        if (use_lc_split) {
            kernels::launch_rms_norm(
                dfly_ws_->d_prev_emb, reinterpret_cast<const __nv_bfloat16*>(DF.lc_embed_norm),
                dfly_ws_->d_prev_emb_n, 1, kHidden, kRmsNormEps, stream_);
            const __nv_bfloat16* h_part_step = dfly_ws_->d_lc_h_part + static_cast<size_t>(step) * (2 * DF.lc_inter_loc);
            kernels::launch_int4g32_lc_add_swiglu(
                dfly_ws_->d_prev_emb_n, DF.lc_gu_e_i4, h_part_step,
                dfly_ws_->d_lc_gu, dfly_ws_->d_lc_mid, dfly_ws_->i4_sc,
                DF.lc_inter_loc, kHidden, stream_);
            kernels::launch_int4g32_linear(
                dfly_ws_->d_lc_mid, DF.lc_dn_i4, dfly_ws_->d_lc_feat,
                dfly_ws_->i4_sc, 1, kDflyLcRank, DF.lc_inter_loc, stream_);
            if (cfg_.world_size > 1) {
                comm_.allreduce_bf16_inplace(dfly_ws_->d_lc_feat, kDflyLcRank, stream_);
            }
        } else {
            kernels::launch_dfly_cat_norms(
                h_slot, reinterpret_cast<const __nv_bfloat16*>(DF.lc_hidden_norm),
                dfly_ws_->d_prev_emb, reinterpret_cast<const __nv_bfloat16*>(DF.lc_embed_norm),
                dfly_ws_->d_cat2, 1, kHidden, kRmsNormEps, stream_);
            kernels::launch_bf16_linear(
                dfly_ws_->d_cat2, reinterpret_cast<const __nv_bfloat16*>(DF.lc_gu_w), nullptr,
                dfly_ws_->d_lc_gu, 1, 2 * kDflyLcInter, 2 * kHidden, cublas_, stream_);
            kernels::launch_swiglu_fused(dfly_ws_->d_lc_gu, dfly_ws_->d_lc_mid, 1, kDflyLcInter, stream_);
            kernels::launch_bf16_linear(
                dfly_ws_->d_lc_mid, reinterpret_cast<const __nv_bfloat16*>(DF.lc_dn_w), nullptr,
                dfly_ws_->d_lc_feat, 1, kDflyLcRank, kDflyLcInter, cublas_, stream_);
        }
    };

    auto run_greedy_lc_argmax_step = [&](int step, float* d_conf_dst) {
        const __nv_bfloat16* h_slot = dfly_ws_->d_h + static_cast<size_t>(step) * kHidden;
        float* slot_logits = dfly_ws_->d_base_logits + static_cast<size_t>(step) * weights_.vocab_loc();
        if (has_lc) {
            run_lc_feat(step, h_slot, (step == 0) ? dfly_ws_->d_blk_ids : dfly_ws_->d_prev_tok);
            if (d_conf_dst && DF.conf_w && DF.conf_b) {
                kernels::launch_dfly_confidence_scalar(
                    h_slot, dfly_ws_->d_lc_feat,
                    reinterpret_cast<const __nv_bfloat16*>(DF.conf_w),
                    reinterpret_cast<const __nv_bfloat16*>(DF.conf_b),
                    d_conf_dst, stream_);
            }
            if (use_pruned_lc) {
                if (DF.lc_out_mx.valid()) {
                    kernels::launch_dfly_lc_pruned_argmax_mxfp8(
                        dfly_ws_->d_lc_feat, DF.lc_out_mx, DF.lc_out_row_l2, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        dfly_ws_->d_am_loc, dfly_ws_->d_lc_cta_am, dfly_ws_->d_lc_bound,
                        weights_.vocab_loc(), weights_.vocab_off(), stream_);
                } else {
                    kernels::launch_dfly_lc_pruned_argmax_bf16(
                        dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                        DF.lc_out_row_l2, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        dfly_ws_->d_am_loc, dfly_ws_->d_lc_cta_am, dfly_ws_->d_lc_bound,
                        weights_.vocab_loc(), weights_.vocab_off(), stream_);
                }
            } else {
                if (DF.lc_out_mx.valid()) {
                    kernels::launch_mxfp8_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, DF.lc_out_mx, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        weights_.vocab_loc(), kDflyLcRank, stream_);
                } else if (use_lc_split && DF.lc_out_i4.valid()) {
                    kernels::launch_int4g32_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, DF.lc_out_i4, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        dfly_ws_->i4_sc, weights_.vocab_loc(), kDflyLcRank, stream_);
                } else {
                    kernels::launch_bf16_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                        slot_logits, reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        weights_.vocab_loc(), kDflyLcRank, stream_);
                }
                kernels::launch_local_argmax_f32(
                    slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
            }
        } else {
            kernels::launch_local_argmax_f32(
                slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
        }
        if (cfg_.world_size > 1) {
            comm_.ring_allgather_raw(dfly_ws_->d_am_loc, dfly_ws_->d_am_all, sizeof(kernels::ArgmaxPair), stream_);
            kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_all, cfg_.world_size, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
        } else {
            kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_loc, 1, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
        }
    };

    // 2. Execute DFly2.1 via 1-Shot Distributed CUDA Graph!
    //    Greedy mode captures Trunk + ALL W pruned LC + Confidence + Argmax + D2H in ONE monolithic graph (1 sync total!).
    //    Sampling mode captures the 5-layer Trunk graph and runs pinned D2H sampling per step.
    const bool use_dfly_graph = cfg_.enable_graphs && (d_target_post_norm_hidden == d_last_post_norm_);
    const bool want_full_lc_graph = use_dfly_graph && greedy && env_mono;
    out_draft_toks.clear();
    if (out_draft_probs) out_draft_probs->clear();

    if (use_dfly_graph) {
        if (want_full_lc_graph) {
            HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_prev_tok, dfly_ws_->h_blk_ids, 4, cudaMemcpyHostToDevice, stream_));
        }
        DflyWorkspace::TrunkGraph* tg = nullptr;
        for (auto& g : dfly_ws_->trunk_graphs) {
            if (g.W == W && g.use_i4 == use_i4 && g.full_lc == want_full_lc_graph) { tg = &g; break; }
        }
        if (!tg) {
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (cfg_.world_size > 1) {
                comm_.ring_wait_idle();
                comm_.set_next_slot(0);
            }
            comm_.reset_capture_ring_ops();
            HY41_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
            run_dfly_trunk(true);
            if (want_full_lc_graph) {
                const bool do_conf = has_lc && DF.conf_w && DF.conf_b;
                for (int step = 0; step < W; ++step) {
                    run_greedy_lc_argmax_step(step, do_conf ? (dfly_ws_->d_conf_out + step) : nullptr);
                }
                HY41_CUDA_CHECK(cudaMemcpyAsync(
                    dfly_ws_->h_draft_out, dfly_ws_->d_draft_out,
                    static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                if (do_conf) {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(
                        dfly_ws_->h_conf_out, dfly_ws_->d_conf_out,
                        static_cast<size_t>(W) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                }
            }
            cudaGraph_t g = nullptr;
            HY41_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            DflyWorkspace::TrunkGraph nt{};
            nt.W = W;
            nt.use_i4 = use_i4;
            nt.full_lc = want_full_lc_graph;
            nt.ring_ops = comm_.take_capture_ring_ops();
            HY41_CUDA_CHECK(cudaGraphInstantiate(&nt.exec, g, nullptr, nullptr, 0));
            cudaGraphDestroy(g);
            dfly_ws_->trunk_graphs.push_back(nt);
            tg = &dfly_ws_->trunk_graphs.back();
        }
        HY41_CUDA_CHECK(cudaGraphLaunch(tg->exec, stream_));
        if (cfg_.world_size > 1) {
            comm_.ring_note_submitted(tg->ring_ops);
            comm_.set_next_slot(static_cast<int>(tg->ring_ops & 3ULL));
        }
        if (want_full_lc_graph) {
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            int out_len = W;
            if (has_lc && conf_stop > 0.0f && DF.conf_w && DF.conf_b) {
                float cum_prob = 1.0f;
                for (int step = 0; step < W; ++step) {
                    const float p_step = dfly_ws_->h_conf_out[step];
                    cum_prob *= p_step;
                    if (step > 0 && (p_step < conf_stop || (cum_stop > 0.0f && cum_prob < cum_stop))) {
                        out_len = step;
                        break;
                    }
                }
            }
            out_draft_toks.assign(dfly_ws_->h_draft_out, dfly_ws_->h_draft_out + out_len);
            if (cfg_.profile_layers && cfg_.rank == 0) {
                prof_.dfly_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return true;
        }
    } else {
        run_dfly_trunk(false);
    }

    // 3. Sequential Rank-128 Logit Correction + Confidence Head + Token Selection (non-monolithic greedy OR temperature > 0)
    if (greedy) {
        float cum_prob = 1.0f;
        HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_prev_tok, dfly_ws_->h_blk_ids, 4, cudaMemcpyHostToDevice, stream_));
        int out_len = 0;
        for (int step = 0; step < draft_k; ++step) {
            const __nv_bfloat16* h_slot = dfly_ws_->d_h + static_cast<size_t>(step) * kHidden;
            float* slot_logits = dfly_ws_->d_base_logits + static_cast<size_t>(step) * weights_.vocab_loc();

            if (has_lc) {
                run_lc_feat(step, h_slot, (step == 0) ? dfly_ws_->d_blk_ids : dfly_ws_->d_prev_tok);

                if (conf_stop > 0.0f && DF.conf_w && DF.conf_b && (step > 0 || cum_stop > 0.0f)) {
                    kernels::launch_dfly_confidence_scalar(
                        h_slot, dfly_ws_->d_lc_feat,
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_w),
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_b),
                        dfly_ws_->d_conf_prob, stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_conf, dfly_ws_->d_conf_prob, 4, cudaMemcpyDeviceToHost, stream_));
                    HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    const float p_step = dfly_ws_->h_conf[0];
                    cum_prob *= p_step;
                    if (step > 0 && (p_step < conf_stop || (cum_stop > 0.0f && cum_prob < cum_stop))) break;
                }

                if (use_pruned_lc) {
                    if (DF.lc_out_mx.valid()) {
                        kernels::launch_dfly_lc_pruned_argmax_mxfp8(
                            dfly_ws_->d_lc_feat, DF.lc_out_mx, DF.lc_out_row_l2, slot_logits,
                            reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                            dfly_ws_->d_am_loc, dfly_ws_->d_lc_cta_am, dfly_ws_->d_lc_bound,
                            weights_.vocab_loc(), weights_.vocab_off(), stream_);
                    } else {
                        kernels::launch_dfly_lc_pruned_argmax_bf16(
                            dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                            DF.lc_out_row_l2, slot_logits,
                            reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                            dfly_ws_->d_am_loc, dfly_ws_->d_lc_cta_am, dfly_ws_->d_lc_bound,
                            weights_.vocab_loc(), weights_.vocab_off(), stream_);
                    }
                } else {
                    if (DF.lc_out_mx.valid()) {
                        kernels::launch_mxfp8_gemv_f32_accum(
                            dfly_ws_->d_lc_feat, DF.lc_out_mx, slot_logits,
                            reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                            weights_.vocab_loc(), kDflyLcRank, stream_);
                    } else if (use_lc_split && DF.lc_out_i4.valid()) {
                        kernels::launch_int4g32_gemv_f32_accum(
                            dfly_ws_->d_lc_feat, DF.lc_out_i4, slot_logits,
                            reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                            dfly_ws_->i4_sc, weights_.vocab_loc(), kDflyLcRank, stream_);
                    } else {
                        kernels::launch_bf16_gemv_f32_accum(
                            dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                            slot_logits, reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                            weights_.vocab_loc(), kDflyLcRank, stream_);
                    }
                    kernels::launch_local_argmax_f32(
                        slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
                }
            } else {
                kernels::launch_local_argmax_f32(
                    slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
            }
            if (cfg_.world_size > 1) {
                comm_.ring_allgather_raw(dfly_ws_->d_am_loc, dfly_ws_->d_am_all, sizeof(kernels::ArgmaxPair), stream_);
                kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_all, cfg_.world_size, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
            } else {
                kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_loc, 1, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
            }
            ++out_len;
        }
        if (out_len > 0) {
            HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_draft_out, dfly_ws_->d_draft_out, static_cast<size_t>(out_len) * 4, cudaMemcpyDeviceToHost, stream_));
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            out_draft_toks.assign(dfly_ws_->h_draft_out, dfly_ws_->h_draft_out + out_len);
        }
    } else {
        float cum_prob = 1.0f;
        if (out_draft_probs) out_draft_probs->reserve(static_cast<size_t>(draft_k) * kVocab);
        SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = top_p;

        int32_t prev_tok = anchor_tok;
        for (int step = 0; step < draft_k; ++step) {
            const __nv_bfloat16* h_slot = dfly_ws_->d_h + static_cast<size_t>(step) * kHidden;
            float* slot_logits = dfly_ws_->d_base_logits + static_cast<size_t>(step) * weights_.vocab_loc();

            if (has_lc) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_prev_tok, &prev_tok, 4, cudaMemcpyHostToDevice, stream_));
                run_lc_feat(step, h_slot, dfly_ws_->d_prev_tok);

                if (conf_stop > 0.0f && DF.conf_w && DF.conf_b && (step > 0 || cum_stop > 0.0f)) {
                    kernels::launch_dfly_confidence_scalar(
                        h_slot, dfly_ws_->d_lc_feat,
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_w),
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_b),
                        dfly_ws_->d_conf_prob, stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_conf, dfly_ws_->d_conf_prob, 4, cudaMemcpyDeviceToHost, stream_));
                    HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    const float p_step = dfly_ws_->h_conf[0];
                    cum_prob *= p_step;
                    if (step > 0 && (p_step < conf_stop || (cum_stop > 0.0f && cum_prob < cum_stop))) break;
                }

                if (DF.lc_out_mx.valid()) {
                    kernels::launch_mxfp8_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, DF.lc_out_mx, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        weights_.vocab_loc(), kDflyLcRank, stream_);
                } else if (use_lc_split && DF.lc_out_i4.valid()) {
                    kernels::launch_int4g32_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, DF.lc_out_i4, slot_logits,
                        reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        dfly_ws_->i4_sc, weights_.vocab_loc(), kDflyLcRank, stream_);
                } else {
                    kernels::launch_bf16_gemv_f32_accum(
                        dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                        slot_logits, reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                        weights_.vocab_loc(), kDflyLcRank, stream_);
                }
            }

            int32_t chosen = 0;
            if (cfg_.world_size > 1) {
                comm_.ring_allgather_raw(slot_logits, dfly_ws_->d_full_logits, static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
                HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_full_logits, dfly_ws_->d_full_logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            } else {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_full_logits, slot_logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
            float* probs = nullptr;
            if (out_draft_probs) {
                out_draft_probs->resize(static_cast<size_t>(step + 1) * kVocab);
                probs = out_draft_probs->data() + static_cast<size_t>(step) * kVocab;
            }
            sample_token_from_logits(dfly_ws_->h_full_logits, kVocab, sp, rng_state, chosen, probs);

            out_draft_toks.push_back(chosen);
            prev_tok = chosen;
        }
    }

    if (cfg_.profile_layers && cfg_.rank == 0) {
        prof_.dfly_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

} // namespace hy41
