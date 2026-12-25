// ============================================================================
// hy41_dfly2.cu — Inline Zero-KV DFly2.1 Speculative Drafter for Hy4.1-flash
//
// Features:
//  - Zero extra KV cache: shares target DSA layers [25, 29, 33, 37, 41]
//    latent (c_kv, k_pe) AND last_topk_row sparse indices -> O(2048) cost to 1M ctx!
//  - MTP Fusion (fuse012: gate + gate1 + gate2)
//  - 5 dense head-sharded MLA layers (32H/TP, inter=9216/TP, 10 tiny AllReduces!)
//  - 1-SHOT BATCHED `lm_head` across all `draft_k` slots (reads 742 MiB / TP ONCE!)
//  - Sequential rank-128 `logit_correction` (only 30 MiB / TP `out_proj` per step!)
//    with `slot_scale[0..6]` + `confidence_head` (`[1, 3200]` + bias) adaptive early exit!
//  - Distributed TP=2 / TP=4 vocab-sharded argmax & exact full-vocab sampling!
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
    float*         d_mla_split   = nullptr; // [8 * H_loc * 4 * 514]

    // MLP
    __nv_bfloat16* d_mlp_gu      = nullptr; // [8, 2 * inter_loc]
    __nv_bfloat16* d_mlp_mid     = nullptr; // [8, inter_loc]

    // Batched base_logits [7, vocab_loc] + Logit Correction + Confidence Head
    float*         d_base_logits = nullptr; // [7, vocab_loc]
    float*         d_full_logits = nullptr; // [kVocab]
    int32_t*       d_prev_tok    = nullptr; // [1]
    __nv_bfloat16* d_prev_emb    = nullptr; // [1, 3072]
    __nv_bfloat16* d_lc_gu       = nullptr; // [1, 2 * 3072]
    __nv_bfloat16* d_lc_mid      = nullptr; // [1, 3072]
    __nv_bfloat16* d_lc_feat     = nullptr; // [1, 128]
    float*         d_conf_prob   = nullptr; // [1]
    kernels::ArgmaxPair* d_am_loc = nullptr; // [1]
    kernels::ArgmaxPair* d_am_all = nullptr; // [4]
    kernels::ArgmaxPair* h_am_all = nullptr; // pinned [4]
    int32_t*             d_draft_out = nullptr; // [8] GPU-side draft token output (ZERO inter-step host syncs!)
    int32_t*             h_draft_out = nullptr; // pinned [8]
    float*               h_conf   = nullptr; // pinned [1]
};

bool Hy41Engine::dfly2_init(std::string* err) {
    dfly2_destroy();
    dfly_ws_ = new DflyWorkspace();
    const int H_loc = kDflyHeads / cfg_.world_size;
    const int inter_loc = kDflyInter / cfg_.world_size;
    const int max_kv = kIdxCandidateTopK + kDflyBlockSize;

    auto alloc = [](auto*& p, size_t cnt) { HY41_CUDA_CHECK(cudaMalloc(&p, cnt * sizeof(*p))); };
    alloc(dfly_ws_->d_blk_ids, kDflyBlockSize);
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
    alloc(dfly_ws_->d_lc_gu, 2 * kDflyLcInter);
    alloc(dfly_ws_->d_lc_mid, kDflyLcInter);
    alloc(dfly_ws_->d_lc_feat, kDflyLcRank);
    alloc(dfly_ws_->d_conf_prob, 1);
    alloc(dfly_ws_->d_am_loc, 1);
    alloc(dfly_ws_->d_am_all, 4);
    alloc(dfly_ws_->d_draft_out, kDflyBlockSize);
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_am_all, 4 * sizeof(kernels::ArgmaxPair), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_draft_out, kDflyBlockSize * sizeof(int32_t), cudaHostAllocDefault));
    HY41_CUDA_CHECK(cudaHostAlloc(&dfly_ws_->h_conf, sizeof(float), cudaHostAllocDefault));
    (void)err;
    return true;
}

void Hy41Engine::dfly2_destroy() {
    if (!dfly_ws_) return;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(dfly_ws_->d_blk_ids); cf(dfly_ws_->d_h); cf(dfly_ws_->d_normed);
    cf(dfly_ws_->d_cat2); cf(dfly_ws_->d_anchor_rep); cf(dfly_ws_->d_eh_out);
    cf(dfly_ws_->d_qkvl); cf(dfly_ws_->d_q_c); cf(dfly_ws_->d_blk_kv); cf(dfly_ws_->d_blk_pe);
    cf(dfly_ws_->d_gate); cf(dfly_ws_->d_q_b); cf(dfly_ws_->d_q_abs); cf(dfly_ws_->d_q_pe);
    cf(dfly_ws_->d_all_kv); cf(dfly_ws_->d_all_pe); cf(dfly_ws_->d_dfly_ids);
    cf(dfly_ws_->d_out_lat); cf(dfly_ws_->d_attn_out); cf(dfly_ws_->d_branch); cf(dfly_ws_->d_branch_loc);
    cf(dfly_ws_->d_mla_split); cf(dfly_ws_->d_mlp_gu); cf(dfly_ws_->d_mlp_mid);
    cf(dfly_ws_->d_base_logits); cf(dfly_ws_->d_full_logits); cf(dfly_ws_->d_prev_tok);
    cf(dfly_ws_->d_prev_emb); cf(dfly_ws_->d_lc_gu); cf(dfly_ws_->d_lc_mid); cf(dfly_ws_->d_lc_feat);
    cf(dfly_ws_->d_conf_prob); cf(dfly_ws_->d_am_loc); cf(dfly_ws_->d_am_all); cf(dfly_ws_->d_draft_out);
    if (dfly_ws_->h_am_all) { cudaFreeHost(dfly_ws_->h_am_all); dfly_ws_->h_am_all = nullptr; }
    if (dfly_ws_->h_draft_out) { cudaFreeHost(dfly_ws_->h_draft_out); dfly_ws_->h_draft_out = nullptr; }
    if (dfly_ws_->h_conf) { cudaFreeHost(dfly_ws_->h_conf); dfly_ws_->h_conf = nullptr; }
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
    // dfly_sample_from_anchor=True + dfly_attn_causal=True:
    //   blk = [anchor, mask_1, ..., mask_{K-1}] (W = draft_k slots, 0..K-1 predict draft[0..K-1]!)
    //   Dropping unused slot K saves 12.5% DFly2.1 compute with 0-ULP identical outputs!
    const int W = draft_k;
    const auto t0 = std::chrono::steady_clock::now();
    const DflyWeights& DF = weights_.dfly;

    // 1. Build block_ids = [anchor, mask, ..., mask] & embed
    int32_t blk_ids[kDflyBlockSize];
    blk_ids[0] = anchor_tok;
    for (int i = 1; i < W; ++i) blk_ids[i] = kDflyMaskTokId;
    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_blk_ids, blk_ids, W * 4, cudaMemcpyHostToDevice, stream_));
    kernels::launch_embed_rows(
        dfly_ws_->d_blk_ids, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
        dfly_ws_->d_h, W, kHidden, stream_);

    // 2. MTP Fusion (fuse012: slots 0, 1, 2 fuse anchor target_post_norm_hidden via gate, gate1, gate2)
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
    kernels::launch_bf16_linear(
        dfly_ws_->d_cat2, reinterpret_cast<const __nv_bfloat16*>(DF.eh_proj_w), nullptr,
        dfly_ws_->d_eh_out, fuse_rows, kHidden, 2 * kHidden, cublas_, stream_);
    kernels::launch_dfly_mtp_fuse(
        dfly_ws_->d_h, dfly_ws_->d_eh_out,
        reinterpret_cast<const __nv_bfloat16*>(DF.gate),
        reinterpret_cast<const __nv_bfloat16*>(DF.gate1),
        reinterpret_cast<const __nv_bfloat16*>(DF.gate2),
        W, kHidden, fuse_rows == 3, stream_);

    // 3. Run 5 DFly2.1 layers in parallel, sharing target DSA caches [25, 29, 33, 37, 41] (0 extra KV!)
    const int anchor_pos = state_.seq_len;
    for (int li = 0; li < kDflyNumLayers; ++li) {
        const DflyLayerWeights& DL = DF.layers[li];
        const int tgt_layer = kDflyTargetLayers[li];
        const int dsa_i = dsa_index_of_layer(tgt_layer);
        const DsaLayerState& dsa = state_.dsa[dsa_i];
        const int H_loc = DL.heads_loc;

        kernels::launch_rms_norm(
            dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DL.input_norm),
            dfly_ws_->d_normed, W, kHidden, kRmsNormEps, stream_);

        const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim;
        kernels::launch_bf16_linear(
            dfly_ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(DL.qkvl_w), nullptr,
            dfly_ws_->d_qkvl, W, qkvl_n, kHidden, cublas_, stream_);
        kernels::launch_split_qkvl_norm_rope(
            dfly_ws_->d_qkvl,
            reinterpret_cast<const __nv_bfloat16*>(DL.q_a_norm_w),
            reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_norm_w),
            d_inv_freq_dsa_,
            dfly_ws_->d_q_c, dfly_ws_->d_blk_kv, dfly_ws_->d_blk_pe, dfly_ws_->d_gate,
            W, H_loc, anchor_pos, kRmsNormEps, stream_);
        kernels::launch_bf16_linear(
            dfly_ws_->d_q_c, reinterpret_cast<const __nv_bfloat16*>(DL.q_b_w), nullptr,
            dfly_ws_->d_q_b, W, H_loc * kQkHeadDim, kQLoraRank, cublas_, stream_);
        kernels::launch_mla_q_absorb_rope(
            dfly_ws_->d_q_b, reinterpret_cast<const __nv_bfloat16*>(DL.w_uk),
            d_inv_freq_dsa_, dfly_ws_->d_q_abs, dfly_ws_->d_q_pe,
            W, H_loc, anchor_pos, cublas_, nullptr, nullptr, stream_);

        const int ctx_len = dsa.len;
        const bool use_sparse = (ctx_len > 0 && dsa.last_topk_k > 0);
        const int ctx_k = use_sparse ? dsa.last_topk_k : ctx_len;

        // Compact [selected_ctx_kv, blk_kv] + causal index table (O(2048) even at 1M context!)
        kernels::launch_dfly_gather_kv_and_ids(
            dsa.d_c_kv, dsa.d_k_pe, use_sparse ? dsa.d_last_topk_row : nullptr,
            dfly_ws_->d_blk_kv, dfly_ws_->d_blk_pe,
            dfly_ws_->d_all_kv, dfly_ws_->d_all_pe, dfly_ws_->d_dfly_ids,
            ctx_len, ctx_k, W, use_sparse, stream_);

        kernels::launch_absorbed_flash_mla(
            dfly_ws_->d_q_abs, dfly_ws_->d_q_pe,
            dfly_ws_->d_all_kv, dfly_ws_->d_all_pe,
            reinterpret_cast<const __nv_bfloat16*>(DL.sinks),
            dfly_ws_->d_dfly_ids, dfly_ws_->d_out_lat, dfly_ws_->d_mla_split,
            W, H_loc, ctx_k, ctx_k + W, 0, 0, kMlaSoftmaxScale, stream_);

        kernels::launch_mla_v_unembed_gate(
            dfly_ws_->d_out_lat, reinterpret_cast<const __nv_bfloat16*>(DL.w_uv), dfly_ws_->d_gate,
            dfly_ws_->d_attn_out, W, H_loc, cublas_, nullptr, nullptr, stream_);
        kernels::launch_bf16_linear(
            dfly_ws_->d_attn_out, reinterpret_cast<const __nv_bfloat16*>(DL.o_proj_w), nullptr,
            dfly_ws_->d_branch_loc, W, kHidden, H_loc * kVHeadDim, cublas_, stream_);

        // Attention AllReduce + post_proj_norm + residual add
        comm_.allreduce_post_norm_bf16(
            dfly_ws_->d_branch_loc, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(DL.post_proj_norm),
            dfly_ws_->d_branch, W, kHidden, kRmsNormEps, stream_);
        kernels::launch_add_bf16(dfly_ws_->d_h, dfly_ws_->d_branch, dfly_ws_->d_h, static_cast<size_t>(W) * kHidden, stream_);

        // Dense SwiGLU MLP (no post-MLP norm in DFly2.1)
        kernels::launch_rms_norm(
            dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DL.post_attn_norm),
            dfly_ws_->d_normed, W, kHidden, kRmsNormEps, stream_);
        kernels::launch_bf16_linear(
            dfly_ws_->d_normed, reinterpret_cast<const __nv_bfloat16*>(DL.mlp_gu_w), nullptr,
            dfly_ws_->d_mlp_gu, W, 2 * DL.inter_loc, kHidden, cublas_, stream_);
        kernels::launch_swiglu_fused(dfly_ws_->d_mlp_gu, dfly_ws_->d_mlp_mid, W, DL.inter_loc, stream_);
        kernels::launch_bf16_linear(
            dfly_ws_->d_mlp_mid, reinterpret_cast<const __nv_bfloat16*>(DL.mlp_dn_w), nullptr,
            dfly_ws_->d_branch, W, kHidden, DL.inter_loc, cublas_, stream_);
        comm_.allreduce_bf16_inplace(dfly_ws_->d_branch, static_cast<size_t>(W) * kHidden, stream_);
        kernels::launch_add_bf16(dfly_ws_->d_h, dfly_ws_->d_branch, dfly_ws_->d_h, static_cast<size_t>(W) * kHidden, stream_);
    }

    // 4. Final RMSNorm over slots [0..W-1]
    kernels::launch_rms_norm(
        dfly_ws_->d_h, reinterpret_cast<const __nv_bfloat16*>(DF.final_norm),
        dfly_ws_->d_h, W, kHidden, kRmsNormEps, stream_);

    // 5. 1-SHOT BATCHED `lm_head` across ALL `draft_k` slots [0..draft_k-1] ONCE!!
    //    (Reads 742 MiB / TP lm_head weight ONLY ONCE instead of 7x!)
    kernels::launch_bf16_linear_f32_out(
        dfly_ws_->d_h,
        reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
        dfly_ws_->d_base_logits, draft_k, weights_.vocab_loc(), kHidden, cublas_, stream_);

    // 6. Sequential rank-128 Logit Correction + Confidence Head + Token Selection for step = 0..draft_k-1
    //    GREEDY FAST PATH (no conf-stop): 100% ON-GPU with ZERO host syncs between steps 0..draft_k-1!!
    out_draft_toks.clear();
    if (out_draft_probs) out_draft_probs->clear();
    const bool greedy = (temperature <= 1e-6f);
    const bool use_gpu_loop = greedy && (cfg_.dfly_conf_stop <= 0.0f);

    if (use_gpu_loop) {
        HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_prev_tok, &anchor_tok, 4, cudaMemcpyHostToDevice, stream_));
        for (int step = 0; step < draft_k; ++step) {
            const __nv_bfloat16* h_slot = dfly_ws_->d_h + static_cast<size_t>(step) * kHidden;
            float* slot_logits = dfly_ws_->d_base_logits + static_cast<size_t>(step) * weights_.vocab_loc();

            if (DF.lc_gu_w && DF.lc_dn_w && DF.lc_out_w) {
                kernels::launch_embed_rows(
                    dfly_ws_->d_prev_tok, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
                    dfly_ws_->d_prev_emb, 1, kHidden, stream_);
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
                kernels::launch_bf16_gemv_f32_accum(
                    dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                    slot_logits, reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                    weights_.vocab_loc(), kDflyLcRank, stream_);
            }
            kernels::launch_local_argmax_f32(slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
            if (cfg_.world_size > 1) {
                comm_.ring_allgather_raw(dfly_ws_->d_am_loc, dfly_ws_->d_am_all, sizeof(kernels::ArgmaxPair), stream_);
                kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_all, cfg_.world_size, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
            } else {
                kernels::launch_dfly_argmax_to_tok(dfly_ws_->d_am_loc, 1, dfly_ws_->d_prev_tok, dfly_ws_->d_draft_out + step, stream_);
            }
        }
        HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_draft_out, dfly_ws_->d_draft_out, static_cast<size_t>(draft_k) * 4, cudaMemcpyDeviceToHost, stream_));
        HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_draft_toks.assign(dfly_ws_->h_draft_out, dfly_ws_->h_draft_out + draft_k);
    } else {
        std::vector<float> host_logits(greedy ? 0 : kVocab);
        SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = top_p;

        int32_t prev_tok = anchor_tok;
        for (int step = 0; step < draft_k; ++step) {
            const __nv_bfloat16* h_slot = dfly_ws_->d_h + static_cast<size_t>(step) * kHidden;
            float* slot_logits = dfly_ws_->d_base_logits + static_cast<size_t>(step) * weights_.vocab_loc();

            if (DF.lc_gu_w && DF.lc_dn_w && DF.lc_out_w) {
                HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->d_prev_tok, &prev_tok, 4, cudaMemcpyHostToDevice, stream_));
                kernels::launch_embed_rows(
                    dfly_ws_->d_prev_tok, reinterpret_cast<const __nv_bfloat16*>(weights_.embed_tokens),
                    dfly_ws_->d_prev_emb, 1, kHidden, stream_);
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
                kernels::launch_bf16_gemv_f32_accum(
                    dfly_ws_->d_lc_feat, reinterpret_cast<const __nv_bfloat16*>(DF.lc_out_w),
                    slot_logits, reinterpret_cast<const __nv_bfloat16*>(DF.lc_slot_scale) + step,
                    weights_.vocab_loc(), kDflyLcRank, stream_);

                if (cfg_.dfly_conf_stop > 0.0f && DF.conf_w && DF.conf_b && step > 0) {
                    kernels::launch_dfly_confidence_scalar(
                        h_slot, dfly_ws_->d_lc_feat,
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_w),
                        reinterpret_cast<const __nv_bfloat16*>(DF.conf_b),
                        dfly_ws_->d_conf_prob, stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_conf, dfly_ws_->d_conf_prob, 4, cudaMemcpyDeviceToHost, stream_));
                }
            }

            int32_t chosen = 0;
            float prob = 1.0f;
            if (greedy) {
                kernels::launch_local_argmax_f32(slot_logits, dfly_ws_->d_am_loc, 1, weights_.vocab_loc(), weights_.vocab_off(), stream_);
                if (cfg_.world_size > 1) {
                    comm_.ring_allgather_raw(dfly_ws_->d_am_loc, dfly_ws_->d_am_all, sizeof(kernels::ArgmaxPair), stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_am_all, dfly_ws_->d_am_all, cfg_.world_size * sizeof(kernels::ArgmaxPair), cudaMemcpyDeviceToHost, stream_));
                } else {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(dfly_ws_->h_am_all, dfly_ws_->d_am_loc, sizeof(kernels::ArgmaxPair), cudaMemcpyDeviceToHost, stream_));
                }
                HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
                float bv = -INFINITY;
                for (int rk = 0; rk < cfg_.world_size; ++rk) {
                    const auto& p = dfly_ws_->h_am_all[rk];
                    if (p.val > bv || (p.val == bv && p.id < chosen)) { bv = p.val; chosen = p.id; }
                }
            } else {
                if (cfg_.world_size > 1) {
                    comm_.ring_allgather_raw(slot_logits, dfly_ws_->d_full_logits, static_cast<size_t>(weights_.vocab_loc()) * sizeof(float), stream_);
                    HY41_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), dfly_ws_->d_full_logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                } else {
                    HY41_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), slot_logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                }
                HY41_CUDA_CHECK(cudaStreamSynchronize(stream_));
                sample_token_from_logits(host_logits.data(), kVocab, sp, rng_state, chosen, &prob);
            }

            if (cfg_.dfly_conf_stop > 0.0f && DF.conf_w && step > 0 && dfly_ws_->h_conf[0] < cfg_.dfly_conf_stop) {
                break;
            }
            out_draft_toks.push_back(chosen);
            if (out_draft_probs) out_draft_probs->push_back(prob);
            prev_tok = chosen;
        }
    }

    if (cfg_.profile_layers && cfg_.rank == 0) {
        prof_.dfly_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

} // namespace hy41
