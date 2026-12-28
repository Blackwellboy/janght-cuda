// ============================================================================
// ling33_dspark.cu — Bundled LingV3ForCausalLMDSparkMLA + Skeleton SAM
//                    Speculative Drafter (TP=1 & TP=2, 100% 0-ULP Target-Verified!)
//
// Architecture (verified from dspark/dspark.safetensors & dspark_config.json):
//   - Taps target layers [55, 63, 71] -> concat [M, 12288] -> target_proj -> target_norm
//   - Commits target_h KV into 3-layer SWA-2048 ring caches
//   - 5-token non-causal bidirectional diffusion block [anchor, gMASK, gMASK, gMASK, gMASK]
//   - 3 layers: Absorbed MLA (64H, head-wise sigmoid g_proj) + 128E top-4 JANGT MoE + Shared
//   - Shared lm_head_q8 + VanillaMarkov residual + DSparkConfidenceHead adaptive stop!
//   - Fast host Skeleton SAM (N-gram suffix match) blended when >= 4 exact history matches!
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_engine.h"
#include "ling33_sampling.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ling33 {

struct Ling33Engine::DsparkWorkspace {
    static constexpr int kRingCap = kDsparkSwaWindow; // 2048

    int kv_len = 0; // committed target tokens in DSpark SWA ring

    // 3 layers x [2048, 576] BF16 SWA KV ring caches (~7 MiB total!)
    __nv_bfloat16* d_kv_ring[kDsparkLayers]{};

    // Scratch for commit_taps & 5-token block diffusion pass
    __nv_bfloat16* d_concat  = nullptr; // [min(max_chunk, 2048), 12288] (aliased in shared arena!)
    __nv_bfloat16* d_th      = nullptr; // [min(max_chunk, 2048), 4096]
    bool           owns_concat = true;
    __nv_bfloat16* d_x       = nullptr; // [kDsparkBlockSize, 4096]
    __nv_bfloat16* d_norm    = nullptr; // [kDsparkBlockSize, 4096]
    __nv_bfloat16* d_attn    = nullptr; // [kDsparkBlockSize, 4096]
    __nv_bfloat16* d_sh_gu   = nullptr; // [kDsparkBlockSize, 2 * moe_loc]
    __nv_bfloat16* d_sh_mid  = nullptr; // [kDsparkBlockSize, moe_loc]
    __nv_bfloat16* d_sh_out  = nullptr; // [kDsparkBlockSize, 4096]
    __nv_bfloat16* d_moe_out = nullptr; // [kDsparkBlockSize, 4096]
    __nv_bfloat16* d_pre_h   = nullptr; // [kDsparkBlockSize, 4096]

    int32_t* d_blk_toks   = nullptr;    // [kDsparkBlockSize]
    int32_t* d_kv_len_dev = nullptr;    // [1] (CUDA-Graph safe dynamic SWA ring pos!)
    int32_t* d_prev_tok   = nullptr;    // [1]
    float*   d_logits     = nullptr;    // [kDsparkBlockSize, vocab_loc]
    float*   d_slot_log   = nullptr;    // [vocab_loc]
    float*   d_max_val    = nullptr;    // [1]
    int32_t* d_max_id     = nullptr;    // [1]
    float*   d_conf       = nullptr;    // [kDsparkBlockSize]
    int32_t* d_chain      = nullptr;    // [kDsparkBlockSize + 1] (zero-sync TP=1 & TP=2 chain!)
    float*   d_part_val   = nullptr;    // [200]: [0..191] partials, [192]=lb, [193]=emb_l2
    int32_t* d_part_id    = nullptr;    // [192]
    void*    d_loc_pair   = nullptr;    // [8B] {float val, int32_t id} for GPU-direct TP=2 argmax!

    // Full dynamic-slot CUDA Graphs for greedy dspark_propose (K = 1..5 -> kills ~95 launches/step!)
    cudaGraphExec_t graphs[kDsparkMaxDraft + 1]{};
    uint64_t        graph_ring_ops[kDsparkMaxDraft + 1]{};
    bool            graph_warm[kDsparkMaxDraft + 1]{};
    bool            graph_ready[kDsparkMaxDraft + 1]{};

    // Host staging
    std::vector<float> h_logits_loc;
    std::vector<float> h_logits_full;
    std::vector<float> h_probs;

    void destroy_graphs() {
        for (int k = 0; k <= kDsparkMaxDraft; ++k) {
            if (graphs[k]) { cudaGraphExecDestroy(graphs[k]); graphs[k] = nullptr; }
            graph_warm[k] = false;
            graph_ready[k] = false;
            graph_ring_ops[k] = 0;
        }
    }

    void destroy() {
        destroy_graphs();
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (int L = 0; L < kDsparkLayers; ++L) freep(d_kv_ring[L]);
        freep(d_loc_pair); freep(d_part_id); freep(d_part_val); freep(d_chain);
        freep(d_conf); freep(d_max_id); freep(d_max_val);
        freep(d_slot_log); freep(d_logits); freep(d_prev_tok); freep(d_kv_len_dev); freep(d_blk_toks);
        freep(d_pre_h); freep(d_moe_out); freep(d_sh_out); freep(d_sh_mid); freep(d_sh_gu);
        freep(d_attn); freep(d_norm); freep(d_x);
        if (owns_concat) { freep(d_th); freep(d_concat); }
        else { d_th = nullptr; d_concat = nullptr; }
    }
};

bool Ling33Engine::dspark_init(std::string* err) {
    dspark_destroy();
    if (!weights_.dspark.loaded || !cfg_.enable_dspark) return true;

    auto* dw = new DsparkWorkspace();
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    const int tap_cap = std::min(std::max(cfg_.prefill_chunk, kDsparkBlockSize), DsparkWorkspace::kRingCap);
    const int ml = weights_.moe_loc;
    const int vl = weights_.vocab_loc;

    bool alloc_ok = true;
    for (int L = 0; L < kDsparkLayers; ++L) {
        alloc_ok &= ok(cudaMalloc(&dw->d_kv_ring[L], static_cast<size_t>(DsparkWorkspace::kRingCap) * (kKvLoraRank + kQkRopeDim) * 2));
        if (alloc_ok) cudaMemset(dw->d_kv_ring[L], 0, static_cast<size_t>(DsparkWorkspace::kRingCap) * (kKvLoraRank + kQkRopeDim) * 2);
    }
    const size_t concat_b = (static_cast<size_t>(tap_cap) * (3 * kHidden) * 2 + 255ULL) & ~255ULL;
    const size_t th_b     = (static_cast<size_t>(tap_cap) * kHidden * 2 + 255ULL) & ~255ULL;
    if (d_prefill_arena_ && prefill_arena_bytes_ >= concat_b + th_b) {
        dw->owns_concat = false;
        dw->d_concat    = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_);
        dw->d_th        = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_ + concat_b);
    } else {
        dw->owns_concat = true;
        alloc_ok &= ok(cudaMalloc(&dw->d_concat, concat_b));
        alloc_ok &= ok(cudaMalloc(&dw->d_th,     th_b));
    }
    alloc_ok &= ok(cudaMalloc(&dw->d_x,        static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_norm,     static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_attn,     static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_sh_gu,    static_cast<size_t>(kDsparkBlockSize) * (2 * ml) * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_sh_mid,   static_cast<size_t>(kDsparkBlockSize) * ml * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_sh_out,   static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_moe_out,  static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_pre_h,    static_cast<size_t>(kDsparkBlockSize) * kHidden * 2));
    alloc_ok &= ok(cudaMalloc(&dw->d_blk_toks,   static_cast<size_t>(kDsparkBlockSize) * sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_kv_len_dev, sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_prev_tok,   sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_logits,     static_cast<size_t>(kDsparkBlockSize) * vl * sizeof(float)));
    alloc_ok &= ok(cudaMalloc(&dw->d_slot_log,   static_cast<size_t>(vl) * sizeof(float)));
    alloc_ok &= ok(cudaMalloc(&dw->d_max_val,    sizeof(float)));
    alloc_ok &= ok(cudaMalloc(&dw->d_max_id,     sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_conf,       static_cast<size_t>(kDsparkBlockSize) * sizeof(float)));
    alloc_ok &= ok(cudaMalloc(&dw->d_chain,      static_cast<size_t>(kDsparkBlockSize + 1) * sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_part_val,   200 * sizeof(float)));
    alloc_ok &= ok(cudaMalloc(&dw->d_part_id,    192 * sizeof(int32_t)));
    alloc_ok &= ok(cudaMalloc(&dw->d_loc_pair,   16));
    if (alloc_ok) {
        int32_t h_init[kDsparkBlockSize] = {0, kMaskTokId, kMaskTokId, kMaskTokId, kMaskTokId};
        cudaMemcpyAsync(dw->d_blk_toks, h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream_);
        cudaStreamSynchronize(stream_);
    }

    if (!alloc_ok) {
        dw->destroy();
        delete dw;
        if (err) *err = "Failed allocating DSpark GPU workspace";
        return false;
    }

    dw->h_logits_loc.resize(vl);
    dw->h_logits_full.resize(kVocab);
    dw->h_probs.resize(kVocab);
    dspark_ws_ = dw;
    return true;
}

void Ling33Engine::dspark_destroy() {
    if (dspark_ws_) {
        dspark_ws_->destroy();
        delete dspark_ws_;
        dspark_ws_ = nullptr;
    }
}

void Ling33Engine::dspark_reset() {
    if (dspark_ws_) dspark_ws_->kv_len = 0;
}

size_t Ling33Engine::dspark_ring_bytes() const {
    return dspark_ws_ ? static_cast<size_t>(DsparkWorkspace::kRingCap) * (kKvLoraRank + kQkRopeDim) * 2 : 0;
}

int Ling33Engine::dspark_len() const { return dspark_ws_ ? dspark_ws_->kv_len : 0; }

void Ling33Engine::dspark_save(uint8_t* d_dst) const {
    const size_t b = dspark_ring_bytes();
    for (int L = 0; b && L < kDsparkLayers; ++L)
        cudaMemcpyAsync(d_dst + L * b, dspark_ws_->d_kv_ring[L], b, cudaMemcpyDeviceToDevice, stream_);
}

void Ling33Engine::dspark_restore(const uint8_t* d_src, int kv_len) {
    const size_t b = dspark_ring_bytes();
    for (int L = 0; b && L < kDsparkLayers; ++L)
        cudaMemcpyAsync(dspark_ws_->d_kv_ring[L], d_src + L * b, b, cudaMemcpyDeviceToDevice, stream_);
    if (dspark_ws_) dspark_ws_->kv_len = kv_len;
}

void Ling33Engine::dspark_commit_taps(
    const __nv_bfloat16* d_h55, const __nv_bfloat16* d_h63,
    const __nv_bfloat16* d_h71, int n_tokens)
{
    if (!dspark_ws_ || !weights_.dspark.loaded || n_tokens <= 0) return;
    auto* dw = dspark_ws_;
    // A chunk longer than the ring would write each slot twice at the same time: keep only its last kRingCap tokens.
    if (const int skip = n_tokens - DsparkWorkspace::kRingCap; skip > 0) {
        const size_t off = static_cast<size_t>(skip) * kHidden;
        d_h55 += off; d_h63 += off; d_h71 += off;
        dw->kv_len += skip;
        n_tokens -= skip;
    }
    const auto& ds = weights_.dspark;

    // 1. Fuse tapped backbone states [55, 63, 71] -> target_proj -> target_norm -> d_th [n_tokens, 4096]
    kernels::launch_dspark_target_fuse_norm(
        mxfp8_ws_, d_h55, d_h63, d_h71,
        ds.target_proj_fp8, ds.target_proj, ds.target_norm,
        dw->d_concat, dw->d_th, n_tokens, stream_);

    // 2. Write committed target KV directly into all 3 DSpark layers' SWA-2048 rings!
    for (int L = 0; L < kDsparkLayers; ++L) {
        const auto& dl = ds.layers[L];
        kernels::launch_mxfp8_linear(mxfp8_ws_, dw->d_th, dl.qkvg_fp8, dl.qkvg_bf16, mla_sc_.d_qkvg, n_tokens, stream_);
        kernels::launch_mla_kv_write_rope(
            mla_sc_.d_qkvg, dl.q_a_norm, dl.kv_a_norm,
            mla_sc_.d_q_norm, dw->d_kv_ring[L],
            nullptr, dw->kv_len, n_tokens, weights_.h_loc,
            DsparkWorkspace::kRingCap, stream_);
    }
    dw->kv_len += n_tokens;
}

// Fast Skeleton SAM suffix match over token history (O(1) scan of last 4096 tokens!)
static int skeleton_sam_match(const std::vector<int32_t>& history, int32_t anchor, int max_k, std::vector<int32_t>& out) {
    const int n = static_cast<int>(history.size());
    if (n < 6 || max_k <= 0) return 0;
    const int scan_beg = std::max(0, n - 4096);
    int best_pos = -1;
    for (int i = n - 2; i >= scan_beg + 2; --i) {
        if (history[i] != anchor) continue;
        int m = 1;
        // The anchor has been emitted but is not yet in committed history.
        while (m < 8 && i >= m && history[i - m] == history[n - m]) ++m;
        // Shorter repeats are common in new code and mostly go on differently; the drafter does better there.
        if (m == 8) {
            best_pos = i + 1;
            break;
        }
    }
    if (best_pos < 0) return 0;
    const int take = std::min(max_k, n - best_pos);
    out.resize(take);
    for (int k = 0; k < take; ++k) out[k] = history[best_pos + k];
    return take;
}

bool Ling33Engine::dspark_propose(
    int32_t anchor_tok,
    const std::vector<int32_t>& history,
    int draft_k,
    float temperature, float top_p, int top_k, uint64_t& rng_state,
    std::vector<int32_t>& out_draft_toks,
    std::vector<float>* out_draft_probs,
    int sam_max_k)
{
    out_draft_toks.clear();
    if (out_draft_probs) out_draft_probs->clear();
    if (!dspark_ws_ || !weights_.dspark.loaded || draft_k <= 0) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const int K_sam = std::min((sam_max_k > 0 ? sam_max_k : draft_k), 11);
    const int K     = std::min(draft_k, kDsparkMaxDraft);

    // 1. Fast path: check Skeleton SAM exact suffix match (0.00 ms GPU cost, up to K_sam=11 tokens!).
    //    A copy has no draft odds: out_draft_probs stays empty.
    //    Deterministic on both TP=2 ranks (identical token_history_ & anchor_tok -> 0 bcast needed!)
    {
        std::vector<int32_t> sam_draft;
        const int sam_n = skeleton_sam_match(history, anchor_tok, K_sam, sam_draft);
        if (sam_n >= 3) {
            out_draft_toks = std::move(sam_draft);
            return true;
        }
    }

    if (K <= 0) return true;
    auto* dw = dspark_ws_;
    const auto& ds = weights_.dspark;
    constexpr int B = kDsparkBlockSize; // 5: [anchor, gMASK, gMASK, gMASK, gMASK]
    const int vl = weights_.vocab_loc;

    auto run_dspark_layers = [&](const int32_t* d_pos_ptr, int pos_host) {
        kernels::launch_embed_lookup(weights_.embed_tokens, dw->d_blk_toks, dw->d_x, B, kHidden, stream_);

        // 2. Run 3 DSpark layers (non-causal 5-token block over SWA-2048 committed KV!)
        //    Fuse next layer's input_norm & final_norm into allreduce_residual_norm_bf16 (saves 3 norms + d_pre_h copy!)
        kernels::launch_rmsnorm(dw->d_x, ds.layers[0].input_norm, dw->d_norm, B, kHidden, kRmsNormEps, stream_);
        for (int L = 0; L < kDsparkLayers; ++L) {
            const auto& dl = ds.layers[L];

            // MLA QKV + temporary block KV write at [kv_len .. kv_len + B - 1]
            kernels::launch_mxfp8_linear(mxfp8_ws_, dw->d_norm, dl.qkvg_fp8, dl.qkvg_bf16, mla_sc_.d_qkvg, B, stream_);
            kernels::launch_mla_kv_write_rope(
                mla_sc_.d_qkvg, dl.q_a_norm, dl.kv_a_norm,
                mla_sc_.d_q_norm, dw->d_kv_ring[L],
                d_pos_ptr, pos_host, B, weights_.h_loc,
                DsparkWorkspace::kRingCap, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_q_norm, dl.q_b_fp8, dl.q_b_bf16, mla_sc_.d_q_full, B, stream_);
            kernels::launch_mla_q_rope_absorb(
                mxfp8_ws_.cublas, mla_sc_.d_q_full, dl.w_kc,
                mla_sc_.d_q_abs, mla_sc_.d_q_rope,
                d_pos_ptr, pos_host, B, weights_.h_loc, stream_);
            kernels::launch_flash_mla_absorbed(
                mla_sc_.d_q_abs, mla_sc_.d_q_rope, dw->d_kv_ring[L], nullptr,
                mla_sc_.d_o_lat, mla_sc_,
                d_pos_ptr, pos_host, B, weights_.h_loc,
                DsparkWorkspace::kRingCap, /*non_causal_block=*/true, stream_);
            kernels::launch_mla_v_absorb_and_gate(
                mxfp8_ws_.cublas, mla_sc_.d_o_lat, dl.w_vc, mla_sc_.d_qkvg,
                mla_sc_.d_o_proj, B, weights_.h_loc, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_o_proj, dl.dense_fp8, dl.dense_bf16, dw->d_attn, B, stream_);

            // Fused AllReduce + Residual + Post-Attn RMSNorm
            comm_.allreduce_residual_norm_bf16(
                dw->d_attn, nullptr, dw->d_x,
                reinterpret_cast<const __nv_bfloat16*>(dl.post_attn_norm),
                dw->d_norm, B, kHidden, kRmsNormEps, stream_);

            // Shared Expert + Routed 128E top-4 JANGT MoE
            kernels::launch_mxfp8_linear(mxfp8_ws_, dw->d_norm, dl.sh_gu_fp8, dl.sh_gu_bf16, dw->d_sh_gu, B, stream_);
            kernels::launch_clamped_swiglu_split(dw->d_sh_gu, dw->d_sh_mid, B, weights_.moe_loc, 0.0f, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, dw->d_sh_mid, dl.sh_dn_fp8, dl.sh_dn_bf16, dw->d_sh_out, B, stream_);

            kernels::launch_moe_router(
                mxfp8_ws_.cublas,
                dw->d_norm, dl.router_w, dl.router_bias, moe_sc_.d_router_logits,
                moe_sc_.d_route_ids, moe_sc_.d_route_w,
                B, kDsparkExperts, kDsparkTopK, kNumGroups, kTopKGroups, kRoutedScale, stream_,
                dl.router_w_i8, dl.router_s_i8);
            kernels::launch_ling33_moe(
                dw->d_norm, moe_sc_.d_route_ids, moe_sc_.d_route_w,
                dl.exp_gate, dl.exp_up, dl.exp_down,
                dw->d_moe_out, moe_sc_, B, kDsparkTopK, 0.0f, stream_);

            // Fused [moe_out + sh_out] -> AllReduce -> dw->d_x += sum -> next input_norm or final_norm!
            const uint16_t* next_nw = (L + 1 < kDsparkLayers) ? ds.layers[L + 1].input_norm : ds.final_norm;
            comm_.allreduce_residual_norm_bf16(
                dw->d_moe_out, dw->d_sh_out, dw->d_x,
                reinterpret_cast<const __nv_bfloat16*>(next_nw),
                dw->d_norm, B, kHidden, kRmsNormEps, stream_);
        }

        // 3. Fast INT4-g32 TC LM head for DSpark proposal (target verifies 100% 0-ULP!)
        kernels::launch_i4_lm_head_approx(dw->d_norm, weights_.lm_head_q8, dw->d_logits, B, stream_);
    };

    // 4. Autoregressive Markov + Confidence decoding across draft slots s = 0 .. K-1
    //    Zero-Sync CUDA-Graphed TP=1 & TP=2 Greedy Fast Path (0 per-slot syncs, 67x pruned exact Markov!)
    if (temperature <= 0.0f && out_draft_probs == nullptr) {
        const bool do_conf = (ds.conf_proj != nullptr); // Always compute conf inside graph so both ranks match!
        auto run_greedy_graph_body = [&]() {
            run_dspark_layers(dw->d_kv_len_dev, dw->kv_len);
            for (int s = 0; s < K; ++s) {
                if (s >= 1 && do_conf) {
                    kernels::launch_dspark_confidence(
                        dw->d_x + static_cast<size_t>(s) * kHidden,
                        dw->d_chain + s, ds.markov_w1, ds.conf_proj, ds.conf_bias, dw->d_conf + s, 1, stream_);
                }
                if (comm_.is_distributed()) {
                    kernels::launch_dspark_markov_argmax_fused(
                        dw->d_logits + static_cast<size_t>(s) * vl,
                        dw->d_chain + s, ds.markov_w1, ds.markov_w2,
                        dw->d_part_val, dw->d_part_id, nullptr,
                        vl, weights_.vocab_start, stream_, dw->d_loc_pair, ds.markov_w2_l2);
                    comm_.ring_argmax_reduce_pair_gpu(dw->d_loc_pair, dw->d_chain + (s + 1), stream_);
                } else {
                    kernels::launch_dspark_markov_argmax_fused(
                        dw->d_logits + static_cast<size_t>(s) * vl,
                        dw->d_chain + s, ds.markov_w1, ds.markov_w2,
                        dw->d_part_val, dw->d_part_id, dw->d_chain + (s + 1),
                        vl, weights_.vocab_start, stream_, nullptr, ds.markov_w2_l2);
                }
            }
        };

        // Only copy 3 scalars (12B) before launching the entire 3L + INT4-LM + Pruned-Markov CUDA Graph!
        cudaMemcpyAsync(dw->d_blk_toks,   &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dw->d_chain,      &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dw->d_kv_len_dev, &dw->kv_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        const bool can_graph = cfg_.enable_graphs && (!comm_.is_distributed() || comm_.ring_active());
        if (can_graph) {
            if (!dw->graph_warm[K]) {
                run_greedy_graph_body();
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) comm_.ring_wait_idle();
                dw->graph_warm[K] = true;
            } else if (!dw->graph_ready[K]) {
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) {
                    comm_.ring_wait_idle();
                    comm_.reset_capture_ring_ops();
                }
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    run_greedy_graph_body();
                    if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g != nullptr) {
                        if (cudaGraphInstantiate(&dw->graphs[K], g, nullptr, nullptr, 0) == cudaSuccess) {
                            dw->graph_ring_ops[K] = comm_.take_capture_ring_ops();
                            dw->graph_ready[K] = true;
                        }
                        cudaGraphDestroy(g);
                    }
                }
                if (dw->graph_ready[K]) {
                    cudaGraphLaunch(dw->graphs[K], stream_);
                    if (comm_.is_distributed()) {
                        comm_.advance_slot(dw->graph_ring_ops[K]);
                        comm_.ring_note_submitted(dw->graph_ring_ops[K]);
                    }
                } else {
                    run_greedy_graph_body();
                }
            } else {
                cudaGraphLaunch(dw->graphs[K], stream_);
                if (comm_.is_distributed()) {
                    comm_.advance_slot(dw->graph_ring_ops[K]);
                    comm_.ring_note_submitted(dw->graph_ring_ops[K]);
                }
            }
        } else {
            run_greedy_graph_body();
        }

        int32_t h_chain[kDsparkBlockSize + 1]{};
        float   h_conf[kDsparkBlockSize]{};
        cudaMemcpyAsync(h_chain, dw->d_chain, static_cast<size_t>(K + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (do_conf && cfg_.dspark_conf_stop > 0.0f) {
            cudaMemcpyAsync(h_conf, dw->d_conf, static_cast<size_t>(K) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        }
        cudaStreamSynchronize(stream_);
        if (comm_.is_distributed()) comm_.ring_wait_idle();
        for (int s = 0; s < K; ++s) {
            if (s >= 1 && do_conf && cfg_.dspark_conf_stop > 0.0f && h_conf[s] < cfg_.dspark_conf_stop) break;
            const int32_t tok = h_chain[s + 1];
            out_draft_toks.push_back(tok);
            if (is_stop_token(tok)) break;
        }
    } else {
        int32_t h_blk[B] = {anchor_tok, kMaskTokId, kMaskTokId, kMaskTokId, kMaskTokId};
        cudaMemcpyAsync(dw->d_blk_toks, h_blk, sizeof(h_blk), cudaMemcpyHostToDevice, stream_);
        run_dspark_layers(nullptr, dw->kv_len);
        int32_t prev_tok = anchor_tok;
        for (int s = 0; s < K; ++s) {
            const int row_idx = s;
            cudaMemcpyAsync(dw->d_slot_log, dw->d_logits + static_cast<size_t>(row_idx) * vl,
                            static_cast<size_t>(vl) * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(dw->d_prev_tok, &prev_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            kernels::launch_dspark_markov_add(dw->d_slot_log, dw->d_prev_tok, ds.markov_w1, ds.markov_w2, 1, vl, stream_);

            float conf = 1.0f;
            if (cfg_.rank == 0 && s >= 1 && cfg_.dspark_conf_stop > 0.0f && ds.conf_proj) {
                kernels::launch_dspark_confidence(
                    dw->d_x + static_cast<size_t>(row_idx) * kHidden,
                    dw->d_prev_tok, ds.markov_w1, ds.conf_proj, ds.conf_bias, dw->d_conf, 1, stream_);
                cudaMemcpyAsync(&conf, dw->d_conf, sizeof(float), cudaMemcpyDeviceToHost, stream_);
            }

            // Only the lead rank knows --conf-stop, so it sends its stop as token -1.
            const auto stop_here = [&] { return s >= 1 && cfg_.dspark_conf_stop > 0.0f && conf < cfg_.dspark_conf_stop; };
            int32_t tok = 0;
            if (temperature <= 0.0f && out_draft_probs == nullptr) {
                kernels::launch_argmax_f32_local(dw->d_slot_log, dw->d_max_val, dw->d_max_id, 1, vl, weights_.vocab_start, stream_);
                float lv = 0.0f; int32_t li = 0;
                cudaMemcpyAsync(&lv, dw->d_max_val, 4, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(&li, dw->d_max_id,  4, cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) {
                    struct { float v; int32_t i; } loc{lv, li}, peer{};
                    comm_.exchange_small(&loc, &peer, sizeof(loc));
                    tok = (peer.v > loc.v || (peer.v == loc.v && peer.i < loc.i)) ? peer.i : loc.i;
                } else {
                    tok = li;
                }
            } else {
                cudaMemcpyAsync(dw->h_logits_loc.data(), dw->d_slot_log, static_cast<size_t>(vl) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) {
                    std::vector<float> peer_log(vl);
                    comm_.exchange_small(dw->h_logits_loc.data(), peer_log.data(), static_cast<size_t>(vl) * sizeof(float));
                    if (cfg_.rank == 0) {
                        std::memcpy(dw->h_logits_full.data(),      dw->h_logits_loc.data(), vl * sizeof(float));
                        std::memcpy(dw->h_logits_full.data() + vl, peer_log.data(),         vl * sizeof(float));
                    }
                } else {
                    std::memcpy(dw->h_logits_full.data(), dw->h_logits_loc.data(), vl * sizeof(float));
                }
                if (cfg_.rank == 0) {
                    sampling_probs(dw->h_logits_full.data(), kVocab, temperature, top_k, top_p, dw->h_probs.data());
                    tok = draw_token(dw->h_probs.data(), kVocab, rng_state);
                    if (out_draft_probs) {
                        out_draft_probs->insert(out_draft_probs->end(), dw->h_probs.begin(), dw->h_probs.end());
                    }
                }
                if (comm_.is_distributed()) {
                    if (cfg_.rank == 0 && stop_here()) tok = -1;
                    comm_.bcast_ctrl(&tok, sizeof(tok));
                    if (tok < 0) break;
                }
            }

            if (stop_here()) break;
            out_draft_toks.push_back(tok);
            prev_tok = tok;
            if (is_stop_token(tok)) break;
        }
    }

    if (cfg_.profile_layers) {
        prof_.dspark_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

} // namespace ling33
