#pragma once

#include "glm54_comm.h"
#include "glm54_config.h"
#include "glm54_kernels.h"
#include "glm54_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace glm54 {

// ============================================================================
// Adaptive Acceptance & Draft-Depth Controller + Prompt-Lookup / SAM Hybrid
// ============================================================================
struct AdaptiveSpecStats {
    uint64_t spec_cycles     = 0;
    uint64_t ar_steps        = 0;
    uint64_t draft_proposed  = 0;
    uint64_t draft_accepted  = 0;
    uint64_t lookup_proposed = 0;
    uint64_t lookup_accepted = 0;
    uint64_t tree_branches   = 0;
    uint64_t tree_hits       = 0;
    uint64_t chained_blocks  = 0;
    double   avg_accept_len  = 0.0;
    double   avg_draft_ms    = 0.0;
    double   avg_verify_ms   = 0.0;
};

class AdaptiveDraftController {
public:
    void reset(int max_depth = 14, bool enable_tree = true);

    // Zero-cost O(1) verbatim 3-gram suffix lookup over up to 32,768 tokens of history.
    int try_prompt_lookup(const std::vector<int32_t>& history, int max_k, std::vector<int32_t>& out_draft);

    // DFlash2-Verified Baker Suffix Automaton: matches backward context (exact or 1-to-1 Baker symbol/numeric
    // renaming) AND cross-verifies against DFlash2's predictions & probabilities, extending up to max_k (<= 31)!
    int extend_with_verified_sam(const std::vector<int32_t>& history, int max_k,
                                 std::vector<int32_t>& draft_ids,
                                 const std::vector<float>& draft_probs);

    // Choose whether to run 1 block (K=7), 2 chained blocks (K=14), or fallback AR (K=0).
    int choose_depth(int remaining_budget, bool stochastic) const;

    // Wave G4.3: Bayes-optimal per-step verify depth using DFlash2 top-1 softmax probabilities & MoE unique-expert cost model!
    int choose_verify_k(const std::vector<float>& probs, int max_k, bool chained = false) const;

    // Decide whether to chain a 2nd DFlash2 block (+7 tokens => K=14) based on block-1 confidence probabilities.
    bool should_chain_second_block(int remaining_budget, bool stochastic,
                                   const std::vector<float>& block1_probs) const;

    // Decide whether to chain a 3rd/4th DFlash2 block (+7 tokens => K=21 / K=28) based on block confidence probabilities.
    bool should_chain_third_block(int remaining_budget, bool stochastic,
                                  const std::vector<float>& block2_probs) const;
    bool should_chain_fourth_block(int remaining_budget, bool stochastic,
                                   const std::vector<float>& block3_probs) const;

    // Wave G6c.2: Bayes-optimal Zero-Cost Same-M Tree Builder (swaps low-prob tail trunk slots for high-prob alt[j] forks!)
    // Returns number of fork leaves placed at rows [L + 1 .. Mv - 1], with trunk rows [0 .. L] (L + 1 + n_forks == K + 1).
    int build_same_m_tree(int K, int base_kv,
                          int32_t anchor_tok,
                          const std::vector<int32_t>& draft_ids,
                          const std::vector<int32_t>& alt_ids,
                          const std::vector<float>& margins,
                          const std::vector<float>& probs,
                          int32_t* out_toks,
                          int32_t* out_pos,
                          int32_t* out_kv_slot,
                          int32_t* out_tree_parent,
                          int* out_trunk_len,
                          int* out_fork_trunk_j) const;

    // Select up to 2 early-position Top-2 tree forks (inside M <= 16 target verify tile!).
    int select_tree_forks(int depth, bool stochastic,
                          const std::vector<int32_t>& draft_ids,
                          const std::vector<int32_t>& alt_ids,
                          const std::vector<float>& margins,
                          int fork_positions[2]) const;

    void observe_ar(double ar_ms);
    void observe_spec(int depth, int accepted, double draft_ms, double verify_ms,
                      bool used_lookup, bool tree_hit, bool chained);

    AdaptiveSpecStats stats() const noexcept { return stats_; }

private:
    static constexpr int kMaxDepth = 63;
    int  max_depth_      = 63;
    bool enable_tree_    = true;
    double pos_acc_[kMaxDepth]{};
    double pos_obs_[kMaxDepth]{};
    double ar_ms_        = 0.0;
    double verify_7_ms_  = 0.0;
    double verify_14_ms_ = 0.0;
    double draft_ms_     = 0.0;
    int    parked_ar_left_ = 0;
    int    sub_ar_streak_  = 0;
    int    reprobe_span_   = 16;
    double lookup_acc_ema_ = 0.85;

    struct PosBucket {
        int32_t pos[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int8_t  cnt = 0;
    };
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    std::unordered_map<uint64_t, PosBucket> bigram_index_;
    std::unordered_map<int32_t,  PosBucket> unigram_index_;
    int indexed_len_ = 0;
    int bi_indexed_len_ = 0;
    int uni_indexed_len_ = 0;
    AdaptiveSpecStats stats_{};
};

// ============================================================================
// Native TP=1/2/4 GPU DFlash2 Runtime (Inferact/GLM-5.4-DFlash2)
//   - 5 Qwen3 layers (96Q/12KV, head_dim=64, rotate-half RoPE theta=8e6)
//   - Block-local grouped dynamic conv (taps=2, group=16) + non-causal SWA-2048
//   - Shared target TP=4 INT6-G32 lm_head + GPU Top-16 AllGather + 256-rank Markov
//   - 100% CUDA-Graph captured & replayed over 4x Spark RoCEv2 (~2.4 ms/propose!)
// ============================================================================
struct Df2TopKCand {
    float   val;
    int32_t id;
};

struct Df2StepMeta {
    int32_t  anchor_id;
    int32_t  draft_start_pos;
    float    temperature;
    float    draw_scale;
    uint64_t seed;
};

// Copy target layer hidden state `d_h [M, 6144]` into `d_taps [M, 5, 6144]` at `tap_idx` (CUDA-Graph safe!)
void df2_copy_tap_slice_bf16(
    const __nv_bfloat16* d_h,
    __nv_bfloat16* d_taps,
    int M, int tap_idx,
    cudaStream_t stream);

class DFlash2Runtime {
public:
    DFlash2Runtime() = default;
    ~DFlash2Runtime();
    DFlash2Runtime(const DFlash2Runtime&) = delete;
    DFlash2Runtime& operator=(const DFlash2Runtime&) = delete;

    bool init(const DFlash2RankWeights& df2_w,
              const LoadedRankWeights& target_w,
              kernels::GemmHandle* gh,
              comm::DirectComm* comm,
              cudaStream_t stream,
              std::string* err = nullptr);
    void destroy();
    void reset_kv();
    void truncate_kv(int new_len) { kv_len_ = new_len; }
    void skip_kv(int n_skip) { kv_len_ += n_skip; }
    void invalidate_graphs();

    bool active() const noexcept { return initialized_; }
    int  kv_len() const noexcept { return kv_len_; }

    // Commit target hidden taps `[n_new, 5 * 6144]` into persistent SWA-2048 drafter KV cache!
    void commit_taps(const __nv_bfloat16* d_taps, int n_new, cudaStream_t stream);

    // Run 1 DFlash2 masked-block forward pass (`rows = prefix_len + depth`, <= 15) on GPU (TP=1/2/4!)
    // - Normal block 1: `prefix_ids = {anchor_id}` (`prefix_len = 1`, `depth <= 7`)
    // - Fixed Chained block 2: `prefix_ids = {anchor_id, d0..d6}` (`prefix_len = 8`, `depth <= 7`) -> attends to REAL block-1 tokens!
    // Returns `depth` draft token IDs + optional secondary branch candidates, margins, & exact top-1 softmax probabilities!
    void propose(
        const int32_t* prefix_ids,
        int prefix_len,
        int depth,
        float temperature,
        float draw_scale,
        uint64_t seed,
        int draft_start_pos,
        std::vector<int32_t>& out_draft_ids,
        std::vector<int32_t>* out_alt_ids = nullptr,
        std::vector<float>*   out_margins = nullptr,
        std::vector<float>*   out_probs   = nullptr,
        cudaStream_t stream = nullptr);

private:
    struct ProposeGraph {
        cudaGraph_t     graph    = nullptr;
        cudaGraphExec_t exec     = nullptr;
        uint64_t        ring_ops = 0;
    };

    void commit_taps_body(
        const __nv_bfloat16* src, int n,
        int kv_len_host, const int32_t* d_kv_len_ptr,
        cudaStream_t stream);

    void propose_body(
        int prefix_len, int depth, bool want_alt, int kv_splits,
        const int32_t* d_kv_len_ptr, const Df2StepMeta* d_meta_ptr,
        int32_t anchor_id, float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
        cudaStream_t stream);

    const DFlash2RankWeights* w_      = nullptr;
    const LoadedRankWeights*  target_ = nullptr;
    kernels::GemmHandle*      gh_     = nullptr;
    comm::DirectComm*         comm_   = nullptr;
    bool initialized_   = false;
    bool enable_graphs_ = true;
    int  kv_len_        = 0;
    int  kv_cap_        = kDf2SlidingWindow + 64; // 2112
    int  max_rows_      = 32;
    int  commit_chunk_  = 512;

    // Persistent SWA-2048 KV cache: [5][kv_heads_loc, kv_cap, 64] BF16 (~4.0 MiB total!)
    __nv_bfloat16* d_k_cache_[kDf2NumLayers]{};
    __nv_bfloat16* d_v_cache_[kDf2NumLayers]{};

    // Fixed-address GPU scratch (CUDA-Graph safe!)
    int32_t*       d_ids_        = nullptr; // [16]
    __nv_bfloat16* d_mask_emb_   = nullptr; // [6144] cached TP-allreduced kDf2MaskTokenId embedding!
    __nv_bfloat16* d_fc_sh_      = nullptr; // [commit_chunk, fc_out_loc]
    __nv_bfloat16* d_h_          = nullptr; // [commit_chunk, 6144]
    __nv_bfloat16* d_x_          = nullptr; // [commit_chunk, 6144]
    __nv_bfloat16* d_prep_       = nullptr; // [16, 6144]
    __nv_bfloat16* d_y_          = nullptr; // [16, 6144]
    __nv_bfloat16* d_fin_        = nullptr; // [16, 6144]
    __nv_bfloat16* d_delta_      = nullptr; // [16, 1536]
    __nv_bfloat16* d_q_          = nullptr; // [16, q_out_loc]
    __nv_bfloat16* d_kv_         = nullptr; // [commit_chunk, 2 * kv_out_loc]
    __nv_bfloat16* d_attn_       = nullptr; // [16, q_out_loc]
    __nv_bfloat16* d_gu_         = nullptr; // [16, 2 * inter_loc]
    __nv_bfloat16* d_act_        = nullptr; // [16, inter_loc]
    __nv_bfloat16* d_sel_h_      = nullptr; // [16, 256]
    __nv_bfloat16* d_logits_sh_  = nullptr; // [16, vocab_count]
    float*         d_split_buf_  = nullptr; // [16 * q_heads_loc * 8 * 66]
    Df2TopKCand*   d_top16_loc_  = nullptr; // [16, 16]
    Df2TopKCand*   d_top16_all_  = nullptr; // [4, 16, 16]
    Df2TopKCand*   d_top16_mrg_  = nullptr; // [16, 16]
    int32_t*       d_out_ids_    = nullptr; // [16]
    int32_t*       d_alt_ids_    = nullptr; // [16]
    float*         d_margins_    = nullptr; // [16]
    float*         d_probs_      = nullptr; // [16]
    int32_t*       d_kv_len_        = nullptr; // [1]
    int32_t*       d_commit_kv_len_ = nullptr; // [1]
    Df2StepMeta*   d_meta_          = nullptr; // [1]

    int32_t*       h_ids_pin_           = nullptr;
    int32_t*       h_kv_len_pin_        = nullptr;
    int32_t*       h_commit_kv_len_pin_ = nullptr;
    Df2StepMeta*   h_meta_pin_          = nullptr;
    int32_t*       h_out_ids_pin_       = nullptr;
    int32_t*       h_alt_ids_pin_       = nullptr;
    float*         h_margins_pin_       = nullptr;
    float*         h_probs_pin_         = nullptr;

    std::unordered_map<uint64_t, ProposeGraph> propose_graphs_;
    std::unordered_map<uint64_t, ProposeGraph> commit_graphs_;
};

} // namespace glm54
