#pragma once

#include "muse_comm.h"
#include "muse_config.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace muse {

// ============================================================================
// Adaptive Acceptance & Draft-Depth Controller + Prompt-Lookup / SAM Hybrid
// ============================================================================
// Tracks online EMA of:
//   - per-position conditional acceptance probabilities p_0..p_{15}
//   - measured draft latency T_draft(K) and target verify latency T_verify(K+1)
//   - baseline AR step latency T_ar
// Selects optimal draft width K* in {0, 4, 6, 8, 12, 16} maximizing expected
// accepted tokens per second: E[accepted(K)] / (T_draft(K) + T_verify(K+1)).
// Includes smooth AR fallback hysteresis + fast re-probe recovery + zero-cost
// exact Suffix/Prompt-Lookup drafting for verbatim code/JSON/agentic edits!

struct AdaptiveSpecStats {
    uint64_t spec_cycles     = 0;
    uint64_t ar_steps        = 0;
    uint64_t draft_proposed  = 0;
    uint64_t draft_accepted  = 0;
    uint64_t lookup_proposed = 0;
    uint64_t lookup_accepted = 0;
    uint64_t tree_branches   = 0;
    uint64_t tree_hits       = 0;
    double   avg_accept_len  = 0.0;
    double   avg_draft_ms    = 0.0;
    double   avg_verify_ms   = 0.0;
};

class AdaptiveDraftController {
public:
    void reset(int max_block_size = 16, bool enable_tree = true);

    // Zero-cost O(1) verbatim n-gram suffix lookup over up to 32,768 tokens of history.
    // Returns number of verbatim draft tokens copied into `out_draft` (0 if no confident match).
    int try_prompt_lookup(const std::vector<int32_t>& history, int max_k, std::vector<int32_t>& out_draft);

    // Choose optimal draft depth K in {0, 4, 6, 8, 10, 12, 14, 15} (0 => run 1 AR step / re-probe).
    int choose_depth(int remaining_budget, bool stochastic) const;

    // Select up to 2 early-position top-2 tree forks (inside the same M<=16 verify tile!)
    // Returns number of selected forks (0, 1, or 2) in `fork_positions`.
    int select_tree_forks(int depth, bool stochastic,
                          const std::vector<int32_t>& draft_ids,
                          const std::vector<int32_t>& alt_ids,
                          const std::vector<float>& margins,
                          int fork_positions[2]) const;

    // Record measured step timings & acceptance outcome.
    void observe_ar(double ar_ms);
    void observe_spec(int depth, int accepted, double draft_ms, double verify_ms, bool used_lookup, bool tree_hit);

    AdaptiveSpecStats stats() const { return stats_; }

private:
    static constexpr int kMaxDepth = 16;
    int max_depth_ = 16;
    bool enable_tree_ = true;

    // Per-position conditional acceptance EMA (position j given 0..j-1 accepted)
    double pos_acc_[kMaxDepth]{};
    double pos_obs_[kMaxDepth]{};

    // Measured latency model (ms): verify(W) = base_ms + slope_ms * (W - 1)
    double ar_ms_       = 0.0;
    double draft_ms_[kMaxDepth + 1]{};
    double verify_ms_[kMaxDepth + 2]{};

    // Smooth AR fallback hysteresis & bounded re-probe
    int    parked_ar_left_ = 0;
    int    sub_ar_streak_  = 0;
    int    reprobe_span_   = 16;
    double lookup_acc_ema_ = 0.85;

    // O(1) incremental 3-gram hash table indexing up to 32,768 tokens of history!
    struct PosBucket {
        int32_t pos[4] = {-1, -1, -1, -1};
        int8_t  cnt = 0;
    };
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    int indexed_len_ = 0;

    AdaptiveSpecStats stats_{};
};

// ============================================================================
// GPU DFlash2 Drafter Runtime (TP=1 and TP=2 Sharded!)
// ============================================================================
class DFlash2Runtime {
public:
    DFlash2Runtime() = default;
    ~DFlash2Runtime();
    DFlash2Runtime(const DFlash2Runtime&) = delete;
    DFlash2Runtime& operator=(const DFlash2Runtime&) = delete;

    bool init(const DFlash2Weights& weights,
              const MuseWeights& target_weights,
              comm::DirectComm* comm,
              cudaStream_t stream,
              std::string* err = nullptr);
    void destroy();
    void reset_kv();

    // Dynamic Active Draft Vocabulary (`base_vocab + prompt/recent high IDs + Muse control tokens`):
    // 0 B extra weight VRAM -> reads only ~33K rows (~1.0 ms instead of 4.8-6.4 ms!) while keeping
    // target verification 100% full-vocab lossless!
    void reset_active_vocab();
    void note_token(int32_t tok);
    void note_tokens(const int32_t* toks, int n);
    int  active_vocab_limit() const noexcept { return static_cast<int>(h_active_rows_.size()); }

    bool active() const noexcept { return initialized_; }
    int  block_size() const noexcept { return weights_ ? weights_->cfg.block_size : 0; }
    int  num_taps() const noexcept { return weights_ ? static_cast<int>(weights_->cfg.target_layer_ids.size()) : 0; }
    int  tap_k_off() const noexcept { return weights_ ? weights_->fc_k_off : 0; }
    int  tap_k_loc() const noexcept { return weights_ ? weights_->fc_k_loc : 0; }
    int  kv_len() const noexcept { return kv_len_; }

    // Commit target hidden taps `[n_new, num_taps * hidden]` for newly committed target tokens
    // into persistent sliding-window (2048) drafter KV cache!
    void commit_taps(const __nv_bfloat16* d_taps, int n_new, cudaStream_t stream);

    // Advance logical `kv_len_` without computing KV for prompt chunks strictly outside the 2048 window!
    void skip_kv(int n_skip) { kv_len_ += n_skip; }

    // Safe logical rewind when prefix cache reuses a shorter prefix strictly inside the un-wrapped SWA window.
    void truncate_kv(int new_len) { kv_len_ = new_len; }

    void set_graphs_enabled(bool en) { enable_graphs_ = en; }
    void invalidate_graphs();

    // Run 1 DFlash2 masked-block forward pass (`rows = depth + 1`) on GPU (TP=1 or TP=2!)
    // and return `depth` draft token IDs + optional secondary branch candidates & margins for Tree Verify!
    void propose(
        int32_t anchor_id,
        int depth,
        float temperature,
        float draw_scale,
        uint64_t seed,
        int draft_start_pos,
        std::vector<int32_t>& out_draft_ids,
        std::vector<int32_t>* out_alt_ids = nullptr,
        std::vector<float>*   out_margins = nullptr,
        cudaStream_t stream = nullptr);

private:
    struct ProposeGraph {
        cudaGraph_t     graph    = nullptr;
        cudaGraphExec_t exec     = nullptr;
        uint64_t        ring_ops = 0;
    };

    void propose_body(
        int depth, bool want_alt, int kv_splits, bool use_indexed,
        const int32_t* d_kv_len_ptr, const void* d_meta_ptr,
        int32_t anchor_id, float temperature, float draw_scale, uint64_t seed, int draft_start_pos,
        cudaStream_t stream);

    const DFlash2Weights* weights_ = nullptr;
    const MuseWeights*    target_  = nullptr;
    comm::DirectComm*     comm_    = nullptr;
    bool initialized_   = false;
    bool enable_graphs_ = true;
    int  kv_len_        = 0;
    int  kv_cap_        = 2112; // sliding_window (2048) + max_block (64)
    int  max_rows_      = 64;   // propose block rows
    int  commit_chunk_  = 512;  // Wave M4: 512-row FP8 prefill commit_taps (8x fewer fc dequants!)
    int  active_base_vocab_ = 32768; // env MUSE_DRAFT_BASE_VOCAB (default 32768; >=vocab => full contiguous)
    bool active_rows_dirty_ = true;
    std::vector<int32_t> h_active_rows_;   // local shard row indices in [0, vocab_loc)
    std::vector<uint8_t> h_active_bitmap_; // [vocab_loc] O(1) dedup!
    int32_t*             d_active_rows_ = nullptr; // [vocab_loc] GPU row list
    int                  d_active_count_ = 0;

    // Graph-safe dynamic scalars & pinned host staging (0-overhead replay across steps!)
    int32_t* d_kv_len_      = nullptr;
    void*    d_meta_        = nullptr; // kernels::DFlash2StepMeta
    int32_t* h_ids_pin_     = nullptr; // [max_rows]
    int32_t* h_kv_len_pin_  = nullptr; // [1]
    void*    h_meta_pin_    = nullptr; // [1]
    int32_t* h_out_ids_pin_ = nullptr; // [max_rows]
    int32_t* h_alt_ids_pin_ = nullptr; // [max_rows]
    float*   h_margins_pin_ = nullptr; // [max_rows]
    std::unordered_map<uint64_t, ProposeGraph> propose_graphs_;

    // Persistent sliding-window KV cache: [num_layers][kv_heads_loc * kv_cap * head_dim] BF16
    std::vector<__nv_bfloat16*> d_k_cache_;
    std::vector<__nv_bfloat16*> d_v_cache_;

    // Scratch buffers (fixed GPU addresses -> CUDA-Graph friendly!)
    int32_t*       d_ids_       = nullptr; // [max_rows]
    __nv_bfloat16* d_h_         = nullptr; // [commit_chunk, hidden]
    __nv_bfloat16* d_x_         = nullptr; // [commit_chunk, hidden]
    __nv_bfloat16* d_prep_      = nullptr; // [max_rows, hidden]
    __nv_bfloat16* d_y_         = nullptr; // [max_rows, hidden]
    __nv_bfloat16* d_fin_       = nullptr; // [max_rows, hidden]
    __nv_bfloat16* d_delta_     = nullptr; // [max_rows, 2 * taps * (hidden/group)]
    __nv_bfloat16* d_q_         = nullptr; // [max_rows, q_out_loc]
    __nv_bfloat16* d_k_         = nullptr; // [commit_chunk, kv_out_loc]
    __nv_bfloat16* d_v_         = nullptr; // [commit_chunk, kv_out_loc]
    __nv_bfloat16* d_attn_      = nullptr; // [max_rows, q_out_loc]
    __nv_bfloat16* d_act_       = nullptr; // [max_rows, inter_loc]
    __nv_bfloat16* d_sel_h_     = nullptr; // [max_rows, selector_rank]
    float*         d_logits_    = nullptr; // [max_rows, vocab_loc]
    float*         d_split_buf_ = nullptr; // Split-KV attention scratch
    // INT8 pre-quant scratch
    int8_t*        d_xq_        = nullptr; // [max_rows, max(num_taps*hidden, inter_loc)]
    float*         d_dx_        = nullptr;
    float*         d_sx_        = nullptr;
    // Candidate selector buffers
    void*          d_top16_loc_ = nullptr; // TopKCand [max_rows, 16]
    void*          d_top16_all_ = nullptr; // TopKCand [kMaxWorld, max_rows, 16] (TP=2 & TP=4)
    void*          d_top16_mrg_ = nullptr; // TopKCand [max_rows, 16]
    int32_t*       d_out_ids_   = nullptr; // [max_rows]
    int32_t*       d_alt_ids_   = nullptr; // [max_rows]
    float*         d_margins_   = nullptr; // [max_rows]
};

} // namespace muse
