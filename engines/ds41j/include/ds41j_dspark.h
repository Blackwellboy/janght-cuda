#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_kernels.h"
#include "ds41j_comm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ds41j::dspark {

// ============================================================================
// Skeleton SAM (Online Suffix Automaton / N-gram Copy Drafter)
// Zero GPU cost (< 0.02 ms CPU): detects exact prompt/history continuations
// during agentic code edits, tool schemas, JSON structures, and multi-turn quotes.
// ============================================================================
class SkeletonSam {
public:
    void reset();
    void feed(const int32_t* tokens, int count);
    void feed_one(int32_t tok);
    // Attempts to draft up to `max_k` tokens continuing the current tail.
    // Returns number of drafted tokens (0 if no strong suffix match >= min_match_len).
    int draft(int max_k, int32_t* out_tokens, int min_match_len = 4) const;

    size_t length() const noexcept { return hist_.size(); }

private:
    std::vector<int32_t> hist_;
    // Map 4-gram hash -> most recent end positions (bounded ring of 4 positions per key)
    struct Entry {
        int32_t pos[4] = {-1, -1, -1, -1};
        uint8_t next_idx = 0;
    };
    std::unordered_map<uint64_t, Entry> index4_;

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept;
};

// ============================================================================
// Adaptive Speculative Depth Controller (NEVER hard-capped!)
// Dynamically adapts draft depth K in [0, max_depth] per slot using:
//  - Calibrated acceptance EMA + instantaneous DSpark confidence head
//  - Measured target verify step slope vs AR step latency
//  - Automatically backs off to K=0 on genuinely high-entropy steps and scales
//    up freely (e.g. K=8..15) on structured code/JSON/reasoning chains!
// ============================================================================
struct AdaptiveDepthController {
    float ema_accept_rate = 0.65f;
    float ema_accept_len  = 3.0f;
    int   cur_k           = 5;
    int   low_streak      = 0;
    int   skip_remaining  = 0;

    void reset() {
        ema_accept_rate = 0.65f;
        ema_accept_len  = 3.0f;
        cur_k           = 5;
        low_streak      = 0;
        skip_remaining  = 0;
    }

    // Choose next draft depth K (up to max_k, e.g. 15; 0 = skip speculation this step)
    int choose_k(int max_k, bool sam_hit, int sam_len) noexcept;

    // Update EMA from observed verification result (drafted `k_sent`, accepted `n_acc` of them)
    void observe(int k_sent, int n_acc, float mean_conf) noexcept;
};

// ============================================================================
// Native 3-Layer DeepSeek-V4.1-Flash-1214 DSpark Drafter (TP=1 & TP=2)
// ============================================================================
class DsparkDrafter {
public:
    DsparkDrafter() = default;
    ~DsparkDrafter();
    DsparkDrafter(const DsparkDrafter&) = delete;
    DsparkDrafter& operator=(const DsparkDrafter&) = delete;

    bool init(const LoadedRankWeights& weights, int max_slots, int max_draft_k,
              const float* d_ord_cos, const float* d_ord_sin);
    void destroy();

    bool available() const noexcept { return available_; }

    // Reset per-slot DSpark SWA window state (on slot alloc/free)
    void reset_slot(int slot);

    // Copy/fork DSpark SWA window from src_slot -> dst_slot (for exact prefix cache hits!)
    void fork_slot(int src_slot, int dst_slot, int seq_len, cudaStream_t stream);

    // Rollback DSpark SWA window tracking on speculative rejection
    void rollback_slot(int slot, int new_seq_len);

    // Seed DSpark 128-token SWA window from target layers 37/38/39 taps:
    // `d_taps` is `[C, 3, 5120]` BF16 representing target positions `start_pos .. start_pos + C - 1`.
    void seed_from_taps(
        int slot,
        const __nv_bfloat16* d_taps,
        int start_pos, int C,
        kernels::MxFp8Workspace& mws,
        cudaStream_t stream
    );

    // Run 3-layer DSpark block draft for `slot` at `start_pos` given just-emitted `anchor_token`.
    // Produces `K` drafted tokens in `h_out_tokens[0..K-1]` and per-token confidence in `h_out_conf[0..K-1]`.
    // Returns actual number of drafted tokens `<= K` (may stop early if confidence drops sharply!).
    int draft_block(
        int slot,
        int32_t anchor_token,
        int start_pos,
        int K,
        kernels::MxFp8Workspace& mws,
        kernels::MoeWorkspace& moe_ws,
        comm::DirectComm& comm,
        int32_t* h_out_tokens,
        float* h_out_conf,
        cudaStream_t stream
    );

private:
    const LoadedRankWeights* weights_ = nullptr;
    const float* d_ord_cos_ = nullptr;
    const float* d_ord_sin_ = nullptr;
    bool available_ = false;
    int max_slots_ = 0;
    int max_k_ = 16;
    int heads_local_ = 64;
    int o_groups_local_ = 8;
    int i_rank_ = 2304;
    int v_local_ = kVocabSize;
    int vocab_offset_ = 0;

    // Per-slot DSpark 128-token SWA window [max_slots, 3, 128, 512] BF16 (384 KiB/slot)
    __nv_bfloat16* d_win_ = nullptr;
    std::vector<int> win_last_pos_;
    std::vector<int> win_valid_;

    // Scratch buffers for seeding (up to 128 rows) and drafting (up to max_k rows)
    __nv_bfloat16* d_main_x_   = nullptr;   // [128, 5120]
    __nv_bfloat16* d_kv_seed_  = nullptr;   // [128, 512]
    __nv_bfloat16* d_emb_      = nullptr;   // [max_k, 5120]
    __nv_bfloat16* d_h4_a_     = nullptr;   // [max_k, 4, 5120]
    __nv_bfloat16* d_h4_b_     = nullptr;   // [max_k, 4, 5120]
    float*         d_pre_a_    = nullptr;   // [max_k, 4]
    float*         d_pre_b_    = nullptr;   // [max_k, 4]
    float*         d_post_     = nullptr;   // [max_k, 4]
    float*         d_comb_     = nullptr;   // [max_k, 16]
    __nv_bfloat16* d_x_norm_   = nullptr;   // [max_k, 5120]
    __nv_bfloat16* d_x_pre_    = nullptr;   // [max_k, 5120]
    __nv_bfloat16* d_qr_       = nullptr;   // [max_k, 1280]
    __nv_bfloat16* d_q_        = nullptr;   // [max_k, heads_local * 512]
    __nv_bfloat16* d_kv_own_   = nullptr;   // [max_k, 512]
    __nv_bfloat16* d_attn_out_ = nullptr;   // [max_k, heads_local * 512]
    __nv_bfloat16* d_o_mid_    = nullptr;   // [max_k, o_groups_local * 1024]
    __nv_bfloat16* d_branch_   = nullptr;   // [max_k, 5120]
    float*         d_logits_   = nullptr;   // [max_k, V_local]
    int32_t*       d_ids_      = nullptr;   // [max_k]
    __nv_bfloat16* d_me_vec_   = nullptr;   // [256]
    float*         d_best_sc_  = nullptr;   // [1]
    int32_t*       d_best_id_  = nullptr;   // [1]
    float*         d_conf_out_ = nullptr;   // [1]
    // Block reduction scratch for markov argmax (256 blocks)
    float*         d_blk_sc_   = nullptr;   // [256]
    int32_t*       d_blk_id_   = nullptr;   // [256]
};

} // namespace ds41j::dspark
