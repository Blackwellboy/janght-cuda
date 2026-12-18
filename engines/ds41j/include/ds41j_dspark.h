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
    // If `out_match_len` is non-null, writes the matched suffix length (4..64).
    int draft(int max_k, int32_t* out_tokens, int min_match_len = 4, int* out_match_len = nullptr) const;

    // Wave 3C: Zero-cost 6-gram/8-gram tail extension on top of DSpark's just-drafted block!
    // Checks if the tail of (hist_ + draft_buf[0..cur_k-1]) matches an earlier span in hist_,
    // extending `draft_buf` up to `max_k` verbatim tokens at 0.0 ms GPU cost (100% lossless!).
    int extend_tail(int32_t* draft_buf, int cur_k, int max_k, int min_match_len = 6) const;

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
// Dinkelbach Online-EMA Adaptive-K Speculative Depth Controller (NEVER hard-capped!)
// Solves exact fractional-programming throughput maximization at every step:
//   K* = argmax_{K in 0..max_k} E[emit(K)] / (T_draft(K) + T_ver(K))
// using:
//  - Per-position conditional acceptance EMAs q_j = P(acc j | acc 1..j-1) (j=1..15)
//  - Live measured draft latency model T_draft(K) = a0 + a1 * K
//  - Live measured verify latency model T_ver(K)  = b0 + b1 * K
//  - Automatic K=0 backoff on pure high-entropy text (with periodic probe) and
//    unbounded K=8..15 expansion on structured code, JSON, reasoning, and SAM!
// ============================================================================
struct AdaptiveDepthController {
    static constexpr int kMaxDepth       = 31; // Wave 3C: COPY=32 verbatim SAM depth (0 ms GPU draft cost -> up to 31!)
    static constexpr int kMaxDsparkDepth = 7;  // Wave 5B: Up to D=7 (runtime-tunable via DS41J_MAX_DSPARK_DEPTH)
    float q_ema[kMaxDepth + 1]{};       // conditional acceptance prob at pos 1..31
    float draft_base_ms    = 0.80f;
    float draft_per_tok_ms = 0.08f;
    float ver_base_ms      = 12.0f;
    float ver_per_tok_ms   = 0.60f;
    float ema_accept_rate  = 0.65f;
    int   cur_k            = 5;
    int   steps_since_spec = 0;

    AdaptiveDepthController() { reset(1); }

    void reset(int world_size = 1) {
        q_ema[0] = 1.0f;
        // Smooth geometric prior across positions 1..15
        float p = 0.78f;
        for (int j = 1; j <= kMaxDepth; ++j) {
            q_ema[j] = p;
            p = std::max(0.25f, p * 0.92f);
        }
        if (world_size >= 4) {
            draft_base_ms    = 0.65f;
            draft_per_tok_ms = 0.03f;
            ver_base_ms      = 6.90f;
            ver_per_tok_ms   = 0.55f;
        } else if (world_size >= 2) {
            draft_base_ms    = 0.85f;
            draft_per_tok_ms = 0.05f;
            ver_base_ms      = 12.0f;
            ver_per_tok_ms   = 0.85f;
        } else {
            draft_base_ms    = 1.20f;
            draft_per_tok_ms = 0.08f;
            ver_base_ms      = 22.0f;
            ver_per_tok_ms   = 1.40f;
        }
        ema_accept_rate  = 0.65f;
        cur_k            = 5;
        steps_since_spec = 0;
    }

    // Choose optimal Dinkelbach K* in [0, max_k] (batch-aware across B=1..16!)
    int choose_k(int max_k, bool sam_hit, int sam_len, int batch_size = 1) noexcept;

    // Update per-position conditional EMAs & live timing model from verified step
    void observe(int k_sent, int n_acc, float mean_conf,
                 float draft_ms = 0.0f, float ver_ms = 0.0f, bool was_sam = false,
                 int total_rows = 0, int total_draft_rows = 0) noexcept;
};

// Fixed-address per-row device metadata for CUDA-Graph-captured 3-layer DSpark drafting (B=1..16!)
struct DsparkMeta {
    int32_t slot[kMaxVerifyRows];
    int32_t start_pos[kMaxVerifyRows];
    int32_t win_v[kMaxVerifyRows];
    int32_t seg_base[kMaxVerifyRows];
    int32_t seg_len[kMaxVerifyRows];
};

// Wave 3B: Fixed-address GPU-resident state for zero-intermediate-sync Top-512 Markov loop!
struct alignas(8) DsparkTopCand {
    float   v;
    int32_t i;
};

struct alignas(16) DsparkPinnedCand {
    float   sc;
    int32_t id;
    float   conf;
    int32_t pad;
};

struct DsparkGpuMarkovState {
    int32_t cur_tok[kMaxBatchSlots];
    int32_t seg_base[kMaxBatchSlots];
    int32_t seg_k[kMaxBatchSlots];
    int32_t active[kMaxBatchSlots];
    int32_t out_emitted[kMaxBatchSlots];
    int32_t out_tokens[kMaxBatchSlots][kMaxDraftPerSlot];
    float   out_conf[kMaxBatchSlots][kMaxDraftPerSlot];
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
              const double* d_ord_inv_freq);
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

    // Batched seed for B=2..16 slots in ONE main_proj + 3 wkv launch (4x faster than serial!)
    void seed_from_taps_batch(
        int B,
        const int* slots,
        const int* row_offs,
        const int* start_pos,
        const int* n_commits,
        int total_M,
        const __nv_bfloat16* d_taps,
        kernels::MxFp8Workspace& mws,
        cudaStream_t stream
    );

    // Wave 5B: Seg-10 overlapped precomputation of main_proj + main_norm + 3x wkv + fused norm+RoPE
    // for all M verify rows concurrently with affine_lm_head on stream_aux (inside Seg-10 CUDA Graph!).
    void precompute_seed_from_taps(
        int M,
        const __nv_bfloat16* d_taps,
        const int32_t* d_pos,
        kernels::MxFp8Workspace& mws,
        cudaStream_t stream
    );

    // Wave 5B: Single 1.5 us kernel to commit accepted rows from precomputed d_kv_seed_all_ -> d_win_!
    void commit_precomputed_seed_batch(
        int B,
        const int* slots,
        const int* row_offs,
        const int* start_pos,
        const int* n_commits,
        int total_M,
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

    // Batched 3-layer DSpark block draft for B=1..16 slots in ONE full-pass CUDA Graph (body + Markov loop)!
    void draft_block_batch(
        int B,
        const int* slots,
        const int32_t* anchors,
        const int* start_pos,
        const int* K_req,
        kernels::MxFp8Workspace& mws,
        kernels::MoeWorkspace& moe_ws,
        comm::DirectComm& comm,
        int32_t h_out_tokens[kMaxBatchSlots][kMaxDraftPerSlot],
        float   h_out_conf[kMaxBatchSlots][kMaxDraftPerSlot],
        int*    h_out_emitted,
        cudaStream_t stream,
        cudaStream_t stream_aux = nullptr,
        cudaEvent_t  ev_mhc_go = nullptr,
        cudaEvent_t  ev_mhc_done = nullptr,
        cudaEvent_t  ev_shr_done = nullptr
    );

private:
    const LoadedRankWeights* weights_ = nullptr;
    const double* d_ord_inv_freq_ = nullptr;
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
    __nv_bfloat16* d_main_x_      = nullptr;   // [128, 5120]
    __nv_bfloat16* d_kv_seed_     = nullptr;   // [128, 512]
    __nv_bfloat16* d_kv_seed_all_ = nullptr;   // [3, max_k, 512] (Seg-10 precomputed KV seed!)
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
    __nv_bfloat16* d_me_vec_   = nullptr;   // [kMaxBatchSlots, 256] (RoCEv2 fallback)

    // Wave 3B: L2-resident 100% exact full-vocab BF16 Markov + GPU-only P2P loop state (frees 8-32 MiB d_mh_i8!)
    DsparkTopCand*        d_blk_cand_      = nullptr;   // [kMaxBatchSlots * 512] (64 KiB)
    DsparkPinnedCand*     d_local_cand_    = nullptr;   // [kMaxBatchSlots]
    DsparkPinnedCand*     d_global_cand_   = nullptr;   // [kMaxWorld * kMaxBatchSlots]
    DsparkGpuMarkovState* d_mk_state_      = nullptr;
    DsparkGpuMarkovState* h_mk_state_pin_  = nullptr;

    // 3-Layer DSpark CUDA Graph state + pinned metadata/result buffers
    DsparkMeta*       d_meta_      = nullptr;
    DsparkMeta*       h_meta_pin_  = nullptr;
    int32_t*          d_pos_       = nullptr;   // [max_k]
    int32_t*          h_pos_pin_   = nullptr;   // [max_k]
    int32_t*          h_ids_pin_   = nullptr;   // [max_k]
    DsparkPinnedCand* h_cand_pin_  = nullptr;
    bool              disable_graphs_ = false;
    struct DraftGraphPlan {
        int  hits = 0;
        bool captured = false;
        cudaGraphExec_t exec = nullptr;
    };
    std::unordered_map<uint32_t, DraftGraphPlan> draft_graphs_;
};

} // namespace ds41j::dspark
