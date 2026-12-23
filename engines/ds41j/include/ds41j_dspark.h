#pragma once
#include <cstdlib>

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

// Lightweight L1-resident 2/3/4-gram SAM Soft Prior Table (8 KiB, Graph-safe, 0 extra RoCE hops!)
struct SamSoftPriorTable {
    static constexpr int kSize = 512;
    static constexpr int kMask = kSize - 1;
    uint64_t keys[kSize];    // 0 = empty; tagged FNV-1a hash for 2/3/4-gram
    int32_t  toks[kSize];    // predicted next token id
    float    boosts[kSize];  // logit boost (+1.0 .. +3.0)
    int32_t  init_ctx[4];    // trailing 4 tokens (oldest..newest)
    int32_t  init_ctx_len;   // 0..4
    float    scale;          // 0.0f = disabled
};

// ============================================================================
// Skeleton SAM (Online Suffix Automaton / N-gram Copy Drafter)
// Zero GPU cost (< 0.02 ms CPU): detects exact prompt/history continuations
// during agentic code edits, tool schemas, JSON structures, and multi-turn quotes.
// ============================================================================
class SkeletonSam {
public:
    void reset();
    void release();   // reset and release hash table storage (PR #38, credit @Blackwellboy)
    void feed(const int32_t* tokens, int count);
    void feed_one(int32_t tok, bool index_gap = true);
    // Attempts to draft up to `max_k` tokens continuing the current tail.
    // Supports Exact 4-gram/3-gram Conservative Diff-Stopping + Zero-Tokenizer Gap-Skeleton Diff-Stopping!
    int draft(int max_k, int32_t* out_tokens, int min_match_len = 4,
              int* out_match_len = nullptr, bool* out_diff_verified = nullptr) const;

    // Zero-cost exact + Gap-Skeleton + Baker tail extension on top of DSpark's just-drafted block!
    int draft_with_suffix(const int32_t* extra, int extra_len, int max_k, int32_t* out_tokens,
                          int min_match_len = 4, int* out_match_len = nullptr,
                          bool* out_diff_verified = nullptr) const;
    int extend_tail(int32_t* draft_buf, int cur_k, int max_k, int min_match_len = 6,
                    bool* out_diff_verified = nullptr) const;
    void build_soft_prior(SamSoftPriorTable& out, const int32_t* extra = nullptr,
                          int extra_len = 0, float scale = 1.0f) const;

    size_t length() const noexcept { return hist_.size(); }

    struct Entry {
        int32_t pos[4] = {-1, -1, -1, -1};
        uint8_t next_idx = 0;
        uint8_t hits     = 0;
    };

private:
    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, Entry> index4_;
    std::unordered_map<uint64_t, Entry> index3_;
    std::unordered_map<uint64_t, Entry> index_gap_;
    std::unordered_map<uint64_t, Entry> index_gap2_;
    // Baker Parameterized Renaming SAM (zero-tokenizer structural literal/parameter bijection!)
    std::unordered_map<int32_t, uint32_t> tok_freq_;
    std::unordered_map<uint64_t, Entry>   index_lit2_;

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept;
    static uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept;
    int probe_impl(const int32_t* extra, int extra_len, int max_k, int32_t* out_tokens,
                   int min_match_len, int* out_match_len, bool* out_diff_verified) const;
};

// ============================================================================
// Online-EMA C1StepTimeModel (Live Wall-Clock Calibration of T_draft & T_verify
// for Spark GB10 UMA Renewal Planner)
// ============================================================================
struct C1StepTimeModel {
    double verify_base_ms       = 29.0;
    double verify_prior_base_ms = 29.0;
    double verify_slope_ms      = 4.8;
    double verify_batch_slot_ms = 2.0;
    double batch_base_ms        = 14.0;  // Wave 4D: concave MoE coupon-collector B>1 verify model (never poisoned by B=1 vs!)
    double batch_exp_ms         = 0.45;  // ms per expected unique routed expert u(M) = 384*(1 - (378/384)^M)
    double batch_lin_ms         = 0.50;  // ms per row for non-MoE dense/attn/AR work
    double batch_scale          = 1.00;  // online multiplicative calibration (preserves concave MoE sharing curvature!)
    double draft_base_ms        = 2.2;
    double draft_per_k_ms       = 0.12;
    double draft_b_slope        = 0.25;
    int    m1_obs               = 0;
    int    verify_obs           = 0;
    int    batch_obs            = 0;
    int    draft_obs            = 0;

    void init_priors(int world_size) noexcept {
        if (world_size >= 4) {
            verify_base_ms       = 13.0;
            verify_prior_base_ms = 13.0;
            verify_slope_ms      = 2.65;
            verify_batch_slot_ms = 0.65;
            batch_base_ms        = 11.5;
            batch_exp_ms         = 0.50;
            batch_lin_ms         = 0.68;
            batch_scale          = 1.00;
            draft_base_ms        = 2.05;
            draft_per_k_ms       = 0.12;
            draft_b_slope        = 0.18;
        } else if (world_size >= 2) {
            verify_base_ms       = 17.5;
            verify_prior_base_ms = 17.5;
            verify_slope_ms      = 3.25;
            verify_batch_slot_ms = 1.6;
            batch_base_ms        = 14.0;
            batch_exp_ms         = 0.36;
            batch_lin_ms         = 0.92;
            batch_scale          = 1.00;
            draft_base_ms        = 1.45;
            draft_per_k_ms       = 0.05;
            draft_b_slope        = 0.22;
        } else {
            verify_base_ms       = 27.6;
            verify_prior_base_ms = 27.6;
            verify_slope_ms      = 5.10;
            verify_batch_slot_ms = 2.2;
            batch_base_ms        = 18.0;
            batch_exp_ms         = 0.64;
            batch_lin_ms         = 1.25;
            batch_scale          = 1.00;
            draft_base_ms        = 2.05;
            draft_per_k_ms       = 0.08;
            draft_b_slope        = 0.25;
        }
        m1_obs     = 0;
        verify_obs = 0;
        batch_obs  = 0;
        draft_obs  = 0;
    }

    static double eff_dm_fn_f(double M, int B = 1) noexcept {
        if (M <= 1.0) return 0.0;
        const double sb = (B <= 1) ? 1.0 : (1.0 + 0.015 * static_cast<double>(std::min(B - 1, 15)));
        const double b1 = 3.0 * sb;
        const double b2 = 4.0 * sb;
        const double b3 = 8.0 * sb;
        const double b4 = 16.0;
        const double b5 = 32.0;
        const double dm = M - 1.0;
        const double d1 = (dm < b1) ? dm : b1;
        const double r1 = (dm > b1) ? (dm - b1) : 0.0;
        const double d2 = (r1 < b2) ? r1 : b2;
        const double r2 = (r1 > b2) ? (r1 - b2) : 0.0;
        const double d3 = (r2 < b3) ? r2 : b3;
        const double r3 = (r2 > b3) ? (r2 - b3) : 0.0;
        const double d4 = (r3 < b4) ? r3 : b4;
        const double r4 = (r3 > b4) ? (r3 - b4) : 0.0;
        const double d5 = (r4 < b5) ? r4 : b5;
        const double r5 = (r4 > b5) ? (r4 - b5) : 0.0;
        return d1 + 0.68 * d2 + 0.50 * d3 + 0.24 * d4 + 0.14 * d5 + 0.09 * r5;
    }

    static double eff_dm_fn(int M, int B = 1) noexcept {
        return eff_dm_fn_f(static_cast<double>(M), B);
    }

    double batch_raw_ms(double M_eff) const noexcept {
        static const bool use_zipf = []() {
            const char* e = std::getenv("DS41J_BATCH_ZIPF");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        const double m = std::max(1.0, M_eff);
        // Wave 4H: Real MoE routing is Zipfian (~160 effective active experts vs 384 uniform),
        // matching measured 4x/2x/1x v_ms(24..64) curves without over-drafting on 1x/2x B=8/16!
        const double u_exp = use_zipf
            ? (160.0 * (1.0 - std::pow(154.0 / 160.0, m)))
            : (384.0 * (1.0 - std::pow(378.0 / 384.0, m)));
        return batch_base_ms + batch_exp_ms * u_exp + batch_lin_ms * m;
    }

    void observe_verify(int M, double ms, int B = 1) noexcept {
        if (M <= 0 || ms <= 0.1 || ms > 5000.0) return;
        if (B > 1) {
            const double raw = batch_raw_ms(static_cast<double>(M));
            const double obs_sc = std::max(0.65, std::min(1.60, ms / std::max(1.0, raw)));
            const double alpha  = (batch_obs < 8) ? 0.20 : 0.10;
            batch_scale = (1.0 - alpha) * batch_scale + alpha * obs_sc;
            ++batch_obs;
            return;
        }
        if (M == 1) {
            const double alpha = (m1_obs < 4) ? 0.35 : 0.15;
            verify_base_ms = std::max(4.0, std::min(80.0, (1.0 - alpha) * verify_base_ms + alpha * ms));
            ++m1_obs;
        } else {
            const double alpha = (verify_obs < 8) ? 0.20 : 0.10;
            const double eff_dm = eff_dm_fn(M);
            const double pred = verify_base_ms + verify_slope_ms * eff_dm;
            const double err  = ms - pred;
            if (m1_obs == 0) {
                const double lo_b = std::max(4.0, 0.85 * verify_prior_base_ms);
                const double hi_b = std::min(80.0, 1.04 * verify_prior_base_ms);
                verify_base_ms = std::max(lo_b, std::min(hi_b, verify_base_ms + 0.25 * alpha * err));
            }
            if (m1_obs > 0 || M >= 4) {
                const double obs_slope = (ms - verify_base_ms) / std::max(1.0, eff_dm);
                const double max_sl = (verify_base_ms < 28.0) ? 6.2 : 8.5;
                const double clamped_slope = std::max(0.6, std::min(max_sl, obs_slope));
                const double s_alpha = (M >= 4) ? alpha : (0.20 * alpha);
                verify_slope_ms = std::max(0.6, std::min(max_sl, (1.0 - s_alpha) * verify_slope_ms + s_alpha * clamped_slope));
            }
        }
        ++verify_obs;
    }

    void observe_draft(int K, double ms, int B = 1) noexcept {
        if (K <= 0 || ms <= 0.05 || ms > 1000.0) return;
        if (B <= 1) {
            const int n_rounds = std::max(1, (K + kDsparkBlock - 1) / kDsparkBlock);
            if (n_rounds > 1) return;
            const double alpha = (draft_obs < 8) ? 0.25 : 0.12;
            const double pred = draft_base_ms + draft_per_k_ms * static_cast<double>(K);
            const double err  = ms - pred;
            draft_base_ms  = std::max(0.4, std::min(20.0, draft_base_ms  + 0.85 * alpha * err));
            draft_per_k_ms = std::max(0.02, std::min(0.80, draft_per_k_ms + 0.15 * alpha * (err / static_cast<double>(K))));
            ++draft_obs;
        } else {
            const double base_k = std::max(0.4, draft_base_ms + draft_per_k_ms * static_cast<double>(K));
            const double obs_bs = (ms / base_k - 1.0) / static_cast<double>(B - 1);
            const double cl_bs  = std::max(0.05, std::min(1.50, obs_bs));
            draft_b_slope = 0.80 * draft_b_slope + 0.20 * cl_bs;
        }
    }

    double verify_ms(int M, int B = 1) const noexcept {
        if (B > 1) return batch_scale * batch_raw_ms(static_cast<double>(M));
        if (M <= 1) return verify_base_ms;
        return verify_base_ms + verify_slope_ms * eff_dm_fn(M, 1);
    }

    double verify_ms_f(double M_eff, int B = 1) const noexcept {
        if (B > 1) return batch_scale * batch_raw_ms(M_eff);
        if (M_eff <= 1.0) return verify_base_ms;
        return verify_base_ms + verify_slope_ms * eff_dm_fn_f(M_eff, 1);
    }

    double draft_ms(int K, int B = 1) const noexcept {
        if (K <= 0) return 0.0;
        const double b1 = draft_base_ms + draft_per_k_ms * static_cast<double>(K);
        return b1 * (1.0 + draft_b_slope * static_cast<double>(std::max(0, B - 1)));
    }
};

// Multi-Fork Zero-Duplicate Y-Tree Fork Continuation + Free SAM Chaining (100% 0-ULP lossless!)
struct YTreeForkBranch {
    int     fork_depth = 0;        // Main-branch position where alt branches off
    int     fork_len   = 0;        // 0..16 ([alt_{jd}, cont_1, cont_2, ... + free SAM tail!])
    int32_t fork_toks[16]{};
    float   fork_cont_conf[15]{};  // Confidence for fork_toks[1..fork_len-1] (index fj-1)
    uint8_t fork_is_sam[16]{};     // 1 if token came from free SAM chaining on the fork branch
    float   gap        = 1e9f;     // top1_score - top2_score at fork_depth
};

struct YTreeForkOut {
    static constexpr int kMaxForks = 3;
    int             num_forks = 0;
    YTreeForkBranch forks[kMaxForks]{};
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
// Decides when a lookup copy may replace the drafter for one user, from how often copies were right in this reply. Copies are
// found for free at every step, so each one is also compared with the words the step produced when the drafter was used instead.
struct CopyJudge {
    static constexpr int kClasses = 7;
    float ok[kClasses]{}, bad[kClasses]{};
    int   world_size_ = 1;
    void reset(int world_size = 1) noexcept {
        world_size_ = world_size;
        static constexpr float kPrior[kClasses] = {0.512f, 0.480f, 0.543f, 0.732f, 0.9605f, 0.978f, 0.984f};
        for (int c = 0; c < kClasses; ++c) { ok[c] = 20.0f * kPrior[c]; bad[c] = 20.0f - ok[c]; }
    }
    // 0, 1: two earlier places agree on under 6 words, on 6 and up; else by how many words before the copy match:
    // under 6, under 10, under 16, under 32, 32 and up. A long match is strong proof by itself, so it starts out trusted.
    static int cls(int len, int match_len, bool verified) noexcept {
        if (verified) return len < 6 ? 0 : 1;
        return match_len < 6 ? 2 : match_len < 10 ? 3 : match_len < 16 ? 4 : match_len < 32 ? 5 : 6;
    }
    void note(int len, int match_len, bool verified, int right, bool missed) noexcept {
        const int c = cls(len, match_len, verified);
        ok[c] = 0.8f * ok[c] + static_cast<float>(right); bad[c] = 0.8f * bad[c] + (missed ? 1.0f : 0.0f);
    }
    // Words to copy (0: use the drafter). `words_per_ms` is the speed the copy has to beat.
    int choose(int len, int match_len, bool verified, double words_per_ms) const noexcept {
        const int c = cls(len, match_len, verified);
        const double p = ok[c] / (ok[c] + bad[c]);
        double reach = 1.0, words = 1.0, best = 0.0;
        int best_k = 0;
        for (int k = 1; k <= len; ++k) {
            reach *= p; words += reach;
            const double gain = words - words_per_ms * row_ms(1 + k);
            if (k >= 2 && gain > best) { best = gain; best_k = k; }
        }
        return best_k;
    }
    // Measured graphed step time on 1x, 2x, and 4x DGX Spark, by rows checked.
    double row_ms(int rows) const noexcept {
        static constexpr int    kM[]     = {3, 7, 12, 17, 22, 32};
        static constexpr double kMs4x[]  = {20.0, 29.0, 39.5, 48.0, 56.0, 68.0};
        static constexpr double kMs2x[]  = {24.8, 30.5, 44.5, 53.0, 59.5, 76.0};
        static constexpr double kMs1x[]  = {38.8, 46.5, 73.5, 86.0, 96.5, 125.0};
        const double* kMs = (world_size_ >= 4) ? kMs4x : ((world_size_ >= 2) ? kMs2x : kMs1x);
        if (rows <= kM[0]) return kMs[0];
        for (int i = 1; i < 6; ++i)
            if (rows <= kM[i]) return kMs[i - 1] + (kMs[i] - kMs[i - 1]) * (rows - kM[i - 1]) / (kM[i] - kM[i - 1]);
        return kMs[5];
    }
};

struct AdaptiveDepthController {
    static constexpr int kMaxDepth       = 31; // Wave 3C: COPY=32 verbatim SAM depth (0 ms GPU draft cost -> up to 31!)
    static constexpr int kMaxDsparkDepth = 7;  // Wave 5B: Up to D=7 on discrete GPUs (UMA uses multi-round iterative DSpark up to 15!)
    static constexpr int kUmaTrackMax    = 24;
    float q_ema[kMaxDepth + 1]{};       // conditional acceptance prob at pos 1..31 (RTX PRO)
    float ema_pos_acc[kUmaTrackMax]{};  // Spark UMA per-position Bernoulli EMA (0..23)
    float ema_cont         = 0.72f;
    float ema_accept_len   = 3.2f;
    float conf_bias        = 0.0f;      // Online Platt logit-bias calibration for mtp_2_confidence_head
    int   conf_obs         = 0;
    int   steps_seen       = 0;
    int   zero_streak      = 0;
    int   cooldown_steps   = 0;
    int   skip_streak      = 0;
    float draft_base_ms    = 0.80f;
    float draft_per_tok_ms = 0.08f;
    float ver_base_ms      = 12.0f;
    float ver_per_tok_ms   = 0.60f;
    float ema_accept_rate  = 0.65f;
    int   cur_k            = 5;
    int   steps_since_spec = 0;
    bool  is_uma_mode      = false;
    CopyJudge copies;

    AdaptiveDepthController() { reset(1, false); }

    void reset(int world_size = 1, bool is_uma = false) {
        is_uma_mode = is_uma;
        q_ema[0] = 1.0f;
        float p = 0.78f;
        for (int j = 1; j <= kMaxDepth; ++j) {
            q_ema[j] = p;
            p = std::max(0.25f, p * 0.92f);
        }
        static constexpr float kUmaPriors[kUmaTrackMax] = {
            0.84f, 0.78f, 0.72f, 0.66f, 0.58f,
            0.55f, 0.52f, 0.50f, 0.48f, 0.46f,
            0.44f, 0.42f, 0.40f, 0.38f, 0.36f,
            0.35f, 0.34f, 0.33f, 0.32f, 0.31f,
            0.30f, 0.30f, 0.30f, 0.30f
        };
        for (int j = 0; j < kUmaTrackMax; ++j) ema_pos_acc[j] = kUmaPriors[j];
        ema_cont         = 0.72f;
        ema_accept_len   = 3.2f;
        conf_bias        = 0.0f;
        conf_obs         = 0;
        steps_seen       = 0;
        zero_streak      = 0;
        cooldown_steps   = 0;
        skip_streak      = 0;
        copies.reset(world_size);
        if (is_uma) {
            if (world_size >= 2) {
                draft_base_ms    = 1.45f;
                draft_per_tok_ms = 0.05f;
                ver_base_ms      = 17.5f;
                ver_per_tok_ms   = 3.25f;
            } else {
                draft_base_ms    = 2.05f;
                draft_per_tok_ms = 0.08f;
                ver_base_ms      = 27.6f;
                ver_per_tok_ms   = 5.10f;
            }
        } else if (world_size >= 4) {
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
        ema_accept_rate  = 0.72f;
        cur_k            = 5;
        steps_since_spec = 0;
    }

    // Choose optimal Dinkelbach K* in [0, max_k] (discrete RTX PRO path)
    int choose_k(int max_k, bool sam_hit, int sam_len, int batch_size = 1) noexcept;

    // Update per-position conditional EMAs & live timing model from verified step (discrete RTX PRO path)
    void observe(int k_sent, int n_acc, float mean_conf,
                 float draft_ms = 0.0f, float ver_ms = 0.0f, bool was_sam = false,
                 int total_rows = 0, int total_draft_rows = 0) noexcept;

    // Spark GB10 UMA Platt-Calibrated Renewal Planner API
    float calibrate_conf(float raw_conf) const noexcept;
    void  observe_conf(int k_sent, int n_acc, const float* raw_confs) noexcept;
    int   choose_k_uma(int max_k, bool sam_hit, int sam_len, int sam_match_len, bool sam_diff_verified,
                       const C1StepTimeModel& tm, int active_batch = 1, bool* out_use_sam = nullptr) noexcept;
    void  observe_uma(int k_sent, int n_acc, float mean_conf, bool from_sam = false) noexcept;
    void  observe_skip() noexcept;
};

// Fixed-address per-row device metadata for CUDA-Graph-captured 3-layer DSpark drafting (B=1..16!)
struct DsparkMeta {
    int32_t slot[kMaxVerifyRows];
    int32_t start_pos[kMaxVerifyRows];
    int32_t win_v[kMaxVerifyRows];
    int32_t seg_base[kMaxVerifyRows];
    int32_t seg_len[kMaxVerifyRows];
    uint64_t draw_seed[kMaxVerifyRows];    // temperature > 0: the sampler's draw for each head row, see ds41j_draw.h
    uint64_t draw_step[kMaxVerifyRows];
    float    draw_temp[kMaxVerifyRows];    // 0: draft the likeliest words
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

struct alignas(16) DsparkBaseTop2Uma {
    float   v1;
    int32_t i1;
    float   v2;
    int32_t i2;
};

struct alignas(16) DsparkUmaMarkovState {
    int32_t cur_tok[kMaxBatchSlots];
    int32_t stopped[kMaxBatchSlots];
    int32_t out_emitted[kMaxBatchSlots];
    int32_t k_req[kMaxBatchSlots];
    int32_t out_tok[kMaxBatchSlots][8];
    float   out_conf[kMaxBatchSlots][8];
    int32_t alt_id[8];
    float   alt_gap[8];
    int32_t batch_alt_id[kMaxBatchSlots][8];   // Wave 4C: per-slot top-2 alternative token for Batched Y-Tree!
    float   batch_alt_gap[kMaxBatchSlots][8];  // Wave 4C: per-slot (top1 - top2) logit gap for Batched Y-Tree!
    int32_t fork_row_base[kMaxBatchSlots];     // Wave 4C: per-fork base row in R1 shortlist (b * K_r1 + jd_b + 1)
    int32_t sp_ctx[4][4];    // [slot 0..3][0..3] live trailing 4-token context for in-graph SAM Soft Prior
    int32_t sp_ctx_len[4];
    float   reach = 1.0f;         // chance, by the drafter's own confidence, that every main-chain token so far is right
    float   min_reach = 0.0f;     // stop the main chain below this (0: off)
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
              const double* d_ord_inv_freq,
              comm::DirectComm* comm = nullptr, cudaStream_t stream = nullptr,
              const AffineLinear* embed_full = nullptr,
              cublasLtHandle_t lt_handle = nullptr);
    void destroy();

    bool available() const noexcept { return available_; }

    // HFD-1214 Lite (Per-Slot L2-Resident Rank-16 Fast-Weights on Spark UMA; 0 B on RTX PRO)
    bool hfd_active() const noexcept { return hfd_enabled_ && d_hfd_F_ != nullptr && d_hfd_b_ != nullptr; }
    void reset_hfd_slot(int slot, cudaStream_t stream);
    void copy_hfd_slot(int src_slot, int dst_slot, cudaStream_t stream);
    void prime_hfd_prompt(int slot, const int32_t* d_prompt_tokens, int num_tokens, cudaStream_t stream);
    void update_hfd_greedy_miss(int slot, int32_t prev_tok, int32_t target_tok, int32_t draft_tok, cudaStream_t stream);

    // Reset per-slot DSpark SWA window state (on slot alloc/free)
    void reset_slot(int slot);

    // Copy/fork DSpark SWA window from src_slot -> dst_slot (for exact prefix cache hits!)
    void fork_slot(int src_slot, int dst_slot, int seq_len, cudaStream_t stream);
    void capture_slot_host(int slot, std::vector<uint16_t>& win_host, int& last_pos, int& valid, cudaStream_t stream) const;
    void restore_slot_host(int slot, const std::vector<uint16_t>& win_host, int last_pos, int valid, cudaStream_t stream);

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

    // Spark UMA Wave-9.16d/10 Supercharged Single-Slot Drafter:
    //   1-Graph 3-Layer Body (via RoCE Ring!) + Layer-0 Noise Dedup + Pruned mtp.2 + SVD/I4 Proposal Head +
    //   16-lane uint4 INT8 __dp4a Markov + HFD-1214 Lite + Multi-Depth Y-Tree Fork + Fork/Sandwich/Inter-Round SAM!
    // Temperature and seed of request b of the next draft call (temperature 0: draft the likeliest words).
    // DS41J_DRAW_SCALE: how strongly the draw steers the drafter (1: as strongly as the sampler; 0.7 gave the most words a step).
    // It only changes how often guesses are right.
    void set_draw(int b, float temp, uint64_t seed) {
        static const float scale = [] { const char* e = std::getenv("DS41J_DRAW_SCALE"); return (e && *e) ? static_cast<float>(std::atof(e)) : 0.7f; }();
        draw_temp_[b] = temp > 1e-6f ? temp * scale : 0.0f; draw_seed_[b] = seed;
    }

    int draft_block_uma_v2(
        int slot,
        int32_t anchor_token,
        int start_pos,
        int K,
        kernels::MxFp8Workspace& mws,
        kernels::MoeWorkspace& moe_ws,
        comm::DirectComm& comm,
        int32_t* h_out_tokens,
        float* h_out_conf,
        cudaStream_t stream,
        YTreeForkOut* fork_out = nullptr,
        const SkeletonSam* sam = nullptr,
        const int32_t* sam_prefix = nullptr,
        int sam_prefix_len = 0,
        uint8_t* h_out_is_sam = nullptr,
        float conf_bias = 0.0f,
        cudaStream_t stream_aux = nullptr,
        cudaEvent_t  ev_mhc_go = nullptr,
        cudaEvent_t  ev_mhc_done = nullptr,
        cudaEvent_t  ev_shr_done = nullptr,
        float iter_hurdle = 0.0f,
        int sam_max_k = -1,
        int iter_blocks_override = -1
    );

    // Spark UMA Wave-9.16d/10 + Wave 4C Supercharged Batched Drafter (B=2..16):
    //   1-Graph 3-Layer Body + Layer-0 Dedup (M_ded = B+1) + Batched Top-2 INT8 __dp4a Markov +
    //   Zero-Body Batched Y-Tree Fork Continuations + Fixed-Bucket Round-2 (K=6..10) + HFD-1214 Lite!
    void draft_block_batch_uma_v2(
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
        cudaEvent_t  ev_shr_done = nullptr,
        YTreeForkOut* out_forks = nullptr,
        const float*  conf_biases = nullptr
    );

    // Legacy Spark UMA Iterative Multi-Round DSpark wrapper (delegates cleanly)
    int draft_block_uma_ext(
        int slot,
        int32_t anchor_token,
        int start_pos,
        int max_k,
        const int32_t* sam_prefix,
        int sam_prefix_len,
        const SkeletonSam* sam,
        kernels::MxFp8Workspace& mws,
        kernels::MoeWorkspace& moe_ws,
        comm::DirectComm& comm,
        int32_t* h_out_tokens,
        float* h_out_conf,
        cudaStream_t stream,
        cudaStream_t stream_aux = nullptr,
        cudaEvent_t  ev_mhc_go = nullptr,
        cudaEvent_t  ev_mhc_done = nullptr,
        cudaEvent_t  ev_shr_done = nullptr
    );

private:
    const LoadedRankWeights* weights_ = nullptr;
    const AffineLinear* embed_full_ = nullptr;
    const double* d_ord_inv_freq_ = nullptr;
    bool available_ = false;
    int max_slots_ = 0;
    int max_k_ = 16;
    int heads_local_ = 64;
    int o_groups_local_ = 8;
    int i_rank_ = 2304;
    int v_local_ = kVocabSize;
    int vocab_offset_ = 0;

    // Spark UMA-only fast-path buffers (0 B allocated on RTX PRO!)
    static constexpr int kHfdRank = 16;
    static constexpr int kSvdRank = 256;
    int8_t*               d_mh_i8_          = nullptr; // [V_local, 256]
    float*                d_mh_sc_          = nullptr; // [V_local]
    uint8_t*              d_mh_i4_          = nullptr; // [V_local, 128] top 4 bits of mh_i8 (first pass, DS41J_MARKOV_I4=0: off)
    float*                d_mh_e2_          = nullptr; // [V_local] residual L2 norm of 4-bit truncation, times mh_sc
    float*                d_mh_l2_          = nullptr; // [V_local] exact ||mh_i8[v]||_2 * mh_sc[v] (CS bound!)
    float                 mh_l2_max_        = 0.0f;    // max_v d_mh_l2_[v]
    DsparkBaseTop2Uma*    d_base_top2_uma_  = nullptr; // [32] exact (v1, i1, v2, i2) of base_logits per row
    double*               d_blk_sc_uma_     = nullptr; // [16 * 256]
    int32_t*              d_blk_id_uma_     = nullptr; // [16 * 256]
    int32_t*              h_cur_toks_pin_   = nullptr; // [16] mapped-pinned (zero DMA handoff!)
    int32_t*              d_cur_toks_uma_   = nullptr; // [16]
    int32_t*              h_b_slot_pin_     = nullptr; // [16] mapped-pinned slot ids (graph-safe HFD!)
    int32_t*              d_b_slot_uma_     = nullptr; // [16]
    DsparkUmaMarkovState* h_uma_mk_pin_     = nullptr; // mapped-pinned zero-sync GPU Markov state!
    DsparkUmaMarkovState* d_uma_mk_pin_     = nullptr;
    SamSoftPriorTable*    h_sam_sp_pin_     = nullptr; // mapped-pinned 8 KiB SAM Soft Prior table!
    SamSoftPriorTable*    d_sam_sp_         = nullptr;
    void*                 d_uma_cand_local_ = nullptr; // [8] DsparkCand2Uma (256B) for in-graph RoCE ring!
    void*                 d_uma_cand_peer_  = nullptr; // [8] DsparkCand2Uma (256B) for in-graph RoCE ring!
    void*                 h_cand2_pin_      = nullptr; // [16] DsparkCand2 mapped pinned
    void*                 d_cand2_pin_      = nullptr;
    bool           hfd_enabled_     = false;
    int            hfd_slots_       = 0;
    __nv_bfloat16* d_hfd_F_         = nullptr; // [hfd_slots_, V_local, 16]
    __nv_bfloat16* d_hfd_b_         = nullptr; // [hfd_slots_, V_local]
    uint8_t*       d_hfd_active_    = nullptr; // [hfd_slots_, V_local] exact per-token non-zero mask!
    int32_t*       d_hfd_prime_cnt_ = nullptr; // [V_local]
    int32_t*       d_hfd_prime_idx_ = nullptr; // [V_local]
    int32_t*       d_hfd_prime_n_   = nullptr; // [1]
    __half*        d_svd_vt_        = nullptr; // [256, 5120]
    int8_t*        d_svd_uq_        = nullptr; // [V_local, 256]
    float*         d_svd_usc_       = nullptr; // [V_local]
    float*         d_svd_z_         = nullptr; // [32, 256]
    int8_t*        d_svd_zq_        = nullptr; // [32, 256]
    float*         d_svd_zsc_       = nullptr; // [32]
    int32_t*       d_svd_cand_      = nullptr; // [32, 1024] exact shortlist vocab indices
    float*         d_svd_scores_    = nullptr; // [32, 1024] exact target Affine6/8 or I4 base logits (L2-resident!)
    uint32_t*      d_head_i2_       = nullptr; // [V_local, 80 * 4] 2-bit symmetric Lloyd-Max g64 screening head (93 MiB TP=2!)
    __half*        d_head_i2_sc_    = nullptr; // [V_local, 80] FP16 scales
    int8_t*        d_head_i2_xq_    = nullptr; // [32, 5120] INT8 g64 activation scratch
    float*         d_head_i2_xsc_   = nullptr; // [32, 80] FP32 activation scales
    bool           shortlist_ready() const noexcept { return d_svd_cand_ != nullptr && d_svd_scores_ != nullptr; }
    bool           head_i2_ready()   const noexcept { return d_head_i2_ != nullptr && d_head_i2_sc_ != nullptr && d_head_i2_xq_ != nullptr && d_head_i2_xsc_ != nullptr && shortlist_ready(); }
    bool           svd_shortlist_ready() const noexcept { return d_svd_vt_ != nullptr && d_svd_uq_ != nullptr && shortlist_ready(); }
    bool           build_head_i2_gpu(cudaStream_t stream);
    bool           build_svd_head_gpu(cublasLtHandle_t lt, cudaStream_t stream);
    // Returns active shortlist K_cand (0 if full-vocab d_logits_ should be scanned by Markov)
    int            run_proposal_lm_head(kernels::MxFp8Workspace& mws, const __nv_bfloat16* x,
                                        float* out_logits, int M, cudaStream_t stream);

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
    __nv_bfloat16* d_me_full_  = nullptr;   // [world_size * V_local, 256] replicated on RoCEv2 (0 B on 1x/PCIe!)

    // Wave 3B: L2-resident 100% exact full-vocab BF16 Markov + GPU-only P2P loop state (frees 8-32 MiB d_mh_i8!)
    DsparkTopCand*        d_blk_cand_      = nullptr;   // [kMaxBatchSlots * 512] (64 KiB)
    DsparkPinnedCand*     d_local_cand_    = nullptr;   // [kMaxBatchSlots]
    DsparkPinnedCand*     d_global_cand_   = nullptr;   // [kMaxWorld * kMaxBatchSlots]
    DsparkGpuMarkovState* d_mk_state_      = nullptr;
    DsparkGpuMarkovState* h_mk_state_pin_  = nullptr;

    // 3-Layer DSpark CUDA Graph state + pinned metadata/result buffers
    float             draw_temp_[kMaxBatchSlots] = {};
    uint64_t          draw_seed_[kMaxBatchSlots] = {};
    void fill_draw(int row, int b, uint64_t step) {
        h_meta_pin_->draw_seed[row] = draw_seed_[b]; h_meta_pin_->draw_step[row] = step; h_meta_pin_->draw_temp[row] = draw_temp_[b];
    }
    DsparkMeta*       d_meta_      = nullptr;
    DsparkMeta*       h_meta_pin_  = nullptr;
    int32_t*          d_pos_       = nullptr;   // [max_k]
    int32_t*          h_pos_pin_   = nullptr;   // [max_k]
    int32_t*          h_ids_pin_   = nullptr;   // [max_k]
    DsparkPinnedCand* h_cand_pin_  = nullptr;
    bool              disable_graphs_ = false;
    struct DraftGraphPlan {
        int      hits = 0;
        bool     captured = false;
        uint64_t ring_ops = 0;
        cudaGraphExec_t exec = nullptr;
        cudaGraphExec_t head = nullptr;   // launched before exec when set, so the GPU starts while exec is being submitted
    };
    std::unordered_map<uint32_t, DraftGraphPlan> draft_graphs_;
};

} // namespace ds41j::dspark
