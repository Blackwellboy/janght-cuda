#pragma once

#include "ling33_comm.h"
#include "ling33_config.h"
#include "ling33_kernels.h"
#include "ling33_weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ling33 {

struct EngineConfig {
    std::string pack_dir;
    int         rank           = 0;
    int         world_size     = 1;       // 1 or 2
    int         max_seq_len    = 65536;
    int         prefill_chunk  = 4096;    // chunked WY/UT-32 KDA + BM=128 FP8 TC MoE prefill (reads 84 GiB experts ONCE!)
    bool        enable_dspark  = true;    // Bundled DSpark + Skeleton SAM
    int         dspark_draft_k = 5;       // 1..5 (sample_from_anchor=true: all 5 block positions draft!)
    float       dspark_conf_stop = 0.45f; // DSparkConfidenceHead adaptive stop (0 = off)
    bool        enable_graphs  = true;
    bool        reclaim_bf16   = true;    // Free temp BF16 after MXFP8 shadow build (more UMA for prefix cache!)
    int         prefix_slots   = 16;      // Branching multi-turn hybrid checkpoints (KDA 261/131 MiB + 9 MLA layers!)
    int         max_batch      = 0;       // 0 = auto (8 on TP=2, 4 on TP=1, bounded by UMA headroom), 1 = single-stream
    int         batch_slot_ctx = 8192;    // Context capacity for secondary batch slots 1..max_batch-1 (slot 0 keeps max_seq_len)
    bool        profile_layers = false;
    comm::CommConfig comm_cfg;
};

struct SamplingParams {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    int      top_k              = -1;
    uint64_t seed               = 42;
    int      max_tokens         = 256;
    bool     use_dspark         = true;
    std::vector<int32_t> stop_tokens;
    std::function<void(const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset)> logit_mask_fn;
    float    repetition_penalty = 1.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    std::function<bool()> cancel_prefill; // rank zero, at prompt piece boundaries
    int      save_len           = 0; // Save the chat after this many prompt tokens: the next turn leaves out the rest. 0 = all.
};

struct StepTiming {
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    int    prompt_tokens     = 0;
    int    cached_tokens     = 0;
    int    generated_tokens  = 0;
    int    dspark_steps      = 0;
    int    dspark_accepted   = 0;
    int    dspark_drafted    = 0;
    double ttft_ms           = 0.0;
    double avg_accept_len    = 0.0;
    double prefill_tps       = 0.0;
    double decode_tps        = 0.0;
};

struct LayerProfile {
    double kda_ms    = 0.0;
    double mla_ms    = 0.0;
    double moe_ms    = 0.0;
    double comm_ms   = 0.0;
    double lm_ms     = 0.0;
    double dspark_ms = 0.0;
    int    steps     = 0;
};

// ============================================================================
// Hybrid Sequence State: 63 KDA Recurrent Layers + 9 Sparse CSA-MLA Layers
// ============================================================================
struct KdaState {
    __nv_bfloat16* d_conv_q = nullptr; // [63, dim_loc, 3]
    __nv_bfloat16* d_conv_k = nullptr; // [63, dim_loc, 3]
    __nv_bfloat16* d_conv_v = nullptr; // [63, dim_loc, 3]
    float*         d_ssm    = nullptr; // [63, h_loc, 128, 128] FP32 (261 MiB TP=1, 131 MiB TP=2!)

    // Zero-journal verify backup for M <= 6 DSpark verify (1x backup = 261 MiB instead of 6x = 1.56 GiB!)
    __nv_bfloat16* d_j_conv_q = nullptr; // [63, dim_loc, 3] final conv backup
    __nv_bfloat16* d_j_conv_k = nullptr; // [63, dim_loc, 3]
    __nv_bfloat16* d_j_conv_v = nullptr; // [63, dim_loc, 3]
    float*         d_j_ssm    = nullptr; // [63, h_loc, 128, 128] final SSM backup (1x!)
    __nv_bfloat16* d_j_qkv    = nullptr; // [63, 6, 5*dim_loc + h_loc] saved verify qkvfgb (31 MiB!)
};

struct MlaState {
    __nv_bfloat16* d_kv_cache[kNumMlaLayers]{};   // [max_seq_len, 576]
    __nv_bfloat16* d_idx_k[kNumMlaLayers]{};      // [max_blocks, 128]
    __nv_bfloat16* d_k_buf[kNumMlaLayers]{};      // [4, 128] partial block staging
    __nv_bfloat16* d_kg_buf[kNumMlaLayers]{};     // [4, 128] partial block staging

    // 6-slot rollback journal for partial block staging (exact 0-ULP > 2052 ctx!)
    __nv_bfloat16* d_saved_k_buf[kNumMlaLayers]{};  // [6, 4, 128]
    __nv_bfloat16* d_saved_kg_buf[kNumMlaLayers]{}; // [6, 4, 128]
};

// Compact Hybrid Branching Prefix Cache Checkpoint!
// Stores exact KDA recurrent+conv snapshot + 9 MLA layer KV slices [0..seq_len) + DSpark SWA ring!
struct HybridCheckpoint {
    std::vector<int32_t> tokens;
    uint64_t lru_stamp = 0;
    void*    d_blob    = nullptr;
    size_t   bytes     = 0;
    int      dspark_len = 0; // tokens the drafter had seen; its ring is at the end of d_blob
    // Also stores the last token's logits/taps so 100% cache hit needs 0 prefill tokens!
    std::vector<float>   last_logits_host;
};

// ============================================================================
// Ling-3.3-flash Native Blackwell Engine (TP=1 JANGT1.5 / TP=2 JANGHT3.0)
// ============================================================================
class Ling33Engine {
public:
    Ling33Engine();
    ~Ling33Engine();
    Ling33Engine(const Ling33Engine&) = delete;
    Ling33Engine& operator=(const Ling33Engine&) = delete;

    bool init(const EngineConfig& cfg, std::string* err = nullptr);
    void destroy();

    int  rank() const noexcept { return cfg_.rank; }
    int  world_size() const noexcept { return cfg_.world_size; }
    int  max_seq_len() const noexcept { return cfg_.max_seq_len; }
    int  max_batch_size() const noexcept { return max_batch_size_; }
    bool has_dspark() const noexcept { return weights_.dspark.loaded && cfg_.enable_dspark; }
    const ModelWeights& weights() const noexcept { return weights_; }
    const comm::DirectComm& comm() const noexcept { return comm_; }

    void reset_sequence();

    // Forward `n` tokens, updating 63 KDA + 9 MLA states and tapping layers {55, 63, 71} for DSpark.
    bool forward_tokens(
        const int32_t* tokens, int n, int logit_rows,
        float* out_logits_f32_host,
        bool record_rollback = false,
        int32_t* out_greedy_toks = nullptr,
        bool commit_dspark = true);

    bool rollback_verify(int retained, int verify_n);

    bool generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_ids,
        StepTiming* timing = nullptr,
        std::function<bool(int32_t)> on_token = nullptr);

    // Lockstep multi-sequence continuous batch benchmark/execution helper (B in 1..max_batch_size())
    bool generate_batch(
        const std::vector<std::vector<int32_t>>& prompts,
        const SamplingParams& params,
        std::vector<std::vector<int32_t>>& out_ids,
        double* out_decode_ms = nullptr,
        double* out_prefill_ms = nullptr);

    bool compute_prompt_nll(const std::vector<int32_t>& tokens, double& out_nll, bool step_by_step_m1 = false);

    int  run_worker_loop();
    void stop_workers();

    void reset_profile();
    LayerProfile get_profile() const;

    // Bundled DSpark + Skeleton SAM API (implemented in ling33_dspark.cu)
    bool dspark_init(std::string* err);
    void dspark_destroy();
    void dspark_reset();
    size_t dspark_ring_bytes() const; // one layer; 0 without a drafter
    void dspark_save(uint8_t* d_dst) const;
    void dspark_restore(const uint8_t* d_src, int kv_len);
    int  dspark_len() const;
    void dspark_commit_taps(const __nv_bfloat16* d_h55, const __nv_bfloat16* d_h63,
                            const __nv_bfloat16* d_h71, int n_tokens);
    bool dspark_propose(
        int32_t anchor_tok,
        const std::vector<int32_t>& history,
        int draft_k,
        float temperature, float top_p, int top_k, uint64_t& rng_state,
        std::vector<int32_t>& out_draft_toks,
        std::vector<float>* out_draft_probs = nullptr,
        int sam_max_k = -1);

private:
    EngineConfig     cfg_;
    ModelWeights     weights_;
    comm::DirectComm comm_;
    KdaState         kda_state_{};
    MlaState         mla_state_{};
    LayerProfile     prof_{};
    bool             save_refused_ = false; // said once that there is no room for saved chats

    int                  seq_len_ = 0;
    int                  saved_seq_len_ = 0;
    int                  kda_bank_ = 0;
    int                  max_batch_size_ = 1;
    int                  batch_slot_ctx_ = 0;
    std::array<int, 16>  slot_seq_len_{};
    std::array<int, 16>  slot_max_ctx_{};
    __nv_bfloat16*       d_ex_conv_q_ = nullptr; // [max_batch-1, 63, dim_loc, 3]
    __nv_bfloat16*       d_ex_conv_k_ = nullptr;
    __nv_bfloat16*       d_ex_conv_v_ = nullptr;
    float*               d_ex_ssm_    = nullptr; // [max_batch-1, 63, h_loc, 128, 128]
    std::vector<MlaState> mla_slots_;
    void*                d_mla_tables_ = nullptr; // [9] MlaBatchTable on GPU
    size_t               kda_conv_slot_stride_ = 0;
    size_t               kda_ssm_slot_stride_  = 0;
    std::vector<int32_t> token_history_;
    std::vector<float>   live_last_logits_;
    int                  live_last_logits_len_ = -1;

    cudaStream_t     stream_ = nullptr;
    uint8_t*         d_prefill_arena_ = nullptr;
    size_t           prefill_arena_bytes_ = 0;
    double           ema_acc_ = 3.5;
    kernels::Mxfp8Workspace    mxfp8_ws_;
    kernels::MoeScratch        moe_sc_;
    kernels::KdaPrefillScratch kda_sc_;
    kernels::MlaScratch        mla_sc_;

    struct Workspace;
    std::unique_ptr<Workspace> ws_;

    struct DsparkWorkspace;
    DsparkWorkspace* dspark_ws_ = nullptr;

    struct BatchScheduler;
    std::unique_ptr<BatchScheduler> sched_;

    // Multi-turn hybrid branching prefix cache
    std::vector<HybridCheckpoint> checkpoints_;
    uint64_t lru_clock_ = 0;
    int  find_best_checkpoint(const std::vector<int32_t>& prompt_ids, int& out_match_len) const;
    bool restore_checkpoint(int slot_idx);
    void save_checkpoint_current(const float* last_logits_opt);

    void reset_slot(int slot);
    bool prefill_slot(int slot, const int32_t* tokens, int n, float* out_logits_host, int32_t* out_greedy_tok);
    bool forward_batch_step(const int32_t* slot_ids, const int32_t* tokens, int B,
                            float* out_logits_host, int32_t* out_greedy_toks, bool commit_dspark = false);
    bool forward_batch_impl(int B, bool capture_safe, bool exact_full_logits);
    bool generate_solo(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_ids,
        StepTiming* timing,
        std::function<bool(int32_t)> on_token);

    bool forward_chunk_impl(const int32_t* d_toks, int n, int pos0, int logit_rows,
                            bool record_rollback, bool capture_safe, bool exact_full_logits = true,
                            int seq_slot = 0);
};

} // namespace ling33
