#pragma once

#include "ds41_fast.h"
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_comm.h"
#include "ds41j_engram.h"
#include "ds41j_kernels.h"
#include "ds41j_attn.h"
#include "ds41j_dspark.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ds41j {

namespace vision {
bool encode_image_1214(
    const VisionWeights& vw,
    cublasLtHandle_t lt,
    const float* h_patches_f32,
    int n_vit_h, int n_vit_w,
    __nv_bfloat16* d_out_span,
    cudaStream_t s
);
} // namespace vision

// Internal C++ engine backing `ds41_engine_t`
class Engine {
public:
    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    ds41_status_t init(const ds41_init_cfg_t& cfg);
    void destroy();

    ds41_status_t info(ds41_engine_info_t* out_info) const;
    ds41_status_t submit_ex(
        const ds41_req_params_t& params,
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const ds41_submit_opts_t* opts,
        const ds41_image_input_t* images,
        size_t num_images,
        uint32_t* out_cached_tokens
    );
    ds41_status_t prompt_logprobs(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        float* out_logprobs,
        int32_t* out_next_token_id,
        float* out_next_logprob
    );
    ds41_status_t cancel(uint64_t request_id);
    ds41_status_t abort_all();
    ds41_status_t step(ds41_step_token_t* out_tokens, size_t max_out, size_t* out_count);
    ds41_status_t health_generate(uint32_t timeout_ms);
    ds41_status_t metrics(ds41_metrics_t* out_metrics) const;

    // Blocking worker loop executed on Rank 1 in 2x DGX Spark TP=2 mode
    int run_worker_loop();

private:
    enum class SlotState : uint8_t {
        Free = 0,
        Prefill = 1,
        Decode = 2,
        Parked = 3,
    };

    struct VlSpanMeta {
        uint32_t span_start = 0;
        uint32_t span_len = 0;
        uint64_t content_hash = 0;
        __nv_bfloat16* d_embeds = nullptr;  // [span_len, 5120] GPU buffer (freed when prefill finishes!)
    };

    struct Slot {
        SlotState state = SlotState::Free;
        uint64_t request_id = 0;
        uint64_t cache_salt_hash = 0;
        uint64_t last_used_tick = 0;
        ds41_req_params_t params{};
        bool ignore_eos = false;

        // Full token history (prompt + emitted tokens) for Engram prev3, SAM, and Prefix Cache matching!
        std::vector<int32_t> tokens;
        int prompt_len = 0;
        int prefill_done = 0;               // How many prompt tokens have been prefilled into KV
        int generated = 0;                  // Tokens emitted so far
        int32_t pending_tok = -1;           // Last emitted token waiting to be fed into next decode/verify step!

        // Vision spans (hashes kept while parked so VL never clashes in Prefix Cache!)
        std::vector<VlSpanMeta> vl_spans;

        // Exact 0-ULP Prefix Cache checkpoints (SWA ring + odd carry)
        std::vector<attn::KvCheckpoint> checkpoints;

        // Speculative decoding state
        dspark::SkeletonSam sam;
        dspark::AdaptiveDepthController adapt;

        void free_vl_gpu() {
            for (auto& sp : vl_spans) {
                if (sp.d_embeds) { cudaFree(sp.d_embeds); sp.d_embeds = nullptr; }
            }
        }
    };

    // Control plane opcodes broadcast from Rank 0 -> Rank 1 on TP=2
    enum class CtrlOp : uint32_t {
        Submit = 1,
        Cancel = 2,
        AbortAll = 3,
        Step = 4,
        PromptLogprobs = 5,
        Health = 6,
        Shutdown = 7,
    };

    enum class LogitsMode : uint8_t {
        None = 0,
        LastOnly = 1,
        AllRows = 2,
    };

    // Internal rank-lockstep implementations
    ds41_status_t submit_impl(
        const ds41_req_params_t& params,
        const int32_t* prompt_tokens,
        size_t prompt_len,
        const ds41_submit_opts_t& opts,
        const std::vector<VlSpanMeta>& vl_metas,
        uint32_t* out_cached_tokens
    );
    ds41_status_t cancel_impl(uint64_t request_id);
    ds41_status_t abort_all_impl();
    ds41_status_t step_impl(ds41_step_token_t* out_tokens, size_t max_out, size_t* out_count);
    ds41_status_t prompt_logprobs_impl(
        const int32_t* prompt_tokens,
        size_t prompt_len,
        float* out_logprobs,
        int32_t* out_next_token_id,
        float* out_next_logprob
    );

    // Core 40-layer forward pass for `M` contiguous tokens at `start_pos` on `slot_idx`.
    void forward_chunk(
        int slot_idx,
        const int32_t* h_tokens,
        const int32_t* h_prev3,
        int start_pos,
        int M,
        const std::vector<VlSpanMeta>* vl_spans,
        bool capture_taps,
        LogitsMode logits_mode
    );

    // Sample `n_rows` rows from `d_logits_` using exact FP64 Philox4x32 Gumbel-Max (+ TP=2 16B merge)
    void sample_rows(
        int n_rows,
        uint64_t seed,
        const uint64_t* steps,
        float temp,
        float top_p,
        int32_t top_k,
        int32_t* h_out_tokens
    );

    // Slot management & 0-ULP Prefix Cache
    int allocate_slot();
    void park_or_free_slot(int s, bool allow_park);
    void maybe_capture_checkpoint(int s, bool force);

    ds41_init_cfg_t cfg_{};
    bool initialized_ = false;
    bool disable_spec_ = false;
    int max_prefill_chunk_ = 2048;
    int heads_local_ = 64;
    int o_groups_local_ = 8;
    int i_rank_ = 2304;
    int v_local_ = kVocabSize;
    int vocab_offset_ = 0;
    int engram_mode_ = 0; // 0=none, 1=local_nvme, 2=r0_bcast
    uint64_t tick_counter_ = 0;
    uint64_t startup_digest_ = 0;
    int next_decode_rr_ = 0;

    cudaStream_t stream_ = nullptr;
    LoadedRankWeights weights_;
    comm::DirectComm comm_;
    engram::EngramStore engram_;
    kernels::MxFp8Workspace mws_;
    kernels::MoeWorkspace moe_ws_;
    attn::KvPool kv_pool_;
    attn::AttnWorkspace aws_;
    dspark::DsparkDrafter dspark_;

    std::vector<Slot> slots_;
    mutable std::mutex api_mu_;

    // Metrics
    std::atomic<uint64_t> steps_total_{0};
    std::atomic<uint64_t> draft_tokens_total_{0};
    std::atomic<uint64_t> accepted_tokens_total_{0};
    std::atomic<uint64_t> sam_accepted_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_misses_{0};
    std::atomic<uint64_t> emitted_tokens_total_{0};
    std::atomic<uint64_t> spec_slot_steps_total_{0};

    // RoPE tables [max_model_len + 64, 32]
    float* d_ord_cos_  = nullptr;
    float* d_ord_sin_  = nullptr;
    float* d_yarn_cos_ = nullptr;
    float* d_yarn_sin_ = nullptr;

    // Main 40-layer forward activation buffers (sized for max_prefill_chunk_ = 2048!)
    int32_t*       d_tokens_     = nullptr; // [max_M]
    uint8_t*       d_img_mask_   = nullptr; // [max_M]
    __nv_bfloat16* d_emb_        = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_h4_a_       = nullptr; // [max_M, 4, 5120]
    __nv_bfloat16* d_h4_b_       = nullptr; // [max_M, 4, 5120]
    float*         d_pre_a_      = nullptr; // [max_M, 4]
    float*         d_pre_b_      = nullptr; // [max_M, 4]
    float*         d_post_       = nullptr; // [max_M, 4]
    float*         d_comb_       = nullptr; // [max_M, 16]
    __nv_bfloat16* d_x_norm_     = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_qr_         = nullptr; // [max_M, 1280]
    __nv_bfloat16* d_q_          = nullptr; // [max_M, heads_local * 512]
    __nv_bfloat16* d_kv_win_     = nullptr; // [max_M, 512]
    __nv_bfloat16* d_attn_out_   = nullptr; // [max_M, heads_local * 512]
    __nv_bfloat16* d_o_mid_      = nullptr; // [max_M, o_groups_local * 1024]
    __nv_bfloat16* d_branch_     = nullptr; // [max_M, 5120]
    __nv_bfloat16* d_engram_in_  = nullptr; // [max_M, 6144]
    __nv_bfloat16* d_engram_kv_  = nullptr; // [max_M, 25600]
    __nv_bfloat16* d_taps_       = nullptr; // [128, 3, 5120] (captures trailing <=128 rows for DSpark!)
    float*         d_logits_     = nullptr; // [max_logits_rows, V_local]
    int            max_logits_rows_ = 64;

    // Pinned host staging for Engram async prefetch & sampling
    uint16_t* h_engram_l1_  = nullptr;      // [max_M, 6144]
    uint16_t* h_engram_l14_ = nullptr;      // [max_M, 6144]
    std::vector<int64_t> h_rows_l1_;
    std::vector<int64_t> h_rows_l14_;
    uint64_t* d_seeds_ = nullptr;
    uint64_t* d_steps_ = nullptr;
    float*    d_temps_ = nullptr;
    float*    d_topps_ = nullptr;
    int32_t*  d_topks_ = nullptr;
    kernels::ShardSampleCand* d_cands_ = nullptr;
};

} // namespace ds41j

extern "C" {
// Helper entry point for `ds41j_worker` binary
int ds41j_run_worker(const ds41_init_cfg_t* cfg);
}
