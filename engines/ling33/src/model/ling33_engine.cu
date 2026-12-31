// ============================================================================
// ling33_engine.cu — Native Blackwell sm_121a Engine for Ling-3.3-flash
//                    (1x JANGT1.5 & 2x JANGHT3.0 + Bundled DSpark + Hybrid
//                     Branching Multi-Turn Prefix Cache + CUDA Graphs!)
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_engine.h"
#include "ling33_sampling.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ling33 {

namespace {
enum WorkerOp : uint32_t {
    kOpForward      = 1u,
    kOpRollback     = 2u,
    kOpReset        = 3u,
    kOpDspark       = 4u,
    kOpRestore      = 5u,
    kOpSaveCkpt     = 6u,
    kOpSlotReset    = 7u,
    kOpSlotPrefill  = 8u,
    kOpForwardBatch = 9u,
    kOpSlotRestore  = 10u,
    kOpStop         = 99u,
};

// Single-shot packed RDMA mailbox packet (96B <= 232B kMboxPayload):
// Packs op + metadata + up to 16 inline tokens into ONE RDMA write!
struct alignas(8) SmallStepMsg {
    uint32_t op;
    int32_t  a0, a1, a2, a3;
    float    f0, f1;
    int32_t  toks[16];
};
static_assert(sizeof(SmallStepMsg) <= 128, "SmallStepMsg must fit in single RDMA mailbox slot");
} // namespace

struct Ling33Engine::Workspace {
    int max_chunk = 0;
    int tap_cap   = 0;

    __nv_bfloat16* d_x         = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* d_norm      = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* d_kda_qkv   = nullptr; // [max_chunk, 5*kda_dim_loc + h_loc] (aliased in shared arena!)
    __nv_bfloat16* d_kda_out   = nullptr; // [max_chunk, kda_dim_loc]
    __nv_bfloat16* d_attn_out  = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* d_mlp_gu    = nullptr; // [max_chunk, 2 * dense_loc] (aliased in shared arena!)
    __nv_bfloat16* d_mlp_mid   = nullptr; // [max_chunk, dense_loc] (aliased in shared arena!)
    __nv_bfloat16* d_sh_out    = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* d_moe_out   = nullptr; // [max_chunk, 4096]

    // DSpark tapped backbone states {55, 63, 71} (capped to trailing 2048 SWA ring!)
    __nv_bfloat16* d_tap55     = nullptr; // [tap_cap, 4096]
    __nv_bfloat16* d_tap63     = nullptr; // [tap_cap, 4096]
    __nv_bfloat16* d_tap71     = nullptr; // [tap_cap, 4096]

    // Inputs / Outputs
    int32_t* d_tok_ids         = nullptr; // [max_chunk]
    int32_t* d_pos_dev         = nullptr; // [1] (CUDA-Graph safe position pointer!)
    kernels::BatchDecodeMeta* d_batch_meta = nullptr; // [1] (CUDA-Graph safe batched slot/pos POD!)
    float*   d_logits          = nullptr; // [max_chunk, vocab_loc]
    float*   d_max_val         = nullptr; // [16]
    int32_t* d_max_id          = nullptr; // [16]

    // CUDA Graphs for M = 1 (AR) & M = 2..12 (DSpark & Skeleton SAM verify), indexed by [M][kda_bank]
    static constexpr int kMaxGraphM = 12;
    static constexpr int kGraphSlots = 4;
    cudaGraphExec_t graphs[kMaxGraphM + 1][kGraphSlots]{};
    uint64_t        graph_ring_ops[kMaxGraphM + 1][kGraphSlots]{};
    bool            graph_warm[kMaxGraphM + 1][kGraphSlots]{};
    bool            graph_ready[kMaxGraphM + 1][kGraphSlots]{};

    // CUDA Graphs for lockstep continuous batching B = 2..16, indexed by [B][kda_bank]
    static constexpr int kMaxBatchGraph = 16;
    cudaGraphExec_t batch_graphs[kMaxBatchGraph + 1][2]{};
    uint64_t        batch_graph_ring_ops[kMaxBatchGraph + 1][2]{};
    bool            batch_graph_warm[kMaxBatchGraph + 1][2]{};
    bool            batch_graph_ready[kMaxBatchGraph + 1][2]{};

    // Host staging buffers
    std::vector<float> h_logits_loc;
    std::vector<float> h_logits_peer;

    void destroy_graphs() {
        for (int m = 0; m <= kMaxGraphM; ++m) {
            for (int s = 0; s < kGraphSlots; ++s) {
                if (graphs[m][s]) { cudaGraphExecDestroy(graphs[m][s]); graphs[m][s] = nullptr; }
                graph_warm[m][s] = false;
                graph_ready[m][s] = false;
                graph_ring_ops[m][s] = 0;
            }
        }
        for (int b = 0; b <= kMaxBatchGraph; ++b) {
            for (int s = 0; s < 2; ++s) {
                if (batch_graphs[b][s]) { cudaGraphExecDestroy(batch_graphs[b][s]); batch_graphs[b][s] = nullptr; }
                batch_graph_warm[b][s] = false;
                batch_graph_ready[b][s] = false;
                batch_graph_ring_ops[b][s] = 0;
            }
        }
    }

    void destroy() {
        destroy_graphs();
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_max_id); freep(d_max_val); freep(d_logits);
        freep(d_batch_meta); freep(d_pos_dev); freep(d_tok_ids);
        freep(d_tap71); freep(d_tap63); freep(d_tap55);
        freep(d_moe_out); freep(d_sh_out);
        d_mlp_mid = nullptr; d_mlp_gu = nullptr; d_kda_qkv = nullptr; // owned by d_prefill_arena_
        freep(d_attn_out); freep(d_kda_out);
        freep(d_norm); freep(d_x);
    }
};

struct BatchJob {
    std::vector<int32_t> prompt_ids;
    SamplingParams       params;
    std::vector<int32_t> out_ids;
    StepTiming           timing{};
    bool                 ok = false;

    std::mutex              mu;
    std::condition_variable cv;
    std::deque<int32_t>     ready_toks;
    bool                    done = false;
    std::atomic<bool>       cancelled{false};

    // Driver-thread-owned execution state
    int                     slot = -1;
    bool                    need_host_logits = false;
    bool                    use_ds = false;
    bool                    batched_ever = false;
    int                     moved_prompt = 0; // Original prompt length once the job has left a full secondary slot
    int32_t                 last_tok = 0;
    uint64_t                rng = 42;
    std::unique_ptr<TokenPenalties> penalties;
    std::chrono::steady_clock::time_point t_start;
    std::chrono::steady_clock::time_point t_dec_start;
    double                  pf_ms = 0.0;
    int                     matched = 0;
    int                     ds_steps = 0, ds_drafted = 0, ds_accepted = 0;
};

struct Ling33Engine::BatchScheduler {
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<BatchJob>> pending;
    std::atomic<int>        pending_count{0};
    bool                    stop = false;
    std::thread             worker;
};

// On a Spark cudaMemGetInfo leaves out the page cache, which the system gives back on demand. After loading a pack
// that can be most of what is left, and no chat would ever be saved.
static size_t free_memory() {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return 0;
    int dev = 0, unified = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&unified, cudaDevAttrIntegrated, dev) != cudaSuccess || !unified) return free_b;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) if (std::sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
        std::fclose(f);
        free_b = std::max<size_t>(free_b, kb * 1024ULL);
    }
    return free_b;
}

Ling33Engine::Ling33Engine() = default;
Ling33Engine::~Ling33Engine() { destroy(); }

bool Ling33Engine::init(const EngineConfig& cfg, std::string* err) {
    destroy();
    cfg_ = cfg;

    if (cfg_.world_size > 1) {
        if (!comm_.init(cfg_.comm_cfg, err)) return false;
    }

    if (!weights_.load_pack(cfg_.pack_dir, cfg_.rank, cfg_.world_size, /*quiet=*/false, err)) return false;

    if (cudaStreamCreate(&stream_) != cudaSuccess) { if (err) *err = "cudaStreamCreate failed"; return false; }

    // ------------------------------------------------------------------------
    // Shared Mutually-Exclusive Prefill Scratch Arena (reclaims ~1.3-1.7 GiB UMA!)
    //   Phase 1 (KDA):        ws_->d_kda_qkv + kda_sc_
    //   Phase 2 (MLA-Idx):    mla_sc_ Phase A (indexer)
    //   Phase 3 (MLA-Flash):  mla_sc_ Phase B (absorbed FlashMLA)
    //   Phase 4 (MLP-Shared): ws_->d_mlp_gu + ws_->d_mlp_mid
    //   Phase 5 (MoE-Routed): moe_sc_.d_mid + d_x_fp8 + d_x_mxfp8_sc
    //   Phase 6 (DSpark):     dspark_ws_.d_concat + d_th (capped to 2048!)
    // ------------------------------------------------------------------------
    const int mc = std::max(cfg_.prefill_chunk, 16);
    const int tap_cap = std::min(mc, kDsparkSwaWindow);
    const int qkvfgb_n = 5 * weights_.kda_dim_loc + weights_.h_loc;
    auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t qkv_b = a256(static_cast<size_t>(mc) * qkvfgb_n * 2ULL);
    const size_t mlp_gu_b  = a256(static_cast<size_t>(mc) * (2 * weights_.dense_loc) * 2ULL);
    const size_t mlp_mid_b = a256(static_cast<size_t>(mc) * weights_.dense_loc * 2ULL);
    const size_t ds_cat_b  = a256(static_cast<size_t>(tap_cap) * (3 * kHidden) * 2ULL)
                           + a256(static_cast<size_t>(tap_cap) * kHidden * 2ULL);
    const size_t p_kda = qkv_b + kernels::KdaPrefillScratch::arena_bytes(mc, weights_.h_loc);
    const size_t p_mla = kernels::MlaScratch::pf_arena_bytes(mc, weights_.h_loc, cfg_.max_seq_len);
    const size_t p_mlp = mlp_gu_b + mlp_mid_b;
    const size_t p_moe = kernels::MoeScratch::pf_arena_bytes(mc, weights_.moe_loc);
    prefill_arena_bytes_ = std::max({p_kda, p_mla, p_mlp, p_moe, ds_cat_b});
    if (cudaMalloc(&d_prefill_arena_, prefill_arena_bytes_) != cudaSuccess) {
        if (err) *err = "Failed allocating shared prefill scratch arena";
        return false;
    }

    if (!mxfp8_ws_.init(mc, std::max(3 * kHidden, weights_.kda_dim_loc))) { if (err) *err = "mxfp8_ws init failed"; return false; }
    if (!moe_sc_.alloc(mc, weights_.moe_loc, d_prefill_arena_)) { if (err) *err = "moe_sc alloc failed"; return false; }
    if (!kda_sc_.alloc(mc, weights_.h_loc, d_prefill_arena_ + qkv_b)) { if (err) *err = "kda_sc alloc failed"; return false; }
    if (!mla_sc_.alloc(mc, weights_.h_loc, cfg_.max_seq_len, d_prefill_arena_)) { if (err) *err = "mla_sc alloc failed"; return false; }

    // Allocate 63-layer KDA recurrent + conv states (261 MiB TP=1, 131 MiB TP=2!)
    const size_t conv_el = static_cast<size_t>(kNumKdaLayers) * weights_.kda_dim_loc * 3ULL;
    const size_t ssm_el  = static_cast<size_t>(kNumKdaLayers) * weights_.h_loc * kKdaHeadDim * kKdaHeadDim;
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!ok(cudaMalloc(&kda_state_.d_conv_q, conv_el * 2)) ||
        !ok(cudaMalloc(&kda_state_.d_conv_k, conv_el * 2)) ||
        !ok(cudaMalloc(&kda_state_.d_conv_v, conv_el * 2)) ||
        !ok(cudaMalloc(&kda_state_.d_ssm,    ssm_el * 4))) {
        if (err) *err = "Failed allocating KDA state";
        return false;
    }
    if (cfg_.enable_dspark && weights_.dspark.loaded) {
        // Zero-Journal 1x verify backup + 12-slot saved verify qkvfgb (unlocks K_sam <= 11!)
        const size_t qkv_stride = static_cast<size_t>(5 * weights_.kda_dim_loc + weights_.h_loc);
        const size_t qkv_el     = static_cast<size_t>(kNumKdaLayers) * static_cast<size_t>(Workspace::kMaxGraphM) * qkv_stride;
        if (!ok(cudaMalloc(&kda_state_.d_j_conv_q, conv_el * 2)) ||
            !ok(cudaMalloc(&kda_state_.d_j_conv_k, conv_el * 2)) ||
            !ok(cudaMalloc(&kda_state_.d_j_conv_v, conv_el * 2)) ||
            !ok(cudaMalloc(&kda_state_.d_j_ssm,    ssm_el * 4)) ||
            !ok(cudaMalloc(&kda_state_.d_j_qkv,    qkv_el * 2))) {
            if (err) *err = "Failed allocating KDA verify backup";
            return false;
        }
    }

    // Allocate 9-layer MLA KV & Indexer caches (tiny: 9 * 65536 * 576 * 2 = 648 MiB for 64K!)
    const int max_blks = (cfg_.max_seq_len + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    for (int i = 0; i < kNumMlaLayers; ++i) {
        if (!ok(cudaMalloc(&mla_state_.d_kv_cache[i],     static_cast<size_t>(cfg_.max_seq_len) * (kKvLoraRank + kQkRopeDim) * 2)) ||
            !ok(cudaMalloc(&mla_state_.d_idx_k[i],        static_cast<size_t>(max_blks) * kIdxHeadDim * 2)) ||
            !ok(cudaMalloc(&mla_state_.d_k_buf[i],        4ULL * kIdxHeadDim * 2)) ||
            !ok(cudaMalloc(&mla_state_.d_kg_buf[i],       4ULL * kIdxHeadDim * 2)) ||
            !ok(cudaMalloc(&mla_state_.d_saved_k_buf[i],  static_cast<size_t>(Workspace::kMaxGraphM) * 4ULL * kIdxHeadDim * 2)) ||
            !ok(cudaMalloc(&mla_state_.d_saved_kg_buf[i], static_cast<size_t>(Workspace::kMaxGraphM) * 4ULL * kIdxHeadDim * 2))) {
            if (err) *err = "Failed allocating MLA KV state";
            return false;
        }
    }

    ws_ = std::make_unique<Workspace>();
    ws_->max_chunk = mc;
    ws_->tap_cap   = tap_cap;
    ws_->d_kda_qkv = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_);
    ws_->d_mlp_gu  = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_);
    ws_->d_mlp_mid = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_ + mlp_gu_b);
    if (!ok(cudaMalloc(&ws_->d_x,          static_cast<size_t>(mc) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_norm,       static_cast<size_t>(mc) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_kda_out,    static_cast<size_t>(mc) * weights_.kda_dim_loc * 2)) ||
        !ok(cudaMalloc(&ws_->d_attn_out,   static_cast<size_t>(mc) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_sh_out,     static_cast<size_t>(mc) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_moe_out,    static_cast<size_t>(mc) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_tap55,      static_cast<size_t>(tap_cap) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_tap63,      static_cast<size_t>(tap_cap) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_tap71,      static_cast<size_t>(tap_cap) * kHidden * 2)) ||
        !ok(cudaMalloc(&ws_->d_tok_ids,    static_cast<size_t>(mc) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&ws_->d_pos_dev,    sizeof(int32_t))) ||
        !ok(cudaMalloc(&ws_->d_batch_meta, sizeof(kernels::BatchDecodeMeta))) ||
        !ok(cudaMalloc(&ws_->d_logits,     static_cast<size_t>(16) * weights_.vocab_loc * sizeof(float))) ||
        !ok(cudaMalloc(&ws_->d_max_val,    16 * sizeof(float))) ||
        !ok(cudaMalloc(&ws_->d_max_id,     16 * sizeof(int32_t)))) {
        if (err) *err = "Failed allocating engine workspace";
        return false;
    }
    ws_->h_logits_loc.resize(static_cast<size_t>(16) * weights_.vocab_loc);
    ws_->h_logits_peer.resize(static_cast<size_t>(16) * weights_.vocab_loc);

    if (!dspark_init(err)) return false;

    // ------------------------------------------------------------------------
    // Unanimous UMA-Budgeted Multi-Slot Continuous Batching Pool (C = 4 / 8):
    //   Slot 0 keeps full cfg_.max_seq_len (64K+); slots 1..max_batch-1 hold
    //   batch_slot_ctx (8K default -> ~217 MiB/slot TP=2, ~350 MiB/slot TP=1),
    //   always leaving >= 6.5 GiB free UMA for decode shadows + prefix cache!
    // ------------------------------------------------------------------------
    {
        int req_batch = cfg_.max_batch;
        if (const char* env_b = std::getenv("LING33_MAX_BATCH")) {
            req_batch = std::atoi(env_b);
        }
        if (req_batch <= 0) req_batch = (cfg_.world_size >= 2) ? 8 : 4;
        req_batch = std::max(1, std::min(req_batch, 8));
        if (cfg_.world_size > 1) {
            // LING33_MAX_BATCH can be set on one Spark only: take the smaller number, or the ranks wait for different messages.
            int32_t mine_b = req_batch, peer_b = mine_b;
            comm_.exchange_small(&mine_b, &peer_b, sizeof(mine_b));
            req_batch = std::max(1, std::min(mine_b, peer_b));
        }

        batch_slot_ctx_ = std::min(cfg_.max_seq_len, std::max(1024, cfg_.batch_slot_ctx));
        const int b_blks = (batch_slot_ctx_ + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
        const size_t kda_slot_b = 3ULL * conv_el * 2ULL + ssm_el * 4ULL;
        const size_t mla_slot_b = static_cast<size_t>(kNumMlaLayers) * (
            static_cast<size_t>(batch_slot_ctx_) * (kKvLoraRank + kQkRopeDim) * 2ULL +
            static_cast<size_t>(b_blks) * kIdxHeadDim * 2ULL +
            8ULL * kIdxHeadDim * 2ULL);
        const size_t per_slot_b = kda_slot_b + mla_slot_b;

        uint64_t mine_f = free_memory(), peer_f = mine_f;
        if (cfg_.world_size > 1) comm_.exchange_small(&mine_f, &peer_f, sizeof(mine_f));
        const uint64_t min_f = std::min(mine_f, peer_f);
        constexpr uint64_t kBatchReserve = 6144ULL << 20; // leave >= 6.0 GiB for shadows + graphs + prefix cache!
        const int fit_extra = (min_f > kBatchReserve && per_slot_b > 0)
            ? static_cast<int>((min_f - kBatchReserve) / per_slot_b) : 0;
        max_batch_size_ = std::max(1, std::min(req_batch, 1 + fit_extra));
        kda_conv_slot_stride_ = conv_el;
        kda_ssm_slot_stride_  = ssm_el;

        mla_slots_.resize(static_cast<size_t>(max_batch_size_));
        mla_slots_[0] = mla_state_;
        slot_seq_len_.fill(0);
        slot_max_ctx_.fill(0);
        slot_max_ctx_[0] = cfg_.max_seq_len;

        if (max_batch_size_ > 1) {
            const size_t extra = static_cast<size_t>(max_batch_size_ - 1);
            bool alloc_ok = ok(cudaMalloc(&d_ex_conv_q_, extra * conv_el * 2ULL)) &&
                            ok(cudaMalloc(&d_ex_conv_k_, extra * conv_el * 2ULL)) &&
                            ok(cudaMalloc(&d_ex_conv_v_, extra * conv_el * 2ULL)) &&
                            ok(cudaMalloc(&d_ex_ssm_,    extra * ssm_el  * 4ULL));
            for (int s = 1; alloc_ok && s < max_batch_size_; ++s) {
                slot_max_ctx_[s] = batch_slot_ctx_;
                for (int i = 0; alloc_ok && i < kNumMlaLayers; ++i) {
                    alloc_ok = ok(cudaMalloc(&mla_slots_[s].d_kv_cache[i], static_cast<size_t>(batch_slot_ctx_) * (kKvLoraRank + kQkRopeDim) * 2ULL)) &&
                               ok(cudaMalloc(&mla_slots_[s].d_idx_k[i],    static_cast<size_t>(b_blks) * kIdxHeadDim * 2ULL)) &&
                               ok(cudaMalloc(&mla_slots_[s].d_k_buf[i],    4ULL * kIdxHeadDim * 2ULL)) &&
                               ok(cudaMalloc(&mla_slots_[s].d_kg_buf[i],   4ULL * kIdxHeadDim * 2ULL));
                }
            }
            std::vector<kernels::MlaBatchTable> h_tbl(kNumMlaLayers);
            std::memset(h_tbl.data(), 0, h_tbl.size() * sizeof(kernels::MlaBatchTable));
            for (int i = 0; i < kNumMlaLayers; ++i) {
                for (int s = 0; s < max_batch_size_; ++s) {
                    h_tbl[i].kv_cache[s] = mla_slots_[s].d_kv_cache[i];
                    h_tbl[i].idx_k[s]    = mla_slots_[s].d_idx_k[i];
                    h_tbl[i].k_buf[s]    = mla_slots_[s].d_k_buf[i];
                    h_tbl[i].kg_buf[s]   = mla_slots_[s].d_kg_buf[i];
                }
            }
            if (alloc_ok) {
                alloc_ok = ok(cudaMalloc(&d_mla_tables_, static_cast<size_t>(kNumMlaLayers) * sizeof(kernels::MlaBatchTable))) &&
                           ok(cudaMemcpyAsync(d_mla_tables_, h_tbl.data(), static_cast<size_t>(kNumMlaLayers) * sizeof(kernels::MlaBatchTable), cudaMemcpyHostToDevice, stream_)) &&
                           ok(cudaStreamSynchronize(stream_));
            }
            int32_t my_ok = alloc_ok ? 1 : 0, peer_ok = my_ok;
            if (cfg_.world_size > 1) comm_.exchange_small(&my_ok, &peer_ok, sizeof(my_ok));
            if (!my_ok || !peer_ok) {
                // Clean fallback to max_batch_size_ = 1 if any rank ran short of UMA
                if (d_mla_tables_) { cudaFree(d_mla_tables_); d_mla_tables_ = nullptr; }
                for (int s = 1; s < max_batch_size_; ++s) {
                    for (int i = 0; i < kNumMlaLayers; ++i) {
                        if (mla_slots_[s].d_kg_buf[i])   cudaFree(mla_slots_[s].d_kg_buf[i]);
                        if (mla_slots_[s].d_k_buf[i])    cudaFree(mla_slots_[s].d_k_buf[i]);
                        if (mla_slots_[s].d_idx_k[i])    cudaFree(mla_slots_[s].d_idx_k[i]);
                        if (mla_slots_[s].d_kv_cache[i]) cudaFree(mla_slots_[s].d_kv_cache[i]);
                    }
                }
                if (d_ex_ssm_)    { cudaFree(d_ex_ssm_);    d_ex_ssm_    = nullptr; }
                if (d_ex_conv_v_) { cudaFree(d_ex_conv_v_); d_ex_conv_v_ = nullptr; }
                if (d_ex_conv_k_) { cudaFree(d_ex_conv_k_); d_ex_conv_k_ = nullptr; }
                if (d_ex_conv_q_) { cudaFree(d_ex_conv_q_); d_ex_conv_q_ = nullptr; }
                mla_slots_.resize(1);
                max_batch_size_ = 1;
            } else if (cfg_.rank == 0) {
                std::printf("[ling33] Continuous batching pool ready: max_batch=%d (slot0=%d ctx, slots1..%d=%d ctx, %.2f GiB)\n",
                            max_batch_size_, cfg_.max_seq_len, max_batch_size_ - 1, batch_slot_ctx_,
                            static_cast<double>(extra * per_slot_b) / 1073741824.0);
                std::fflush(stdout);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Post-Workspace Unanimous UMA-Budgeted Decode Shadow Builder (PR #249):
    //   - Always measures EXACT post-workspace free memory on EVERY rank!
    //   - Reserves >= 4.75 GiB free UMA so branching prefix cache checkpoints
    //     ALWAYS succeed on both 1x and 2x Spark!
    //   - Default: 0-ULP Certified LM Head + Exact Markov L2 + Zero-Drift INT6-g32
    //     (LING33_DECODE_BITS=6; override with 5/4/0; router_i8 OFF by default!).
    // ------------------------------------------------------------------------
    {
        const char* env_bits = std::getenv("LING33_DECODE_BITS");
        const char* env_i4   = std::getenv("LING33_DENSE_DECODE_INT4");
        const char* env_kf   = std::getenv("LING33_KDA_F_INT4");
        const char* env_rtr  = std::getenv("LING33_ROUTER_INT8");
        const char* env_cert = std::getenv("LING33_CERT_LM_HEAD");

        const bool want_cert = (env_cert == nullptr) || (std::atoi(env_cert) != 0);
        const bool want_kf   = (env_kf != nullptr) && (std::atoi(env_kf) != 0);
        const bool want_rtr  = (env_rtr != nullptr) && (std::atoi(env_rtr) != 0);
        // Default: 100% ZERO-DRIFT exact MXFP8 backbone (0.000000 NLL drift, 32K NIAH PASS,
        // 6.5+ GiB free UMA for prefix caching & C=4/8 continuous batching!), with 0-ULP Certified
        // LM Head + Exact Markov L2 + target-verified INT4-g32 DSpark drafter (0.30 GiB total!).
        // Opt-in backbone decode compression: LING33_DECODE_BITS=6|5|4.
        int want_bits = 0;
        if (env_bits != nullptr) {
            want_bits = std::atoi(env_bits);
            if (want_bits != 4 && want_bits != 5 && want_bits != 6) want_bits = 0;
        } else if (env_i4 != nullptr) {
            want_bits = (std::atoi(env_i4) != 0) ? 4 : 0;
        }
        const char* env_force = std::getenv("LING33_SHADOW_FORCE_LOW_MEM");
        const bool force_low_mem = (env_force != nullptr) && (std::atoi(env_force) != 0);

        struct ShadowVote { uint64_t avail_b; uint32_t flags; uint32_t bits; };
        ShadowVote mine{free_memory(), 0u, static_cast<uint32_t>(want_bits)};
        if (want_cert) mine.flags |= 1u;
        if (want_rtr)  mine.flags |= 2u;
        if (want_kf)   mine.flags |= 8u;
        ShadowVote peer = mine;
        if (cfg_.world_size > 1) comm_.exchange_small(&mine, &peer, sizeof(mine));

        const uint64_t min_free = std::min(mine.avail_b, peer.avail_b);
        const uint32_t agreed_f = mine.flags & peer.flags;
        const int agreed_bits   = (mine.bits == peer.bits) ? static_cast<int>(mine.bits) : 0;
        const bool do_cert      = ((agreed_f & 1u) != 0u) && (min_free >= (1536ULL << 20));
        const bool do_rtr       = ((agreed_f & 2u) != 0u) && (min_free >= (2048ULL << 20));
        const size_t cert_est   = (do_cert ? (cfg_.world_size > 1 ? 200ULL : 400ULL) : 0ULL) << 20;
        // Reserve 5.25 GiB pre-graph UMA (~4.6 GiB post-cuBLAS/CUDA-graph) so branching multi-turn
        // prefix checkpoints (>= 4.2 GiB required) ALWAYS succeed on both 1x and 2x Spark!
        const size_t reserve_b  = force_low_mem ? (1536ULL << 20) : (5376ULL << 20);
        const size_t budget_b   = (min_free > cert_est + reserve_b) ? (min_free - cert_est - reserve_b) : 0ULL;

        if (!weights_.build_runtime_shadows_consensus(
                agreed_bits, budget_b, do_rtr, do_cert, (agreed_f & 8u) != 0u, err)) {
            return false;
        }
    }

    // Startup deterministic cuBLASLt MXFP8 autotuning: Rank 0 benchmarks the unique dense shapes
    // once and shares winning algo indices over exchange_small so TP=2 ranks always match!
    {
        std::vector<const Mxfp8Linear*> uniq;
        auto add_w = [&](const Mxfp8Linear& w) {
            if (!w.data || !w.scales || (w.N & 15) != 0 || (w.K & 31) != 0) return;
            for (const auto* u : uniq) if (u->N == w.N && u->K == w.K) return;
            uniq.push_back(&w);
        };
        for (int i = 0; i < kNumLayers; ++i) {
            const auto& lw = weights_.layers[i];
            if (!lw.is_mla) { add_w(lw.kda.qkvfgb_fp8); add_w(lw.kda.o_proj_fp8); }
            else { add_w(lw.mla.qkvg_fp8); add_w(lw.mla.idx_wq_b_fp8); add_w(lw.mla.q_b_fp8); add_w(lw.mla.dense_fp8); }
            add_w(lw.mlp_gu_fp8); add_w(lw.mlp_dn_fp8);
        }
        const int cnt = static_cast<int>(uniq.size());
        if (cnt > 0 && mc >= 64) {
            std::vector<int32_t> my_idx(cnt, 0), peer_idx(cnt, 0);
            const size_t half_arena_el = (prefill_arena_bytes_ / 2ULL) / sizeof(__nv_bfloat16);
            __nv_bfloat16* d_tune_in   = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_);
            __nv_bfloat16* d_tune_out  = reinterpret_cast<__nv_bfloat16*>(d_prefill_arena_ + (prefill_arena_bytes_ / 2ULL));
            if (cfg_.world_size <= 1 || cfg_.rank == 0) {
                const int max_k_ws = std::max(3 * kHidden, weights_.kda_dim_loc);
                const int tm_cap   = mc;
                cudaMemsetAsync(mxfp8_ws_.d_act_fp8, 0, static_cast<size_t>(tm_cap) * max_k_ws, stream_);
                cudaMemsetAsync(mxfp8_ws_.d_act_sc, 127,
                                static_cast<size_t>((tm_cap + 127) & ~127) * (((max_k_ws >> 5) + 3) & ~3), stream_);
                for (int i = 0; i < cnt; ++i) {
                    const int max_fit = static_cast<int>(half_arena_el / std::max(1, uniq[i]->N));
                    const int tm = std::min(tm_cap, max_fit) & ~15;
                    if (tm >= 64) {
                        my_idx[i] = kernels::mxfp8_autotune_shape_idx(mxfp8_ws_, *uniq[i], d_tune_out, tm, stream_);
                    }
                }
            }
            if (cfg_.world_size > 1 && comm_.exchange_small(my_idx.data(), peer_idx.data(), static_cast<size_t>(cnt) * sizeof(int32_t))) {
                if (cfg_.rank != 0) my_idx = peer_idx;
            }
            cudaMemsetAsync(d_tune_in, 0, prefill_arena_bytes_ / 2ULL, stream_);
            for (int i = 0; i < cnt; ++i) {
                kernels::mxfp8_install_shape_algo(mxfp8_ws_, uniq[i]->N, uniq[i]->K, my_idx[i]);
                const int max_fit_in  = static_cast<int>(half_arena_el / std::max(1, uniq[i]->K));
                const int max_fit_out = static_cast<int>(half_arena_el / std::max(1, uniq[i]->N));
                const int tm = std::min({mc, max_fit_in, max_fit_out}) & ~15;
                if (tm >= 64) {
                    kernels::launch_mxfp8_linear(mxfp8_ws_, d_tune_in, *uniq[i], nullptr, d_tune_out, tm, stream_);
                }
            }
            cudaStreamSynchronize(stream_);
        }
    }

    reset_sequence();
    if (cfg_.rank == 0 && max_batch_size_ > 1) {
        sched_ = std::make_unique<BatchScheduler>();
        sched_->worker = std::thread([this]() {
            cudaSetDevice(0);
            auto is_stopped_job = [](const BatchJob& j, int32_t t) -> bool {
                if (is_stop_token(t)) return true;
                for (int32_t st : j.params.stop_tokens) if (t == st) return true;
                return false;
            };
            std::vector<float> probs(kVocab);
            std::vector<uint64_t> bitset;
            auto pick_for_job = [&](BatchJob& j, float* lg) -> int32_t {
                j.penalties->apply(lg, kVocab);
                if (j.params.logit_mask_fn) {
                    j.params.logit_mask_fn(j.out_ids, bitset);
                    if (!bitset.empty()) {
                        for (int i = 0; i < kVocab; ++i) {
                            if (((bitset[i >> 6] >> (i & 63)) & 1ULL) == 0ULL) lg[i] = -1e30f;
                        }
                    }
                }
                if (j.params.temperature <= 0.0f) {
                    return static_cast<int32_t>(std::max_element(lg, lg + kVocab) - lg);
                }
                sampling_probs(lg, kVocab, j.params.temperature, j.params.top_k, j.params.top_p, probs.data());
                return draw_token(probs.data(), kVocab, j.rng);
            };
            auto push_tok = [](BatchJob& j, int32_t tok) {
                {
                    std::lock_guard<std::mutex> lk(j.mu);
                    j.ready_toks.push_back(tok);
                }
                j.cv.notify_one();
            };
            auto finish_job = [&](BatchJob& j, bool ok_flag, std::array<bool, 16>& slot_busy) {
                if (j.slot >= 0 && j.slot < 16) slot_busy[j.slot] = false;
                const double dec_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - j.t_dec_start).count();
                j.timing.prefill_ms       = j.pf_ms;
                j.timing.decode_ms        = dec_ms;
                j.timing.prompt_tokens    = j.moved_prompt ? j.moved_prompt : static_cast<int>(j.prompt_ids.size());
                j.timing.cached_tokens    = j.matched;
                j.timing.generated_tokens = static_cast<int>(j.out_ids.size());
                j.timing.dspark_steps     = j.ds_steps;
                j.timing.dspark_drafted   = j.ds_drafted;
                j.timing.dspark_accepted  = j.ds_accepted;
                j.timing.ttft_ms          = j.pf_ms;
                j.timing.avg_accept_len   = (j.ds_steps > 0) ? (1.0 + static_cast<double>(j.ds_accepted) / j.ds_steps) : 1.0;
                const int to_pf           = std::max(0, j.timing.prompt_tokens - j.matched);
                j.timing.prefill_tps      = (j.pf_ms > 0.0 && to_pf > 0) ? (to_pf * 1000.0 / j.pf_ms) : 0.0;
                j.timing.decode_tps       = (dec_ms > 0.0 && j.out_ids.size() > 1) ? ((j.out_ids.size() - 1) * 1000.0 / dec_ms) : 0.0;
                {
                    std::lock_guard<std::mutex> lk(j.mu);
                    j.ok   = ok_flag;
                    j.done = true;
                }
                j.cv.notify_one();
            };

            std::vector<std::shared_ptr<BatchJob>> active;
            std::array<bool, 16> slot_busy{};
            // A reply that outgrows a secondary slot continues in slot 0, which reads the prompt and the reply so far.
            auto move_to_slot0 = [&](const std::shared_ptr<BatchJob>& j) {
                slot_busy[j->slot] = false;
                j->slot = -1;
                j->batched_ever = false;
                j->moved_prompt = static_cast<int>(j->prompt_ids.size());
                j->prompt_ids.insert(j->prompt_ids.end(), j->out_ids.begin(), j->out_ids.end());
                std::lock_guard<std::mutex> lk(sched_->mu);
                sched_->pending.push_front(j);
                sched_->pending_count.fetch_add(1);
            };
            std::vector<float> logits_one(kVocab);
            std::vector<float> batch_logits;

            // Multi-Slot Lockstep Continuous Batching Step (B in 1..max_batch_size_!)
            auto step_active = [&]() {
                const int B = static_cast<int>(active.size());
                int32_t slot_ids[16]{};
                int32_t step_toks[16]{};
                int32_t greedy_toks[16]{};
                bool commit_dspark = false;
                bool any_logits = false;
                for (int b = 0; b < B; ++b) {
                    active[b]->batched_ever = true;
                    slot_ids[b]  = active[b]->slot;
                    step_toks[b] = active[b]->last_tok;
                    if (active[b]->need_host_logits) any_logits = true;
                    if (active[b]->slot == 0) {
                        commit_dspark = active[b]->use_ds;
                        live_last_logits_len_ = -1;
                    }
                }
                if (any_logits && batch_logits.size() < static_cast<size_t>(B) * kVocab) {
                    batch_logits.resize(static_cast<size_t>(B) * kVocab);
                }
                if (comm_.is_distributed()) {
                    SmallStepMsg msg{};
                    msg.op = kOpForwardBatch;
                    msg.a0 = B;
                    msg.a2 = commit_dspark;
                    msg.a3 = (any_logits ? 1 : 0) | 2;
                    for (int b = 0; b < B; ++b) {
                        msg.toks[b]     = step_toks[b];
                        msg.toks[8 + b] = slot_ids[b];
                    }
                    comm_.bcast_ctrl(&msg, sizeof(msg));
                }
                forward_batch_step(slot_ids, step_toks, B, any_logits ? batch_logits.data() : nullptr, greedy_toks, commit_dspark);

                std::vector<std::shared_ptr<BatchJob>> still_active;
                still_active.reserve(active.size());
                for (int b = 0; b < B; ++b) {
                    auto& j = *active[b];
                    int32_t next_tok = j.need_host_logits
                        ? pick_for_job(j, batch_logits.data() + static_cast<size_t>(b) * kVocab)
                        : greedy_toks[b];
                    j.out_ids.push_back(next_tok);
                    j.penalties->note(next_tok);
                    j.last_tok = next_tok;
                    const bool st = is_stopped_job(j, next_tok);
                    if (!st) push_tok(j, next_tok);
                    const bool full = slot_seq_len_[j.slot] + 1 >= slot_max_ctx_[j.slot];
                    if (st || j.cancelled.load() || static_cast<int>(j.out_ids.size()) >= j.params.max_tokens ||
                        (full && slot_max_ctx_[j.slot] >= cfg_.max_seq_len)) {
                        finish_job(j, true, slot_busy);
                    } else if (full) {
                        move_to_slot0(active[b]);
                    } else {
                        still_active.push_back(active[b]);
                    }
                }
                active.swap(still_active);
            };
            // The other chats keep writing while long prompts are read: after 2,048 words at most, also from
            // several reads in a row, they get about 15% of that time.
            int words_read = 0; // since the others last wrote
            std::chrono::steady_clock::duration read_time{};
            // Slot zero has token_history_. Keep the same proof of a live prefix
            // for interrupted secondary slots, only until their next admission.
            std::array<std::vector<int32_t>, 16> partial;
            auto read_in_pieces = [&](BatchJob& j, int beg, int end, auto&& read) {
                constexpr int kPiece = 2048;
                for (;;) {
                    // Only rank zero decides, between complete commands. After migration
                    // the caller is already draining tokens and signals via cancelled.
                    const bool watch = !j.moved_prompt && j.params.cancel_prefill;
                    if (j.cancelled.load() || (watch && j.params.cancel_prefill())) {
                        if (j.slot == 0) slot_seq_len_[0] = seq_len_;
                        else partial[j.slot].assign(j.prompt_ids.begin(), j.prompt_ids.begin() + beg);
                        if (!j.moved_prompt) {
                            j.t_dec_start = std::chrono::steady_clock::now();
                            j.pf_ms = std::chrono::duration<double, std::milli>(j.t_dec_start - j.t_start).count();
                        }
                        finish_job(j, false, slot_busy);
                        return false;
                    }
                    if (beg == end) return true;
                    int n = active.empty() ? end - beg : std::min(end - beg, kPiece);
                    if (watch) n = std::min(n, cfg_.prefill_chunk);
                    if (!active.empty() && words_read + n > kPiece) {
                        const auto t = std::chrono::steady_clock::now();
                        do step_active();
                        while (!active.empty() && (std::chrono::steady_clock::now() - t) * 6 < read_time);
                        words_read = 0;
                        read_time = {};
                        continue; // they may all be done now
                    }
                    const auto t = std::chrono::steady_clock::now();
                    read(beg, beg + n);
                    beg += n;
                    if (!active.empty()) {
                        words_read += n;
                        read_time += std::chrono::steady_clock::now() - t;
                    }
                }
            };

            while (true) {
                // 1. Wait for work when idle
                if (active.empty()) {
                    std::unique_lock<std::mutex> lk(sched_->mu);
                    sched_->cv.wait(lk, [&]() { return sched_->stop || !sched_->pending.empty(); });
                    if (sched_->stop && sched_->pending.empty()) break;
                }

                // 2. Admit pending jobs into free slots
                {
                    std::vector<std::shared_ptr<BatchJob>> to_admit;
                    {
                        std::lock_guard<std::mutex> lk(sched_->mu);
                        if (sched_->stop && active.empty() && sched_->pending.empty()) break;
                        auto it = sched_->pending.begin();
                        while (it != sched_->pending.end()) {
                            auto& cand = *it;
                            if (cand->cancelled.load()) { // no need to wait for a slot
                                if (!cand->moved_prompt) cand->t_dec_start = cand->t_start;
                                finish_job(*cand, true, slot_busy);
                                it = sched_->pending.erase(it);
                                sched_->pending_count.fetch_sub(1);
                                continue;
                            }
                            const int plen = static_cast<int>(cand->prompt_ids.size());
                            if (plen <= 0 || plen > cfg_.max_seq_len) {
                                cand->t_dec_start = cand->t_start;
                                finish_job(*cand, plen == 0, slot_busy);
                                it = sched_->pending.erase(it);
                                sched_->pending_count.fetch_sub(1);
                                continue;
                            }
                            int chosen = -1;
                            if (active.empty() && sched_->pending.size() == 1 && !slot_busy[0]) {
                                chosen = 0; // Solo request always takes slot 0 (full ctx + prefix cache + DSpark!)
                            } else {
                                // Prefer secondary slots 1..max_batch-1 for requests fitting batch_slot_ctx_
                                if (!slot_busy[0] && cand->params.max_tokens > batch_slot_ctx_ - plen) chosen = 0;
                                if (chosen < 0 && plen < batch_slot_ctx_) {
                                    for (int s = 1; s < max_batch_size_; ++s) {
                                        if (!slot_busy[s]) { chosen = s; break; }
                                    }
                                }
                                if (chosen < 0 && !slot_busy[0]) chosen = 0;
                            }
                            if (chosen < 0) { ++it; continue; }
                            slot_busy[chosen] = true;
                            cand->slot = chosen;
                            to_admit.push_back(cand);
                            it = sched_->pending.erase(it);
                            sched_->pending_count.fetch_sub(1);
                        }
                    }

                    // Prefill admitted jobs
                    words_read = 0;
                    read_time = {};
                    for (auto& j : to_admit) {
                        if (j->cancelled.load()) {
                            if (!j->moved_prompt) j->t_dec_start = j->t_start;
                            finish_job(*j, true, slot_busy);
                            continue;
                        }
                        const int s = j->slot;
                        const int plen = static_cast<int>(j->prompt_ids.size());
                        j->need_host_logits = (j->params.temperature > 0.0f || j->params.logit_mask_fn != nullptr ||
                                               (j->params.repetition_penalty > 0.0f && j->params.repetition_penalty != 1.0f) ||
                                               j->params.presence_penalty != 0.0f || j->params.frequency_penalty != 0.0f);
                        j->use_ds = (s == 0) && has_dspark() && j->params.use_dspark && cfg_.dspark_draft_k > 0;
                        const double first_pf_ms = j->pf_ms;
                        if (!j->moved_prompt) {
                            j->rng = j->params.seed;
                            j->penalties = std::make_unique<TokenPenalties>(
                                j->params.repetition_penalty, j->params.presence_penalty, j->params.frequency_penalty, j->prompt_ids);
                        }

                        int32_t first_tok = 0;
                        bool have_first_logits = false;
                        int matched = 0;
                        if (s == 0) {
                            const bool live_match = (seq_len_ > 0 && seq_len_ <= plen &&
                                std::memcmp(token_history_.data(), j->prompt_ids.data(), static_cast<size_t>(seq_len_) * 4) == 0);
                            int ckpt_idx = -1, ckpt_match = 0;
                            ckpt_idx = find_best_checkpoint(j->prompt_ids, ckpt_match);
                            const bool ckpt_whole = ckpt_idx >= 0 && ckpt_match == plen && !checkpoints_[ckpt_idx].last_logits_host.empty();
                            if (live_match && seq_len_ >= ckpt_match && !ckpt_whole) {
                                matched = seq_len_;
                                if (matched == plen && live_last_logits_len_ == plen && !live_last_logits_.empty()) {
                                    logits_one = live_last_logits_;
                                    have_first_logits = true;
                                }
                            } else if (ckpt_idx >= 0 && ckpt_match > 0) {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpRestore; msg.a0 = ckpt_idx;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                restore_checkpoint(ckpt_idx);
                                matched = ckpt_match;
                                if (matched == plen && !checkpoints_[ckpt_idx].last_logits_host.empty()) {
                                    logits_one = checkpoints_[ckpt_idx].last_logits_host;
                                    have_first_logits = true;
                                }
                            } else {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpReset;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                reset_sequence();
                                matched = 0;
                            }
                            if (matched == plen && !have_first_logits) {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpReset;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                reset_sequence();
                                matched = 0;
                            }
                            const int to_pf = plen - matched;
                            const bool can_save = cfg_.prefix_slots > 0;
                            const bool save_prompt = can_save && to_pf >= 64;
                            const bool want_logits = j->need_host_logits || save_prompt;
                            auto read_to_s0 = [&](int end, bool with_logits) {
                                const int beg = seq_len_, n = end - beg, rows = (end == plen) ? 1 : 0;
                                const bool do_commit = j->use_ds || can_save || j->params.cancel_prefill;
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{};
                                    msg.op = kOpForward; msg.a0 = n; msg.a1 = rows; msg.a2 = 0;
                                    msg.a3 = (with_logits ? 1 : 0) | 2 | (do_commit ? 0 : 4);
                                    if (n <= 16) std::memcpy(msg.toks, j->prompt_ids.data() + beg, static_cast<size_t>(n) * 4);
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                    if (n > 16) comm_.bcast_ctrl(const_cast<int32_t*>(j->prompt_ids.data() + beg), static_cast<size_t>(n) * 4);
                                }
                                forward_tokens(j->prompt_ids.data() + beg, n, rows, with_logits ? logits_one.data() : nullptr, false, &first_tok, do_commit);
                                if (with_logits && end == plen) {
                                    live_last_logits_ = logits_one;
                                    live_last_logits_len_ = plen;
                                }
                            };
                            const auto sys_it = std::find(j->prompt_ids.begin(), j->prompt_ids.end(), kEosTokId);
                            const int sys_end = (sys_it == j->prompt_ids.end()) ? 0 : static_cast<int>(sys_it - j->prompt_ids.begin()) + 1;
                            if (can_save && sys_end - matched >= 512 && plen - sys_end >= 1) {
                                if (!read_in_pieces(*j, seq_len_, sys_end, [&](int, int end) { read_to_s0(end, false); })) continue;
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                save_checkpoint_current(nullptr);
                            }
                            const int save_len = std::min(j->params.save_len, plen - 1);
                            // The line also ends the live chat, so what counts is how much of this chat is saved, not how much is live.
                            if (save_len >= matched && can_save && save_len - ckpt_match >= 64) {
                                if (!read_in_pieces(*j, seq_len_, save_len, [&](int, int end) { read_to_s0(end, false); })) continue;
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                save_checkpoint_current(nullptr);
                            }
                            if (!read_in_pieces(*j, seq_len_, plen, [&](int, int end) {
                                read_to_s0(end, want_logits && end == plen);
                            })) continue;
                            j->pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j->t_start).count();
                            if (save_prompt && save_len <= 0) {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                save_checkpoint_current(logits_one.data());
                            }
                            slot_seq_len_[0] = seq_len_;
                            ema_acc_ = 3.5;
                        } else {
                            // Secondary slot s in 1..max_batch-1: check prefix checkpoint first!
                            int ckpt_idx = -1, ckpt_match = 0;
                            ckpt_idx = find_best_checkpoint(j->prompt_ids, ckpt_match);
                            const auto saved = std::move(partial[s]);
                            partial[s].clear();
                            if (!saved.empty() && saved.size() == static_cast<size_t>(slot_seq_len_[s]) &&
                                slot_seq_len_[s] < plen && slot_seq_len_[s] >= ckpt_match &&
                                std::equal(saved.begin(), saved.end(), j->prompt_ids.begin())) {
                                matched = slot_seq_len_[s]; // both ranks still hold this exact prefix
                            } else if (ckpt_idx >= 0 && ckpt_match > 0 && ckpt_match <= slot_max_ctx_[s] &&
                                (ckpt_match < plen || !checkpoints_[ckpt_idx].last_logits_host.empty())) {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpSlotRestore; msg.a0 = ckpt_idx; msg.a1 = s;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                // Restore checkpoint directly into slot s!
                                auto& ck = checkpoints_[ckpt_idx];
                                ck.lru_stamp = ++lru_clock_;
                                const int cn = static_cast<int>(ck.tokens.size());
                                const uint8_t* p = static_cast<const uint8_t*>(ck.d_blob);
                                const size_t conv_b = kda_conv_slot_stride_ * 2ULL;
                                const size_t ssm_b  = kda_ssm_slot_stride_  * 4ULL;
                                const size_t ex_i   = static_cast<size_t>(s - 1);
                                cudaMemcpyAsync(d_ex_conv_q_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                                cudaMemcpyAsync(d_ex_conv_k_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                                cudaMemcpyAsync(d_ex_conv_v_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                                cudaMemcpyAsync(d_ex_ssm_    + ex_i * kda_ssm_slot_stride_,  p, ssm_b,  cudaMemcpyDeviceToDevice, stream_); p += ssm_b;
                                const size_t kv_b  = static_cast<size_t>(cn) * (kKvLoraRank + kQkRopeDim) * 2ULL;
                                const size_t idx_b = static_cast<size_t>(cn >> 2) * kIdxHeadDim * 2ULL;
                                const size_t buf_b = 4ULL * kIdxHeadDim * 2ULL;
                                for (int i = 0; i < kNumMlaLayers; ++i) {
                                    if (kv_b > 0)  cudaMemcpyAsync(mla_slots_[s].d_kv_cache[i], p, kv_b,  cudaMemcpyDeviceToDevice, stream_); p += kv_b;
                                    if (idx_b > 0) cudaMemcpyAsync(mla_slots_[s].d_idx_k[i],    p, idx_b, cudaMemcpyDeviceToDevice, stream_); p += idx_b;
                                    cudaMemcpyAsync(mla_slots_[s].d_k_buf[i],  p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
                                    cudaMemcpyAsync(mla_slots_[s].d_kg_buf[i], p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
                                }
                                cudaStreamSynchronize(stream_);
                                slot_seq_len_[s] = cn;
                                matched = cn;
                                if (matched == plen && !ck.last_logits_host.empty()) {
                                    logits_one = ck.last_logits_host;
                                    have_first_logits = true;
                                }
                            } else {
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{}; msg.op = kOpSlotReset; msg.a0 = s;
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                }
                                reset_slot(s);
                                matched = 0;
                            }
                            auto read_to_slot = [&](int beg, int end) {
                                const int n = end - beg;
                                const bool last = end == plen;
                                const bool with_logits = last && j->need_host_logits;
                                const int32_t* toks = j->prompt_ids.data() + beg;
                                if (comm_.is_distributed()) {
                                    SmallStepMsg msg{};
                                    msg.op = kOpSlotPrefill; msg.a0 = n; msg.a1 = s;
                                    msg.a3 = (with_logits ? 1 : 0) | (last ? 2 : 0);
                                    if (n <= 16) std::memcpy(msg.toks, toks, static_cast<size_t>(n) * 4);
                                    comm_.bcast_ctrl(&msg, sizeof(msg));
                                    if (n > 16) comm_.bcast_ctrl(const_cast<int32_t*>(toks), static_cast<size_t>(n) * 4);
                                }
                                prefill_slot(s, toks, n, with_logits ? logits_one.data() : nullptr, last ? &first_tok : nullptr);
                            };
                            if (!read_in_pieces(*j, matched, plen, read_to_slot)) continue;
                            j->pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j->t_start).count();
                        }

                        if (j->moved_prompt) j->pf_ms = first_pf_ms;
                        else j->matched = matched;
                        if (j->need_host_logits || have_first_logits) {
                            first_tok = pick_for_job(*j, logits_one.data());
                        }
                        if (!j->moved_prompt) j->t_dec_start = std::chrono::steady_clock::now();
                        if (j->params.max_tokens <= 0) {
                            finish_job(*j, true, slot_busy);
                            continue;
                        }
                        j->out_ids.push_back(first_tok);
                        j->penalties->note(first_tok);
                        j->last_tok = first_tok;
                        const bool stop0 = is_stopped_job(*j, first_tok);
                        if (!stop0) push_tok(*j, first_tok);
                        const bool full = slot_seq_len_[s] + 1 >= slot_max_ctx_[s];
                        if (stop0 || static_cast<int>(j->out_ids.size()) >= j->params.max_tokens ||
                            (full && slot_max_ctx_[s] >= cfg_.max_seq_len) || j->cancelled.load()) {
                            finish_job(*j, true, slot_busy);
                        } else if (full) {
                            move_to_slot0(j);
                        } else {
                            active.push_back(j);
                        }
                    }
                }

                // Prune any cancelled active jobs before stepping
                for (auto it = active.begin(); it != active.end();) {
                    if ((*it)->cancelled.load()) {
                        finish_job(**it, true, slot_busy);
                        it = active.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (active.empty()) continue;

                // 3A. Solo slot-0 DSpark+SAM fast path (when active==1 && no pending arrivals!)
                if (active.size() == 1 && active[0]->slot == 0 &&
                    (!active[0]->batched_ever || active[0]->use_ds) &&
                    sched_->pending_count.load() == 0) {
                    auto& j = *active[0];
                    const int32_t anchor = j.last_tok;
                    bool keep_going = true;
                    if (j.use_ds && seq_len_ + 6 < cfg_.max_seq_len &&
                        (j.params.max_tokens - static_cast<int>(j.out_ids.size())) >= 2) {
                        const int rem_toks   = j.params.max_tokens - static_cast<int>(j.out_ids.size());
                        const int room_draft = std::max(0, cfg_.max_seq_len - seq_len_ - 2);
                        int dyn_k = cfg_.dspark_draft_k;
                        if (cfg_.dspark_draft_k >= 5) {
                            if (ema_acc_ < 1.15)      dyn_k = 3;
                            else if (ema_acc_ < 1.85) dyn_k = 4;
                        }
                        const int max_k     = std::min(dyn_k, std::min(room_draft, rem_toks));
                        const int max_sam_k = std::min({11, room_draft, rem_toks});
                        std::vector<int32_t> draft;
                        std::vector<float> draft_probs;
                        const bool sample_mode = (j.params.temperature > 0.0f);
                        if (comm_.is_distributed()) {
                            SmallStepMsg msg{};
                            msg.op = kOpDspark; msg.a0 = anchor; msg.a1 = max_k;
                            msg.a2 = sample_mode ? 1 : 0; msg.a3 = max_sam_k;
                            msg.f0 = j.params.temperature; msg.f1 = j.params.top_p;
                            comm_.bcast_ctrl(&msg, sizeof(msg));
                        }
                        dspark_propose(anchor, token_history_, max_k,
                                       sample_mode ? j.params.temperature : 0.0f, j.params.top_p, j.params.top_k, j.rng,
                                       draft, sample_mode ? &draft_probs : nullptr, max_sam_k);
                        const int k_got = static_cast<int>(draft.size());
                        if (k_got > 0) {
                            ++j.ds_steps;
                            j.ds_drafted += k_got;
                            std::vector<int32_t> verify_in(1 + k_got);
                            verify_in[0] = anchor;
                            for (int i = 0; i < k_got; ++i) verify_in[1 + i] = draft[i];
                            const int V = 1 + k_got;
                            std::vector<float> v_logits;
                            if (j.need_host_logits) v_logits.resize(static_cast<size_t>(V) * kVocab);
                            std::vector<int32_t> v_greedy(V, 0);
                            if (comm_.is_distributed()) {
                                SmallStepMsg msg{};
                                msg.op = kOpForward; msg.a0 = V; msg.a1 = V; msg.a2 = 1;
                                msg.a3 = (j.need_host_logits ? 1 : 0) | 2;
                                std::memcpy(msg.toks, verify_in.data(), static_cast<size_t>(V) * 4);
                                comm_.bcast_ctrl(&msg, sizeof(msg));
                            }
                            forward_tokens(verify_in.data(), V, V,
                                           j.need_host_logits ? v_logits.data() : nullptr,
                                           true, v_greedy.data());
                            int accepted = 0;
                            for (int i = 0; i < k_got; ++i) {
                                int32_t target_tok = v_greedy[i];
                                if (j.need_host_logits) {
                                    float* lg = v_logits.data() + static_cast<size_t>(i) * kVocab;
                                    if (j.params.temperature <= 0.0f) {
                                        target_tok = pick_for_job(j, lg);
                                    } else {
                                        j.penalties->apply(lg, kVocab);
                                        if (j.params.logit_mask_fn) {
                                            j.params.logit_mask_fn(j.out_ids, bitset);
                                            if (!bitset.empty()) {
                                                for (int v = 0; v < kVocab; ++v)
                                                    if (((bitset[v >> 6] >> (v & 63)) & 1ULL) == 0ULL) lg[v] = -1e30f;
                                            }
                                        }
                                        sampling_probs(lg, kVocab, j.params.temperature, j.params.top_k, j.params.top_p, probs.data());
                                        if (draft_probs.empty()) {
                                            target_tok = draw_token(probs.data(), kVocab, j.rng);
                                        } else if (accept_draft(probs.data(), draft_probs.data() + static_cast<size_t>(i) * kVocab,
                                                                kVocab, draft[i], j.rng, target_tok)) {
                                            target_tok = draft[i];
                                        }
                                    }
                                }
                                if (target_tok == draft[i]) {
                                    ++accepted;
                                    j.out_ids.push_back(target_tok);
                                    j.penalties->note(target_tok);
                                    j.last_tok = target_tok;
                                    const bool st = is_stopped_job(j, target_tok);
                                    if (!st) push_tok(j, target_tok);
                                    if (st || j.cancelled.load() || static_cast<int>(j.out_ids.size()) >= j.params.max_tokens) {
                                        keep_going = false;
                                        break;
                                    }
                                } else {
                                    j.out_ids.push_back(target_tok);
                                    j.penalties->note(target_tok);
                                    j.last_tok = target_tok;
                                    const bool st = is_stopped_job(j, target_tok);
                                    if (!st) push_tok(j, target_tok);
                                    if (st || j.cancelled.load() || static_cast<int>(j.out_ids.size()) >= j.params.max_tokens) {
                                        keep_going = false;
                                    }
                                    break;
                                }
                            }
                            if (accepted == k_got && keep_going && static_cast<int>(j.out_ids.size()) < j.params.max_tokens) {
                                int32_t bonus = j.need_host_logits
                                    ? pick_for_job(j, v_logits.data() + static_cast<size_t>(k_got) * kVocab)
                                    : v_greedy[k_got];
                                j.out_ids.push_back(bonus);
                                j.penalties->note(bonus);
                                j.last_tok = bonus;
                                const bool st = is_stopped_job(j, bonus);
                                if (!st) push_tok(j, bonus);
                                if (st || j.cancelled.load() || static_cast<int>(j.out_ids.size()) >= j.params.max_tokens) {
                                    keep_going = false;
                                }
                            }
                            const int retained = std::min(V, 1 + accepted);
                            j.ds_accepted += accepted;
                            if (k_got <= kDsparkMaxDraft) ema_acc_ = 0.70 * ema_acc_ + 0.30 * static_cast<double>(accepted);
                            if (comm_.is_distributed()) {
                                SmallStepMsg msg{}; msg.op = kOpRollback; msg.a0 = retained; msg.a1 = V;
                                comm_.bcast_ctrl(&msg, sizeof(msg));
                            }
                            rollback_verify(retained, V);
                            slot_seq_len_[0] = seq_len_;
                            if (!keep_going || seq_len_ + 1 >= cfg_.max_seq_len) {
                                finish_job(j, true, slot_busy);
                                active.clear();
                            }
                            continue;
                        }
                    }

                    // Solo M=1 AR step on slot 0
                    int32_t next_tok = 0;
                    if (comm_.is_distributed()) {
                        SmallStepMsg msg{};
                        msg.op = kOpForward; msg.a0 = 1; msg.a1 = 1; msg.a2 = 0;
                        msg.a3 = (j.need_host_logits ? 1 : 0) | 2 | (j.use_ds ? 0 : 4);
                        msg.toks[0] = anchor;
                        comm_.bcast_ctrl(&msg, sizeof(msg));
                    }
                    forward_tokens(&anchor, 1, 1, j.need_host_logits ? logits_one.data() : nullptr, false, &next_tok, j.use_ds);
                    slot_seq_len_[0] = seq_len_;
                    if (j.need_host_logits) next_tok = pick_for_job(j, logits_one.data());
                    j.out_ids.push_back(next_tok);
                    j.penalties->note(next_tok);
                    j.last_tok = next_tok;
                    const bool st = is_stopped_job(j, next_tok);
                    if (!st) push_tok(j, next_tok);
                    if (st || j.cancelled.load() || static_cast<int>(j.out_ids.size()) >= j.params.max_tokens ||
                        seq_len_ + 1 >= cfg_.max_seq_len) {
                        finish_job(j, true, slot_busy);
                        active.clear();
                    }
                    continue;
                }

                // 3B. Several chats: one word for each
                step_active();
            }
        });
    }
    return true;
}

void Ling33Engine::destroy() {
    if (sched_) {
        {
            std::lock_guard<std::mutex> lk(sched_->mu);
            sched_->stop = true;
        }
        sched_->cv.notify_all();
        if (sched_->worker.joinable()) sched_->worker.join();
        sched_.reset();
    }
    for (auto& ck : checkpoints_) {
        if (ck.d_blob) { cudaFree(ck.d_blob); ck.d_blob = nullptr; }
    }
    checkpoints_.clear();
    dspark_destroy();
    if (ws_) { ws_->destroy(); ws_.reset(); }
    if (d_mla_tables_) { cudaFree(d_mla_tables_); d_mla_tables_ = nullptr; }
    for (size_t s = 1; s < mla_slots_.size(); ++s) {
        for (int i = 0; i < kNumMlaLayers; ++i) {
            if (mla_slots_[s].d_kg_buf[i])   cudaFree(mla_slots_[s].d_kg_buf[i]);
            if (mla_slots_[s].d_k_buf[i])    cudaFree(mla_slots_[s].d_k_buf[i]);
            if (mla_slots_[s].d_idx_k[i])    cudaFree(mla_slots_[s].d_idx_k[i]);
            if (mla_slots_[s].d_kv_cache[i]) cudaFree(mla_slots_[s].d_kv_cache[i]);
        }
    }
    mla_slots_.clear();
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_ex_ssm_); freep(d_ex_conv_v_); freep(d_ex_conv_k_); freep(d_ex_conv_q_);
    max_batch_size_ = 1;
    for (int i = 0; i < kNumMlaLayers; ++i) {
        freep(mla_state_.d_saved_kg_buf[i]); freep(mla_state_.d_saved_k_buf[i]);
        freep(mla_state_.d_kg_buf[i]);       freep(mla_state_.d_k_buf[i]);
        freep(mla_state_.d_idx_k[i]);        freep(mla_state_.d_kv_cache[i]);
    }
    freep(kda_state_.d_j_qkv);
    freep(kda_state_.d_j_ssm); freep(kda_state_.d_j_conv_v); freep(kda_state_.d_j_conv_k); freep(kda_state_.d_j_conv_q);
    freep(kda_state_.d_ssm);   freep(kda_state_.d_conv_v);   freep(kda_state_.d_conv_k);   freep(kda_state_.d_conv_q);
    mla_sc_.destroy();
    kda_sc_.destroy();
    moe_sc_.destroy();
    mxfp8_ws_.destroy();
    if (d_prefill_arena_) { cudaFree(d_prefill_arena_); d_prefill_arena_ = nullptr; prefill_arena_bytes_ = 0; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    weights_.destroy();
    comm_.destroy();
}

void Ling33Engine::reset_sequence() {
    seq_len_ = 0;
    saved_seq_len_ = 0;
    live_last_logits_len_ = -1;
    token_history_.clear();
    const size_t conv_el = static_cast<size_t>(kNumKdaLayers) * weights_.kda_dim_loc * 3ULL;
    const size_t ssm_el  = static_cast<size_t>(kNumKdaLayers) * weights_.h_loc * kKdaHeadDim * kKdaHeadDim;
    cudaMemsetAsync(kda_state_.d_conv_q, 0, conv_el * 2, stream_);
    cudaMemsetAsync(kda_state_.d_conv_k, 0, conv_el * 2, stream_);
    cudaMemsetAsync(kda_state_.d_conv_v, 0, conv_el * 2, stream_);
    cudaMemsetAsync(kda_state_.d_ssm,    0, ssm_el * 4,  stream_);
    for (int i = 0; i < kNumMlaLayers; ++i) {
        cudaMemsetAsync(mla_state_.d_k_buf[i],  0, 4ULL * kIdxHeadDim * 2, stream_);
        cudaMemsetAsync(mla_state_.d_kg_buf[i], 0, 4ULL * kIdxHeadDim * 2, stream_);
    }
    dspark_reset();
    cudaStreamSynchronize(stream_);
}

// ============================================================================
// Hybrid Branching Multi-Turn Prefix Cache (Exact KDA + 9-Layer MLA Checkpoints!)
// ============================================================================
int Ling33Engine::find_best_checkpoint(const std::vector<int32_t>& prompt_ids, int& out_match_len) const {
    out_match_len = 0;
    int best_idx = -1;
    // Match exact prefix of a saved checkpoint (KDA is recurrent, so we can only restore EXACT checkpoint lengths!)
    for (int i = 0; i < static_cast<int>(checkpoints_.size()); ++i) {
        const auto& tk = checkpoints_[i].tokens;
        const int n = static_cast<int>(tk.size());
        if (n <= 0 || n > static_cast<int>(prompt_ids.size())) continue;
        if (n > out_match_len && std::memcmp(tk.data(), prompt_ids.data(), static_cast<size_t>(n) * 4) == 0) {
            out_match_len = n;
            best_idx = i;
        }
    }
    return best_idx;
}

bool Ling33Engine::restore_checkpoint(int slot_idx) {
    if (slot_idx < 0 || slot_idx >= static_cast<int>(checkpoints_.size())) return false;
    auto& ck = checkpoints_[slot_idx];
    ck.lru_stamp = ++lru_clock_;
    const int n = static_cast<int>(ck.tokens.size());
    const uint8_t* p = static_cast<const uint8_t*>(ck.d_blob);

    const size_t conv_b = static_cast<size_t>(kNumKdaLayers) * weights_.kda_dim_loc * 3ULL * 2ULL;
    const size_t ssm_b  = static_cast<size_t>(kNumKdaLayers) * weights_.h_loc * kKdaHeadDim * kKdaHeadDim * 4ULL;
    cudaMemcpyAsync(kda_state_.d_conv_q, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(kda_state_.d_conv_k, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(kda_state_.d_conv_v, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(kda_state_.d_ssm,    p, ssm_b,  cudaMemcpyDeviceToDevice, stream_); p += ssm_b;

    const size_t kv_b   = static_cast<size_t>(n) * (kKvLoraRank + kQkRopeDim) * 2ULL;
    const size_t blks   = static_cast<size_t>(n >> 2);
    const size_t idx_b  = blks * kIdxHeadDim * 2ULL;
    const size_t buf_b  = 4ULL * kIdxHeadDim * 2ULL;
    for (int i = 0; i < kNumMlaLayers; ++i) {
        if (kv_b > 0)  cudaMemcpyAsync(mla_state_.d_kv_cache[i], p, kv_b,  cudaMemcpyDeviceToDevice, stream_); p += kv_b;
        if (idx_b > 0) cudaMemcpyAsync(mla_state_.d_idx_k[i],    p, idx_b, cudaMemcpyDeviceToDevice, stream_); p += idx_b;
        cudaMemcpyAsync(mla_state_.d_k_buf[i],  p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
        cudaMemcpyAsync(mla_state_.d_kg_buf[i], p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
    }

    seq_len_ = n;
    live_last_logits_len_ = -1;
    token_history_ = ck.tokens;
    dspark_restore(p, ck.dspark_len);
    cudaStreamSynchronize(stream_);
    return true;
}

void Ling33Engine::save_checkpoint_current(const float* last_logits_opt) {
    if (cfg_.prefix_slots <= 0 || seq_len_ <= 0) return;
    // Skip if identical checkpoint already exists
    for (auto& ck : checkpoints_) {
        if (ck.tokens == token_history_) {
            ck.lru_stamp = ++lru_clock_;
            if (last_logits_opt && ck.last_logits_host.empty()) {
                ck.last_logits_host.assign(last_logits_opt, last_logits_opt + kVocab);
            }
            return;
        }
    }

    const int n = seq_len_;
    const size_t conv_b = static_cast<size_t>(kNumKdaLayers) * weights_.kda_dim_loc * 3ULL * 2ULL;
    const size_t ssm_b  = static_cast<size_t>(kNumKdaLayers) * weights_.h_loc * kKdaHeadDim * kKdaHeadDim * 4ULL;
    const size_t kv_b   = static_cast<size_t>(n) * (kKvLoraRank + kQkRopeDim) * 2ULL;
    const size_t blks   = static_cast<size_t>(n >> 2);
    const size_t idx_b  = blks * kIdxHeadDim * 2ULL;
    const size_t buf_b  = 4ULL * kIdxHeadDim * 2ULL;
    const size_t total  = 3 * conv_b + ssm_b + static_cast<size_t>(kNumMlaLayers) * (kv_b + idx_b + 2 * buf_b)
                        + kDsparkLayers * dspark_ring_bytes();

    // Check free UMA headroom (keep at least 6 GiB free on Spark!)
    // Both ranks must evict alike, or a slot index sent with kOpRestore names different chats: use the smaller free size.
    auto shared_free = [&]() {
        uint64_t mine = free_memory(), peer = mine;
        comm_.exchange_small(&mine, &peer, sizeof(mine));
        return static_cast<size_t>(std::min(mine, peer));
    };
    size_t free_b = shared_free(), saved_b = 0;
    for (const auto& ck : checkpoints_) saved_b += ck.bytes;
    // Only drop chats for this one if it then fits, and only down to 4 GiB if 6 GiB is out of reach.
    // If it can't fit, drop chats only to get 4 GiB free again.
    const size_t most = free_b + saved_b;
    const bool fits   = most >= total + (4ULL << 30);
    const size_t need = !fits ? (4ULL << 30) : total + (most >= total + (6ULL << 30) ? (6ULL << 30) : (4ULL << 30));
    while (!checkpoints_.empty() &&
           ((fits && static_cast<int>(checkpoints_.size()) >= cfg_.prefix_slots) || free_b < need)) {
        auto victim = std::min_element(checkpoints_.begin(), checkpoints_.end(),
                                       [](const auto& a, const auto& b) { return a.lru_stamp < b.lru_stamp; });
        if (victim->d_blob) cudaFree(victim->d_blob);
        checkpoints_.erase(victim);
        free_b = shared_free();
    }
    if (free_b < total + (4ULL << 30)) {
        if (!save_refused_) std::fprintf(stderr, "[ling33] Too little free memory to save chats (%.1f GiB), so each prompt is read in full\n",
                                         static_cast<double>(free_b) / (1ULL << 30));
        save_refused_ = true;
        return;
    }

    void* blob = nullptr;
    int32_t mine = cudaMalloc(&blob, total) == cudaSuccess, peer = mine;
    comm_.exchange_small(&mine, &peer, sizeof(mine));
    if (!mine || !peer) {
        if (mine) cudaFree(blob);
        return;
    }
    uint8_t* p = static_cast<uint8_t*>(blob);
    cudaMemcpyAsync(p, kda_state_.d_conv_q, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(p, kda_state_.d_conv_k, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(p, kda_state_.d_conv_v, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
    cudaMemcpyAsync(p, kda_state_.d_ssm,    ssm_b,  cudaMemcpyDeviceToDevice, stream_); p += ssm_b;
    for (int i = 0; i < kNumMlaLayers; ++i) {
        if (kv_b > 0)  cudaMemcpyAsync(p, mla_state_.d_kv_cache[i], kv_b,  cudaMemcpyDeviceToDevice, stream_); p += kv_b;
        if (idx_b > 0) cudaMemcpyAsync(p, mla_state_.d_idx_k[i],    idx_b, cudaMemcpyDeviceToDevice, stream_); p += idx_b;
        cudaMemcpyAsync(p, mla_state_.d_k_buf[i],  buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
        cudaMemcpyAsync(p, mla_state_.d_kg_buf[i], buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
    }
    dspark_save(p);
    cudaStreamSynchronize(stream_);

    HybridCheckpoint ck;
    ck.dspark_len = dspark_len();
    ck.tokens    = token_history_;
    ck.lru_stamp = ++lru_clock_;
    ck.d_blob    = blob;
    ck.bytes     = total;
    if (last_logits_opt) ck.last_logits_host.assign(last_logits_opt, last_logits_opt + kVocab);
    checkpoints_.push_back(std::move(ck));
}

// ============================================================================
// Core Forward Chunk Implementation (72 Layers: 63 KDA + 9 CSA-MLA; 4 Dense + 68 MoE)
// ============================================================================
bool Ling33Engine::forward_chunk_impl(
    const int32_t* d_toks, int n, int pos0, int logit_rows,
    bool record_rollback, bool capture_safe, bool exact_full_logits,
    int seq_slot)
{
    const int32_t* d_pos = capture_safe ? ws_->d_pos_dev : nullptr;
    const size_t kda_conv_stride = static_cast<size_t>(weights_.kda_dim_loc) * 3ULL;
    const size_t kda_ssm_stride  = static_cast<size_t>(weights_.h_loc) * kKdaHeadDim * kKdaHeadDim;
    const int slot_ctx = (seq_slot == 0) ? cfg_.max_seq_len : batch_slot_ctx_;
    const int max_blks = (slot_ctx + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    const MlaState& ms = (seq_slot == 0) ? mla_state_ : mla_slots_[static_cast<size_t>(seq_slot)];
    __nv_bfloat16* slot_cq_base = (seq_slot == 0) ? kda_state_.d_conv_q : (d_ex_conv_q_ + static_cast<size_t>(seq_slot - 1) * kda_conv_slot_stride_);
    __nv_bfloat16* slot_ck_base = (seq_slot == 0) ? kda_state_.d_conv_k : (d_ex_conv_k_ + static_cast<size_t>(seq_slot - 1) * kda_conv_slot_stride_);
    __nv_bfloat16* slot_cv_base = (seq_slot == 0) ? kda_state_.d_conv_v : (d_ex_conv_v_ + static_cast<size_t>(seq_slot - 1) * kda_conv_slot_stride_);
    float*         slot_ss_base = (seq_slot == 0) ? kda_state_.d_ssm    : (d_ex_ssm_    + static_cast<size_t>(seq_slot - 1) * kda_ssm_slot_stride_);

    const bool do_prof = cfg_.profile_layers && !capture_safe && (n == 1 || n == 5 || n == 6 || n >= 1024);
    double t_qkv = 0, t_kda = 0, t_mla = 0, t_o = 0, t_sh = 0, t_rtr = 0, t_moe = 0, t_lm = 0, t_norm = 0;
    auto mark = [&](double& acc) {
        if (!do_prof) return;
        cudaStreamSynchronize(stream_);
        static auto prev = std::chrono::steady_clock::now();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };
    if (do_prof) { double dummy = 0; mark(dummy); }

    // Token Embedding -> ws_->d_x [n, 4096]
    kernels::launch_embed_lookup(weights_.embed_tokens, d_toks, ws_->d_x, n, kHidden, stream_);

    for (int L = 0; L < kNumLayers; ++L) {
        const auto& lw = weights_.layers[L];

        // 1. Input RMSNorm (for L == 0; for L > 0 we ALREADY fused it into previous layer's AllReduce+Residual+RMSNorm!!)
        if (L == 0) {
            kernels::launch_rmsnorm(ws_->d_x, lw.input_norm, ws_->d_norm, n, kHidden, kRmsNormEps, stream_);
        }
        mark(t_norm);

        // 2. Attention Sublayer (KDA on 63 layers, Sparse CSA-MLA on 9 layers)
        if (!lw.is_mla) {
            const int ki = kda_index_of_layer(L);
            if (n <= 16 && lw.kda.qkv_i4.valid()) {
                kernels::launch_kda_qkvfgb_decode(
                    mxfp8_ws_, ws_->d_norm, lw.kda, ws_->d_kda_qkv,
                    n, weights_.kda_dim_loc, weights_.h_loc, stream_);
            } else {
                kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.kda.qkvfgb_fp8, lw.kda.qkvfgb_bf16, ws_->d_kda_qkv, n, stream_);
            }
            mark(t_qkv);

            __nv_bfloat16* cq = slot_cq_base + static_cast<size_t>(ki) * kda_conv_stride;
            __nv_bfloat16* ck = slot_ck_base + static_cast<size_t>(ki) * kda_conv_stride;
            __nv_bfloat16* cv = slot_cv_base + static_cast<size_t>(ki) * kda_conv_stride;
            float*         ss = slot_ss_base + static_cast<size_t>(ki) * kda_ssm_stride;

            if (n <= 16) {
                const size_t qkv_layer_el = static_cast<size_t>(Workspace::kMaxGraphM) *
                                            static_cast<size_t>(5 * weights_.kda_dim_loc + weights_.h_loc);
                __nv_bfloat16* jcq = (record_rollback && kda_state_.d_j_conv_q) ? (kda_state_.d_j_conv_q + static_cast<size_t>(ki) * kda_conv_stride) : nullptr;
                __nv_bfloat16* jck = (record_rollback && kda_state_.d_j_conv_k) ? (kda_state_.d_j_conv_k + static_cast<size_t>(ki) * kda_conv_stride) : nullptr;
                __nv_bfloat16* jcv = (record_rollback && kda_state_.d_j_conv_v) ? (kda_state_.d_j_conv_v + static_cast<size_t>(ki) * kda_conv_stride) : nullptr;
                float*         jss = (record_rollback && kda_state_.d_j_ssm)    ? (kda_state_.d_j_ssm    + static_cast<size_t>(ki) * kda_ssm_stride)  : nullptr;
                __nv_bfloat16* jqv = (record_rollback && kda_state_.d_j_qkv)    ? (kda_state_.d_j_qkv    + static_cast<size_t>(ki) * qkv_layer_el)    : nullptr;
                kernels::launch_kda_step_smem(
                    ws_->d_kda_qkv, lw.kda.q_conv_w, lw.kda.k_conv_w, lw.kda.v_conv_w,
                    lw.kda.a_log, lw.kda.dt_bias, lw.kda.o_norm_w,
                    cq, ck, cv, ss, jcq, jck, jcv, jss, ws_->d_kda_out, n, weights_.h_loc, stream_, jqv);
            } else {
                kernels::launch_kda_prefill_chunked(
                    ws_->d_kda_qkv, lw.kda.q_conv_w, lw.kda.k_conv_w, lw.kda.v_conv_w,
                    lw.kda.a_log, lw.kda.dt_bias, lw.kda.o_norm_w,
                    cq, ck, cv, ss, ws_->d_kda_out, kda_sc_, n, weights_.h_loc, stream_);
            }
            mark(t_kda);

            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_kda_out, lw.kda.o_proj_fp8, lw.kda.o_proj_bf16, ws_->d_attn_out, n, stream_);
            mark(t_o);
        } else {
            const int mi = mla_index_of_layer(L);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mla.qkvg_fp8, lw.mla.qkvg_bf16, mla_sc_.d_qkvg, n, stream_);
            kernels::launch_mla_kv_write_rope(
                mla_sc_.d_qkvg, lw.mla.q_a_norm, lw.mla.kv_a_norm,
                mla_sc_.d_q_norm, ms.d_kv_cache[mi],
                d_pos, pos0, n, weights_.h_loc, /*kv_ring_mod=*/0, stream_);

            // BailingCSAIndexer update + top-512 sparse block selection
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_q_norm, lw.mla.idx_wq_b_fp8, lw.mla.idx_wq_b_bf16, mla_sc_.d_idx_q, n, stream_);
            kernels::launch_bf16_gemm(mxfp8_ws_.cublas, ws_->d_norm, reinterpret_cast<const __nv_bfloat16*>(lw.mla.idx_wk_bf16),      mla_sc_.d_idx_k_tok, n, kIdxHeadDim, kHidden, false, stream_);
            kernels::launch_bf16_gemm(mxfp8_ws_.cublas, ws_->d_norm, reinterpret_cast<const __nv_bfloat16*>(lw.mla.idx_wk_gate_bf16), mla_sc_.d_idx_kg,    n, kIdxHeadDim, kHidden, false, stream_);
            {
                cublasSetStream(mxfp8_ws_.cublas, stream_);
                const float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(mxfp8_ws_.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             kIdxNumHeads, n, kHidden, &alpha,
                             lw.mla.idx_weights_proj, CUDA_R_16BF, kHidden,
                             ws_->d_norm,             CUDA_R_16BF, kHidden,
                             &beta, mla_sc_.d_idx_w,  CUDA_R_32F,  kIdxNumHeads,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            kernels::launch_csa_indexer_update_and_topk(
                mxfp8_ws_.cublas,
                mla_sc_.d_idx_q, mla_sc_.d_idx_k_tok, mla_sc_.d_idx_kg,
                lw.mla.idx_wk_gate_ape, lw.mla.idx_k_norm_w, lw.mla.idx_k_norm_b,
                mla_sc_.d_idx_w, ms.d_k_buf[mi], ms.d_kg_buf[mi],
                (record_rollback && seq_slot == 0) ? mla_state_.d_saved_k_buf[mi] : nullptr,
                (record_rollback && seq_slot == 0) ? mla_state_.d_saved_kg_buf[mi] : nullptr,
                ms.d_idx_k[mi], mla_sc_.d_idx_scores,
                mla_sc_.d_idx_gemm, mla_sc_.idx_gemm_elems, mla_sc_.d_topk_blk,
                d_pos, pos0, n, max_blks, stream_);

            // Absorbed FlashMLA
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_q_norm, lw.mla.q_b_fp8, lw.mla.q_b_bf16, mla_sc_.d_q_full, n, stream_);
            kernels::launch_mla_q_rope_absorb(
                mxfp8_ws_.cublas, mla_sc_.d_q_full, lw.mla.w_kc,
                mla_sc_.d_q_abs, mla_sc_.d_q_rope, d_pos, pos0, n, weights_.h_loc, stream_);
            kernels::launch_flash_mla_absorbed(
                mla_sc_.d_q_abs, mla_sc_.d_q_rope, ms.d_kv_cache[mi],
                mla_sc_.d_topk_blk, mla_sc_.d_o_lat, mla_sc_,
                d_pos, pos0, n, weights_.h_loc, /*swa_window=*/0, /*non_causal=*/false, stream_);
            kernels::launch_mla_v_absorb_and_gate(
                mxfp8_ws_.cublas, mla_sc_.d_o_lat, lw.mla.w_vc, mla_sc_.d_qkvg,
                mla_sc_.d_o_proj, n, weights_.h_loc, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_o_proj, lw.mla.dense_fp8, lw.mla.dense_bf16, ws_->d_attn_out, n, stream_);
            mark(t_mla);
        }

        // 3. 1-Launch Fused AllReduce + Residual + Post-Attn RMSNorm!
        comm_.allreduce_residual_norm_bf16(
            ws_->d_attn_out, nullptr, ws_->d_x,
            reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_norm),
            ws_->d_norm, n, kHidden, kRmsNormEps, stream_);
        mark(t_norm);

        // 4. MLP Sublayer (Dense L0..3, Shared + 512E Top-8 JANGT/JANGH MoE L4..71)
        const float sw_lim = swiglu_limit_for_layer(L);
        const uint16_t* next_norm_w = (L + 1 < kNumLayers) ? weights_.layers[L + 1].input_norm : weights_.final_norm;

        if (!lw.is_moe) {
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mlp_gu_fp8, lw.mlp_gu_bf16, ws_->d_mlp_gu, n, stream_);
            kernels::launch_clamped_swiglu_split(ws_->d_mlp_gu, ws_->d_mlp_mid, n, weights_.dense_loc, sw_lim, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_mlp_mid, lw.mlp_dn_fp8, lw.mlp_dn_bf16, ws_->d_sh_out, n, stream_);
            mark(t_sh);
            comm_.allreduce_residual_norm_bf16(
                ws_->d_sh_out, nullptr, ws_->d_x,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w),
                ws_->d_norm, n, kHidden, kRmsNormEps, stream_);
            mark(t_norm);
        } else {
            // Shared expert
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mlp_gu_fp8, lw.mlp_gu_bf16, ws_->d_mlp_gu, n, stream_);
            kernels::launch_clamped_swiglu_split(ws_->d_mlp_gu, ws_->d_mlp_mid, n, weights_.moe_loc, sw_lim, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_mlp_mid, lw.mlp_dn_fp8, lw.mlp_dn_bf16, ws_->d_sh_out, n, stream_);
            mark(t_sh);

            // Routed 512E top-8 (8G/4G) JANGT/JANGH MoE
            kernels::launch_moe_router(
                mxfp8_ws_.cublas,
                ws_->d_norm, lw.router_w, lw.router_bias, moe_sc_.d_router_logits,
                moe_sc_.d_route_ids, moe_sc_.d_route_w,
                n, kNumRoutedExperts, kTopK, kNumGroups, kTopKGroups, kRoutedScale, stream_,
                lw.router_w_i8, lw.router_s_i8);
            mark(t_rtr);
            kernels::launch_ling33_moe(
                ws_->d_norm, moe_sc_.d_route_ids, moe_sc_.d_route_w,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                ws_->d_moe_out, moe_sc_, n, kTopK, sw_lim, stream_);
            mark(t_moe);

            // 1-Launch Fused [moe_out + sh_out] -> AllReduce -> ws_->d_x += sum -> NEXT layer's input_norm (or final_norm)!
            comm_.allreduce_residual_norm_bf16(
                ws_->d_moe_out, ws_->d_sh_out, ws_->d_x,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w),
                ws_->d_norm, n, kHidden, kRmsNormEps, stream_);
            mark(t_norm);
        }

        // Tap backbone layers {55, 63, 71} (last 3 CSA layers, pre-norm residual) for bundled DSpark!
        if (seq_slot == 0 && dspark_ws_ && (L == 55 || L == 63 || L == 71)) {
            const int keep = std::min(n, ws_->tap_cap);
            const size_t src_off = static_cast<size_t>(n - keep) * kHidden;
            __nv_bfloat16* dst = (L == 55) ? ws_->d_tap55 : ((L == 63) ? ws_->d_tap63 : ws_->d_tap71);
            cudaMemcpyAsync(dst, ws_->d_x + src_off, static_cast<size_t>(keep) * kHidden * 2, cudaMemcpyDeviceToDevice, stream_);
        }
    }

    // 5. Certified INT8-g32 LM Head (or 0-ULP Certified INT4-g32 Shortlist for greedy M<=16!)
    if (logit_rows > 0) {
        const int row0 = n - logit_rows;
        if (!exact_full_logits && logit_rows <= 16 && weights_.lm_head_q8.has_cert_i4()) {
            kernels::launch_q8_lm_head_certified_greedy(
                ws_->d_norm + static_cast<size_t>(row0) * kHidden,
                weights_.lm_head_q8, ws_->d_logits, logit_rows, stream_);
        } else {
            kernels::launch_q8_lm_head(
                ws_->d_norm + static_cast<size_t>(row0) * kHidden,
                weights_.lm_head_q8, ws_->d_logits, logit_rows, stream_);
        }
        kernels::launch_argmax_f32_local(
            ws_->d_logits, ws_->d_max_val, ws_->d_max_id,
            logit_rows, weights_.vocab_loc, weights_.vocab_start, stream_);
        mark(t_lm);
    }
    if (do_prof) {
        static int pcnt_m1 = 0, pcnt_mv = 0, pcnt_pf = 0;
        int& cnt = (n == 1) ? pcnt_m1 : ((n < 1024) ? pcnt_mv : pcnt_pf);
        if (cnt < 4) {
            std::printf("[PROF M=%4d] qkv=%.1f kda=%.1f mla=%.1f o=%.1f sh=%.1f rtr=%.1f moe=%.1f lm=%.1f norm=%.1f | tot=%.1f ms\n",
                        n, t_qkv, t_kda, t_mla, t_o, t_sh, t_rtr, t_moe, t_lm, t_norm,
                        t_qkv + t_kda + t_mla + t_o + t_sh + t_rtr + t_moe + t_lm + t_norm);
            std::fflush(stdout);
            ++cnt;
        }
    }

    return true;
}

bool Ling33Engine::forward_tokens(
    const int32_t* tokens, int n, int logit_rows,
    float* out_logits_f32_host, bool record_rollback, int32_t* out_greedy_toks,
    bool commit_dspark)
{
    if (n <= 0) return true;
    if (record_rollback) saved_seq_len_ = seq_len_;
    live_last_logits_len_ = -1;

    // Chunked prefill for large prompts (M > cfg_.prefill_chunk)
    int off = 0;
    while (off < n) {
        const int cur = std::min(n - off, cfg_.prefill_chunk);
        const bool is_last = (off + cur == n);
        const int cur_lr = is_last ? std::min(logit_rows, cur) : 0;

        cudaMemcpyAsync(ws_->d_tok_ids, tokens + off, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        const int pos0 = seq_len_;
        cudaMemcpyAsync(ws_->d_pos_dev, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        // CUDA Graph fast path for decode M = 1 (non-rollback) & DSpark/SAM verify M = 2..12 (rollback)
        // Indexed by kda_bank_ (0 or 1) so 2-bank ping-pong KDA SSM swap is 100% CUDA-Graph safe (0.00 ms commit!)
        // Only capture greedy path (out_logits_f32_host == nullptr) so certified 0-ULP INT4 LM Head is baked in!
        const bool need_full_logits = (out_logits_f32_host != nullptr);
        const int gslot = kda_bank_ & 1;
        const bool can_graph = cfg_.enable_graphs && !need_full_logits &&
                               cur <= Workspace::kMaxGraphM && cur_lr == cur &&
                               ((cur == 1 && !record_rollback) || (cur > 1 && record_rollback)) &&
                               (!comm_.is_distributed() || comm_.ring_active());
        if (can_graph) {
            if (!ws_->graph_warm[cur][gslot]) {
                forward_chunk_impl(ws_->d_tok_ids, cur, pos0, cur_lr, record_rollback, /*capture_safe=*/true, /*exact_full_logits=*/false);
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) comm_.ring_wait_idle();
                ws_->graph_warm[cur][gslot] = true;
            } else if (!ws_->graph_ready[cur][gslot]) {
                cudaStreamSynchronize(stream_);
                if (comm_.is_distributed()) {
                    comm_.ring_wait_idle();
                    comm_.reset_capture_ring_ops();
                }
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    forward_chunk_impl(ws_->d_tok_ids, cur, pos0, cur_lr, record_rollback, /*capture_safe=*/true, /*exact_full_logits=*/false);
                    if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g != nullptr) {
                        if (cudaGraphInstantiate(&ws_->graphs[cur][gslot], g, nullptr, nullptr, 0) == cudaSuccess) {
                            ws_->graph_ring_ops[cur][gslot] = comm_.take_capture_ring_ops();
                            ws_->graph_ready[cur][gslot] = true;
                        }
                        cudaGraphDestroy(g);
                    }
                }
                if (ws_->graph_ready[cur][gslot]) {
                    cudaGraphLaunch(ws_->graphs[cur][gslot], stream_);
                    if (comm_.is_distributed()) {
                        comm_.advance_slot(ws_->graph_ring_ops[cur][gslot]);
                        comm_.ring_note_submitted(ws_->graph_ring_ops[cur][gslot]);
                    }
                } else {
                    forward_chunk_impl(ws_->d_tok_ids, cur, pos0, cur_lr, record_rollback, /*capture_safe=*/true, /*exact_full_logits=*/false);
                }
            } else {
                cudaGraphLaunch(ws_->graphs[cur][gslot], stream_);
                if (comm_.is_distributed()) {
                    comm_.advance_slot(ws_->graph_ring_ops[cur][gslot]);
                    comm_.ring_note_submitted(ws_->graph_ring_ops[cur][gslot]);
                }
            }
        } else {
            forward_chunk_impl(ws_->d_tok_ids, cur, pos0, cur_lr, record_rollback, /*capture_safe=*/false, need_full_logits);
        }

        // Commit DSpark taps ONLY when DSpark is enabled & within the trailing SWA-2048 window!
        // Skips 100% of wasted tap work during Pure AR (commit_dspark=false) AND early chunks of 8K..32K prefill!
        if (!record_rollback && commit_dspark && dspark_ws_) {
            const int rem_after = n - (off + cur);
            if (rem_after < kDsparkSwaWindow) {
                const int saved_taps = std::min(cur, ws_->tap_cap);
                const int keep = std::min(saved_taps, kDsparkSwaWindow - rem_after);
                const size_t skip_el = static_cast<size_t>(saved_taps - keep) * kHidden;
                dspark_commit_taps(ws_->d_tap55 + skip_el, ws_->d_tap63 + skip_el, ws_->d_tap71 + skip_el, keep);
            }
        }

        seq_len_ += cur;
        token_history_.insert(token_history_.end(), tokens + off, tokens + off + cur);
        off += cur;
    }

    if (logit_rows > 0) {
        if (out_logits_f32_host != nullptr) {
            const size_t loc_n = static_cast<size_t>(logit_rows) * weights_.vocab_loc;
            cudaMemcpyAsync(ws_->h_logits_loc.data(), ws_->d_logits, loc_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            if (comm_.is_distributed()) {
                comm_.exchange_small(ws_->h_logits_loc.data(), ws_->h_logits_peer.data(), loc_n * sizeof(float));
                if (cfg_.rank == 0) {
                    for (int r = 0; r < logit_rows; ++r) {
                        std::memcpy(out_logits_f32_host + static_cast<size_t>(r) * kVocab,
                                    ws_->h_logits_loc.data() + static_cast<size_t>(r) * weights_.vocab_loc,
                                    weights_.vocab_loc * sizeof(float));
                        std::memcpy(out_logits_f32_host + static_cast<size_t>(r) * kVocab + weights_.vocab_loc,
                                    ws_->h_logits_peer.data() + static_cast<size_t>(r) * weights_.vocab_loc,
                                    weights_.vocab_loc * sizeof(float));
                    }
                }
            } else {
                std::memcpy(out_logits_f32_host, ws_->h_logits_loc.data(), loc_n * sizeof(float));
            }
        }
        if (out_greedy_toks != nullptr) {
            struct GreedyPack { float mv[16]; int32_t mi[16]; };
            GreedyPack loc{}, peer{};
            cudaMemcpyAsync(loc.mv, ws_->d_max_val, static_cast<size_t>(logit_rows) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(loc.mi, ws_->d_max_id,  static_cast<size_t>(logit_rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            if (comm_.is_distributed()) {
                comm_.exchange_small(&loc, &peer, sizeof(GreedyPack));
                for (int r = 0; r < logit_rows; ++r) {
                    out_greedy_toks[r] = (peer.mv[r] > loc.mv[r] || (peer.mv[r] == loc.mv[r] && peer.mi[r] < loc.mi[r])) ? peer.mi[r] : loc.mi[r];
                }
            } else {
                for (int r = 0; r < logit_rows; ++r) out_greedy_toks[r] = loc.mi[r];
            }
        }
    } else {
        cudaStreamSynchronize(stream_);
    }

    if (comm_.is_distributed()) comm_.ring_wait_idle();
    return true;
}

bool Ling33Engine::rollback_verify(int retained, int verify_n) {
    if (retained < 1 || retained > verify_n) return false;
    const int slot = retained - 1;
    const size_t conv_s = static_cast<size_t>(weights_.kda_dim_loc) * 3ULL;
    const size_t ssm_s  = static_cast<size_t>(weights_.h_loc) * kKdaHeadDim * kKdaHeadDim;

    // 1. Commit or exact 0-ULP replay of KDA conv & SSM state (Zero-Journal + 0.00 ms 2-Bank Pointer Swap!)
    if (kda_state_.d_j_ssm) {
        if (retained == verify_n) {
            // Full accept: O(1) 0.00 ms pointer swap across all 63 layers (eliminates 261/131 MiB D2D copy!)
            std::swap(kda_state_.d_conv_q, kda_state_.d_j_conv_q);
            std::swap(kda_state_.d_conv_k, kda_state_.d_j_conv_k);
            std::swap(kda_state_.d_conv_v, kda_state_.d_j_conv_v);
            std::swap(kda_state_.d_ssm,    kda_state_.d_j_ssm);
            kda_bank_ ^= 1;
        } else {
            // Partial accept: d_ssm / d_conv_* are still untouched at pre-verify state -> exact 0-ULP replay of `retained` steps!
            const size_t qkv_layer_el = static_cast<size_t>(Workspace::kMaxGraphM) *
                                        static_cast<size_t>(5 * weights_.kda_dim_loc + weights_.h_loc);
            for (int L = 0; L < kNumLayers; ++L) {
                const auto& lw = weights_.layers[L];
                if (lw.is_mla) continue;
                const int ki = kda_index_of_layer(L);
                kernels::launch_kda_step_smem(
                    kda_state_.d_j_qkv + static_cast<size_t>(ki) * qkv_layer_el,
                    lw.kda.q_conv_w, lw.kda.k_conv_w, lw.kda.v_conv_w,
                    lw.kda.a_log, lw.kda.dt_bias, lw.kda.o_norm_w,
                    kda_state_.d_conv_q + static_cast<size_t>(ki) * conv_s,
                    kda_state_.d_conv_k + static_cast<size_t>(ki) * conv_s,
                    kda_state_.d_conv_v + static_cast<size_t>(ki) * conv_s,
                    kda_state_.d_ssm    + static_cast<size_t>(ki) * ssm_s,
                    nullptr, nullptr, nullptr, nullptr, /*d_out=*/nullptr,
                    retained, weights_.h_loc, stream_, nullptr);
            }
        }
    }

    if (retained < verify_n) {
        // Restore exact MLA partial block staging at slot = retained - 1 (0-ULP even > 2052 ctx!)
        const size_t mla_slot_off = static_cast<size_t>(slot) * 4ULL * kIdxHeadDim;
        for (int mi = 0; mi < kNumMlaLayers; ++mi) {
            cudaMemcpyAsync(mla_state_.d_k_buf[mi],  mla_state_.d_saved_k_buf[mi]  + mla_slot_off, 4ULL * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mla_state_.d_kg_buf[mi], mla_state_.d_saved_kg_buf[mi] + mla_slot_off, 4ULL * kIdxHeadDim * 2, cudaMemcpyDeviceToDevice, stream_);
        }
    }

    // 2. Commit ONLY the `retained` tapped states into DSpark SWA ring (async on same stream_!)
    if (dspark_ws_) {
        dspark_commit_taps(ws_->d_tap55, ws_->d_tap63, ws_->d_tap71, retained);
    }

    seq_len_ = saved_seq_len_ + retained;
    token_history_.resize(static_cast<size_t>(seq_len_));
    return true;
}

void Ling33Engine::reset_slot(int slot) {
    if (slot == 0) {
        reset_sequence();
        slot_seq_len_[0] = 0;
        return;
    }
    if (slot < 1 || slot >= max_batch_size_) return;
    slot_seq_len_[slot] = 0;
    const size_t ex_i = static_cast<size_t>(slot - 1);
    cudaMemsetAsync(d_ex_conv_q_ + ex_i * kda_conv_slot_stride_, 0, kda_conv_slot_stride_ * 2ULL, stream_);
    cudaMemsetAsync(d_ex_conv_k_ + ex_i * kda_conv_slot_stride_, 0, kda_conv_slot_stride_ * 2ULL, stream_);
    cudaMemsetAsync(d_ex_conv_v_ + ex_i * kda_conv_slot_stride_, 0, kda_conv_slot_stride_ * 2ULL, stream_);
    cudaMemsetAsync(d_ex_ssm_    + ex_i * kda_ssm_slot_stride_,  0, kda_ssm_slot_stride_  * 4ULL, stream_);
    for (int i = 0; i < kNumMlaLayers; ++i) {
        cudaMemsetAsync(mla_slots_[slot].d_k_buf[i],  0, 4ULL * kIdxHeadDim * 2ULL, stream_);
        cudaMemsetAsync(mla_slots_[slot].d_kg_buf[i], 0, 4ULL * kIdxHeadDim * 2ULL, stream_);
    }
    cudaStreamSynchronize(stream_);
}

bool Ling33Engine::prefill_slot(int slot, const int32_t* tokens, int n, float* out_logits_host, int32_t* out_greedy_tok) {
    if (slot == 0) {
        const bool r = forward_tokens(tokens, n, 1, out_logits_host, false, out_greedy_tok, false);
        slot_seq_len_[0] = seq_len_;
        return r;
    }
    if (slot < 1 || slot >= max_batch_size_ || n <= 0) return false;
    int off = 0;
    while (off < n) {
        const int cur = std::min(n - off, cfg_.prefill_chunk);
        const bool is_last = (off + cur == n);
        const int cur_lr = is_last && (out_logits_host || out_greedy_tok) ? 1 : 0;
        cudaMemcpyAsync(ws_->d_tok_ids, tokens + off, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        const int pos0 = slot_seq_len_[slot];
        forward_chunk_impl(ws_->d_tok_ids, cur, pos0, cur_lr, false, false, out_logits_host != nullptr, slot);
        slot_seq_len_[slot] += cur;
        off += cur;
    }
    if (out_logits_host != nullptr) {
        const size_t loc_n = static_cast<size_t>(weights_.vocab_loc);
        cudaMemcpyAsync(ws_->h_logits_loc.data(), ws_->d_logits, loc_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        if (comm_.is_distributed()) {
            comm_.exchange_small(ws_->h_logits_loc.data(), ws_->h_logits_peer.data(), loc_n * sizeof(float));
            if (cfg_.rank == 0) {
                std::memcpy(out_logits_host, ws_->h_logits_loc.data(), loc_n * sizeof(float));
                std::memcpy(out_logits_host + weights_.vocab_loc, ws_->h_logits_peer.data(), loc_n * sizeof(float));
            }
        } else {
            std::memcpy(out_logits_host, ws_->h_logits_loc.data(), loc_n * sizeof(float));
        }
    }
    if (out_greedy_tok != nullptr) {
        struct GreedyOne { float mv; int32_t mi; };
        GreedyOne loc{}, peer{};
        cudaMemcpyAsync(&loc.mv, ws_->d_max_val, sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(&loc.mi, ws_->d_max_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        if (comm_.is_distributed()) {
            comm_.exchange_small(&loc, &peer, sizeof(GreedyOne));
            *out_greedy_tok = (peer.mv > loc.mv || (peer.mv == loc.mv && peer.mi < loc.mi)) ? peer.mi : loc.mi;
        } else {
            *out_greedy_tok = loc.mi;
        }
    } else if (out_logits_host == nullptr) {
        cudaStreamSynchronize(stream_);
    }
    if (comm_.is_distributed()) comm_.ring_wait_idle();
    return true;
}

bool Ling33Engine::forward_batch_impl(int B, bool capture_safe, bool exact_full_logits) {
    (void)capture_safe;
    const size_t kda_conv_stride = static_cast<size_t>(weights_.kda_dim_loc) * 3ULL;
    const size_t kda_ssm_stride  = static_cast<size_t>(weights_.h_loc) * kKdaHeadDim * kKdaHeadDim;
    const int max_blks_stride    = (cfg_.max_seq_len + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    const auto* d_mla_tbl        = static_cast<const kernels::MlaBatchTable*>(d_mla_tables_);

    kernels::launch_embed_lookup(weights_.embed_tokens, ws_->d_tok_ids, ws_->d_x, B, kHidden, stream_);

    for (int L = 0; L < kNumLayers; ++L) {
        const auto& lw = weights_.layers[L];
        if (L == 0) {
            kernels::launch_rmsnorm(ws_->d_x, lw.input_norm, ws_->d_norm, B, kHidden, kRmsNormEps, stream_);
        }

        if (!lw.is_mla) {
            const int ki = kda_index_of_layer(L);
            if (lw.kda.qkv_i4.valid()) {
                kernels::launch_kda_qkvfgb_decode(
                    mxfp8_ws_, ws_->d_norm, lw.kda, ws_->d_kda_qkv,
                    B, weights_.kda_dim_loc, weights_.h_loc, stream_);
            } else {
                kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.kda.qkvfgb_fp8, lw.kda.qkvfgb_bf16, ws_->d_kda_qkv, B, stream_);
            }
            kernels::launch_kda_step_smem_batched(
                ws_->d_kda_qkv, lw.kda.q_conv_w, lw.kda.k_conv_w, lw.kda.v_conv_w,
                lw.kda.a_log, lw.kda.dt_bias, lw.kda.o_norm_w,
                kda_state_.d_conv_q + static_cast<size_t>(ki) * kda_conv_stride,
                kda_state_.d_conv_k + static_cast<size_t>(ki) * kda_conv_stride,
                kda_state_.d_conv_v + static_cast<size_t>(ki) * kda_conv_stride,
                kda_state_.d_ssm    + static_cast<size_t>(ki) * kda_ssm_stride,
                d_ex_conv_q_        + static_cast<size_t>(ki) * kda_conv_stride,
                d_ex_conv_k_        + static_cast<size_t>(ki) * kda_conv_stride,
                d_ex_conv_v_        + static_cast<size_t>(ki) * kda_conv_stride,
                d_ex_ssm_           + static_cast<size_t>(ki) * kda_ssm_stride,
                kda_conv_slot_stride_, kda_ssm_slot_stride_,
                ws_->d_batch_meta, ws_->d_kda_out, B, weights_.h_loc, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_kda_out, lw.kda.o_proj_fp8, lw.kda.o_proj_bf16, ws_->d_attn_out, B, stream_);
        } else {
            const int mi = mla_index_of_layer(L);
            const kernels::MlaBatchTable* tbl = d_mla_tbl + mi;
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mla.qkvg_fp8, lw.mla.qkvg_bf16, mla_sc_.d_qkvg, B, stream_);
            kernels::launch_mla_kv_write_rope_batched(
                mla_sc_.d_qkvg, lw.mla.q_a_norm, lw.mla.kv_a_norm,
                mla_sc_.d_q_norm, tbl, ws_->d_batch_meta, B, weights_.h_loc, stream_);

            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_q_norm, lw.mla.idx_wq_b_fp8, lw.mla.idx_wq_b_bf16, mla_sc_.d_idx_q, B, stream_);
            kernels::launch_bf16_gemm(mxfp8_ws_.cublas, ws_->d_norm, reinterpret_cast<const __nv_bfloat16*>(lw.mla.idx_wk_bf16),      mla_sc_.d_idx_k_tok, B, kIdxHeadDim, kHidden, false, stream_);
            kernels::launch_bf16_gemm(mxfp8_ws_.cublas, ws_->d_norm, reinterpret_cast<const __nv_bfloat16*>(lw.mla.idx_wk_gate_bf16), mla_sc_.d_idx_kg,    B, kIdxHeadDim, kHidden, false, stream_);
            {
                cublasSetStream(mxfp8_ws_.cublas, stream_);
                const float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(mxfp8_ws_.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             kIdxNumHeads, B, kHidden, &alpha,
                             lw.mla.idx_weights_proj, CUDA_R_16BF, kHidden,
                             ws_->d_norm,             CUDA_R_16BF, kHidden,
                             &beta, mla_sc_.d_idx_w,  CUDA_R_32F,  kIdxNumHeads,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            kernels::launch_csa_indexer_batched(
                mla_sc_.d_idx_q, mla_sc_.d_idx_k_tok, mla_sc_.d_idx_kg,
                lw.mla.idx_wk_gate_ape, lw.mla.idx_k_norm_w, lw.mla.idx_k_norm_b,
                mla_sc_.d_idx_w, tbl, mla_sc_.d_idx_scores, mla_sc_.d_topk_blk,
                ws_->d_batch_meta, B, max_blks_stride, stream_);

            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_q_norm, lw.mla.q_b_fp8, lw.mla.q_b_bf16, mla_sc_.d_q_full, B, stream_);
            kernels::launch_mla_q_rope_absorb_batched(
                mxfp8_ws_.cublas, mla_sc_.d_q_full, lw.mla.w_kc,
                mla_sc_.d_q_abs, mla_sc_.d_q_rope, ws_->d_batch_meta, B, weights_.h_loc, stream_);
            kernels::launch_flash_mla_absorbed_batched(
                mla_sc_.d_q_abs, mla_sc_.d_q_rope, tbl,
                mla_sc_.d_topk_blk, mla_sc_.d_o_lat, mla_sc_,
                ws_->d_batch_meta, B, weights_.h_loc, stream_);
            kernels::launch_mla_v_absorb_and_gate(
                mxfp8_ws_.cublas, mla_sc_.d_o_lat, lw.mla.w_vc, mla_sc_.d_qkvg,
                mla_sc_.d_o_proj, B, weights_.h_loc, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, mla_sc_.d_o_proj, lw.mla.dense_fp8, lw.mla.dense_bf16, ws_->d_attn_out, B, stream_);
        }

        comm_.allreduce_residual_norm_bf16(
            ws_->d_attn_out, nullptr, ws_->d_x,
            reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_norm),
            ws_->d_norm, B, kHidden, kRmsNormEps, stream_);

        const float sw_lim = swiglu_limit_for_layer(L);
        const uint16_t* next_norm_w = (L + 1 < kNumLayers) ? weights_.layers[L + 1].input_norm : weights_.final_norm;

        if (!lw.is_moe) {
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mlp_gu_fp8, lw.mlp_gu_bf16, ws_->d_mlp_gu, B, stream_);
            kernels::launch_clamped_swiglu_split(ws_->d_mlp_gu, ws_->d_mlp_mid, B, weights_.dense_loc, sw_lim, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_mlp_mid, lw.mlp_dn_fp8, lw.mlp_dn_bf16, ws_->d_sh_out, B, stream_);
            comm_.allreduce_residual_norm_bf16(
                ws_->d_sh_out, nullptr, ws_->d_x,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w),
                ws_->d_norm, B, kHidden, kRmsNormEps, stream_);
        } else {
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_norm, lw.mlp_gu_fp8, lw.mlp_gu_bf16, ws_->d_mlp_gu, B, stream_);
            kernels::launch_clamped_swiglu_split(ws_->d_mlp_gu, ws_->d_mlp_mid, B, weights_.moe_loc, sw_lim, stream_);
            kernels::launch_mxfp8_linear(mxfp8_ws_, ws_->d_mlp_mid, lw.mlp_dn_fp8, lw.mlp_dn_bf16, ws_->d_sh_out, B, stream_);
            kernels::launch_moe_router(
                mxfp8_ws_.cublas,
                ws_->d_norm, lw.router_w, lw.router_bias, moe_sc_.d_router_logits,
                moe_sc_.d_route_ids, moe_sc_.d_route_w,
                B, kNumRoutedExperts, kTopK, kNumGroups, kTopKGroups, kRoutedScale, stream_,
                lw.router_w_i8, lw.router_s_i8);
            kernels::launch_ling33_moe(
                ws_->d_norm, moe_sc_.d_route_ids, moe_sc_.d_route_w,
                lw.exp_gate, lw.exp_up, lw.exp_down,
                ws_->d_moe_out, moe_sc_, B, kTopK, sw_lim, stream_);
            comm_.allreduce_residual_norm_bf16(
                ws_->d_moe_out, ws_->d_sh_out, ws_->d_x,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w),
                ws_->d_norm, B, kHidden, kRmsNormEps, stream_);
        }
        // Graphs are shared by different slot orders. Save the batch here and
        // pick slot zero's row after replay, when the current order is known.
        if (dspark_ws_ && (L == 55 || L == 63 || L == 71)) {
            auto* dst = L == 55 ? ws_->d_tap55 : (L == 63 ? ws_->d_tap63 : ws_->d_tap71);
            cudaMemcpyAsync(dst, ws_->d_x, static_cast<size_t>(B) * kHidden * 2, cudaMemcpyDeviceToDevice, stream_);
        }
    }

    if (!exact_full_logits && weights_.lm_head_q8.has_cert_i4()) {
        kernels::launch_q8_lm_head_certified_greedy(ws_->d_norm, weights_.lm_head_q8, ws_->d_logits, B, stream_);
    } else {
        kernels::launch_q8_lm_head(ws_->d_norm, weights_.lm_head_q8, ws_->d_logits, B, stream_);
    }
    kernels::launch_argmax_f32_local(
        ws_->d_logits, ws_->d_max_val, ws_->d_max_id,
        B, weights_.vocab_loc, weights_.vocab_start, stream_);
    return true;
}

bool Ling33Engine::forward_batch_step(
    const int32_t* slot_ids, const int32_t* tokens, int B,
    float* out_logits_host, int32_t* out_greedy_toks, bool commit_dspark)
{
    if (B <= 0 || B > max_batch_size_) return false;
    // Slot 0 may have read text on its own before this step. Both ranks must continue from there.
    slot_seq_len_[0] = seq_len_;
    kernels::BatchDecodeMeta bm{};
    for (int b = 0; b < B; ++b) {
        const int sl = slot_ids[b];
        bm.slot[b]     = sl;
        bm.pos[b]      = slot_seq_len_[sl];
        bm.max_blks[b] = (slot_max_ctx_[sl] + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    }
    cudaMemcpyAsync(ws_->d_tok_ids, tokens, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ws_->d_batch_meta, &bm, sizeof(bm), cudaMemcpyHostToDevice, stream_);

    const bool need_full_logits = (out_logits_host != nullptr);
    const int gslot = kda_bank_ & 1;
    const bool can_graph = cfg_.enable_graphs && !need_full_logits &&
                           B <= Workspace::kMaxBatchGraph &&
                           (!comm_.is_distributed() || comm_.ring_active());
    if (can_graph) {
        if (!ws_->batch_graph_warm[B][gslot]) {
            forward_batch_impl(B, true, false);
            cudaStreamSynchronize(stream_);
            if (comm_.is_distributed()) comm_.ring_wait_idle();
            ws_->batch_graph_warm[B][gslot] = true;
        } else if (!ws_->batch_graph_ready[B][gslot]) {
            cudaStreamSynchronize(stream_);
            if (comm_.is_distributed()) {
                comm_.ring_wait_idle();
                comm_.reset_capture_ring_ops();
            }
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                forward_batch_impl(B, true, false);
                if (cudaStreamEndCapture(stream_, &g) == cudaSuccess && g != nullptr) {
                    if (cudaGraphInstantiate(&ws_->batch_graphs[B][gslot], g, nullptr, nullptr, 0) == cudaSuccess) {
                        ws_->batch_graph_ring_ops[B][gslot] = comm_.take_capture_ring_ops();
                        ws_->batch_graph_ready[B][gslot] = true;
                    }
                    cudaGraphDestroy(g);
                }
            }
            if (ws_->batch_graph_ready[B][gslot]) {
                cudaGraphLaunch(ws_->batch_graphs[B][gslot], stream_);
                if (comm_.is_distributed()) {
                    comm_.advance_slot(ws_->batch_graph_ring_ops[B][gslot]);
                    comm_.ring_note_submitted(ws_->batch_graph_ring_ops[B][gslot]);
                }
            } else {
                forward_batch_impl(B, true, false);
            }
        } else {
            cudaGraphLaunch(ws_->batch_graphs[B][gslot], stream_);
            if (comm_.is_distributed()) {
                comm_.advance_slot(ws_->batch_graph_ring_ops[B][gslot]);
                comm_.ring_note_submitted(ws_->batch_graph_ring_ops[B][gslot]);
            }
        }
    } else {
        forward_batch_impl(B, false, need_full_logits);
    }

    for (int b = 0; b < B; ++b) {
        slot_seq_len_[slot_ids[b]] += 1;
        if (slot_ids[b] == 0) {
            seq_len_ += 1;
            token_history_.push_back(tokens[b]);
            if (commit_dspark) {
                const size_t off = static_cast<size_t>(b) * kHidden;
                dspark_commit_taps(ws_->d_tap55 + off, ws_->d_tap63 + off, ws_->d_tap71 + off, 1);
            }
        }
    }

    if (out_logits_host != nullptr) {
        const size_t loc_n = static_cast<size_t>(B) * weights_.vocab_loc;
        cudaMemcpyAsync(ws_->h_logits_loc.data(), ws_->d_logits, loc_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        if (comm_.is_distributed()) {
            comm_.exchange_small(ws_->h_logits_loc.data(), ws_->h_logits_peer.data(), loc_n * sizeof(float));
            if (cfg_.rank == 0) {
                for (int r = 0; r < B; ++r) {
                    std::memcpy(out_logits_host + static_cast<size_t>(r) * kVocab,
                                ws_->h_logits_loc.data() + static_cast<size_t>(r) * weights_.vocab_loc,
                                weights_.vocab_loc * sizeof(float));
                    std::memcpy(out_logits_host + static_cast<size_t>(r) * kVocab + weights_.vocab_loc,
                                ws_->h_logits_peer.data() + static_cast<size_t>(r) * weights_.vocab_loc,
                                weights_.vocab_loc * sizeof(float));
                }
            }
        } else {
            std::memcpy(out_logits_host, ws_->h_logits_loc.data(), loc_n * sizeof(float));
        }
    }
    if (out_greedy_toks != nullptr) {
        struct GreedyPack { float mv[16]; int32_t mi[16]; };
        GreedyPack loc{}, peer{};
        cudaMemcpyAsync(loc.mv, ws_->d_max_val, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(loc.mi, ws_->d_max_id,  static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        if (comm_.is_distributed()) {
            comm_.exchange_small(&loc, &peer, sizeof(GreedyPack));
            for (int r = 0; r < B; ++r) {
                out_greedy_toks[r] = (peer.mv[r] > loc.mv[r] || (peer.mv[r] == loc.mv[r] && peer.mi[r] < loc.mi[r])) ? peer.mi[r] : loc.mi[r];
            }
        } else {
            for (int r = 0; r < B; ++r) out_greedy_toks[r] = loc.mi[r];
        }
    } else if (out_logits_host == nullptr) {
        cudaStreamSynchronize(stream_);
    }
    if (comm_.is_distributed()) comm_.ring_wait_idle();
    return true;
}

bool Ling33Engine::generate(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_ids,
    StepTiming* timing,
    std::function<bool(int32_t)> on_token)
{
    if (!sched_) {
        return generate_solo(prompt_ids, params, out_ids, timing, std::move(on_token));
    }
    out_ids.clear();
    if (prompt_ids.empty()) return true;
    if (prompt_ids.size() > static_cast<size_t>(cfg_.max_seq_len)) {
        std::fprintf(stderr, "[ling33] prompt exceeds the context limit\n");
        return false;
    }

    auto job = std::make_shared<BatchJob>();
    job->prompt_ids = prompt_ids;
    job->params     = params;
    job->t_start    = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(sched_->mu);
        sched_->pending.push_back(job);
        sched_->pending_count.fetch_add(1);
    }
    sched_->cv.notify_one();

    // Drain tokens on caller's thread (non-blocking for GPU driver thread!)
    bool cb_active = static_cast<bool>(on_token);
    while (true) {
        std::deque<int32_t> local;
        bool is_done = false;
        {
            std::unique_lock<std::mutex> lk(job->mu);
            job->cv.wait(lk, [&]() { return !job->ready_toks.empty() || job->done; });
            local.swap(job->ready_toks);
            is_done = job->done;
        }
        if (cb_active) {
            for (int32_t t : local) {
                if (!on_token(t)) {
                    job->cancelled.store(true);
                    cb_active = false;
                    break;
                }
            }
        }
        if (is_done) break;
    }
    out_ids = std::move(job->out_ids);
    if (timing) *timing = job->timing;
    return job->ok;
}

bool Ling33Engine::generate_batch(
    const std::vector<std::vector<int32_t>>& prompts,
    const SamplingParams& params,
    std::vector<std::vector<int32_t>>& out_ids,
    double* out_decode_ms,
    double* out_prefill_ms)
{
    const int B = static_cast<int>(prompts.size());
    out_ids.assign(static_cast<size_t>(B), {});
    if (B <= 0) return true;
    if (B == 1 || max_batch_size_ <= 1) {
        StepTiming tm{};
        bool r = generate(prompts[0], params, out_ids[0], &tm);
        if (out_prefill_ms) *out_prefill_ms = tm.prefill_ms;
        if (out_decode_ms)  *out_decode_ms  = tm.decode_ms;
        return r;
    }
    if (B > max_batch_size_) return false;

    // Direct lockstep batch execution across slots 0..B-1 (deterministic B-slot benchmark!)
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> slot_ids(static_cast<size_t>(B));
    std::vector<int32_t> cur_toks(static_cast<size_t>(B), 0);
    std::vector<int32_t> next_toks(static_cast<size_t>(B), 0);

    for (int b = 0; b < B; ++b) {
        slot_ids[b] = b;
        if (comm_.is_distributed()) {
            SmallStepMsg msg{}; msg.op = kOpSlotReset; msg.a0 = b;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        reset_slot(b);
        const int plen = static_cast<int>(prompts[b].size());
        if (plen <= 0 || plen >= slot_max_ctx_[b]) return false;
        if (comm_.is_distributed()) {
            SmallStepMsg msg{};
            msg.op = kOpSlotPrefill; msg.a0 = plen; msg.a1 = b; msg.a3 = 2;
            if (plen <= 16) std::memcpy(msg.toks, prompts[b].data(), static_cast<size_t>(plen) * 4);
            comm_.bcast_ctrl(&msg, sizeof(msg));
            if (plen > 16) comm_.bcast_ctrl(const_cast<int32_t*>(prompts[b].data()), static_cast<size_t>(plen) * 4);
        }
        int32_t tok0 = 0;
        prefill_slot(b, prompts[b].data(), plen, nullptr, &tok0);
        cur_toks[b] = tok0;
        if (params.max_tokens > 0) out_ids[b].push_back(tok0);
    }
    const auto t_pf_end = std::chrono::steady_clock::now();
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(t_pf_end - t0).count();

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 1; step < params.max_tokens; ++step) {
        if (comm_.is_distributed()) {
            SmallStepMsg msg{};
            msg.op = kOpForwardBatch; msg.a0 = B; msg.a3 = 2;
            for (int b = 0; b < B; ++b) {
                msg.toks[b]     = cur_toks[b];
                msg.toks[8 + b] = slot_ids[b];
            }
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        forward_batch_step(slot_ids.data(), cur_toks.data(), B, nullptr, next_toks.data());
        for (int b = 0; b < B; ++b) {
            out_ids[b].push_back(next_toks[b]);
            cur_toks[b] = next_toks[b];
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    live_last_logits_len_ = -1;
    return true;
}

bool Ling33Engine::generate_solo(
    const std::vector<int32_t>& prompt_ids,
    const SamplingParams& params,
    std::vector<int32_t>& out_ids,
    StepTiming* timing,
    std::function<bool(int32_t)> on_token)
{
    // Rank 0 only: a worker sits in run_worker_loop() and must be sent nothing but an op and that op's payload.
    out_ids.clear();
    if (prompt_ids.empty()) return true;
    // Native callers can append a follow-up to a prompt filling the entire cache.
    if (prompt_ids.size() > static_cast<size_t>(cfg_.max_seq_len)) {
        std::fprintf(stderr, "[ling33] prompt exceeds the context limit\n");
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const int prompt_len = static_cast<int>(prompt_ids.size());

    // 1. Check live sequence prefix OR branching hybrid checkpoints!
    int matched = 0;
    const bool live_match = (seq_len_ > 0 && seq_len_ <= prompt_len &&
                       std::memcmp(token_history_.data(), prompt_ids.data(), static_cast<size_t>(seq_len_) * 4) == 0);
    int ckpt_idx = -1, ckpt_match = 0;
    if (cfg_.rank == 0) {
        ckpt_idx = find_best_checkpoint(prompt_ids, ckpt_match);
    }

    std::vector<float> logits_f32(kVocab);
    bool have_first_logits = false;

    const bool ckpt_whole = ckpt_idx >= 0 && ckpt_match == prompt_len && !checkpoints_[ckpt_idx].last_logits_host.empty();
    if (live_match && seq_len_ >= ckpt_match && !ckpt_whole) {
        matched = seq_len_;
        if (matched == prompt_len && live_last_logits_len_ == prompt_len && !live_last_logits_.empty()) {
            logits_f32 = live_last_logits_;
            have_first_logits = true;
        }
    } else if (ckpt_idx >= 0 && ckpt_match > 0) {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{}; msg.op = kOpRestore; msg.a0 = ckpt_idx;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        restore_checkpoint(ckpt_idx);
        matched = ckpt_match;
        if (matched == prompt_len && !checkpoints_[ckpt_idx].last_logits_host.empty()) {
            logits_f32 = checkpoints_[ckpt_idx].last_logits_host;
            have_first_logits = true;
        }
    } else {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{}; msg.op = kOpReset;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        reset_sequence();
        matched = 0;
    }

    // If full prompt matched live state without cached logits, re-evaluate last token or replay from checkpoint
    if (matched == prompt_len && !have_first_logits) {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{}; msg.op = kOpReset;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        reset_sequence();
        matched = 0;
    }

    // 2. Prefill uncached suffix
    const int to_prefill = prompt_len - matched;
    int32_t first_tok = 0;
    const bool can_save = cfg_.prefix_slots > 0;
    const bool save_prompt = can_save && to_prefill >= 64;
    const bool need_host_logits = (params.temperature > 0.0f || params.logit_mask_fn != nullptr ||
                                   (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) ||
                                   params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f);

    // A saved prompt keeps its last logits, greedy too, so sending it again needs no reading at all.
    const bool want_logits = need_host_logits || save_prompt;

    const bool use_ds = has_dspark() && params.use_dspark && cfg_.dspark_draft_k > 0;

    auto read_to = [&](int end, bool with_logits) {
        const int beg = seq_len_, n = end - beg, rows = end == prompt_len ? 1 : 0;
        const bool do_commit = use_ds || can_save || params.cancel_prefill; // a partial read can also be reused
        if (comm_.is_distributed()) {
            SmallStepMsg msg{};
            msg.op = kOpForward;
            msg.a0 = n;
            msg.a1 = rows;
            msg.a2 = 0;
            msg.a3 = (with_logits ? 1 : 0) | 2 | (do_commit ? 0 : 4);
            if (n <= 16) std::memcpy(msg.toks, prompt_ids.data() + beg, static_cast<size_t>(n) * 4);
            comm_.bcast_ctrl(&msg, sizeof(msg));
            if (n > 16) comm_.bcast_ctrl(const_cast<int32_t*>(prompt_ids.data() + beg), static_cast<size_t>(n) * 4);
        }
        forward_tokens(prompt_ids.data() + beg, n, rows, with_logits ? logits_f32.data() : nullptr, false, &first_tok, do_commit);
        if (with_logits && end == prompt_len && cfg_.rank == 0) {
            live_last_logits_ = logits_f32;
            live_last_logits_len_ = prompt_len;
        }
    };

    auto read_pieces = [&](int end, bool with_logits) {
        while (seq_len_ < end) {
            if (params.cancel_prefill && params.cancel_prefill()) return false;
            const int next = params.cancel_prefill ? seq_len_ + std::min(end - seq_len_, cfg_.prefill_chunk) : end;
            read_to(next, with_logits && next == end);
        }
        return !params.cancel_prefill || !params.cancel_prefill();
    };

    // Save a long system prompt (with its tools) by itself, so a new chat that starts with it skips that part.
    const auto sys_it = std::find(prompt_ids.begin(), prompt_ids.end(), kEosTokId);
    const int sys_end = sys_it == prompt_ids.end() ? 0 : static_cast<int>(sys_it - prompt_ids.begin()) + 1;
    if (can_save && sys_end - matched >= 512 && prompt_len - sys_end >= 1) {
        if (!read_pieces(sys_end, false)) return false;
        if (comm_.is_distributed()) {
            SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        save_checkpoint_current(nullptr);
    }
    const int save_len = std::min(params.save_len, prompt_len - 1);
    // The line also ends the live chat, so what counts is how much of this chat is saved, not how much is live.
    if (save_len >= matched && can_save && save_len - ckpt_match >= 64) {
        if (!read_pieces(save_len, false)) return false;
        if (comm_.is_distributed()) {
            SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        save_checkpoint_current(nullptr);
    }
    if (!read_pieces(prompt_len, want_logits)) return false;

    const auto t_pf_end = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf_end - t_start).count();

    // Save prompt checkpoint for instant multi-turn replay!
    if (save_prompt && save_len <= 0) {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{}; msg.op = kOpSaveCkpt;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        save_checkpoint_current(logits_f32.data());
    }

    // 3. Sampling setup + first token selection
    TokenPenalties penalties(params.repetition_penalty, params.presence_penalty, params.frequency_penalty, prompt_ids);
    uint64_t rng = params.seed;
    std::vector<uint64_t> bitset;
    std::vector<float> probs(kVocab);

    auto pick_from_logits = [&](float* lg, const std::vector<int32_t>& gen_so_far) -> int32_t {
        penalties.apply(lg, kVocab);
        if (params.logit_mask_fn) {
            params.logit_mask_fn(gen_so_far, bitset);
            if (!bitset.empty()) {
                for (int i = 0; i < kVocab; ++i) {
                    if (((bitset[i >> 6] >> (i & 63)) & 1ULL) == 0ULL) lg[i] = -1e30f;
                }
            }
        }
        if (params.temperature <= 0.0f) {
            return static_cast<int32_t>(std::max_element(lg, lg + kVocab) - lg);
        }
        sampling_probs(lg, kVocab, params.temperature, params.top_k, params.top_p, probs.data());
        return draw_token(probs.data(), kVocab, rng);
    };

    auto is_stopped = [&](int32_t t) -> bool {
        if (is_stop_token(t)) return true;
        for (int32_t st : params.stop_tokens) if (t == st) return true;
        return false;
    };

    if (need_host_logits || have_first_logits) {
        first_tok = pick_from_logits(logits_f32.data(), out_ids);
    }

    int ds_steps = 0, ds_drafted = 0, ds_accepted = 0;
    const auto t_dec_start = std::chrono::steady_clock::now();

    if (params.max_tokens > 0) {
        out_ids.push_back(first_tok);
        penalties.note(first_tok);
        bool keep_going = (!is_stopped(first_tok));
        if (on_token && keep_going) keep_going = on_token(first_tok);

        const bool keep_ds_ring = use_ds;
        ema_acc_ = 3.5;

        while (keep_going && static_cast<int>(out_ids.size()) < params.max_tokens && seq_len_ + 1 < cfg_.max_seq_len) {
            const int32_t anchor = out_ids.back();

            // At the end of the context there is still room for single tokens.
            if (use_ds && seq_len_ + 6 < cfg_.max_seq_len && (params.max_tokens - static_cast<int>(out_ids.size())) >= 2) {
                // Allow Skeleton SAM exact suffix matches up to 11 tokens (V <= 12 CUDA Graph),
                // while neural DSpark adapts K in [2..dspark_draft_k] via EWMA acceptance to cut
                // wasted 512E MoE verify reads on hard prose (100% 0-ULP target-verified & TP=2 agreed!)
                const int rem_toks   = params.max_tokens - static_cast<int>(out_ids.size());
                const int room_draft = std::max(0, cfg_.max_seq_len - seq_len_ - 2);
                int dyn_k = cfg_.dspark_draft_k;
                if (cfg_.dspark_draft_k >= 5) {
                    if (ema_acc_ < 1.15)      dyn_k = 3;
                    else if (ema_acc_ < 1.85) dyn_k = 4;
                }
                const int max_k      = std::min(dyn_k, std::min(room_draft, rem_toks));
                const int max_sam_k  = std::min({11, room_draft, rem_toks});
                std::vector<int32_t> draft;
                std::vector<float> draft_probs;
                const bool sample_mode = (params.temperature > 0.0f);

                if (comm_.is_distributed() && cfg_.rank == 0) {
                    SmallStepMsg msg{};
                    msg.op = kOpDspark;
                    msg.a0 = anchor;
                    msg.a1 = max_k;
                    msg.a2 = sample_mode ? 1 : 0;
                    msg.a3 = max_sam_k;
                    msg.f0 = params.temperature;
                    msg.f1 = params.top_p;
                    comm_.bcast_ctrl(&msg, sizeof(msg));
                }
                dspark_propose(anchor, token_history_, max_k,
                               sample_mode ? params.temperature : 0.0f, params.top_p, params.top_k, rng,
                               draft, sample_mode ? &draft_probs : nullptr, max_sam_k);

                const int k_got = static_cast<int>(draft.size());
                if (k_got > 0) {
                    ++ds_steps;
                    ds_drafted += k_got;
                    std::vector<int32_t> verify_in(1 + k_got);
                    verify_in[0] = anchor;
                    for (int i = 0; i < k_got; ++i) verify_in[1 + i] = draft[i];
                    const int V = 1 + k_got;

                    std::vector<float> v_logits;
                    if (need_host_logits) v_logits.resize(static_cast<size_t>(V) * kVocab);
                    std::vector<int32_t> v_greedy(V, 0);

                    if (comm_.is_distributed() && cfg_.rank == 0) {
                        SmallStepMsg msg{};
                        msg.op = kOpForward;
                        msg.a0 = V;
                        msg.a1 = V;
                        msg.a2 = 1;
                        msg.a3 = (need_host_logits ? 1 : 0) | 2;
                        std::memcpy(msg.toks, verify_in.data(), static_cast<size_t>(V) * 4);
                        comm_.bcast_ctrl(&msg, sizeof(msg));
                    }
                    forward_tokens(verify_in.data(), V, V,
                                   need_host_logits ? v_logits.data() : nullptr,
                                   /*record_rollback=*/true, v_greedy.data());

                    // Exact 0-ULP target verification (greedy OR rejection sampling, with FSM mask!)
                    int accepted = 0;
                    int32_t next_tok = 0;
                    if (cfg_.rank == 0) {
                        for (int i = 0; i < k_got; ++i) {
                            int32_t target_tok = v_greedy[i];
                            if (need_host_logits) {
                                float* lg = v_logits.data() + static_cast<size_t>(i) * kVocab;
                                if (params.temperature <= 0.0f) {
                                    target_tok = pick_from_logits(lg, out_ids);
                                } else {
                                    penalties.apply(lg, kVocab);
                                    if (params.logit_mask_fn) {
                                        params.logit_mask_fn(out_ids, bitset);
                                        if (!bitset.empty()) {
                                            for (int v = 0; v < kVocab; ++v)
                                                if (((bitset[v >> 6] >> (v & 63)) & 1ULL) == 0ULL) lg[v] = -1e30f;
                                        }
                                    }
                                    sampling_probs(lg, kVocab, params.temperature, params.top_k, params.top_p, probs.data());
                                    if (draft_probs.empty()) { // copied from the chat: keep it while the model draws the same word
                                        target_tok = draw_token(probs.data(), kVocab, rng);
                                    } else if (accept_draft(probs.data(), draft_probs.data() + static_cast<size_t>(i) * kVocab,
                                                     kVocab, draft[i], rng, target_tok)) {
                                        target_tok = draft[i];
                                    }
                                }
                            }
                            if (target_tok == draft[i]) {
                                ++accepted;
                                out_ids.push_back(target_tok);
                                penalties.note(target_tok);
                                if (is_stopped(target_tok) || (on_token && !on_token(target_tok)) ||
                                    static_cast<int>(out_ids.size()) >= params.max_tokens) {
                                    keep_going = false;
                                    break;
                                }
                            } else {
                                next_tok = target_tok;
                                out_ids.push_back(next_tok);
                                penalties.note(next_tok);
                                if (is_stopped(next_tok) || (on_token && !on_token(next_tok)) ||
                                    static_cast<int>(out_ids.size()) >= params.max_tokens) {
                                    keep_going = false;
                                }
                                break;
                            }
                        }
                        if (accepted == k_got && keep_going && static_cast<int>(out_ids.size()) < params.max_tokens) {
                            // Bonus token from slot k_got!
                            next_tok = need_host_logits
                                     ? pick_from_logits(v_logits.data() + static_cast<size_t>(k_got) * kVocab, out_ids)
                                     : v_greedy[k_got];
                            out_ids.push_back(next_tok);
                            penalties.note(next_tok);
                            if (is_stopped(next_tok) || (on_token && !on_token(next_tok))) keep_going = false;
                        }
                    }

                    const int retained = std::min(V, 1 + accepted);
                    ds_accepted += accepted;
                    if (k_got <= kDsparkMaxDraft) ema_acc_ = 0.70 * ema_acc_ + 0.30 * static_cast<double>(accepted);
                    if (comm_.is_distributed()) {
                        SmallStepMsg msg{};
                        msg.op = kOpRollback;
                        msg.a0 = retained;
                        msg.a1 = V;
                        comm_.bcast_ctrl(&msg, sizeof(msg));
                    }
                    rollback_verify(retained, V);
                    continue;
                }
            }

            // Standard M == 1 AR step
            int32_t next_tok = 0;
            if (comm_.is_distributed() && cfg_.rank == 0) {
                SmallStepMsg msg{};
                msg.op = kOpForward;
                msg.a0 = 1;
                msg.a1 = 1;
                msg.a2 = 0;
                msg.a3 = (need_host_logits ? 1 : 0) | 2 | (keep_ds_ring ? 0 : 4);
                msg.toks[0] = anchor;
                comm_.bcast_ctrl(&msg, sizeof(msg));
            }
            forward_tokens(&anchor, 1, 1, need_host_logits ? logits_f32.data() : nullptr, false, &next_tok, keep_ds_ring);
            if (need_host_logits) next_tok = pick_from_logits(logits_f32.data(), out_ids);
            out_ids.push_back(next_tok);
            penalties.note(next_tok);
            if (is_stopped(next_tok) || (on_token && !on_token(next_tok))) keep_going = false;
        }
    }

    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec_start).count();
    if (timing) {
        timing->prefill_ms       = pf_ms;
        timing->decode_ms        = dec_ms;
        timing->prompt_tokens    = prompt_len;
        timing->cached_tokens    = matched;
        timing->generated_tokens = static_cast<int>(out_ids.size());
        timing->dspark_steps     = ds_steps;
        timing->dspark_drafted   = ds_drafted;
        timing->dspark_accepted  = ds_accepted;
        timing->ttft_ms          = pf_ms;
        timing->avg_accept_len   = (ds_steps > 0) ? (1.0 + static_cast<double>(ds_accepted) / ds_steps) : 1.0;
        timing->prefill_tps      = (pf_ms > 0.0 && to_prefill > 0) ? (to_prefill * 1000.0 / pf_ms) : 0.0;
        timing->decode_tps       = (dec_ms > 0.0 && out_ids.size() > 1) ? ((out_ids.size() - 1) * 1000.0 / dec_ms) : 0.0;
    }
    return true;
}

bool Ling33Engine::compute_prompt_nll(const std::vector<int32_t>& tokens, double& out_nll, bool step_by_step_m1) {
    if (tokens.size() < 2) { out_nll = 0.0; return true; }
    if (tokens.size() - 1 > static_cast<size_t>(cfg_.max_seq_len)) {
        std::fprintf(stderr, "[ling33] scoring input exceeds the context limit\n");
        return false;
    }
    auto bcast_reset = [&]() {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{}; msg.op = kOpReset;
            comm_.bcast_ctrl(&msg, sizeof(msg));
        }
        reset_sequence();
    };
    auto bcast_fwd = [&](const int32_t* ptr, int m, int n_log, float* out_log) {
        if (comm_.is_distributed() && cfg_.rank == 0) {
            SmallStepMsg msg{};
            msg.op = kOpForward;
            msg.a0 = m;
            msg.a1 = n_log;
            msg.a2 = 0;
            msg.a3 = 1; // bit0=host_logits, bit1=0 (no greedy exchange)
            if (m <= 16) {
                std::memcpy(msg.toks, ptr, static_cast<size_t>(m) * 4);
                comm_.bcast_ctrl(&msg, sizeof(msg));
            } else {
                comm_.bcast_ctrl(&msg, sizeof(msg));
                comm_.bcast_ctrl(const_cast<int32_t*>(ptr), static_cast<size_t>(m) * 4);
            }
        }
        forward_tokens(ptr, m, n_log, out_log, false, nullptr);
    };

    bcast_reset();
    const int n = static_cast<int>(tokens.size()) - 1;
    std::vector<float> logits(kVocab);
    double sum_nll = 0.0;
    if (step_by_step_m1) {
        for (int i = 0; i < n; ++i) {
            bcast_fwd(&tokens[i], 1, 1, logits.data());
            if (cfg_.rank == 0) {
                const float mx = *std::max_element(logits.begin(), logits.end());
                double z = 0.0;
                for (float v : logits) z += std::exp(static_cast<double>(v - mx));
                sum_nll += -(static_cast<double>(logits[tokens[i + 1]] - mx) - std::log(z));
            }
        }
    } else {
        // Chunked prefill verifying exact per-token NLL (one token at a time for last 16 or chunk=16)
        constexpr int C = 16;
        std::vector<float> chunk_log(static_cast<size_t>(C) * kVocab);
        for (int i = 0; i < n; i += C) {
            const int cur = std::min(C, n - i);
            bcast_fwd(tokens.data() + i, cur, cur, chunk_log.data());
            if (cfg_.rank == 0) {
                for (int r = 0; r < cur; ++r) {
                    const float* lg = chunk_log.data() + static_cast<size_t>(r) * kVocab;
                    const float mx = *std::max_element(lg, lg + kVocab);
                    double z = 0.0;
                    for (int v = 0; v < kVocab; ++v) z += std::exp(static_cast<double>(lg[v] - mx));
                    sum_nll += -(static_cast<double>(lg[tokens[i + r + 1]] - mx) - std::log(z));
                }
            }
        }
    }
    bcast_reset(); // Never leave stale KV/KDA state after NLL evaluation (PR #165 parity)
    out_nll = sum_nll / static_cast<double>(n);
    return true;
}

int Ling33Engine::run_worker_loop() {
    while (true) {
        SmallStepMsg msg{};
        if (!comm_.bcast_ctrl(&msg, sizeof(msg))) return 1;
        const uint32_t op = msg.op;
        if (op == kOpStop) { comm_.expect_close(); return 0; }
        if (op == kOpReset) { reset_sequence(); continue; }
        if (op == kOpSaveCkpt) { save_checkpoint_current(nullptr); continue; }
        if (op == kOpRestore) {
            restore_checkpoint(msg.a0);
            continue;
        }
        if (op == kOpSlotReset) {
            reset_slot(msg.a0);
            continue;
        }
        if (op == kOpSlotRestore) {
            const int ckpt_idx = msg.a0;
            const int s = msg.a1;
            if (ckpt_idx >= 0 && ckpt_idx < static_cast<int>(checkpoints_.size()) && s >= 1 && s < max_batch_size_) {
                auto& ck = checkpoints_[ckpt_idx];
                ck.lru_stamp = ++lru_clock_;
                const int cn = static_cast<int>(ck.tokens.size());
                const uint8_t* p = static_cast<const uint8_t*>(ck.d_blob);
                const size_t conv_b = kda_conv_slot_stride_ * 2ULL;
                const size_t ssm_b  = kda_ssm_slot_stride_  * 4ULL;
                const size_t ex_i   = static_cast<size_t>(s - 1);
                cudaMemcpyAsync(d_ex_conv_q_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                cudaMemcpyAsync(d_ex_conv_k_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                cudaMemcpyAsync(d_ex_conv_v_ + ex_i * kda_conv_slot_stride_, p, conv_b, cudaMemcpyDeviceToDevice, stream_); p += conv_b;
                cudaMemcpyAsync(d_ex_ssm_    + ex_i * kda_ssm_slot_stride_,  p, ssm_b,  cudaMemcpyDeviceToDevice, stream_); p += ssm_b;
                const size_t kv_b  = static_cast<size_t>(cn) * (kKvLoraRank + kQkRopeDim) * 2ULL;
                const size_t idx_b = static_cast<size_t>(cn >> 2) * kIdxHeadDim * 2ULL;
                const size_t buf_b = 4ULL * kIdxHeadDim * 2ULL;
                for (int i = 0; i < kNumMlaLayers; ++i) {
                    if (kv_b > 0)  cudaMemcpyAsync(mla_slots_[s].d_kv_cache[i], p, kv_b,  cudaMemcpyDeviceToDevice, stream_); p += kv_b;
                    if (idx_b > 0) cudaMemcpyAsync(mla_slots_[s].d_idx_k[i],    p, idx_b, cudaMemcpyDeviceToDevice, stream_); p += idx_b;
                    cudaMemcpyAsync(mla_slots_[s].d_k_buf[i],  p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
                    cudaMemcpyAsync(mla_slots_[s].d_kg_buf[i], p, buf_b, cudaMemcpyDeviceToDevice, stream_); p += buf_b;
                }
                cudaStreamSynchronize(stream_);
                slot_seq_len_[s] = cn;
            }
            continue;
        }
        if (op == kOpSlotPrefill) {
            const int m = msg.a0;
            const int s = msg.a1;
            std::vector<int32_t> toks(static_cast<size_t>(m));
            if (m <= 16) {
                std::memcpy(toks.data(), msg.toks, static_cast<size_t>(m) * 4);
            } else {
                if (!comm_.bcast_ctrl(toks.data(), toks.size() * 4)) return 1;
            }
            const bool want_log = (msg.a3 & 1) != 0;
            const bool want_g   = (msg.a3 & 2) != 0;
            std::vector<float> dummy_log;
            if (want_log) dummy_log.resize(kVocab);
            int32_t dummy_g = 0;
            prefill_slot(s, toks.data(), m, want_log ? dummy_log.data() : nullptr, want_g ? &dummy_g : nullptr);
            continue;
        }
        if (op == kOpForwardBatch) {
            const int B = msg.a0;
            const bool want_log = (msg.a3 & 1) != 0;
            const bool want_g   = (msg.a3 & 2) != 0;
            int32_t toks[16]{}, slots[16]{};
            for (int b = 0; b < B; ++b) { toks[b] = msg.toks[b]; slots[b] = msg.toks[8 + b]; }
            std::vector<float> dummy_log;
            if (want_log) dummy_log.resize(static_cast<size_t>(B) * kVocab);
            int32_t dummy_g[16]{};
            forward_batch_step(slots, toks, B, want_log ? dummy_log.data() : nullptr, want_g ? dummy_g : nullptr, msg.a2 != 0);
            continue;
        }
        if (op == kOpRollback) {
            rollback_verify(msg.a0, msg.a1);
            continue;
        }
        if (op == kOpDspark) {
            std::vector<int32_t> draft;
            uint64_t rng = 0;
            dspark_propose(msg.a0, token_history_, msg.a1, msg.f0, msg.f1, /*top_k=*/-1, rng, draft, nullptr, msg.a3); // rank 0 picks the words
            continue;
        }
        if (op == kOpForward) {
            const int m = msg.a0;
            std::vector<int32_t> toks(static_cast<size_t>(m));
            if (m <= 16) {
                std::memcpy(toks.data(), msg.toks, static_cast<size_t>(m) * 4);
            } else {
                if (!comm_.bcast_ctrl(toks.data(), toks.size() * 4)) return 1;
            }
            const bool want_log   = (msg.a3 & 1) != 0;
            const bool want_g     = (msg.a3 & 2) != 0;
            const bool commit_ds  = (msg.a3 & 4) == 0;
            std::vector<float> dummy_log;
            if (want_log) dummy_log.resize(static_cast<size_t>(msg.a1) * kVocab);
            std::vector<int32_t> dummy_g;
            if (want_g) dummy_g.resize(static_cast<size_t>(msg.a1));
            forward_tokens(toks.data(), m, msg.a1,
                           want_log ? dummy_log.data() : nullptr,
                           msg.a2 != 0,
                           want_g ? dummy_g.data() : nullptr,
                           commit_ds);
            continue;
        }
    }
}

void Ling33Engine::stop_workers() {
    if (comm_.is_distributed() && cfg_.rank == 0) {
        SmallStepMsg msg{}; msg.op = kOpStop;
        comm_.bcast_ctrl(&msg, sizeof(msg));
        comm_.expect_close();
    }
}

void Ling33Engine::reset_profile() { prof_ = LayerProfile{}; }
LayerProfile Ling33Engine::get_profile() const { return prof_; }

} // namespace ling33
