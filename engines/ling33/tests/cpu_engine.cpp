// Runs the real ling33_engine.cu and ling33_dspark.cu on the CPU with a toy model, on one rank or on two threads.
// The toy next word depends on the whole KDA state and the whole MLA cache, so any wrong restore or rollback changes the reply.
// A control message of the wrong length ends the run: on two Sparks the mailbox would wait for it forever.
#define LING33_WITH_CUDA 1
#include "ling33_engine.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

using namespace ling33;

static std::vector<uint64_t>* g_taps = nullptr;
static std::atomic<bool> g_shared{false}, g_resumed{false};
thread_local int t_rank = 0;
thread_local size_t t_free = 100ULL << 30;              // what cudaMemGetInfo says
thread_local int t_unified = 0;                         // 1 = a Spark, whose /proc/meminfo says 100 GiB in this test
static std::atomic<int> g_read{0}, g_longest_read{0};     // words read in a row, without a word for the other chats
thread_local int t_reads = 0;                           // how often more than one token was read at once
thread_local std::vector<uint64_t>* t_drafts = nullptr; // what the drafter could see at each proposal

cudaError_t cudaMalloc_(void** p, size_t n) { *p = std::calloc(1, n ? n : 1); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = t_free; *t = 128ULL << 30; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = t_unified; return cudaSuccess; }

static uint64_t mix(uint64_t h, uint64_t v) { h = (h ^ v) * 0x9E3779B97F4A7C15ULL; return h ^ (h >> 29); }
template <typename T> static uint64_t get(const T* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
template <typename T> static void put(T* p, uint64_t v) { std::memcpy(p, &v, 8); }
static int32_t easy_next(int32_t tok) { return 1000 + (tok * 7 + 3) % 40; }

// ---- two ranks: one queue each way, with message lengths ----
static std::mutex g_mu;
static std::condition_variable g_cv;
static std::deque<std::string> g_q[2];
static void push(int to, const void* p, size_t n) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_q[to].emplace_back(static_cast<const char*>(p), n);
    g_cv.notify_all();
}
static void pop(int me, void* p, size_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    if (!g_cv.wait_for(lk, std::chrono::seconds(20), [&] { return !g_q[me].empty(); })) { std::puts("FAIL no message"); std::_Exit(3); }
    if (g_q[me].front().size() != n) {
        std::printf("FAIL rank %d waits for %zu bytes, got %zu\n", me, n, g_q[me].front().size());
        std::fflush(stdout);
        std::_Exit(3);
    }
    std::memcpy(p, g_q[me].front().data(), n);
    g_q[me].pop_front();
}
namespace ling33::comm {
DirectComm::~DirectComm() = default;
bool DirectComm::init(const CommConfig& c, std::string*) { rank_ = c.rank; world_size_ = c.world_size; return true; }
void DirectComm::destroy() {}
void DirectComm::expect_close() {}
bool DirectComm::ring_wait_idle() { return true; }
bool DirectComm::bcast_ctrl(void* b, size_t n) {
    if (world_size_ > 1 && n) { if (rank_ == 0) push(1, b, n); else pop(1, b, n); }
    return true;
}
bool DirectComm::send_step(uint32_t op) { return bcast_ctrl(&op, 4); }
bool DirectComm::recv_op(uint32_t* op) { return bcast_ctrl(op, 4); }
bool DirectComm::exchange_small(const void* s, void* r, size_t n) {
    if (world_size_ > 1 && n) { push(1 - rank_, s, n); pop(rank_, r, n); }
    return true;
}
void DirectComm::allreduce_residual_norm_bf16(const __nv_bfloat16* loc, const __nv_bfloat16*, __nv_bfloat16* res,
                                              const __nv_bfloat16*, __nv_bfloat16* norm, int M, int H, float, cudaStream_t) {
    for (int m = 0; m < M; ++m) put(res + m * H + 4, mix(get(res + m * H + 4), get(loc + m * H + 4)));
    uint64_t mine = get(res + (M - 1) * H + 4), peer = mine;
    exchange_small(&mine, &peer, 8);
    if (mine != peer) { std::puts("FAIL the ranks hold different states"); std::fflush(stdout); std::_Exit(4); }
    if (norm) std::memcpy(norm, res, static_cast<size_t>(M) * H * 2);
}
void DirectComm::ring_argmax_reduce_pair_gpu(const void* d_local_pair, int32_t* d_out_tok, cudaStream_t) {
    struct Pair { float v; int32_t i; } loc{}, peer{};
    std::memcpy(&loc, d_local_pair, sizeof(loc));
    if (world_size_ > 1) {
        exchange_small(&loc, &peer, sizeof(loc));
        *d_out_tok = (peer.v > loc.v || (peer.v == loc.v && peer.i < loc.i)) ? peer.i : loc.i;
    } else {
        *d_out_tok = loc.i;
    }
}
} // namespace ling33::comm

bool ModelWeights::load_pack(const std::string&, int r, int w, bool, std::string*) {
    tp_rank = r; tp_world = w;
    h_loc = kNumHeads / w; kda_dim_loc = h_loc * kKdaHeadDim; dense_loc = kDenseInter / w; moe_loc = kMoeInter / w;
    vocab_loc = kVocab / w; vocab_start = r * vocab_loc;
    auto lin = [](Mxfp8Linear& l, int N, int K) { l.N = N; l.K = K; };
    const int qkvg = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
    for (int L = 0; L < kNumLayers; ++L) {
        auto& w_ = layers[L];
        w_.is_mla = is_mla_layer(L); w_.is_moe = L >= kFirstKDense;
        lin(w_.kda.qkvfgb_fp8, 5 * kda_dim_loc + h_loc, kHidden); lin(w_.kda.o_proj_fp8, kHidden, kda_dim_loc);
        lin(w_.mla.qkvg_fp8, qkvg, kHidden); lin(w_.mla.dense_fp8, kHidden, h_loc * kVHeadDim);
    }
    for (auto& d : dspark.layers) { lin(d.qkvg_fp8, qkvg, kHidden); lin(d.dense_fp8, kHidden, h_loc * kVHeadDim); }
    lm_head_q8.N = vocab_loc; lm_head_q8.K = kHidden;
    static uint16_t conf;
    dspark.conf_proj = &conf;
    dspark.loaded = true;
    return true;
}
bool ModelWeights::build_runtime_shadows(bool, std::string*) { return true; }
bool ModelWeights::build_runtime_shadows_consensus(int, size_t, bool, bool, bool, std::string*) { return true; }
void ModelWeights::free_dense_int4_shadows() {}
void ModelWeights::destroy() {}

namespace ling33::kernels {
using B = __nv_bfloat16;
using S = cudaStream_t;
bool Mxfp8Workspace::init(int, int) { return true; }
void Mxfp8Workspace::destroy() {}
size_t MoeScratch::pf_arena_bytes(int, int) { return 4096; }
bool MoeScratch::alloc(int, int, uint8_t*) { return true; }
void MoeScratch::destroy() {}
size_t KdaPrefillScratch::arena_bytes(int, int) { return 4096; }
bool KdaPrefillScratch::alloc(int, int, uint8_t*) { return true; }
void KdaPrefillScratch::destroy() {}
size_t MlaScratch::pf_arena_bytes(int, int, int) { return 4096; }
bool MlaScratch::alloc(int m, int h, int, uint8_t*) {
    const size_t n = static_cast<size_t>(m);
    for (auto [p, w] : {std::pair<B**, int>{&d_qkvg, kQLoraRank + kKvLoraRank + kQkRopeDim + h}, {&d_o_lat, h * kKvLoraRank}, {&d_o_proj, h * kVHeadDim}})
        cudaMalloc(p, n * w * 2);
    return true;
}
void MlaScratch::destroy() {}
// Words 0-1 of a row hold the token, words 4-7 a hash of everything read so far.
void launch_embed_lookup(const uint16_t*, const int32_t* t, B* o, int M, int H, S) {
    t_reads += M > 1;
    if (t_rank == 0) g_longest_read = std::max(g_longest_read.load(), g_read = M > 16 ? g_read + M : 0);
    for (int m = 0; m < M; ++m) { std::memset(o + m * H, 0, H * 2); std::memcpy(o + m * H, t + m, 4); }
}
void launch_rmsnorm(const B* i, const uint16_t*, B* o, int M, int D, float, S) { std::memcpy(o, i, static_cast<size_t>(M) * D * 2); }
void launch_clamped_swiglu_split(const B*, B*, int, int, float, S) {}
void launch_moe_router(cublasHandle_t, const B*, const uint16_t*, const float*, float*, int32_t*, float*, int, int, int, int, int, float, S, const int8_t*, const float*) {}
void launch_kda_qkvfgb_decode(Mxfp8Workspace& ws, const B* x, const KdaLayerWeights& kda, B* y, int M, int, int, S s) {
    launch_mxfp8_linear(ws, x, kda.qkvfgb_fp8, kda.qkvfgb_bf16, y, M, s);
}
void launch_ling33_moe(const B*, const int32_t*, const float*, const MoeProjWeights&, const MoeProjWeights&, const MoeProjWeights&, B* o, MoeScratch&, int M, int, float, S) {
    std::memset(o, 0, static_cast<size_t>(M) * kHidden * 2);
}
void launch_mxfp8_linear(Mxfp8Workspace&, const B* x, const Mxfp8Linear& w, const uint16_t*, B* y, int M, S) {
    if (w.N && w.K) for (int m = 0; m < M; ++m) std::memcpy(y + static_cast<size_t>(m) * w.N, x + static_cast<size_t>(m) * w.K, 16);
}
int mxfp8_autotune_shape_idx(Mxfp8Workspace&, const Mxfp8Linear&, B*, int, S) { return 0; }
void mxfp8_install_shape_algo(Mxfp8Workspace&, int, int, int) {}
// While drafts are checked the state stays as it was; the state after all of them goes to js, the inputs to save.
static void kda(const B* in, float* st, float* js, B* save, B* out, int M, int h) {
    const int stride = 5 * h * kKdaHeadDim + h, dim = h * kKdaHeadDim;
    uint64_t v = get(st);
    for (int m = 0; m < M; ++m) {
        int32_t tok; std::memcpy(&tok, in + static_cast<size_t>(m) * stride, 4);
        v = mix(v, static_cast<uint64_t>(tok));
        if (out) put(out + static_cast<size_t>(m) * dim + 4, v);
    }
    put(js ? js : st, v);
    if (save) std::memcpy(save, in, static_cast<size_t>(M) * stride * 2);
}
void launch_kda_step_smem(const B* q, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*, const uint16_t*, B*, B*, B*, float* s,
                          B*, B*, B*, float* js, B* o, int M, int h, S, B* save) { kda(q, s, js, save, o, M, h); }
void launch_kda_step_smem_batched(const B* q, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*, const uint16_t*,
                                  B*, B*, B*, float* s0, B*, B*, B*, float* ex, size_t, size_t ss_stride,
                                  const BatchDecodeMeta* bm, B* o, int Bn, int h, S) {
    const int stride = 5 * h * kKdaHeadDim + h, dim = h * kKdaHeadDim;
    for (int b = 0; b < Bn; ++b) {
        const int sl = bm->slot[b];
        float* st = (sl == 0) ? s0 : (ex + static_cast<size_t>(sl - 1) * ss_stride);
        kda(q + static_cast<size_t>(b) * stride, st, nullptr, nullptr, o + static_cast<size_t>(b) * dim, 1, h);
    }
}
void launch_kda_prefill_chunked(const B* q, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*, const uint16_t*, B*, B*, B*, float* s,
                                B* o, KdaPrefillScratch&, int M, int h, S) { kda(q, s, nullptr, nullptr, o, M, h); }
void launch_bf16_gemm(cublasHandle_t, const B*, const B*, B*, int, int, int, bool, S) {}
void launch_csa_indexer_update_and_topk(cublasHandle_t, B*, const B*, const B*, const uint16_t*, const uint16_t*, const uint16_t*, const float*, B*, B*, B*, B*, B*, float*, B*, size_t, int32_t*, const int32_t*, int, int, int, S) {}
void launch_csa_indexer_batched(B*, const B*, const B*, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const MlaBatchTable*, float*, int32_t*, const BatchDecodeMeta*, int, int, S) {}
void launch_mla_kv_write_rope(const B* q, const uint16_t*, const uint16_t*, B*, B* kv, const int32_t* dp, int p, int M, int h, int ring, S) {
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h, w = kKvLoraRank + kQkRopeDim;
    if (dp) p = *dp;
    // On a GPU all rows go at once; here the last goes first, so two rows for one slot leave the wrong one.
    for (int m = M; m-- > 0;) std::memcpy(kv + static_cast<size_t>(ring ? (p + m) % ring : p + m) * w, q + static_cast<size_t>(m) * stride, 16);
}
void launch_mla_kv_write_rope_batched(const B* q, const uint16_t*, const uint16_t*, B*, const MlaBatchTable* tbl, const BatchDecodeMeta* bm, int Bn, int h, S) {
    if (t_rank == 0 && Bn > 1) g_shared = true;
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h, w = kKvLoraRank + kQkRopeDim;
    for (int b = 0; b < Bn; ++b) {
        std::memcpy(tbl->kv_cache[bm->slot[b]] + static_cast<size_t>(bm->pos[b]) * w, q + static_cast<size_t>(b) * stride, 16);
    }
}
void launch_mla_q_rope_absorb(cublasHandle_t, const B*, const uint16_t*, B*, B*, const int32_t*, int, int, int, S) {}
void launch_mla_q_rope_absorb_batched(cublasHandle_t, const B*, const uint16_t*, B*, B*, const BatchDecodeMeta*, int, int, S) {}
void launch_flash_mla_absorbed(const B*, const B*, const B* kv, const int32_t*, B* o, MlaScratch&, const int32_t* dp, int p, int M, int h, int win, bool, S) {
    const int w = kKvLoraRank + kQkRopeDim;
    if (dp) p = *dp;
    if (win) { // the drafter: note what its memory holds
        uint64_t v = static_cast<uint64_t>(p);
        for (int i = std::max(0, p - win + M); i < p; ++i) v = mix(v, get(kv + static_cast<size_t>(i % win) * w + 4));
        if (t_rank == 0 && g_shared) g_resumed = true;
        if (t_drafts) t_drafts->push_back(v);
        return;
    }
    uint64_t v = 0;
    for (int i = 0; i < p; ++i) v = mix(v, get(kv + static_cast<size_t>(i) * w));
    for (int m = 0; m < M; ++m) { v = mix(v, get(kv + static_cast<size_t>(p + m) * w)); put(o + static_cast<size_t>(m) * h * kKvLoraRank + 4, v); }
}
void launch_flash_mla_absorbed_batched(const B*, const B*, const MlaBatchTable* tbl, const int32_t*, B* o, MlaScratch&, const BatchDecodeMeta* bm, int Bn, int h, S) {
    const int w = kKvLoraRank + kQkRopeDim;
    for (int b = 0; b < Bn; ++b) {
        const B* kv = tbl->kv_cache[bm->slot[b]];
        const int p = bm->pos[b];
        uint64_t v = 0;
        for (int i = 0; i <= p; ++i) v = mix(v, get(kv + static_cast<size_t>(i) * w));
        put(o + static_cast<size_t>(b) * h * kKvLoraRank + 4, v);
    }
}
void launch_mla_v_absorb_and_gate(cublasHandle_t, const B* o, const uint16_t*, const B*, B* y, int M, int h, S) {
    for (int m = 0; m < M; ++m) std::memcpy(y + static_cast<size_t>(m) * h * kVHeadDim, o + static_cast<size_t>(m) * h * kKvLoraRank, 16);
}
static void bump(float* row, int n, int32_t tok, float v) { tok -= t_rank * n; if (tok >= 0 && tok < n) row[tok] += v; }
void launch_q8_lm_head(const B* x, const Q8Linear& w, float* lg, int M, S) {
    for (int m = 0; m < M; ++m) {
        int32_t tok; std::memcpy(&tok, x + static_cast<size_t>(m) * w.K, 4);
        const uint64_t v = get(x + static_cast<size_t>(m) * w.K + 4);
        float* row = lg + static_cast<size_t>(m) * w.N;
        std::fill(row, row + w.N, -20.0f);
        if (tok == kMaskTokId) continue;
        bump(row, w.N, easy_next(tok), v % 4 ? 26.0f : 24.0f);
        bump(row, w.N, 2000 + static_cast<int>(v % 50), 25.0f);
    }
}
void launch_argmax_f32_local(const float* lg, float* mv, int32_t* mi, int M, int n, int start, S) {
    for (int m = 0; m < M; ++m) {
        const float* r = lg + static_cast<size_t>(m) * n;
        const int i = static_cast<int>(std::max_element(r, r + n) - r);
        mv[m] = r[i]; mi[m] = i + start;
    }
}
void launch_dspark_target_fuse_norm(Mxfp8Workspace&, const B* a, const B*, const B*, const Mxfp8Linear&, const uint16_t*, const uint16_t*, B*, B* o, int M, S) {
    if (t_rank == 0 && g_taps)
        for (int m = 0; m < M; ++m) g_taps->push_back(get(a + m * kHidden + 4));
    std::memcpy(o, a, static_cast<size_t>(M) * kHidden * 2);
}
void launch_dspark_markov_add(float* lg, const int32_t* prev, const uint16_t*, const uint16_t*, int, int n, S) { bump(lg, n, easy_next(*prev), 30.0f); }
void launch_q8_lm_head_certified_greedy(const B* x, const Q8Linear& w, float* lg, int M, S s) { launch_q8_lm_head(x, w, lg, M, s); }
void launch_i4_lm_head_approx(const B* x, const Q8Linear& w, float* lg, int M, S s) { launch_q8_lm_head(x, w, lg, M, s); }
void launch_dspark_markov_argmax_fused(const float* lg, const int32_t* prev, const uint16_t*, const uint16_t*, float*, int32_t*, int32_t* next, int n, int start, S, void* out_pair, const float*) {
    std::vector<float> row(lg, lg + n);
    bump(row.data(), n, easy_next(*prev), 30.0f);
    const auto it = std::max_element(row.begin(), row.end());
    const int32_t best_id = static_cast<int32_t>(it - row.begin()) + start;
    if (next) *next = best_id;
    if (out_pair) {
        struct Pair { float v; int32_t i; } p{*it, best_id};
        std::memcpy(out_pair, &p, sizeof(p));
    }
}
void launch_dspark_confidence(const B*, const int32_t*, const uint16_t*, const uint16_t*, float, float* out, int, S) { *out = 0.25f; }
} // namespace ling33::kernels

// ---- the checks ----
static int g_bad = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_bad += !ok; }

static std::vector<int32_t> words(int n, int seed) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[i] = 3000 + (i * 7919 + seed * 104729) % 90000;
    return v;
}

static std::vector<int32_t> ask(Ling33Engine& e, const std::vector<int32_t>& prompt, float temperature, bool draft) {
    std::vector<int32_t> out;
    SamplingParams sp;
    sp.temperature = temperature; sp.top_p = 0.95f; sp.top_k = 20; sp.max_tokens = 40; sp.use_dspark = draft; sp.seed = 42;
    StepTiming t;
    e.generate(prompt, sp, out, &t);
    if (draft && temperature == 0) check(t.dspark_accepted > 0 && t.dspark_accepted < t.dspark_drafted, "some drafts are kept, some are not");
    return out;
}

static EngineConfig config(int rank, int world, int chunk = 256, int slots = 0) {
    EngineConfig c;
    c.rank = c.comm_cfg.rank = rank; c.world_size = c.comm_cfg.world_size = world;
    c.max_seq_len = 8192; c.prefill_chunk = chunk; c.enable_graphs = false; c.prefix_slots = slots;
    c.max_batch = 1; // keep thread_local probe counters on the caller's thread
    if (rank == 0) c.dspark_conf_stop = 0; // the server's --conf-stop; a worker only has the default
    return c;
}

// The drafter keeps the last 2,048 words.
static void long_read() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    const auto prompt = words(3500, 30);
    std::vector<uint64_t> seen[2];
    for (int i = 0; i < 2; ++i) {
        Ling33Engine e;
        e.init(config(0, 1, i ? 4096 : 256));
        drafts.clear();
        ask(e, prompt, 0.0f, true);
        seen[i] = drafts;
    }
    check(!seen[0].empty() && seen[0] == seen[1], "the drafter sees the same after a long read");
}

static void two_sparks() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    std::thread worker([] {
        t_rank = 1;
        std::vector<uint64_t> own;
        t_drafts = &own;
        Ling33Engine e;
        e.init(config(1, 2));
        check(e.run_worker_loop() == 0, "the worker ends when told to");
    });
    Ling33Engine one, two;
    check(one.init(config(0, 1)) && two.init(config(0, 2)), "start");
    int seed = 1;
    for (float temperature : {0.0f, 1.0f})
        for (bool draft : {false, true}) {
            const auto prompt = words(300, seed++);
            const auto a = ask(one, prompt, temperature, draft), b = ask(two, prompt, temperature, draft);
            check(a.size() == 40 && a == b, "two Sparks give the reply of one");
        }
    two.stop_workers();
    worker.join();
}

// After loading a pack, most of a Spark's free memory is page cache, which cudaMemGetInfo leaves out.
static void saved_chats() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    const auto first = words(200, 60), other = words(150, 61);
    auto next = first; // the next turn of the first chat, after another chat
    for (int w : words(30, 62)) next.push_back(w);
    int cached = 0;
    auto ask_again = [&](Ling33Engine& e) {
        ask(e, first, 0.0f, false);
        ask(e, other, 0.0f, false);
        std::vector<int32_t> out;
        SamplingParams sp;
        sp.temperature = 0.0f; sp.max_tokens = 40; sp.use_dspark = false;
        StepTiming t;
        e.generate(next, sp, out, &t);
        cached = t.cached_tokens;
        return out;
    };
    Ling33Engine fresh;
    fresh.init(config(0, 1));
    const auto want = ask(fresh, next, 0.0f, false);

    t_free = 1ULL << 30;
    for (int spark : {1, 0}) {
        t_unified = spark;
        Ling33Engine e;
        e.init(config(0, 1, 256, 3));
        check(ask_again(e) == want && (cached > 0) == (spark == 1),
              spark ? "a Spark saves chats when its free memory is page cache" : "a full graphics card saves none");
    }
    t_unified = 1;
    for (int room : {0, 1}) {
        std::thread second([room] {
            t_rank = 1; t_free = 3ULL << 30; t_unified = room;
            Ling33Engine e;
            e.init(config(1, 2, 256, 3));
            e.run_worker_loop();
        });
        Ling33Engine e;
        e.init(config(0, 2, 256, 3));
        check(ask_again(e) == want && (cached > 0) == (room == 1),
              room ? "two Sparks save and find the same chat" : "no chat is saved when the second Spark has no room");
        e.stop_workers();
        second.join();
    }
}

// With little free memory, a new chat doesn't push out the others for nothing.
static void crowded_chats() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    constexpr size_t GiB = 1ULL << 30;
    for (int world : {1, 2}) {
        std::thread second([&] {
            if (world == 1) return;
            t_rank = 1; // this Spark has plenty, so the first one's smaller figure must count on both
            Ling33Engine e;
            e.init(config(1, 2, 256, 8));
            e.run_worker_loop();
        });
        t_free = 5 * GiB;
        Ling33Engine e;
        e.init(config(0, world, 256, 8));
        auto cached = [&](int n, int seed) {
            std::vector<int32_t> out;
            SamplingParams sp;
            sp.temperature = 0.0f; sp.max_tokens = 4; sp.use_dspark = false;
            StepTiming t;
            e.generate(words(n, seed), sp, out, &t);
            return t.cached_tokens > 0;
        };
        cached(200, 70);
        cached(200, 71);
        check(cached(200, 70) && cached(200, 71), "with 5 GiB free, two chats stay saved");
        t_free = 4 * GiB + (3ULL << 20);
        cached(7000, 72);
        check(!cached(7000, 72), "a chat that doesn't fit isn't saved");
        check(cached(200, 70) && cached(200, 71), "and the saved ones stay");
        t_free = GiB;
        cached(200, 73);
        t_free = 5 * GiB;
        check(!cached(200, 70) && !cached(200, 71), "when memory runs out, saved chats are given back");
        t_free = 100 * GiB;
        e.stop_workers();
        second.join();
    }
}

// Nothing that was read before is read again: a whole prompt, or the system prompt of another chat.
static void prompt_reuse() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    auto chat = [](int seed) {
        auto p = words(700, 1);
        p.push_back(kEosTokId);
        for (int w : words(100, seed)) p.push_back(w);
        return p;
    };
    Ling33Engine fresh;
    fresh.init(config(0, 1));
    for (int world : {1, 2}) {
        std::thread second([world] {
            if (world == 1) return;
            t_rank = 1;
            Ling33Engine e;
            e.init(config(1, 2, 256, 3));
            e.run_worker_loop();
        });
        Ling33Engine e;
        e.init(config(0, world, 256, 3));
        auto run = [&](int seed, int cached) {
            std::vector<int32_t> out;
            SamplingParams sp;
            sp.temperature = 0.0f; sp.max_tokens = 40; sp.use_dspark = false;
            StepTiming t;
            e.generate(chat(seed), sp, out, &t);
            return t.cached_tokens == cached && out == ask(fresh, chat(seed), 0.0f, false);
        };
        check(run(2, 0), "the first chat is read in full");
        check(run(2, 801), "the same prompt again is not read");
        check(run(3, 701), "a new chat skips the system prompt");
        check(run(2, 801), "also after another chat");
        e.stop_workers();
        second.join();
    }
    Ling33Engine none; // nothing is saved, so the prompt is not split either
    none.init(config(0, 1, 4096, 0));
    t_reads = 0;
    ask(none, chat(2), 0.0f, false);
    check(t_reads == 1, "without saved chats the prompt is read in one go");
}

// A line that only one turn has: the chat is saved up to it, so the next turn, without the line, reads only what is new.
static void one_turn_line() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    auto chat = words(300, 80), next = chat;
    for (int w : words(30, 81)) next.push_back(w);
    auto with_line = [](std::vector<int32_t> p) {
        for (int w : words(20, 82)) p.push_back(w);
        return p;
    };
    Ling33Engine fresh;
    fresh.init(config(0, 1));
    for (int batch : {1, 2}) for (int world : {1, 2}) {
        auto cfg = [batch, world](int rank) {
            auto c = config(rank, world, 256, 3);
            c.max_batch = batch;
            return c;
        };
        std::thread second([&] {
            if (world == 1) return;
            t_rank = 1;
            Ling33Engine e;
            e.init(cfg(1));
            e.run_worker_loop();
        });
        Ling33Engine e;
        e.init(cfg(0));
        auto run = [&](const std::vector<int32_t>& prompt, int save_len, int cached) {
            std::vector<int32_t> out;
            SamplingParams sp;
            sp.temperature = 0.0f; sp.max_tokens = 40; sp.use_dspark = false; sp.save_len = save_len;
            StepTiming t;
            e.generate(prompt, sp, out, &t);
            return t.cached_tokens == cached && out == ask(fresh, prompt, 0.0f, false);
        };
        check(run(with_line(chat), 300, 0), "the first turn is read in full");
        check(run(with_line(next), 330, 300), "the next turn with the line reuses the chat before it");
        check(run(next, 0, 300), "and so does one without it");
        // A long reply is only in the live chat, which the line replaces. A short turn must not lose it.
        std::vector<int32_t> reply, short_turn = words(300, 90);
        SamplingParams sp;
        sp.temperature = 0.0f; sp.max_tokens = 200; sp.use_dspark = false;
        e.generate(short_turn, sp, reply);
        short_turn.insert(short_turn.end(), reply.begin(), reply.end());
        for (int w : words(20, 91)) short_turn.push_back(w);
        const int size = static_cast<int>(short_turn.size());
        check(run(with_line(short_turn), size, 300 + static_cast<int>(reply.size()) - 1), "a short turn with the line reuses the live chat");
        for (int w : words(50, 92)) short_turn.push_back(w);
        check(run(short_turn, 0, size), "and the turn after it doesn't read the long reply again");
        e.stop_workers();
        second.join();
    }
}

// Text that repeats is copied without the drafter. The newest word is not in the history yet.
static void copy() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    Ling33Engine e;
    e.init(config(0, 1));
    for (float temperature : {0.0f, 1.0f}) {
        std::vector<int32_t> seen{6, 7, 8, 9, 10, 11, 12, 13, 20, 21, 22, 6, 7, 8, 9, 10, 11, 12}, out;
        std::vector<float> odds;
        uint64_t seed = 42;
        auto propose = [&] {
            drafts.clear();
            e.dspark_propose(13, seen, 3, temperature, 1.0f, 20, seed, out, temperature > 0 ? &odds : nullptr);
        };
        propose();
        check(out == std::vector<int32_t>({20, 21, 22}) && drafts.empty() && odds.empty(), "a repeated text is copied");
        seen[11] = 14;
        propose();
        check(!drafts.empty(), "a shorter repeat is left to the drafter");
    }
    // Neither copies nor drafts may change how often a word is written.
    std::vector<int32_t> loop{1000};
    while (loop.size() < 100) loop.push_back(easy_next(loop.back()));
    constexpr int N = 700;
    std::vector<int> n[2] = {std::vector<int>(kVocab), std::vector<int>(kVocab)};
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < N; ++i) {
            std::vector<int32_t> out;
            SamplingParams sp;
            sp.temperature = 1.0f; sp.top_p = 0.95f; sp.top_k = 20; sp.max_tokens = 4; sp.use_dspark = k; sp.seed = 1000 + i;
            e.generate(loop, sp, out);
            ++n[k][out[2]];
        }
    int worst = 0;
    for (int v = 0; v < kVocab; ++v) worst = std::max(worst, std::abs(n[0][v] - n[1][v]));
    check(worst < 0.095 * N, "a word comes as often with drafts as without"); // 3.5 standard errors at a share of one half
}

// The last places in the context are used, one word at a time where a full draft no longer fits.
static void context_end() {
    std::vector<uint64_t> drafts;
    t_drafts = &drafts;
    Ling33Engine e;
    auto cfg = config(0, 1);
    cfg.max_seq_len = 128;
    e.init(cfg);
    SamplingParams sp;
    sp.max_tokens = 20;
    std::vector<int32_t> out;
    for (bool draft : {false, true}) {
        sp.use_dspark = draft;
        e.generate(words(122, 63), sp, out);
        check(out.size() == 6, "a reply fills the context");
    }
    // Refused before anything is written past the end.
    double score = 0;
    check(!e.generate(words(129, 63), sp, out) && out.empty() && !e.compute_prompt_nll(words(130, 63), score, false), "a longer text is refused");
    sp.max_tokens = 1;
    check(e.generate(words(128, 63), sp, out) && out.size() == 1, "one that just fits is read");
}

// Beside another chat, a reply that outgrows its small slot goes on in the big one.
static void full_slot() {
    struct Chat { int words, limit; float temperature; std::vector<int32_t> out, want; StepTiming t; };
    auto run = [](Ling33Engine& e, Chat& c, std::vector<int32_t>& out, std::function<bool(int32_t)> on_token = nullptr) {
        SamplingParams sp;
        sp.temperature = c.temperature; sp.top_p = 0.95f; sp.top_k = 20; sp.max_tokens = c.limit; sp.seed = 7;
        sp.presence_penalty = c.temperature; sp.use_dspark = false;
        e.generate(words(c.words, c.words), sp, out, &c.t, std::move(on_token));
    };
    auto cfg = [](int batch) {
        auto c = config(0, 1);
        c.max_seq_len = 4096; c.max_batch = batch; c.batch_slot_ctx = 1024;
        return c;
    };
    Ling33Engine alone;
    alone.init(cfg(1));
    // The first chat keeps the big slot busy. The others fill theirs after 24, 1 and 524 words; the last has room.
    std::vector<Chat> chats{{300, 1500, 0.0f}, {1000, 200, 0.0f}, {1023, 200, 0.0f}, {500, 600, 1.0f}, {400, 100, 0.0f}};
    for (auto& c : chats) run(alone, c, c.want);
    Ling33Engine e;
    check(e.init(cfg(5)) && e.max_batch_size() == 5, "five chats fit");
    std::vector<std::thread> others;
    run(e, chats[0], chats[0].out, [&](int32_t) {
        for (size_t i = others.size() + 1; i < chats.size(); ++i) others.emplace_back([&, i] { run(e, chats[i], chats[i].out); });
        return true;
    });
    for (auto& t : others) t.join();
    for (auto& c : chats) {
        check(static_cast<int>(c.out.size()) == c.limit, "the reply has its full length");
        check(c.out == c.want, "and the words it has alone");
        check(c.t.prompt_tokens == c.words && c.t.generated_tokens == c.limit, "counts leave out the move");
    }

    // Stopped on the word that fills its slot, a chat ends at once and not after the one in the big slot.
    Chat stopped{1000, 200, 0.0f};
    std::atomic<bool> first_ends{false};
    bool waited = true;
    std::thread stops;
    run(e, chats[0], chats[0].out, [&](int32_t) {
        if (!stops.joinable()) stops = std::thread([&] {
            int n = 0;
            run(e, stopped, stopped.out, [&](int32_t) { return ++n < 24; });
            waited = first_ends;
        });
        return true;
    });
    first_ends = true;
    stops.join();
    check(!waited, "a stopped chat doesn't wait for the big slot");
    check(stopped.out.size() == 24 && stopped.t.prompt_tokens == 1000, "and keeps what it wrote");
    check(chats[0].out == chats[0].want, "the other chat goes on");
}

// The drafter must see the same after a saved chat as after reading it all.
static void drafter_memory() {
    std::vector<uint64_t> drafts, seen[2];
    t_drafts = &drafts;
    const auto first = words(200, 60), other = words(150, 61);
    auto next = first;
    for (int w : words(30, 62)) next.push_back(w);
    for (int slots : {0, 3}) {
        Ling33Engine e;
        e.init(config(0, 1, 256, slots));
        ask(e, first, 0.0f, true);
        ask(e, other, 0.0f, true);
        drafts.clear();
        ask(e, next, 0.0f, true);
        seen[slots != 0] = drafts;
    }
    check(!seen[0].empty() && seen[0] == seen[1], "the drafter sees the same after a saved chat");
}

// A second chat joins one that started alone. The first then gets another turn.
// With top_k 1 a sampled reply has the same words whatever random numbers it draws.
static void joined_chat(bool draft = false, float temperature = 0.0f) {
    auto cfg = [](int rank, int world, int batch) {
        auto c = config(rank, world, 256, 3);
        c.max_batch = batch;
        return c;
    };
    auto run = [draft, temperature](Ling33Engine& e, const std::vector<int32_t>& prompt, int limit, std::function<bool(int32_t)> on_token = nullptr) {
        std::vector<int32_t> out;
        SamplingParams sp;
        sp.temperature = temperature; sp.top_k = 1; sp.max_tokens = limit; sp.use_dspark = draft && limit == 400;
        e.generate(prompt, sp, out, nullptr, std::move(on_token));
        return out;
    };
    Ling33Engine alone;
    alone.init(cfg(0, 1, 1));
    const auto first = words(300, 70), other = words(200, 71);
    std::vector<uint64_t> expected, got_taps;
    if (draft) g_taps = &expected;
    const auto want = run(alone, first, 400);
    g_taps = nullptr;
    const auto want_other = run(alone, other, 60);
    auto next = first;
    next.insert(next.end(), want.begin(), want.end());
    for (int w : words(30, 72)) next.push_back(w);
    const auto want_next = run(alone, next, 40);
    for (int world : {1, 2}) {
        std::thread second([&] {
            if (world == 1) return;
            t_rank = 1;
            Ling33Engine e;
            e.init(cfg(1, 2, 2));
            e.run_worker_loop();
        });
        Ling33Engine e;
        check(e.init(cfg(0, world, 2)) && e.max_batch_size() == 2, "two chats fit");
        got_taps.clear();
        if (draft) g_taps = &got_taps;
        g_shared = false;
        g_resumed = false;
        std::thread joins;
        std::vector<int32_t> got_other;
        const auto got = run(e, first, 400, [&](int32_t) {
            if (!joins.joinable()) joins = std::thread([&] { got_other = run(e, other, 60); });
            return true;
        });
        joins.join();
        if (draft) {
            g_taps = nullptr;
            const size_t n = first.size() + got.size() - 1;
            check(got_taps.size() >= n && expected.size() >= n &&
                  std::equal(expected.begin(), expected.begin() + n, got_taps.begin()), "draft inputs match solo at every committed position");
            check(g_shared, "the chats shared a batch");
            check(g_resumed, "the long reply resumes drafting when alone");
            check(e.dspark_len() >= int(first.size() + got.size()) - 1, "all committed rows reached the draft ring");
        }
        check(got == want, "the first chat goes on as if alone");
        check(got_other == want_other, "so does the one that joins");
        check(run(e, next, 40) == want_next, "and the next turn");
        e.stop_workers();
        second.join();
    }
}

// LING33_MAX_BATCH set on one Spark only: both must start with the same number of chats.
static void uneven_batch() {
    for (auto [head, peer] : {std::pair{1, 0}, {0, 1}, {3, 5}}) {
        auto cfg = [&, h = head, p = peer](int rank) {
            auto c = config(rank, 2, 256, 0);
            c.max_batch = rank ? p : h;
            return c;
        };
        int peer_slots = -1;
        std::thread second([&] {
            t_rank = 1;
            Ling33Engine e;
            if (e.init(cfg(1))) peer_slots = e.max_batch_size();
        });
        Ling33Engine e;
        const bool up = e.init(cfg(0));
        second.join();
        check(up && peer_slots == e.max_batch_size() && peer_slots == (head && peer ? std::min(head, peer) : 1), "both Sparks keep the smaller number of chats");
    }
}

// While long prompts are read, the other chats go on. They are read into small slots, or into the big one.
static void read_pause() {
    auto run = [](Ling33Engine& e, const std::vector<int32_t>& prompt, int limit, std::function<bool(int32_t)> on_token = nullptr) {
        std::vector<int32_t> out;
        SamplingParams sp;
        sp.temperature = 0.0f; sp.max_tokens = limit; sp.use_dspark = false;
        e.generate(prompt, sp, out, nullptr, std::move(on_token));
        return out;
    };
    const auto first = words(300, 80), writer = words(200, 81);
    auto prompt = words(3000, 82), prompt2 = words(1500, 83);
    prompt[1499] = kEosTokId; // the end of a system prompt, which is read and saved by itself
    Ling33Engine alone;
    alone.init(config(0, 1));
    const auto want_first = run(alone, first, 30), want_writer = run(alone, writer, 900), want = run(alone, prompt, 40), want2 = run(alone, prompt2, 40);
    for (int world : {1, 2})
        for (int slot_words : {8192, 1024}) {
            auto cfg = [&](int rank) {
                auto c = config(rank, world, 4096, 3);
                c.max_batch = 4; c.batch_slot_ctx = slot_words;
                return c;
            };
            std::thread second([&] {
                if (world == 1) return;
                t_rank = 1;
                Ling33Engine e;
                e.init(cfg(1));
                e.run_worker_loop();
            });
            Ling33Engine e;
            check(e.init(cfg(0)) && e.max_batch_size() == 4, "four chats fit");
            g_read = g_longest_read = 0;
            std::thread writes, reads, reads2;
            std::vector<int32_t> got_writer, got, got2;
            const auto got_first = run(e, first, 30, [&](int32_t) {
                if (!writes.joinable()) writes = std::thread([&] {
                    got_writer = run(e, writer, 900, [&](int32_t) {
                        if (!reads.joinable()) { // both wait at the same time, and are read one after the other
                            reads = std::thread([&] { got = run(e, prompt, 40); });
                            reads2 = std::thread([&] { got2 = run(e, prompt2, 40); });
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        }
                        return true;
                    });
                });
                return true;
            });
            writes.join();
            reads.join();
            reads2.join();
            check(g_longest_read <= 2048, "the others wait for 2,048 words at most");
            check(got_first == want_first && got_writer == want_writer && got == want && got2 == want2, "all chats write what they write alone");
            e.stop_workers();
            second.join();
        }
}

static void cancel_prefill() {
    auto prompt = words(1200, 91);
    prompt[700] = kEosTokId; // cancel inside the separately saved system prompt
    Ling33Engine clean;
    clean.init(config(0, 1));
    const auto want = ask(clean, prompt, 0, false);
    for (int world : {1, 2}) for (int mode : {0, 1, 2}) {
        auto cfg = [&](int rank) {
            auto c = config(rank, world, 256, 3);
            c.max_batch = mode ? 2 : 1;
            c.batch_slot_ctx = 4096;
            return c;
        };
        std::thread worker([&] {
            if (world == 1) return;
            t_rank = 1;
            Ling33Engine peer;
            peer.init(cfg(1));
            peer.run_worker_loop();
        });
        Ling33Engine e;
        e.init(cfg(0));
        auto retry = [&] {
            SamplingParams sp;
            sp.max_tokens = 40; sp.use_dspark = false;
            std::vector<int32_t> out;
            g_read = 0;
            sp.cancel_prefill = [] { return g_read.load() >= 256; };
            int sent = 0;
            bool ok = e.generate(prompt, sp, out, nullptr, [&](int32_t) { ++sent; return true; });
            check(!ok && out.empty() && !sent, "stop before sampling or streaming");
            StepTiming t;
            sp.cancel_prefill = [] { return false; };
            ok = e.generate(prompt, sp, out, &t);
            check(ok && t.cached_tokens == 256 && out == want, "reuse only the piece read, release slot and resume");
        };
        if (mode < 2) { // solo or scheduler slot zero
            retry();
            SamplingParams sp;
            sp.max_tokens = 1;
            sp.cancel_prefill = [] { return g_read.load() >= 100; };
            g_read = 0;
            std::vector<int32_t> out;
            check(!e.generate(words(100, 92), sp, out, nullptr) && out.empty(), "check the final piece before sampling");
        }
        else {
            SamplingParams writer;
            writer.max_tokens = 900; writer.use_dspark = false;
            std::vector<int32_t> out;
            bool tried = false;
            e.generate(words(100, 90), writer, out, nullptr, [&](int32_t) {
                if (!tried) { tried = true; retry(); } // keep the big slot busy
                return true;
            });
            check(tried && out.size() == 900, "the other chat continues");
        }
        e.stop_workers();
        worker.join();
    }
}

int main(int argc, char** argv) {
    const std::string name = argc > 1 ? argv[1] : "";
    if (name == "two-sparks") two_sparks();
    else if (name == "full-slot") full_slot();
    else if (name == "long-read") long_read();
    else if (name == "saved-chats") saved_chats();
    else if (name == "crowded-chats") crowded_chats();
    else if (name == "copy") copy();
    else if (name == "prompt-reuse") prompt_reuse();
    else if (name == "one-turn-line") one_turn_line();
    else if (name == "context-end") context_end();
    else if (name == "drafter-memory") drafter_memory();
    else if (name == "joined-chat") joined_chat();
    else if (name == "resume-draft") joined_chat(true);
    else if (name == "resume-draft-sampled") joined_chat(true, 0.6f);
    else if (name == "uneven-batch") uneven_batch();
    else if (name == "read-pause") read_pause();
    else if (name == "cancel-prefill") cancel_prefill();
    else check(false, "no such check");
    return g_bad ? 1 : 0;
}
