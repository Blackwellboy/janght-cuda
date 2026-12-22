// Multi-rank RoCE transport test: exactness of every collective, CUDA graph replay and latency.
//   On the Sparks, one process per rank:  test_comm_mesh <rank> <rank0_ip> [dev0,dev1|auto] [port] [world=4]
//   Without a network (tests/mock_verbs):  test_comm_mesh --threads [world=4]
//     All ranks then share one GPU. Exchanges driven by the GPU wait inside a kernel, and one GPU does not promise to start
//     the kernel the others wait for, so this mode can stall. TEST_STALL_REPORT=<seconds> says whether that happened.
//     DS41J_ROCE_RING=0 has no waiting kernels. Every rank pins its proxy thread to the same core; prevent it with taskset.
#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ds41j;
using namespace ds41j::comm;

namespace {

uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
// Mixed signs and exponents, so a wrong order of summation or an extra rounding shows up in the bits.
float value(int rank, size_t i, uint32_t salt) {
    const uint32_t h = mix(static_cast<uint32_t>(i) * 4u + static_cast<uint32_t>(rank) + salt * 7919u);
    const float m = 1.0f + static_cast<float>(h & 127u) / 128.0f;
    const float e = static_cast<float>(1u << ((h >> 8) & 7u)) / 16.0f;
    return (h & 0x10000u) ? -m * e : m * e;
}
uint16_t bits(__nv_bfloat16 v) { uint16_t u; std::memcpy(&u, &v, 2); return u; }

struct Check {
    int rank; int failures = 0;
    void operator()(bool ok, const char* what, size_t n, size_t bad) {
        if (!ok) { ++failures; std::fprintf(stderr, "Rank %d FAIL %s n=%zu bad=%zu\n", rank, what, n, bad); }
        else if (rank == 0) std::printf("  ok %-34s n=%zu\n", what, n);
    }
};
// Waits for this rank's stream only: with --threads a device-wide wait would also wait for kernels that wait for this rank.
template <class T> std::vector<T> to_host(const T* d, size_t n, cudaStream_t st) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T> T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));   // cudaMemcpy may return before pageable data has landed
    return d;
}

DirectComm* volatile g_comm[kMaxWorld]{};

int run_rank(const CommConfig& cfg, bool bench) {
    const int R = cfg.rank, W = cfg.world_size;
    DirectComm comm;
    std::string err;
    if (!comm.init(cfg, &err)) { std::fprintf(stderr, "Rank %d init failed: %s\n", R, err.c_str()); return 1; }
    g_comm[R] = &comm;
    Check check{R};
    cudaStream_t st = nullptr;
    if (const char* e = std::getenv("TEST_STREAM_SKIP")) {   // --threads: moves the ranks' streams to other hardware queues
        for (int i = 0; i < std::atoi(e); ++i) { cudaStream_t skip; CUDA_CHECK(cudaStreamCreateWithFlags(&skip, cudaStreamNonBlocking)); }
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // --threads: the ranks share one CUDA context, and cudaFree/cudaMalloc wait for every kernel in it, also for one that
    // waits for this rank. So all ranks finish allocating before any of them starts an exchange.
    auto ready = [&] { comm.tcp_barrier(); };

    auto bf16_in = [&](int r, size_t n, uint32_t salt) {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(value(r, i, salt));
        return v;
    };
    auto sum_ref = [&](size_t i, uint32_t salt) {
        float f = 0.0f;
        for (int r = 0; r < W; ++r) { const float v = __bfloat162float(__float2bfloat16(value(r, i, salt))); f = r ? f + v : v; }
        return f;
    };

    uint32_t salt = 1;
    // graph-sized, unaligned, 1 MiB edge, bulk, and larger than one staging slot
    for (size_t n : {size_t{5120}, size_t{30720}, size_t{15362}, size_t{524288}, size_t{524289}, size_t{1000001}, size_t{10485760}, size_t{31000007}}) {
        ++salt;
        auto* d = to_dev(bf16_in(R, n, salt));
        ready();
        comm.allreduce_bf16_inplace(d, n, st);
        const auto h = to_host(d, n, st);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += bits(h[i]) != bits(__float2bfloat16(sum_ref(i, salt)));
        check(bad == 0, "allreduce_bf16", n, bad);
        cudaFree(d);
    }
    for (size_t n : {size_t{777}, size_t{4000003}}) {
        std::vector<float> in(n);
        for (size_t i = 0; i < n; ++i) in[i] = value(R, i, 50) * 1.0001f;
        auto* a = to_dev(in);
        auto* b = to_dev(in);
        __nv_bfloat16* c = nullptr;
        CUDA_CHECK(cudaMalloc(&c, n * 2));
        ready();
        comm.allreduce_f32_inplace(a, n, st);
        comm.allreduce_f32_to_bf16(b, c, n, st);
        const auto ha = to_host(a, n, st);
        const auto hc = to_host(c, n, st);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            for (int r = 0; r < W; ++r) { const float v = value(r, i, 50) * 1.0001f; f = r ? f + v : v; }
            bad += (std::memcmp(&f, &ha[i], 4) != 0) || bits(hc[i]) != bits(__float2bfloat16(f));
        }
        check(bad == 0, "allreduce_f32 / f32_to_bf16", n, bad);
        cudaFree(a); cudaFree(b); cudaFree(c);
    }
    for (size_t n : {size_t{33}, size_t{8273920}}) {   // the second is the Markov table size per rank at TP=4
        auto* in = to_dev(bf16_in(R, n, 60));
        __nv_bfloat16* out = nullptr;
        CUDA_CHECK(cudaMalloc(&out, n * 2 * static_cast<size_t>(W)));
        ready();
        for (int bytes = 0; bytes < 2; ++bytes) {
            CUDA_CHECK(cudaMemset(out, 0, n * 2 * static_cast<size_t>(W)));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            if (bytes) comm.allgather_bytes_gpu(in, out, n * 2, st);
            else       comm.allgather_bf16(in, out, n, st);
            const auto h = to_host(out, n * static_cast<size_t>(W), st);
            size_t bad = 0;
            for (int r = 0; r < W; ++r) for (size_t i = 0; i < n; ++i)
                bad += bits(h[static_cast<size_t>(r) * n + i]) != bits(__float2bfloat16(value(r, i, 60)));
            check(bad == 0, bytes ? "allgather_bytes_gpu" : "allgather_bf16", n, bad);
        }
        cudaFree(in); cudaFree(out);
    }
    // Reading prompts with the rows split (DS41J_SPARK_SHARD=1 with four ranks): both exchanges queued on a stream, in turns.
    if (!comm.ring_bulk_ok() && R == 0) std::printf("  skipped: queued bulk exchanges need DS41J_SPARK_SHARD=1\n");
    if (comm.ring_bulk_ok()) for (size_t n : {size_t{64} * 16, size_t{320} * 5120, size_t{1024} * 5120, size_t{1300} * 5120}) {
        const size_t all = n * static_cast<size_t>(W);
        auto* in = to_dev(bf16_in(R, all, 65));
        __nv_bfloat16 *seg = nullptr, *out = nullptr;
        CUDA_CHECK(cudaMalloc(&seg, n * 2)); CUDA_CHECK(cudaMalloc(&out, all * 2));
        ready();
        const auto t0 = std::chrono::steady_clock::now();
        for (int turn = 0; turn < 3; ++turn) {
            comm.reduce_scatter_bf16(in, seg, n, st);
            comm.allgather_bf16(seg, out, n, st);
        }
        const auto h = to_host(out, all, st);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3.0;
        size_t bad = 0;
        for (size_t i = 0; i < all; ++i) bad += bits(h[i]) != bits(__float2bfloat16(sum_ref(i, 65)));
        check(bad == 0, "queued reduce_scatter + allgather", n, bad);
        if (R == 0) std::printf("     %.2f ms a pair\n", ms);
        // In place, as the engine does it: the shard is written over this rank's part of the input.
        ready();
        comm.reduce_scatter_bf16(in, in + static_cast<size_t>(R) * n, n, st);
        comm.allgather_bf16(in + static_cast<size_t>(R) * n, in, n, st);
        const auto hi = to_host(in, all, st);
        bad = 0;
        for (size_t i = 0; i < all; ++i) bad += bits(hi[i]) != bits(__float2bfloat16(sum_ref(i, 65)));
        check(bad == 0, "the same in place", n, bad);
        cudaFree(in); cudaFree(seg); cudaFree(out);
    }
    for (size_t n : {size_t{3174}, size_t{100000}, size_t{26000001}}) {
        auto* d = to_dev(bf16_in(R, n, 70));
        ready();
        comm.bcast_bf16_from_r0(d, n, st);
        const auto h = to_host(d, n, st);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += bits(h[i]) != bits(__float2bfloat16(value(0, i, 70)));
        check(bad == 0, "bcast_bf16_from_r0", n, bad);
        cudaFree(d);
    }
    if (!comm.ring_active() && R == 0) std::printf("  skipped: ring_exchange_raw and graph replay need DS41J_ROCE_RING=1\n");
    if (comm.ring_active()) for (size_t n : {size_t{16}, size_t{128}, size_t{8192}}) {   // elements of 2 bytes
        auto* in = to_dev(bf16_in(R, n, 80));
        __nv_bfloat16* out = nullptr;
        CUDA_CHECK(cudaMalloc(&out, n * 2 * static_cast<size_t>(W)));
        ready();
        comm.ring_exchange_raw(in, out, n * 2, st);
        const auto h = to_host(out, n * static_cast<size_t>(W - 1), st);
        size_t bad = 0;
        for (int k = 0; k < W - 1; ++k) for (size_t i = 0; i < n; ++i)
            bad += bits(h[static_cast<size_t>(k) * n + i]) != bits(__float2bfloat16(value(comm.peer_rank(k), i, 80)));
        check(bad == 0, "ring_exchange_raw", n, bad);
        cudaFree(in); cudaFree(out);
    }
    for (size_t n : {size_t{1}, size_t{1000}, size_t{40000}}) {   // 160 KB goes over TCP
        std::vector<uint32_t> in(n), out(n * static_cast<size_t>(W));
        for (size_t i = 0; i < n; ++i) in[i] = mix(static_cast<uint32_t>(i) + 1000u * static_cast<uint32_t>(R));
        const bool sent = comm.allgather_small(in.data(), out.data(), n * 4);
        size_t bad = 0;
        for (int r = 0; r < W; ++r) for (size_t i = 0; i < n; ++i)
            bad += out[static_cast<size_t>(r) * n + i] != mix(static_cast<uint32_t>(i) + 1000u * static_cast<uint32_t>(r));
        check(sent && bad == 0, "allgather_small", n, bad);
        std::vector<uint32_t> ctl = in;
        const bool got = comm.bcast_ctrl(ctl.data(), n * 4);
        bad = 0;
        for (size_t i = 0; i < n; ++i) bad += ctl[i] != mix(static_cast<uint32_t>(i));
        check(got && bad == 0, "bcast_ctrl", n, bad);
    }

    // Fused reduce + mHC must equal a plain all-reduce followed by the same kernel without a peer.
    for (int M : {1, 6, 16, 32}) {
        const size_t mk = static_cast<size_t>(M) * kHiddenSize;
        auto* branch = to_dev(bf16_in(R, mk, 90));
        auto* reduced = to_dev(bf16_in(R, mk, 90));
        auto* h4 = to_dev(bf16_in(0, mk * 4, 91));
        auto* nw = to_dev(bf16_in(0, kHiddenSize, 92));
        std::vector<float> f(static_cast<size_t>(M) * 16);
        for (size_t i = 0; i < f.size(); ++i) f[i] = value(0, i, 93) * 0.1f;
        auto* post = to_dev(f); auto* comb = to_dev(f); auto* pre = to_dev(f);
        __nv_bfloat16 *ho[2], *ox[2]; float* rs[2];
        for (int k = 0; k < 2; ++k) {
            CUDA_CHECK(cudaMalloc(&ho[k], mk * 8)); CUDA_CHECK(cudaMalloc(&ox[k], mk * 2)); CUDA_CHECK(cudaMalloc(&rs[k], M * 4));
        }
        ready();
        comm.allreduce_bf16_mhc_post_collapse(branch, h4, post, comb, ho[0], pre, nw, ox[0], rs[0], nullptr, nullptr, M, st);
        comm.allreduce_bf16_inplace(reduced, mk, st);
        kernels::mhc_post_collapse_roce(reduced, nullptr, 0, 2, 0, h4, post, comb, ho[1], pre, nw, ox[1], rs[1],
                                        nullptr, nullptr, nullptr, nullptr, nullptr, M, st);
        const auto a0 = to_host(ho[0], mk * 4, st), a1 = to_host(ho[1], mk * 4, st), b0 = to_host(ox[0], mk, st), b1 = to_host(ox[1], mk, st);
        const auto c0 = to_host(rs[0], static_cast<size_t>(M), st), c1 = to_host(rs[1], static_cast<size_t>(M), st);
        const bool same = std::memcmp(a0.data(), a1.data(), mk * 8) == 0 && std::memcmp(b0.data(), b1.data(), mk * 2) == 0 &&
                          std::memcmp(c0.data(), c1.data(), static_cast<size_t>(M) * 4) == 0;
        check(same, "fused all-reduce + mHC", static_cast<size_t>(M), same ? 0 : 1);
        for (int k = 0; k < 2; ++k) { cudaFree(ho[k]); cudaFree(ox[k]); cudaFree(rs[k]); }
        for (void* p : {(void*)branch, (void*)reduced, (void*)h4, (void*)nw, (void*)post, (void*)comb, (void*)pre}) cudaFree(p);
    }

    // CUDA graph with an odd number of exchanges: replays start on the slot they ended on, which needs the fence.
    if (comm.ring_active()) {
        const size_t n = 30720, ops = 5;
        auto* src = to_dev(bf16_in(R, n, 100));
        std::vector<__nv_bfloat16*> buf(ops);
        for (auto& b : buf) CUDA_CHECK(cudaMalloc(&b, n * 2));
        comm.reset_capture_ring_ops();
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (auto* b : buf) {
            CUDA_CHECK(cudaMemcpyAsync(b, src, n * 2, cudaMemcpyDeviceToDevice, st));
            comm.allreduce_bf16_inplace(b, n, st);
        }
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        const uint64_t ring_ops = comm.take_capture_ring_ops();
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
        ready();
        const uint64_t f0 = comm.mesh_fences();
        size_t bad = 0;
        const int replays = 200;
        for (int it = 0; it < replays; ++it) {
            const auto fresh = bf16_in(R, n, 100 + static_cast<uint32_t>(it % 3));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (it % 20 == 0) {
                for (auto* b : buf) {
                    if (it == 0) break;
                    const auto h = to_host(b, n, st);
                    for (size_t i = 0; i < n; ++i) bad += bits(h[i]) != bits(__float2bfloat16(sum_ref(i, 100 + static_cast<uint32_t>((it - 1) % 3))));
                }
            }
            CUDA_CHECK(cudaMemcpy(src, fresh.data(), n * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            comm.ring_note_submitted(ring_ops);
            CUDA_CHECK(cudaGraphLaunch(ge, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        const bool idle = comm.ring_wait_idle();
        check(idle && bad == 0 && ring_ops == ops, "graph replay x200", ops, bad);
        if (W > 2) check(comm.mesh_fences() - f0 >= static_cast<uint64_t>(replays) - 1, "fences used on slot repeat",
                         static_cast<size_t>(comm.mesh_fences() - f0), 0);
        ready();
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        for (auto* b : buf) cudaFree(b);
        cudaFree(src);
    }

    if (bench && check.failures == 0) {
        for (size_t nb : {size_t{32}, size_t{10240}, size_t{61440}, size_t{122880}, size_t{524288}, size_t{2097152}, size_t{20971520}}) {
            const size_t n = std::max<size_t>(nb / 2, 16);
            auto* d = to_dev(std::vector<__nv_bfloat16>(n, __float2bfloat16(0.0f)));
            const int iters = nb <= 131072 ? 300 : 40;
            std::vector<double> us;
            comm.tcp_barrier();
            for (int i = 0; i < iters + 10; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                comm.allreduce_bf16_inplace(d, n, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
                if (i >= 10) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us.begin(), us.end());
            if (R == 0) std::printf("  [ALLREDUCE W=%d] %8zu B  median %8.1f us  p95 %8.1f us  %6.2f GB/s\n", W, nb,
                                    us[us.size() / 2], us[us.size() * 95 / 100], static_cast<double>(nb) / us[us.size() / 2] / 1e3);
            cudaFree(d);
        }
    }
    int all[kMaxWorld]{};
    // A rank that cannot collect the others' results, or that has failures of its own, must never report a pass.
    const bool gathered = comm.allgather_small(&check.failures, all, sizeof(int));
    int total = gathered ? 0 : 1;
    if (gathered) for (int r = 0; r < W; ++r) total += all[r];
    if (check.failures && !total) total = 1;
    comm.expect_close();
    if (!comm.tcp_barrier()) ++total;
    if (R == 0) std::printf("%s: W=%d rails=%d fences=%llu failures=%d\n", total ? "COMM MESH TEST FAIL" : "COMM MESH TEST PASS", W,
                            comm.active_rails(), static_cast<unsigned long long>(comm.mesh_fences()), total);
    std::fflush(stdout);
    CUDA_CHECK(cudaStreamDestroy(st));
    return total ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <rank> <rank0_ip> [devs|auto] [port] [world] | --threads [world] [port]\n", argv[0]); return 2; }
    CommConfig cfg;
    cfg.transport = TransportKind::RoceTp2;
    if (std::string(argv[1]) == "--threads") {
        setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1);
        setenv("CUDA_MODULE_LOADING", "EAGER", 1);   // loading a kernel on first use also waits for running ones
        cfg.world_size = (argc > 2) ? std::atoi(argv[2]) : 4;
        cfg.peer_ip = "127.0.0.1";
        cfg.tcp_port = (argc > 3) ? std::atoi(argv[3]) : 29677;
        cfg.ib_devs = {"mock0", "mock1"};
        std::vector<std::thread> th;
        std::vector<int> rc(static_cast<size_t>(cfg.world_size), 1);
        for (int r = 0; r < cfg.world_size; ++r) th.emplace_back([&, r] { CommConfig c = cfg; c.rank = r; rc[static_cast<size_t>(r)] = run_rank(c, false); });
        if (const char* e = std::getenv("TEST_STALL_REPORT")) {   // seconds; says which rank everybody is waiting for
            std::thread([W = cfg.world_size, secs = std::atoi(e)] {
                std::this_thread::sleep_for(std::chrono::seconds(secs));
                for (int r = 0; r < W; ++r) {
                    uint64_t a = 0, b = 0, c = 0;
                    if (g_comm[r]) g_comm[r]->ring_progress(a, b, c);
                    std::printf("  [STALL] rank %d: launched %llu, started on the GPU %llu, finished %llu%s\n", r, (unsigned long long)a,
                                (unsigned long long)b, (unsigned long long)c, a > b ? "  <- GPU has not started it" : (b > c ? "  waits for peers" : ""));
                }
                std::fflush(stdout);
                std::_Exit(3);
            }).detach();
        }
        for (auto& t : th) t.join();
        for (int v : rc) if (v) return 1;
        return 0;
    }
    cfg.rank = std::atoi(argv[1]);
    cfg.peer_ip = (argc > 2) ? argv[2] : "";
    if (argc > 3 && std::string(argv[3]) != "auto") {
        std::string s = argv[3];
        for (size_t p = 0; p < s.size();) {
            const size_t c = std::min(s.find(',', p), s.size());
            cfg.ib_devs.push_back(s.substr(p, c - p));
            p = c + 1;
        }
    }
    if (argc > 4) cfg.tcp_port = std::atoi(argv[4]);
    cfg.world_size = (argc > 5) ? std::atoi(argv[5]) : 4;
    return run_rank(cfg, true);
}
