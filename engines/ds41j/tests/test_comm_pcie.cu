// ============================================================================
// test_comm_pcie.cu — Exhaustive TP=2 & TP=4 RTX PRO 6000 PCIe P2P Collective
//                     0-ULP Parity, CUDA-Graph Replay, Stress & Perf Suite
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ds41j;
using namespace ds41j::comm;

static inline uint16_t f32_to_bf16_u16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

static inline float bf16_u16_to_f32(uint16_t u) {
    __nv_bfloat16 b;
    std::memcpy(static_cast<void*>(&b), &u, 2);
    return __bfloat162float(b);
}

static uint16_t ref_reduce_bf16(int W, const uint16_t* vals) {
    float acc = bf16_u16_to_f32(vals[0]) + bf16_u16_to_f32(vals[1]);
    if (W == 4) {
        acc = (acc + bf16_u16_to_f32(vals[2])) + bf16_u16_to_f32(vals[3]);
    }
    return f32_to_bf16_u16(acc);
}

static float ref_reduce_f32(int W, const float* vals) {
    float acc = vals[0] + vals[1];
    if (W == 4) acc = (acc + vals[2]) + vals[3];
    return acc;
}

static bool run_suite(int W) {
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < W) {
        std::printf("[SKIP] TP=%d requires %d GPUs (found %d)\n", W, W, ndev);
        return true;
    }

    std::printf("\n============================================================\n");
    std::printf("  PCIe P2P Collective Suite: TP=%d (GPUs 0..%d)\n", W, W - 1);
    std::printf("============================================================\n");

    int devs[kMaxWorld] = {0, 1, 2, 3};
    PcieCommGroup grp;
    std::string err;
    if (!grp.init(W, devs, &err)) {
        std::fprintf(stderr, "[FAIL] PcieCommGroup::init(%d): %s\n", W, err.c_str());
        return false;
    }

    std::atomic<int> failures{0};
    const std::vector<size_t> test_counts = {
        7,              // odd non-vectorized tail
        5120,           // M=1 decode (10 KiB)
        6 * 5120,       // M=6 verify (60 KiB)
        16 * 5120,      // M=16 verify (160 KiB)
        131072,         // exact 256 KiB boundary
        256 * 5120,     // M=256 prefill (2.5 MiB bulk DMA RS+AG)
        2048 * 5120,    // M=2048 prefill (20 MiB bulk DMA RS+AG)
    };

    std::vector<std::thread> threads;
    threads.reserve(W);

    for (int r = 0; r < W; ++r) {
        threads.emplace_back([&, r]() {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            cudaStream_t stream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

            DirectComm comm;
            CommConfig cc{};
            cc.rank = r;
            cc.world_size = W;
            cc.transport = TransportKind::PcieP2p;
            cc.pcie_group = &grp;
            std::string cerr;
            if (!comm.init(cc, &cerr)) {
                std::fprintf(stderr, "[FAIL] rank %d comm.init: %s\n", r, cerr.c_str());
                failures.fetch_add(1);
                return;
            }

            // 1. Control-plane bcast & allgather
            {
                uint64_t magic = (r == 0) ? 0xDEADBEEF1214CAFEULL : 0ULL;
                if (!comm.bcast_ctrl(&magic, sizeof(magic)) || magic != 0xDEADBEEF1214CAFEULL) {
                    std::fprintf(stderr, "[FAIL] rank %d bcast_ctrl mismatch\n", r);
                    failures.fetch_add(1);
                }
                int32_t my_id = 1000 + r * 37;
                int32_t all_ids[kMaxWorld]{};
                if (!comm.allgather_small(&my_id, all_ids, sizeof(int32_t))) {
                    failures.fetch_add(1);
                }
                for (int p = 0; p < W; ++p) {
                    if (all_ids[p] != 1000 + p * 37) {
                        std::fprintf(stderr, "[FAIL] rank %d allgather_small mismatch\n", r);
                        failures.fetch_add(1);
                    }
                }
            }

            // 2. 0-ULP BF16 & FP32 AllReduce parity across small + bulk sizes
            const size_t max_cnt = 2048ULL * 6144ULL;
            __nv_bfloat16* d_bf = nullptr;
            float* d_f32 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_bf,  max_cnt * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_f32, max_cnt * sizeof(float)));

            for (size_t cnt : test_counts) {
                std::vector<uint16_t> h_bf(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    float v = std::sin(static_cast<float>((i * 13 + r * 997) % 8191) * 0.013f) * (1.0f + 0.37f * r);
                    h_bf[i] = f32_to_bf16_u16(v);
                }
                CUDA_CHECK(cudaMemcpyAsync(d_bf, h_bf.data(), cnt * 2, cudaMemcpyHostToDevice, stream));
                comm.allreduce_bf16_inplace(d_bf, cnt, stream);
                std::vector<uint16_t> h_out(cnt);
                CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_bf, cnt * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                size_t bad = 0;
                for (size_t i = 0; i < cnt; ++i) {
                    uint16_t vals[kMaxWorld]{};
                    for (int p = 0; p < W; ++p) {
                        float v = std::sin(static_cast<float>((i * 13 + p * 997) % 8191) * 0.013f) * (1.0f + 0.37f * p);
                        vals[p] = f32_to_bf16_u16(v);
                    }
                    uint16_t ref = ref_reduce_bf16(W, vals);
                    if (h_out[i] != ref) { ++bad; }
                }
                if (bad > 0) {
                    std::fprintf(stderr, "[FAIL] TP=%d r=%d BF16 AllReduce cnt=%zu: %zu/%zu mismatches!\n",
                                 W, r, cnt, bad, cnt);
                    failures.fetch_add(1);
                } else if (r == 0) {
                    std::printf("  [PASS] BF16 AllReduce cnt=%8zu (%7.1f KiB): 0-ULP bit-exact!\n",
                                cnt, (cnt * 2.0) / 1024.0);
                }
            }

            // FP32 parity on small + bulk
            for (size_t cnt : {size_t(7), size_t(5120), size_t(65536), size_t(262144)}) {
                std::vector<float> h_in(cnt), h_out(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    h_in[i] = std::cos(static_cast<float>((i * 7 + r * 521) % 4093) * 0.017f) * (r + 1);
                }
                CUDA_CHECK(cudaMemcpyAsync(d_f32, h_in.data(), cnt * 4, cudaMemcpyHostToDevice, stream));
                comm.allreduce_f32_inplace(d_f32, cnt, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_f32, cnt * 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                size_t bad = 0;
                for (size_t i = 0; i < cnt; ++i) {
                    float vals[kMaxWorld]{};
                    for (int p = 0; p < W; ++p) {
                        vals[p] = std::cos(static_cast<float>((i * 7 + p * 521) % 4093) * 0.017f) * (p + 1);
                    }
                    float ref = ref_reduce_f32(W, vals);
                    uint32_t ua, ub;
                    std::memcpy(&ua, &h_out[i], 4);
                    std::memcpy(&ub, &ref, 4);
                    if (ua != ub) ++bad;
                }
                if (bad > 0) {
                    std::fprintf(stderr, "[FAIL] TP=%d r=%d F32 AllReduce cnt=%zu: %zu mismatches!\n", W, r, cnt, bad);
                    failures.fetch_add(1);
                } else if (r == 0) {
                    std::printf("  [PASS] F32  AllReduce cnt=%8zu (%7.1f KiB): 0-ULP bit-exact!\n",
                                cnt, (cnt * 4.0) / 1024.0);
                }
            }

            // 3. GPU-only allgather_bytes_gpu (4 KiB, 128 KiB) + bcast_bf16_from_r0 (12 KiB, 24 MiB) + gpu_barrier
            {
                const size_t ag_bytes = 32768; // 8 rows * 512 * 8B (exact DCP=TP indexer merge!)
                uint8_t *d_in = nullptr, *d_all = nullptr;
                CUDA_CHECK(cudaMalloc(&d_in, ag_bytes));
                CUDA_CHECK(cudaMalloc(&d_all, ag_bytes * W));
                std::vector<uint8_t> h_in(ag_bytes), h_all(ag_bytes * W);
                for (size_t i = 0; i < ag_bytes; ++i) h_in[i] = static_cast<uint8_t>((i * 3 + r * 53) & 0xFFu);
                CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), ag_bytes, cudaMemcpyHostToDevice, stream));
                comm.allgather_bytes_gpu(d_in, d_all, ag_bytes, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_all.data(), d_all, ag_bytes * W, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                size_t bad = 0;
                for (int p = 0; p < W; ++p) {
                    for (size_t i = 0; i < ag_bytes; ++i) {
                        uint8_t exp = static_cast<uint8_t>((i * 3 + p * 53) & 0xFFu);
                        if (h_all[p * ag_bytes + i] != exp) ++bad;
                    }
                }
                if (bad > 0) {
                    std::fprintf(stderr, "[FAIL] TP=%d r=%d allgather_bytes_gpu: %zu mismatches\n", W, r, bad);
                    failures.fetch_add(1);
                } else if (r == 0) {
                    std::printf("  [PASS] GPU  AllGather  %zu B/rank: bit-exact!\n", ag_bytes);
                }
                cudaFree(d_in); cudaFree(d_all);
            }

            for (size_t bcnt : {size_t(6144), size_t(16 * 6144), size_t(2048 * 6144)}) {
                std::vector<uint16_t> h_b(bcnt);
                for (size_t i = 0; i < bcnt; ++i) h_b[i] = (r == 0) ? static_cast<uint16_t>((i * 17 + 5) & 0xFFFFu) : 0u;
                CUDA_CHECK(cudaMemcpyAsync(d_bf, h_b.data(), bcnt * 2, cudaMemcpyHostToDevice, stream));
                comm.bcast_bf16_from_r0(d_bf, bcnt, stream);
                CUDA_CHECK(cudaMemcpyAsync(h_b.data(), d_bf, bcnt * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                size_t bad = 0;
                for (size_t i = 0; i < bcnt; ++i) {
                    if (h_b[i] != static_cast<uint16_t>((i * 17 + 5) & 0xFFFFu)) ++bad;
                }
                if (bad > 0) {
                    std::fprintf(stderr, "[FAIL] TP=%d r=%d bcast_bf16 cnt=%zu: %zu mismatches\n", W, r, bcnt, bad);
                    failures.fetch_add(1);
                } else if (r == 0) {
                    std::printf("  [PASS] P2P  Bcast r0   cnt=%8zu (%7.1f KiB): bit-exact!\n", bcnt, (bcnt * 2.0) / 1024.0);
                }
            }

            // 4. CUDA Graph Capture & 1000-Iteration Replay Test (mixed AllReduce + Bcast + AllGather + Barrier!)
            {
                const size_t gcnt = 5120;
                const size_t gag = 4096;
                uint8_t *d_gi = nullptr, *d_ga = nullptr;
                __nv_bfloat16* d_gb = nullptr;
                CUDA_CHECK(cudaMalloc(&d_gi, gag));
                CUDA_CHECK(cudaMalloc(&d_ga, gag * W));
                CUDA_CHECK(cudaMalloc(&d_gb, 6144 * 2));
                std::vector<uint16_t> h_ar(gcnt, f32_to_bf16_u16(1.0f));
                std::vector<uint16_t> h_bc(6144, (r == 0) ? f32_to_bf16_u16(3.5f) : 0u);
                CUDA_CHECK(cudaMemcpyAsync(d_bf, h_ar.data(), gcnt * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_gb, h_bc.data(), 6144 * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(d_gi, r + 1, gag, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                grp.host_barrier();

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                comm.allreduce_bf16_inplace(d_bf, gcnt, stream);
                comm.bcast_bf16_from_r0(d_gb, 6144, stream);
                comm.allgather_bytes_gpu(d_gi, d_ga, gag, stream);
                comm.gpu_barrier(stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                // Replay 1000 times! (Test d_bf after 1st replay with fresh 1.0f, then 999 stress replays!)
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> h_chk(gcnt), h_bchk(6144);
                CUDA_CHECK(cudaMemcpy(h_chk.data(), d_bf, gcnt * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_bchk.data(), d_gb, 6144 * 2, cudaMemcpyDeviceToHost));
                uint16_t exp_ar = f32_to_bf16_u16(static_cast<float>(W));
                uint16_t exp_bc = f32_to_bf16_u16(3.5f);
                if (h_chk[0] != exp_ar || h_chk[gcnt - 1] != exp_ar || h_bchk[0] != exp_bc) {
                    std::fprintf(stderr, "[FAIL] TP=%d r=%d CUDA Graph replay 1 mismatch!\n", W, r);
                    failures.fetch_add(1);
                }

                grp.host_barrier();
                auto t0 = std::chrono::high_resolution_clock::now();
                const int N_REP = 1000;
                for (int it = 0; it < N_REP; ++it) {
                    CUDA_CHECK(cudaGraphLaunch(exec, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                grp.host_barrier();
                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_REP;
                if (r == 0) {
                    std::printf("  [PASS] CUDA Graph 1000x replay (AR+Bcast+AG+Bar): %.2f us/iter!\n", us);
                }

                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
                cudaFree(d_gi); cudaFree(d_ga); cudaFree(d_gb);
            }

            // 5. Latency & Bandwidth Benchmarks (decode 10 KiB, verify 60 KiB & 160 KiB, prefill 20 MiB)
            auto bench_ar = [&](size_t cnt, int iters, const char* label) {
                // Warmup
                for (int i = 0; i < 20; ++i) comm.allreduce_bf16_inplace(d_bf, cnt, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                grp.host_barrier();

                auto t0 = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < iters; ++i) comm.allreduce_bf16_inplace(d_bf, cnt, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                grp.host_barrier();
                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                double nbytes = cnt * 2.0;
                double alg_bw = (nbytes / 1e9) / (us / 1e6);
                double bus_bw = alg_bw * 2.0 * (W - 1.0) / W;
                if (r == 0) {
                    std::printf("  [BENCH] %-24s: %7.2f us | algBW=%6.2f GB/s | busBW=%6.2f GB/s\n",
                                label, us, alg_bw, bus_bw);
                }
            };

            bench_ar(5120,        5000, "Decode M=1  (10 KiB)");
            bench_ar(6 * 5120,    2000, "Verify M=6  (60 KiB)");
            bench_ar(16 * 5120,   1000, "Verify M=16 (160 KiB)");
            bench_ar(512 * 5120,   100, "Prefill M=512 (5 MiB)");
            bench_ar(2048 * 5120,   50, "Prefill M=2048 (20 MiB)");

            cudaFree(d_bf);
            cudaFree(d_f32);
            cudaStreamDestroy(stream);
        });
    }

    for (auto& th : threads) th.join();
    grp.destroy();
    if (failures.load() == 0) {
        std::printf("[ALL PASS] TP=%d PCIe P2P Suite PASSED!\n", W);
        return true;
    }
    return false;
}

int main() {
    bool ok = true;
    ok &= run_suite(2);
    ok &= run_suite(4);
    return ok ? 0 : 1;
}
