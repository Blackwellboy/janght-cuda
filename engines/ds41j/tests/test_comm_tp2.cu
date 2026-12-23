// Live 2x DGX Spark 200GbE / 400GbE Direct-2 RoCEv2 Latency, Bandwidth & 0-ULP Parity Test
#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ds41j::comm;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <rank 0..W-1> <peer_or_r0_ip> [dev0,dev1|auto|tp4] [port]\n", argv[0]);
        return 1;
    }
    CommConfig cfg;
    cfg.rank = std::atoi(argv[1]);
    const bool is_tp4 = (argc >= 4 && std::string(argv[3]) == "tp4");
    cfg.world_size = is_tp4 ? 4 : 2;
    cfg.transport = is_tp4 ? TransportKind::RoceTp4 : TransportKind::RoceTp2;
    cfg.peer_ip = argv[2];
    if (is_tp4) {
        cfg.all_peer_ips.push_back(argv[2]);
    } else if (argc >= 4 && std::string(argv[3]) != "auto") {
        std::string s = argv[3];
        size_t pos = 0;
        while (pos < s.size()) {
            size_t c = s.find(',', pos);
            if (c == std::string::npos) c = s.size();
            cfg.ib_devs.push_back(s.substr(pos, c - pos));
            pos = c + 1;
        }
    }
    if (argc >= 5) cfg.tcp_port = std::atoi(argv[4]);

    DirectComm comm;
    std::string err;
    if (!comm.init(cfg, &err)) {
        std::fprintf(stderr, "Rank %d DirectComm init failed: %s\n", cfg.rank, err.c_str());
        return 1;
    }
    if (cfg.rank == 0) {
        std::printf("DirectComm TP=%d initialized: active_rails=%d (roce=%d, ring=%d, bulk=%d)\n",
                    cfg.world_size, comm.stats().active_rails, (int)comm.stats().roce_active,
                    (int)comm.ring_active(), (int)comm.ring_bulk_ok());
    }

    auto make_val = [](int r, size_t i) -> __nv_bfloat16 {
        static const float scale[4] = {0.125f, 0.250f, -0.0625f, 0.375f};
        static const size_t mod[4]  = {31, 19, 23, 29};
        return __float2bfloat16(scale[r] * static_cast<float>((i % mod[r]) - (mod[r] / 2)));
    };

    // 1. Exact 0-ULP rank-ordered BF16 AllReduce parity across sizes (10 KiB to 20 MiB)
    const size_t sizes_bytes[] = {
        10240,        // M=1 hidden [1, 5120] BF16 (10 KiB)
        61440,        // M=6 DSpark verify [6, 5120] BF16 (60 KiB)
        122880,       // M=12 verify [12, 5120] BF16 (120 KiB)
        524288,       // 512 KiB
        2097152,      // 2 MiB
        20971520,     // M=2048 prefill [2048, 5120] BF16 (20 MiB!)
    };

    for (size_t nb : sizes_bytes) {
        const size_t count = nb / 2;
        __nv_bfloat16* d_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_buf, nb));
        std::vector<__nv_bfloat16> h_init(count), h_out(count);
        for (size_t i = 0; i < count; ++i) h_init[i] = make_val(cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_buf, h_init.data(), nb, cudaMemcpyHostToDevice));
        comm.allreduce_bf16_inplace(d_buf, count, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_buf, nb, cudaMemcpyDeviceToHost));

        int bad = 0;
        for (size_t i = 0; i < count; ++i) {
            float f0 = __bfloat162float(make_val(0, i));
            float f1 = __bfloat162float(make_val(1, i));
            float s  = f0 + f1;
            if (cfg.world_size == 4) {
                float f2 = __bfloat162float(make_val(2, i));
                float f3 = __bfloat162float(make_val(3, i));
                s = (f0 + f1) + (f2 + f3);
            }
            __nv_bfloat16 exp = __float2bfloat16(s);
            uint16_t u_got, u_exp;
            std::memcpy(&u_got, &h_out[i], 2);
            std::memcpy(&u_exp, &exp, 2);
            if (u_got != u_exp) ++bad;
        }
        if (bad > 0) {
            std::fprintf(stderr, "Rank %d ALLREDUCE PARITY FAIL at %zu B: %d mismatches\n", cfg.rank, nb, bad);
            return 1;
        }

        const int iters = (nb <= 131072) ? 100 : 20;
        for (int i = 0; i < 5; ++i) comm.allreduce_bf16_inplace(d_buf, count, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        comm.tcp_barrier();

        std::vector<double> us_list;
        us_list.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            comm.allreduce_bf16_inplace(d_buf, count, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us_list.begin(), us_list.end());
        double med_us = us_list[us_list.size() / 2];
        double gbps_alg = (static_cast<double>(nb) / (med_us * 1e-6)) / 1e9;
        if (cfg.rank == 0) {
            std::printf("  [TP%d ALLREDUCE]     %8zu B (%7.1f KiB) -> median %7.2f us | %5.2f GB/s (0-ULP PASS)\n",
                        cfg.world_size, nb, nb / 1024.0, med_us, gbps_alg);
        }
        cudaFree(d_buf);
    }

    if (is_tp4) {
        // 2. Test Reduce-Scatter (optimal 2.0x S/link), AllGather, BcastR0, ScatterR0, allgather_small, and CUDA Graph capture!
        const size_t slice_bytes = 5ULL * 1024ULL * 1024ULL; // 5 MiB/rank = 20 MiB total (M=2048/4 = 512 rows x 5120 BF16)
        const size_t slice_elems = slice_bytes / 2;
        __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in,  4ULL * slice_bytes));
        CUDA_CHECK(cudaMalloc(&d_out, 4ULL * slice_bytes));
        std::vector<__nv_bfloat16> h_in(4ULL * slice_elems), h_out(4ULL * slice_elems);
        for (size_t i = 0; i < 4ULL * slice_elems; ++i) h_in[i] = make_val(cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), 4ULL * slice_bytes, cudaMemcpyHostToDevice));

        // 2a. ReduceScatter 0-ULP parity + latency
        comm.reduce_scatter_bf16(d_in, d_out, slice_elems, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, slice_bytes, cudaMemcpyDeviceToHost));
        int bad_rs = 0;
        const size_t base = static_cast<size_t>(cfg.rank) * slice_elems;
        for (size_t i = 0; i < slice_elems; ++i) {
            float s = (__bfloat162float(make_val(0, base + i)) + __bfloat162float(make_val(1, base + i))) +
                      (__bfloat162float(make_val(2, base + i)) + __bfloat162float(make_val(3, base + i)));
            __nv_bfloat16 exp = __float2bfloat16(s);
            uint16_t u0, u1; std::memcpy(&u0, &h_out[i], 2); std::memcpy(&u1, &exp, 2);
            if (u0 != u1) ++bad_rs;
        }
        if (bad_rs > 0) { std::fprintf(stderr, "Rank %d RS4 FAIL: %d mismatches\n", cfg.rank, bad_rs); return 1; }
        for (int i = 0; i < 5; ++i) comm.reduce_scatter_bf16(d_in, d_out, slice_elems, 0);
        CUDA_CHECK(cudaDeviceSynchronize()); comm.tcp_barrier();
        std::vector<double> us_rs;
        for (int i = 0; i < 20; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            comm.reduce_scatter_bf16(d_in, d_out, slice_elems, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            us_rs.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(us_rs.begin(), us_rs.end());
        if (cfg.rank == 0) {
            double med = us_rs[us_rs.size() / 2];
            std::printf("  [TP4 REDUCE_SCATTER] %8zu B slice (%5.1f MiB tot) -> median %7.2f us | %5.2f GB/s wire/dir (0-ULP PASS)\n",
                        slice_bytes, (4.0 * slice_bytes) / 1048576.0, med, (2.0 * slice_bytes / (med * 1e-6)) / 1e9);
        }

        // 2b. AllGather 0-ULP parity + latency (both small 32B/12.8KiB and bulk 5 MiB)
        for (size_t ag_b : {size_t{32}, size_t{12800}, slice_bytes}) {
            const size_t ag_e = ag_b / 2;
            CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), ag_b, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out, 0, 4ULL * ag_b));
            comm.allgather_bf16(d_in, d_out, ag_e, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 4ULL * ag_b, cudaMemcpyDeviceToHost));
            int bad_ag = 0;
            for (int r = 0; r < 4; ++r) {
                for (size_t i = 0; i < ag_e; ++i) {
                    __nv_bfloat16 exp = make_val(r, i);
                    uint16_t u0, u1; std::memcpy(&u0, &h_out[r * ag_e + i], 2); std::memcpy(&u1, &exp, 2);
                    if (u0 != u1) ++bad_ag;
                }
            }
            if (bad_ag > 0) { std::fprintf(stderr, "Rank %d AG4 FAIL at %zu B: %d\n", cfg.rank, ag_b, bad_ag); return 1; }
            const int iters = (ag_b <= 65536) ? 100 : 20;
            for (int i = 0; i < 5; ++i) comm.allgather_bf16(d_in, d_out, ag_e, 0);
            CUDA_CHECK(cudaDeviceSynchronize()); comm.tcp_barrier();
            std::vector<double> us_ag;
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                comm.allgather_bf16(d_in, d_out, ag_e, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                us_ag.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us_ag.begin(), us_ag.end());
            if (cfg.rank == 0) {
                double med = us_ag[us_ag.size() / 2];
                std::printf("  [TP4 ALLGATHER]      %8zu B/rank -> median %7.2f us | %5.2f GB/s out (0-ULP PASS)\n",
                            ag_b, med, (3.0 * ag_b / (med * 1e-6)) / 1e9);
            }
        }

        // 2c. BcastR0 & ScatterR0 0-ULP parity (10 back-to-back calls to prove zero slot overrun!)
        for (int rep = 0; rep < 10; ++rep) {
            if (cfg.rank == 0) {
                for (size_t i = 0; i < slice_elems; ++i) h_in[i] = make_val(rep & 3, i + rep);
                CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), slice_bytes, cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemset(d_in, 0, slice_bytes));
            }
            comm.bcast_bf16_from_r0(d_in, slice_elems, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_in, slice_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < slice_elems; ++i) {
                __nv_bfloat16 exp = make_val(rep & 3, i + rep);
                uint16_t u0, u1; std::memcpy(&u0, &h_out[i], 2); std::memcpy(&u1, &exp, 2);
                if (u0 != u1) { std::fprintf(stderr, "Rank %d BCAST_R0 FAIL rep=%d i=%zu\n", cfg.rank, rep, i); return 1; }
            }
        }
        for (int rep = 0; rep < 10; ++rep) {
            if (cfg.rank == 0) {
                for (int r = 0; r < 4; ++r)
                    for (size_t i = 0; i < slice_elems; ++i) h_in[r * slice_elems + i] = make_val((r + rep) & 3, i + r * 7);
                CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), 4ULL * slice_bytes, cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemset(d_out, 0, slice_bytes));
            comm.scatter_bytes_from_r0(d_in, d_out, slice_bytes, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, slice_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < slice_elems; ++i) {
                __nv_bfloat16 exp = make_val((cfg.rank + rep) & 3, i + cfg.rank * 7);
                uint16_t u0, u1; std::memcpy(&u0, &h_out[i], 2); std::memcpy(&u1, &exp, 2);
                if (u0 != u1) { std::fprintf(stderr, "Rank %d SCATTER_R0 FAIL rep=%d i=%zu\n", cfg.rank, rep, i); return 1; }
            }
        }
        if (cfg.rank == 0) std::printf("  [TP4 BCAST_R0 & SCATTER_R0] 10x back-to-back 5 MiB -> 0-ULP PASS!\n");

        // 2d. CUDA Graph capture & 100x replay test (80 chained M=1 AllReduces = 1 full 40-layer decode step!)
        {
            cudaStream_t st = nullptr;
            CUDA_CHECK(cudaStreamCreate(&st));
            __nv_bfloat16* d_g = nullptr;
            CUDA_CHECK(cudaMalloc(&d_g, 10240));
            CUDA_CHECK(cudaMemcpy(d_g, h_in.data(), 10240, cudaMemcpyHostToDevice));
            comm.reset_capture_ring_ops();
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < 80; ++k) comm.allreduce_bf16_inplace(d_g, 5120, st);
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            const uint64_t gops = comm.take_capture_ring_ops();
            CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(gr));
            for (int w = 0; w < 5; ++w) { comm.ring_note_submitted(gops); CUDA_CHECK(cudaGraphLaunch(ge, st)); }
            CUDA_CHECK(cudaStreamSynchronize(st));
            comm.tcp_barrier();
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 50; ++it) {
                comm.ring_note_submitted(gops);
                CUDA_CHECK(cudaGraphLaunch(ge, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (cfg.rank == 0) {
                std::printf("  [TP4 CUDA GRAPH 80x M=1 AR] %.3f ms/step (%.2f us per 4-node 2-hop AR!) -> PASS!\n",
                            tot_ms / 50.0, (tot_ms * 1000.0) / (50.0 * 80.0));
            }
            cudaGraphExecDestroy(ge);
            cudaFree(d_g);
            cudaStreamDestroy(st);
        }

        // 2e. allgather_small RDMA parity
        uint64_t my_tok[4] = {0x11110000ULL + cfg.rank, 0x22220000ULL + cfg.rank, 0x33330000ULL + cfg.rank, 0x44440000ULL + cfg.rank};
        uint64_t all_tok[16]{};
        if (!comm.allgather_small(my_tok, all_tok, sizeof(my_tok))) { std::fprintf(stderr, "allgather_small failed\n"); return 1; }
        for (int r = 0; r < 4; ++r) {
            if (all_tok[r * 4 + 0] != (0x11110000ULL + r) || all_tok[r * 4 + 3] != (0x44440000ULL + r)) {
                std::fprintf(stderr, "Rank %d allgather_small FAIL at r=%d\n", cfg.rank, r); return 1;
            }
        }
        if (cfg.rank == 0) std::printf("  [TP4 ALLGATHER_SMALL RDMA] 32 B -> PASS!\n");

        cudaFree(d_in);
        cudaFree(d_out);
    }

    if (cfg.rank == 0) std::printf("TP%d DIRECT ROCE TEST PASS!\n", cfg.world_size);
    return 0;
}
