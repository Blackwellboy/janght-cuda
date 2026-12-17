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
        std::fprintf(stderr, "Usage: %s <rank 0|1> <peer_ip> [dev0,dev1] [port]\n", argv[0]);
        return 1;
    }
    CommConfig cfg;
    cfg.rank = std::atoi(argv[1]);
    cfg.world_size = 2;
    cfg.peer_ip = argv[2];
    if (argc >= 4 && std::string(argv[3]) != "auto") {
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
        std::printf("DirectComm TP=2 initialized: active_rails=%d (roce=%d)\n",
                    comm.active_rails(), (int)comm.stats().roce_active);
    }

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
        for (size_t i = 0; i < count; ++i) {
            float v = (cfg.rank == 0) ? (0.125f * static_cast<float>((i % 31) - 15))
                                      : (0.250f * static_cast<float>((i % 19) - 9));
            h_init[i] = __float2bfloat16(v);
        }
        CUDA_CHECK(cudaMemcpy(d_buf, h_init.data(), nb, cudaMemcpyHostToDevice));
        comm.allreduce_bf16_inplace(d_buf, count, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_buf, nb, cudaMemcpyDeviceToHost));

        // Verify exact bit match against reference
        int bad = 0;
        for (size_t i = 0; i < count; ++i) {
            float a = __bfloat162float(__float2bfloat16(0.125f * static_cast<float>((i % 31) - 15)));
            float b = __bfloat162float(__float2bfloat16(0.250f * static_cast<float>((i % 19) - 9)));
            __nv_bfloat16 exp = __float2bfloat16(a + b);
            uint16_t u_got, u_exp;
            std::memcpy(&u_got, &h_out[i], 2);
            std::memcpy(&u_exp, &exp, 2);
            if (u_got != u_exp) ++bad;
        }
        if (bad > 0) {
            std::fprintf(stderr, "Rank %d PARITY FAIL at %zu B: %d mismatches\n", cfg.rank, nb, bad);
            return 1;
        }

        // Benchmark latency & effective bidirectional throughput (median of 50 runs)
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
        double gbps_unidir = (static_cast<double>(nb) / (med_us * 1e-6)) / 1e9;
        if (cfg.rank == 0) {
            std::printf("  [TP2 ALLREDUCE] %8zu B (%6.1f KiB) -> median %7.2f us | %5.2f GB/s (0-ULP PASS)\n",
                        nb, nb / 1024.0, med_us, gbps_unidir);
        }
        cudaFree(d_buf);
    }
    if (cfg.rank == 0) std::printf("TP2 DIRECT ROCE TEST PASS!\n");
    return 0;
}
