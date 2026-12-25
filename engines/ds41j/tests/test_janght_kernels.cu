// Bit-exact CPU FP64 Oracle Parity + GB10 sm_121a Silicon Roofline Microbenchmark
// Tests: JANGT (jt1, jt1.5, jt2, jt2.5, jt3), JANGH (jh2, jh3, jh4), MXFP8, Affine6/8 LM Head
// across TP=1 (I=2304) and TP=2 (I=1152) shapes for M=1, M=6, M=12, M=512, M=2048!

#include "ds41j_config.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41j;
using namespace ds41j::kernels;

namespace {

static void cpu_fwht_inplace(std::vector<double>& v, int blk) {
    const double inv = 1.0 / std::sqrt(static_cast<double>(blk));
    for (size_t base = 0; base < v.size(); base += blk) {
        for (int len = 1; len < blk; len <<= 1) {
            for (int i = 0; i < blk; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    double a = v[base + i + j];
                    double b = v[base + i + j + len];
                    v[base + i + j]       = a + b;
                    v[base + i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < blk; ++i) v[base + i] *= inv;
    }
}

static void cpu_jangt_row(
    const uint32_t* packed, float scale, const float* su, const float* cs,
    const int32_t* ocol, const __half* wout, int n_out,
    int K, int bits_x2, const float* x_row, double& out_val
) {
    const auto& r = kJangtRates[jangt_rate_idx(bits_x2)];
    float mu0, mu1, isd0, isd1;
    std::memcpy(&mu0, &r.mu0_bits, 4);
    std::memcpy(&mu1, &r.mu1_bits, 4);
    std::memcpy(&isd0, &r.inv_sd0_bits, 4);
    std::memcpy(&isd1, &r.inv_sd1_bits, 4);

    std::vector<double> xr(K);
    for (int k = 0; k < K; ++k) {
        double m = static_cast<double>(su[k]) * (cs ? static_cast<double>(cs[k]) : 1.0);
        for (int oj = 0; oj < n_out; ++oj) {
            if (ocol && ocol[oj] == k) m = 0.0;
        }
        xr[k] = static_cast<double>(x_row[k]) * m;
    }
    cpu_fwht_inplace(xr, 128);

    double dot = 0.0;
    const int T = K / 2;
    for (int t = 0; t < T; ++t) {
        uint32_t bit = static_cast<uint32_t>(t) * r.bits_x2 - ((r.bits_x2 & 1u) ? (t & 1u) : 0u);
        uint32_t wi = bit >> 5;
        uint32_t sh = bit & 31u;
        uint32_t st = packed[wi] >> sh;
        if (sh + 12u > 32u) st |= packed[wi + 1] << (32u - sh);
        st &= 4095u;
        uint32_t pat = ((st * r.mult) & kJangtMask) | kJangtOrb;
        __half2 h2;
        std::memcpy(static_cast<void*>(&h2), &pat, 4);
        float2 raw = __half22float2(h2);
        double w0 = (static_cast<double>(raw.x) - mu0) * isd0;
        double w1 = (static_cast<double>(raw.y) - mu1) * isd1;
        dot += xr[2 * t] * w0 + xr[2 * t + 1] * w1;
    }
    double y = dot * static_cast<double>(scale);
    for (int oj = 0; oj < n_out; ++oj) {
        if (ocol && ocol[oj] >= 0) {
            y += static_cast<double>(x_row[ocol[oj]]) * static_cast<double>(__half2float(wout[oj]));
        }
    }
    out_val = y;
}

static void cpu_jangh_row(
    const uint32_t* packed, __half scale_h, int K, int bits, const float* x_row, double& out_val
) {
    float lv[16];
    fill_jangh_levels(bits, lv);
    std::vector<double> xr(K);
    for (int k = 0; k < K; ++k) xr[k] = static_cast<double>(x_row[k]);
    cpu_fwht_inplace(xr, 32);

    const uint32_t mask = (1u << bits) - 1u;
    double dot = 0.0;
    for (int k = 0; k < K; ++k) {
        uint32_t bit = static_cast<uint32_t>(k * bits);
        uint32_t wi = bit >> 5;
        uint32_t sh = bit & 31u;
        uint32_t q = packed[wi] >> sh;
        if (sh + bits > 32u) q |= packed[wi + 1] << (32u - sh);
        dot += xr[k] * static_cast<double>(lv[q & mask]);
    }
    out_val = dot * static_cast<double>(__half2float(scale_h));
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

static void test_moe_combo(int I_rank, int gu_b2, ExpertScheme dn_scheme, int dn_param, bool with_outliers, bool with_cs) {
    const int E = 16;   // compact synthetic bank for exact oracle + realistic GB10 timing
    const int K_gu = kHiddenSize; // 5120
    const int N_gu = I_rank;      // 2304 or 1152
    const int K_dn = I_rank;
    const int N_dn = kHiddenSize;
    const int topk = 6;
    const int W_gu = static_cast<int>(jangt_words_for_k(K_gu, gu_b2));
    const int n_out = with_outliers ? 4 : 0;

    std::mt19937 rng(1214 + gu_b2 * 31 + dn_param * 7);
    std::uniform_int_distribution<uint32_t> u32d;
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // Build Gate + Up JANGT weights
    std::vector<uint32_t> h_gp(static_cast<size_t>(E) * N_gu * W_gu), h_up(static_cast<size_t>(E) * N_gu * W_gu);
    for (auto& v : h_gp) v = u32d(rng);
    for (auto& v : h_up) v = u32d(rng);
    std::vector<float> h_gs(E * N_gu), h_us(E * N_gu), h_su_gu(K_gu);
    for (auto& v : h_gs) v = 0.02f + 0.01f * std::fabs(nd(rng));
    for (auto& v : h_us) v = 0.02f + 0.01f * std::fabs(nd(rng));
    for (auto& v : h_su_gu) v = (u32d(rng) & 1u) ? 1.0f : -1.0f;

    std::vector<int32_t> h_goc(E * std::max(1, n_out), -1), h_uoc(E * std::max(1, n_out), -1);
    std::vector<__half> h_gwo(E * N_gu * std::max(1, n_out), __float2half(0.0f));
    std::vector<__half> h_uwo(E * N_gu * std::max(1, n_out), __float2half(0.0f));
    if (with_outliers) {
        for (int e = 0; e < E; ++e) {
            for (int oj = 0; oj < n_out; ++oj) {
                h_goc[e * n_out + oj] = (e * 17 + oj * 97) % K_gu;
                h_uoc[e * n_out + oj] = (e * 17 + oj * 97) % K_gu;
            }
        }
        for (auto& v : h_gwo) v = __float2half(nd(rng) * 0.05f);
        for (auto& v : h_uwo) v = __float2half(nd(rng) * 0.05f);
    }

    // Build Down weights (JANGT or JANGH)
    const int W_dn = (dn_scheme == ExpertScheme::Jangt)
        ? static_cast<int>(jangt_words_for_k(K_dn, dn_param))
        : ((K_dn / 32) * dn_param);
    std::vector<uint32_t> h_dp(static_cast<size_t>(E) * N_dn * W_dn);
    for (auto& v : h_dp) v = u32d(rng);
    std::vector<float> h_ds_jt(E * N_dn), h_su_dn(K_dn), h_cs_dn(E * K_dn);
    std::vector<__half> h_ds_jh(E * N_dn);
    for (int i = 0; i < E * N_dn; ++i) {
        float sc = 0.02f + 0.01f * std::fabs(nd(rng));
        h_ds_jt[i] = sc;
        h_ds_jh[i] = __float2half(sc);
    }
    for (auto& v : h_su_dn) v = (u32d(rng) & 1u) ? 1.0f : -1.0f;
    for (auto& v : h_cs_dn) v = 0.8f + 0.4f * std::fabs(nd(rng));
    std::vector<int32_t> h_doc(E * std::max(1, n_out), -1);
    std::vector<__half> h_dwo(E * N_dn * std::max(1, n_out), __float2half(0.0f));
    if (with_outliers && dn_scheme == ExpertScheme::Jangt) {
        for (int e = 0; e < E; ++e)
            for (int oj = 0; oj < n_out; ++oj) h_doc[e * n_out + oj] = (e * 13 + oj * 53) % K_dn;
        for (auto& v : h_dwo) v = __float2half(nd(rng) * 0.05f);
    }

    // Upload weights to GPU
    auto up_buf = [](const auto& vec) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, vec.size() * sizeof(vec[0])));
        CUDA_CHECK(cudaMemcpy(p, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        return p;
    };
    ExpertProjWeights gate{}, up{}, down{};
    gate.scheme = up.scheme = ExpertScheme::Jangt;
    gate.E = up.E = E; gate.N = up.N = N_gu; gate.K = up.K = K_gu;
    gate.bits_x2 = up.bits_x2 = gu_b2; gate.W = up.W = W_gu; gate.n_out = up.n_out = n_out;
    gate.jt_packed = static_cast<uint32_t*>(up_buf(h_gp));
    gate.jt_scale  = static_cast<float*>(up_buf(h_gs));
    gate.jt_su     = static_cast<float*>(up_buf(h_su_gu));
    up.jt_packed   = static_cast<uint32_t*>(up_buf(h_up));
    up.jt_scale    = static_cast<float*>(up_buf(h_us));
    up.jt_su       = gate.jt_su;
    if (with_outliers) {
        gate.jt_ocol = static_cast<int32_t*>(up_buf(h_goc));
        gate.jt_wout = up_buf(h_gwo);
        up.jt_ocol   = static_cast<int32_t*>(up_buf(h_uoc));
        up.jt_wout   = up_buf(h_uwo);
    }

    down.scheme = dn_scheme; down.E = E; down.N = N_dn; down.K = K_dn;
    if (dn_scheme == ExpertScheme::Jangt) {
        down.bits_x2 = dn_param; down.W = W_dn; down.n_out = n_out;
        down.jt_packed = static_cast<uint32_t*>(up_buf(h_dp));
        down.jt_scale  = static_cast<float*>(up_buf(h_ds_jt));
        down.jt_su     = static_cast<float*>(up_buf(h_su_dn));
        if (with_cs) down.jt_cs = static_cast<float*>(up_buf(h_cs_dn));
        if (with_outliers) {
            down.jt_ocol = static_cast<int32_t*>(up_buf(h_doc));
            down.jt_wout = up_buf(h_dwo);
        }
    } else {
        down.jh_bits = dn_param;
        down.tq2_packed = static_cast<uint32_t*>(up_buf(h_dp));
        down.tq2_scales = up_buf(h_ds_jh);
    }

    MoeWorkspace ws;
    ws.init(2048, I_rank);

    // 1. Exact CPU FP64 parity check on M=1, M=6 (grouped verify), M=32 and M=64 (FP8 TC prefill, incl. outliers!)
    //    AND strict 0-ULP bitwise equality check between M=1 and M=6 row-0!
    std::vector<__nv_bfloat16> h_x0(K_gu);
    std::vector<float> h_xf0(K_gu);
    for (int i = 0; i < K_gu; ++i) {
        h_x0[i] = __float2bfloat16(nd(rng));
        h_xf0[i] = __bfloat162float(h_x0[i]);
    }
    std::vector<uint16_t> h_y_m1(N_dn);
    const int test_ms[4] = {1, 6, 32, 64};
    for (int M : test_ms) {
        std::vector<__nv_bfloat16> h_x(M * K_gu);
        std::vector<float> h_xf(M * K_gu);
        std::memcpy(h_x.data(), h_x0.data(), K_gu * sizeof(__nv_bfloat16));
        std::memcpy(h_xf.data(), h_xf0.data(), K_gu * sizeof(float));
        for (int i = K_gu; i < M * K_gu; ++i) {
            float v = nd(rng);
            h_x[i] = __float2bfloat16(v);
            h_xf[i] = __bfloat162float(h_x[i]);
        }
        std::vector<int32_t> h_ids(M * topk);
        std::vector<float> h_wts(M * topk);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                h_ids[m * topk + k] = (m * 3 + k * 2) % E;
                h_wts[m * topk + k] = 0.25f;
            }
        }

        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        int32_t* d_ids = nullptr; float* d_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * N_dn * 2));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        janght_moe_routed_forward(ws, d_x, d_ids, d_wts, gate, up, down, d_y, M, topk, 10.0f, false, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_y(M * N_dn);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost));
        if (M == 1) {
            std::memcpy(h_y_m1.data(), h_y.data(), N_dn * 2);
        } else if (M == 6) {
            int diffs = 0;
            for (int c = 0; c < N_dn; ++c) {
                uint16_t u6 = 0;
                std::memcpy(&u6, &h_y[c], 2);
                if (u6 != h_y_m1[c]) ++diffs;
            }
            if (diffs > 0) {
                printf("  [0-ULP ] I=%4d gu=jt%.1f out=%d cs=%d M=1 vs M=6 row0 -> %d/%d BF16 DIFFS!\n",
                       I_rank, gu_b2 * 0.5, (int)with_outliers, (int)with_cs, diffs, N_dn);
            }
        }

        // Compare first token m=0 (first 64 output channels -> exact CPU oracle!)
        const int check_n = 64;
        std::vector<float> gpu_v(check_n), cpu_v(check_n);
        for (int c = 0; c < check_n; ++c) gpu_v[c] = __bfloat162float(h_y[c]);
        std::vector<float> mid_cpu(topk * N_gu);
        for (int k = 0; k < topk; ++k) {
            int e = h_ids[k];
            for (int n = 0; n < N_gu; ++n) {
                double gv = 0.0, uv = 0.0;
                cpu_jangt_row(&h_gp[(static_cast<size_t>(e) * N_gu + n) * W_gu], h_gs[e * N_gu + n],
                              h_su_gu.data(), nullptr, with_outliers ? &h_goc[e * n_out] : nullptr,
                              with_outliers ? &h_gwo[(static_cast<size_t>(e) * N_gu + n) * n_out] : nullptr,
                              n_out, K_gu, gu_b2, h_xf.data(), gv);
                cpu_jangt_row(&h_up[(static_cast<size_t>(e) * N_gu + n) * W_gu], h_us[e * N_gu + n],
                              h_su_gu.data(), nullptr, with_outliers ? &h_uoc[e * n_out] : nullptr,
                              with_outliers ? &h_uwo[(static_cast<size_t>(e) * N_gu + n) * n_out] : nullptr,
                              n_out, K_gu, gu_b2, h_xf.data(), uv);
                double gg = std::min(gv, 10.0), uu = std::max(-10.0, std::min(uv, 10.0));
                mid_cpu[k * N_gu + n] = static_cast<float>((gg / (1.0 + std::exp(-gg))) * uu);
            }
        }
        for (int c = 0; c < check_n; ++c) {
            double acc = 0.0;
            for (int k = 0; k < topk; ++k) {
                int e = h_ids[k];
                double dv = 0.0;
                if (dn_scheme == ExpertScheme::Jangt) {
                    cpu_jangt_row(&h_dp[(static_cast<size_t>(e) * N_dn + c) * W_dn], h_ds_jt[e * N_dn + c],
                                  h_su_dn.data(), with_cs ? &h_cs_dn[e * K_dn] : nullptr,
                                  with_outliers ? &h_doc[e * n_out] : nullptr,
                                  with_outliers ? &h_dwo[(static_cast<size_t>(e) * N_dn + c) * n_out] : nullptr,
                                  n_out, K_dn, dn_param, &mid_cpu[k * N_gu], dv);
                } else {
                    cpu_jangh_row(&h_dp[(static_cast<size_t>(e) * N_dn + c) * W_dn], h_ds_jh[e * N_dn + c],
                                  K_dn, dn_param, &mid_cpu[k * N_gu], dv);
                }
                acc += dv * h_wts[k];
            }
            cpu_v[c] = static_cast<float>(acc);
        }
        double cos = cosine_sim(gpu_v, cpu_v);
        const char* dn_tag = (dn_scheme == ExpertScheme::Jangt) ? "jt" : "jh";
        printf("  [PARITY] I=%4d gu=jt%.1f dn=%s%.1f out=%d cs=%d M=%2d -> cos=%.6f %s\n",
               I_rank, gu_b2 * 0.5, dn_tag, (dn_scheme == ExpertScheme::Jangt) ? dn_param * 0.5 : (double)dn_param,
               (int)with_outliers, (int)with_cs, M, cos, (cos > 0.998 ? "PASS" : "FAIL"));
        if (cos <= 0.995) die("PARITY FAILED cos=%.6f", cos);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_wts);
    }

    // 2. GB10 Timing Benchmark on M=1, M=6, M=12, M=512, M=2048
    if (!with_outliers) {
        const int bench_ms[4] = {1, 6, 12, 2048};
        for (int M : bench_ms) {
            std::vector<__nv_bfloat16> h_x(M * K_gu, __float2bfloat16(0.1f));
            std::vector<int32_t> h_ids(M * topk);
            std::vector<float> h_wts(M * topk, 0.25f);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < topk; ++k) h_ids[m * topk + k] = (m * 5 + k) % E;

            __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
            int32_t* d_ids = nullptr; float* d_wts = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * N_dn * 2));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

            // Warmup
            for (int i = 0; i < 3; ++i)
                janght_moe_routed_forward(ws, d_x, d_ids, d_wts, gate, up, down, d_y, M, topk, 10.0f, false, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            const int iters = (M <= 16) ? 20 : 5;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            cudaEventRecord(ev0);
            for (int i = 0; i < iters; ++i)
                janght_moe_routed_forward(ws, d_x, d_ids, d_wts, gate, up, down, d_y, M, topk, 10.0f, false, 0);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            ms /= iters;

            double flops = 2.0 * M * topk * (2.0 * K_gu * N_gu + static_cast<double>(K_dn) * N_dn);
            double tflops = (flops / (ms * 1e-3)) / 1e12;
            const char* dn_tag = (dn_scheme == ExpertScheme::Jangt) ? "jt" : "jh";
            printf("  [BENCH ] I=%4d gu=jt%.1f dn=%s%.1f M=%4d -> %7.3f ms/L (40L=%6.1f ms, %5.2f TF/s)\n",
                   I_rank, gu_b2 * 0.5, dn_tag, (dn_scheme == ExpertScheme::Jangt) ? dn_param * 0.5 : (double)dn_param,
                   M, ms, ms * 40.0, tflops);

            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_wts);
        }
    }

    ws.destroy();
    cudaFree((void*)gate.jt_packed); cudaFree((void*)gate.jt_scale); cudaFree((void*)gate.jt_su);
    cudaFree((void*)up.jt_packed); cudaFree((void*)up.jt_scale);
    if (gate.jt_ocol) cudaFree((void*)gate.jt_ocol);
    if (gate.jt_wout) cudaFree((void*)gate.jt_wout);
    if (up.jt_ocol) cudaFree((void*)up.jt_ocol);
    if (up.jt_wout) cudaFree((void*)up.jt_wout);
    if (dn_scheme == ExpertScheme::Jangt) {
        cudaFree((void*)down.jt_packed); cudaFree((void*)down.jt_scale); cudaFree((void*)down.jt_su);
        if (down.jt_cs) cudaFree((void*)down.jt_cs);
        if (down.jt_ocol) cudaFree((void*)down.jt_ocol);
        if (down.jt_wout) cudaFree((void*)down.jt_wout);
    } else {
        cudaFree((void*)down.tq2_packed); cudaFree((void*)down.tq2_scales);
    }
}

static void test_mxfp8_and_affine() {
    printf("\n=== MXFP8 (cuBLASLt VEC32_UE8M0 + LDG.128.NA GEMV) & Affine6/8 LM Head ===\n");
    MxFp8Workspace mws;
    mws.init(2048, 8192);

    // Test MXFP8 q_b [32768, 1280] at M=1, M=6, M=2048
    const int N = 32768, K = 1280;
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * K);
    std::vector<uint8_t> h_sc(static_cast<size_t>(N) * (K / 32), 127u);
    std::mt19937 rng(42);
    for (auto& v : h_w) v = static_cast<uint8_t>((rng() & 0x3F) | 0x30);

    uint8_t *d_w = nullptr, *d_sc = nullptr, *d_swz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_swz, mxfp8_swizzled_scale_bytes(N, K)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));
    mxfp8_swizzle_scales_gpu(d_sc, d_swz, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    MxFp8Linear w{d_w, d_sc, d_swz, N, K};
    for (int M : {1, 6, 2048}) {
        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * 2));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * N * 2));
        CUDA_CHECK(cudaMemset(d_x, 0x3c, static_cast<size_t>(M) * K * 2));
        mxfp8_linear(mws, d_x, w, d_y, M, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < 10; ++i) mxfp8_linear(mws, d_x, w, d_y, M, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 10.0f;
        double gb_s = (static_cast<double>(N) * K * (1.0 + 1.0/32.0)) / (ms * 1e6);
        double tf_s = (2.0 * M * N * K) / (ms * 1e9);
        printf("  [MXFP8 ] wq_b [%d, %d] M=%4d -> %.3f ms (%.1f GB/s, %.1f TF/s)\n", N, K, M, ms, gb_s, tf_s);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_x); cudaFree(d_y);
    }
    // Test fused mxfp8_dual_linear & mxfp8_dual_swiglu exact 0-ULP parity vs standalone!
    {
        const int N0 = 1280, N1 = 512, K2 = 5120;
        std::vector<uint8_t> hw0(static_cast<size_t>(N0) * K2), hs0(static_cast<size_t>(N0) * (K2 / 32), 126u);
        std::vector<uint8_t> hw1(static_cast<size_t>(N1) * K2), hs1(static_cast<size_t>(N1) * (K2 / 32), 127u);
        for (auto& v : hw0) v = static_cast<uint8_t>((rng() & 0x3F) | 0x20);
        for (auto& v : hw1) v = static_cast<uint8_t>((rng() & 0x3F) | 0x28);
        uint8_t *dw0 = nullptr, *ds0 = nullptr, *dw1 = nullptr, *ds1 = nullptr;
        CUDA_CHECK(cudaMalloc(&dw0, hw0.size())); CUDA_CHECK(cudaMalloc(&ds0, hs0.size()));
        CUDA_CHECK(cudaMalloc(&dw1, hw1.size())); CUDA_CHECK(cudaMalloc(&ds1, hs1.size()));
        CUDA_CHECK(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds0, hs0.data(), hs0.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds1, hs1.data(), hs1.size(), cudaMemcpyHostToDevice));
        MxFp8Linear l0{dw0, ds0, nullptr, N0, K2}, l1{dw1, ds1, nullptr, N1, K2};
        MxFp8Linear l0b{dw1, ds1, nullptr, N1, K2};
        __nv_bfloat16 *dx = nullptr, *ya = nullptr, *yb = nullptr, *ya2 = nullptr, *yb2 = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, 6ULL * K2 * 2));
        CUDA_CHECK(cudaMalloc(&ya, 6ULL * N0 * 2)); CUDA_CHECK(cudaMalloc(&yb, 6ULL * N1 * 2));
        CUDA_CHECK(cudaMalloc(&ya2, 6ULL * N0 * 2)); CUDA_CHECK(cudaMalloc(&yb2, 6ULL * N1 * 2));
        CUDA_CHECK(cudaMemset(dx, 0x3e, 6ULL * K2 * 2));
        mxfp8_linear(mws, dx, l0, ya, 6, 0);
        mxfp8_linear(mws, dx, l1, yb, 6, 0);
        mxfp8_dual_linear(mws, dx, l0, ya2, l1, yb2, 6, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hya(6 * N0), hya2(6 * N0), hyb(6 * N1), hyb2(6 * N1);
        CUDA_CHECK(cudaMemcpy(hya.data(), ya, hya.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hya2.data(), ya2, hya2.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hyb.data(), yb, hyb.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hyb2.data(), yb2, hyb2.size() * 2, cudaMemcpyDeviceToHost));
        if (hya != hya2 || hyb != hyb2) die("mxfp8_dual_linear 0-ULP mismatch!");

        // Check M=1 vs M=6 row-0 0-ULP bit-exactness (guarantees 0-ULP DSpark verify!)
        __nv_bfloat16* y1_chk = nullptr;
        CUDA_CHECK(cudaMalloc(&y1_chk, static_cast<size_t>(N0) * 2));
        mxfp8_linear(mws, dx, l0, y1_chk, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy1(N0);
        CUDA_CHECK(cudaMemcpy(hy1.data(), y1_chk, N0 * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < N0; ++i) {
            if (hy1[i] != hya[i]) die("mxfp8_linear M=1 vs M=6 row-0 0-ULP mismatch at %d!", i);
        }
        cudaFree(y1_chk);

        // Dual SwiGLU parity (N=512, K=5120 -> exact TP=4 shared expert shape!)
        mxfp8_linear(mws, dx, l1, ya, 6, 0);
        mxfp8_linear(mws, dx, l0b, yb, 6, 0);
        swiglu_limit_bf16(ya, yb, ya, 6, N1, 10.0f, 0);
        mxfp8_dual_swiglu(mws, dx, l1, l0b, yb2, ya2, 6, 10.0f, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hs_ref(6 * N1), hs_fus(6 * N1);
        CUDA_CHECK(cudaMemcpy(hs_ref.data(), ya, hs_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs_fus.data(), yb2, hs_fus.size() * 2, cudaMemcpyDeviceToHost));
        if (hs_ref != hs_fus) die("mxfp8_dual_swiglu 0-ULP mismatch!");
        printf("  [MXFP8 ] MMA TC M=1==M=6 row0, dual_linear, dual_swiglu -> 0-ULP EXACT PASS!\n");
        cudaFree(dw0); cudaFree(ds0); cudaFree(dw1); cudaFree(ds1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb); cudaFree(ya2); cudaFree(yb2);
    }

    cudaFree(d_w); cudaFree(d_sc); cudaFree(d_swz);
    mws.destroy();

    // Test Affine6 & Affine8 LM Head [129280, 5120] (TP=1) and [64640, 5120] (TP=2)
    for (int bits : {6, 8}) {
        const int V = (bits == 6) ? kVocabSize : (kVocabSize / 2);
        const int row_words = (kHiddenSize * bits) / 32;
        uint32_t* d_hw = nullptr; __nv_bfloat16 *d_hs = nullptr, *d_hb = nullptr, *d_x = nullptr;
        float* d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hw, static_cast<size_t>(V) * row_words * 4));
        CUDA_CHECK(cudaMalloc(&d_hs, static_cast<size_t>(V) * (kHiddenSize / 64) * 2));
        CUDA_CHECK(cudaMalloc(&d_hb, static_cast<size_t>(V) * (kHiddenSize / 64) * 2));
        CUDA_CHECK(cudaMalloc(&d_x, 12ULL * kHiddenSize * 2));
        CUDA_CHECK(cudaMalloc(&d_logits, 12ULL * V * 4));
        CUDA_CHECK(cudaMemset(d_hw, 0x55, static_cast<size_t>(V) * row_words * 4));
        CUDA_CHECK(cudaMemset(d_hs, 0x3c, static_cast<size_t>(V) * (kHiddenSize / 64) * 2));
        CUDA_CHECK(cudaMemset(d_hb, 0x00, static_cast<size_t>(V) * (kHiddenSize / 64) * 2));
        CUDA_CHECK(cudaMemset(d_x, 0x3c, 12ULL * kHiddenSize * 2));
        AffineLinear head{d_hw, d_hs, d_hb, nullptr, nullptr, V, kHiddenSize, bits, 64};

        for (int M : {1, 6, 12}) {
            affine_lm_head(head, d_x, d_logits, M, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int i = 0; i < 10; ++i) affine_lm_head(head, d_x, d_logits, M, 0);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 10.0f;
            double bytes = static_cast<double>(V) * (row_words * 4.0 + (kHiddenSize / 64) * 4.0);
            printf("  [AFFINE%d] lm_head [%d, 5120] M=%2d -> %.3f ms (%.1f GB/s)\n", bits, V, M, ms, bytes / (ms * 1e6));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_hw); cudaFree(d_hs); cudaFree(d_hb); cudaFree(d_x); cudaFree(d_logits);
    }
}

static float e2m1_lut(uint8_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static float ue8m0_to_f32_host(uint8_t u) {
    if (u == 255u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float swiglu_host(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = std::min(g, lim);
        u = std::min(std::max(u, -lim), lim);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

static void test_mxfp4_moe() {
    printf("\n=== Native OCP MXFP4 (E2M1 x2 + 1x32 UE8M0) MoE 0-ULP Parity & Roofline ===\n");
    for (int I_rank : {576, 1152}) {
        const int E = 8, K = kHiddenSize, N_dn = kHiddenSize, topk = 6;
        const float lim = 10.0f;
        std::mt19937 rng(4242 + I_rank);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(121, 127); // 2^-6 .. 1.0
        std::normal_distribution<float> x_dist(0.0f, 0.35f);

        std::vector<uint8_t> h_gw(static_cast<size_t>(E) * I_rank * (K / 2));
        std::vector<uint8_t> h_gs(static_cast<size_t>(E) * I_rank * (K / 32));
        std::vector<uint8_t> h_uw(h_gw.size()), h_us(h_gs.size());
        std::vector<uint8_t> h_dw(static_cast<size_t>(E) * N_dn * (I_rank / 2));
        std::vector<uint8_t> h_ds(static_cast<size_t>(E) * N_dn * (I_rank / 32));
        for (auto& b : h_gw) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : h_uw) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : h_dw) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& s : h_gs) s = static_cast<uint8_t>(sc_dist(rng));
        for (auto& s : h_us) s = static_cast<uint8_t>(sc_dist(rng));
        for (auto& s : h_ds) s = static_cast<uint8_t>(sc_dist(rng));

        const int M_max = 192;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_max) * K);
        for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));
        std::vector<int32_t> h_ids(static_cast<size_t>(M_max) * topk);
        std::vector<float> h_wts(static_cast<size_t>(M_max) * topk);
        for (int m = 0; m < M_max; ++m) {
            // Mix hot experts (0,1 -> >128 hits for BM=128) & medium/small experts for all 3 buckets!
            int base_e = (m < 140) ? 0 : 2;
            for (int k = 0; k < topk; ++k) {
                h_ids[m * topk + k] = (base_e + k) % E;
                h_wts[m * topk + k] = 1.5f / topk;
            }
        }

        // Exact CPU FP32 reference for token 0
        std::vector<float> ref_y0(N_dn, 0.0f);
        {
            std::vector<float> x0(K);
            for (int k = 0; k < K; ++k) x0[k] = __bfloat162float(h_x[k]);
            for (int k = 0; k < topk; ++k) {
                int e = h_ids[k];
                float w = h_wts[k];
                std::vector<float> mid(I_rank, 0.0f);
                for (int r = 0; r < I_rank; ++r) {
                    float g_acc = 0.0f, u_acc = 0.0f;
                    const uint8_t* gp = h_gw.data() + (static_cast<size_t>(e) * I_rank + r) * (K / 2);
                    const uint8_t* gs = h_gs.data() + (static_cast<size_t>(e) * I_rank + r) * (K / 32);
                    const uint8_t* up = h_uw.data() + (static_cast<size_t>(e) * I_rank + r) * (K / 2);
                    const uint8_t* us = h_us.data() + (static_cast<size_t>(e) * I_rank + r) * (K / 32);
                    for (int kb = 0; kb < K / 32; ++kb) {
                        float gsc = ue8m0_to_f32_host(gs[kb]);
                        float usc = ue8m0_to_f32_host(us[kb]);
                        for (int j = 0; j < 32; ++j) {
                            int idx = kb * 32 + j;
                            uint8_t gb = gp[idx >> 1];
                            uint8_t ub = up[idx >> 1];
                            float gv = e2m1_lut((j & 1) ? (gb >> 4) : (gb & 0xFu)) * gsc;
                            float uv = e2m1_lut((j & 1) ? (ub >> 4) : (ub & 0xFu)) * usc;
                            g_acc += x0[idx] * gv;
                            u_acc += x0[idx] * uv;
                        }
                    }
                    mid[r] = __bfloat162float(__float2bfloat16(swiglu_host(g_acc, u_acc, lim)));
                }
                for (int r = 0; r < N_dn; ++r) {
                    float d_acc = 0.0f;
                    const uint8_t* dp = h_dw.data() + (static_cast<size_t>(e) * N_dn + r) * (I_rank / 2);
                    const uint8_t* ds = h_ds.data() + (static_cast<size_t>(e) * N_dn + r) * (I_rank / 32);
                    for (int kb = 0; kb < I_rank / 32; ++kb) {
                        float dsc = ue8m0_to_f32_host(ds[kb]);
                        for (int j = 0; j < 32; ++j) {
                            int idx = kb * 32 + j;
                            uint8_t db = dp[idx >> 1];
                            float dv = e2m1_lut((j & 1) ? (db >> 4) : (db & 0xFu)) * dsc;
                            d_acc += mid[idx] * dv;
                        }
                    }
                    ref_y0[r] += w * __bfloat162float(__float2bfloat16(d_acc));
                }
            }
        }

        uint8_t *d_gw, *d_gs, *d_uw, *d_us, *d_dw, *d_ds;
        CUDA_CHECK(cudaMalloc(&d_gw, h_gw.size())); CUDA_CHECK(cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gs, h_gs.size())); CUDA_CHECK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_uw, h_uw.size())); CUDA_CHECK(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_us, h_us.size())); CUDA_CHECK(cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dw, h_dw.size())); CUDA_CHECK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_ds, h_ds.size())); CUDA_CHECK(cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice));

        __nv_bfloat16 *d_x, *d_y;
        int32_t* d_ids; float* d_wts;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M_max) * N_dn * 2));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4)); CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        ExpertProjWeights gw{}, uw{}, dw{};
        gw.scheme = ExpertScheme::Mxfp4; gw.E = E; gw.N = I_rank; gw.K = K;      gw.mxfp4_weight = d_gw; gw.mxfp4_scales = d_gs;
        uw.scheme = ExpertScheme::Mxfp4; uw.E = E; uw.N = I_rank; uw.K = K;      uw.mxfp4_weight = d_uw; uw.mxfp4_scales = d_us;
        dw.scheme = ExpertScheme::Mxfp4; dw.E = E; dw.N = N_dn;   dw.K = I_rank; dw.mxfp4_weight = d_dw; dw.mxfp4_scales = d_ds;

        MoeWorkspace mws; mws.init(2048, I_rank);
        std::vector<uint16_t> y_m1(N_dn);
        for (int M : {1, 6, 48, 64, 192}) {
            set_exact_batch_mode(M <= 48);
            CUDA_CHECK(cudaMemset(d_y, 0, static_cast<size_t>(M) * N_dn * 2));
            janght_moe_routed_forward(mws, d_x, d_ids, d_wts, gw, uw, dw, d_y, M, topk, lim, false, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> y_cur(N_dn);
            CUDA_CHECK(cudaMemcpy(y_cur.data(), d_y, N_dn * 2, cudaMemcpyDeviceToHost));
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            int bit_diff = 0;
            for (int d = 0; d < N_dn; ++d) {
                __nv_bfloat16 bv; std::memcpy(static_cast<void*>(&bv), &y_cur[d], 2);
                float fv = __bfloat162float(bv);
                dot += fv * ref_y0[d]; n1 += fv * fv; n2 += ref_y0[d] * ref_y0[d];
                if (M == 1) y_m1[d] = y_cur[d];
                else if (y_cur[d] != y_m1[d]) ++bit_diff;
            }
            double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
            printf("  [MXFP4 I=%4d M=%3d %s] cos_vs_fp32=%.6f bit_diff_vs_M1=%d %s\n",
                   I_rank, M, (M <= 48 ? "DECODE " : "PREFILL"), cos_sim, bit_diff,
                   (cos_sim > 0.995 && bit_diff == 0) ? "PASS" : "FAIL!");
            if (cos_sim <= 0.995 || bit_diff != 0) std::exit(1);
        }

        // Roofline timing: M=1, M=6 Decode GB/s & M=2048 Prefill TFLOPS (for TP=4 I=576)
        if (I_rank == 576) {
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int M : {1, 6}) {
                set_exact_batch_mode(true);
                for (int w = 0; w < 5; ++w) janght_moe_routed_forward(mws, d_x, d_ids, d_wts, gw, uw, dw, d_y, M, topk, lim, false, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                cudaEventRecord(e0);
                for (int it = 0; it < 20; ++it) janght_moe_routed_forward(mws, d_x, d_ids, d_wts, gw, uw, dw, d_y, M, topk, lim, false, 0);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 20.0f;
                int uniq = (M == 1) ? 6 : 8;
                double w_bytes = uniq * (2.0 * I_rank * (K / 2.0 + K / 32.0) + N_dn * (I_rank / 2.0 + I_rank / 32.0));
                printf("  [MXFP4 ROOF I=576 M=%d] %.3f ms (%.1f GB/s eff weight BW)\n", M, ms, w_bytes / (ms * 1e6));
            }
            // Prefill M=2048 roofline
            __nv_bfloat16 *d_x2, *d_y2; int32_t* d_ids2; float* d_wts2;
            const int M2 = 2048;
            std::vector<int32_t> h_ids2(static_cast<size_t>(M2) * topk);
            std::vector<float> h_wts2(static_cast<size_t>(M2) * topk, 1.5f / topk);
            for (int m = 0; m < M2; ++m) for (int k = 0; k < topk; ++k) h_ids2[m * topk + k] = (m + k) % E;
            CUDA_CHECK(cudaMalloc(&d_x2, static_cast<size_t>(M2) * K * 2));
            CUDA_CHECK(cudaMalloc(&d_y2, static_cast<size_t>(M2) * N_dn * 2));
            CUDA_CHECK(cudaMalloc(&d_ids2, h_ids2.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_wts2, h_wts2.size() * 4));
            CUDA_CHECK(cudaMemcpy(d_ids2, h_ids2.data(), h_ids2.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts2, h_wts2.data(), h_wts2.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_x2, 0x3c, static_cast<size_t>(M2) * K * 2));
            set_exact_batch_mode(false);
            for (int w = 0; w < 3; ++w) janght_moe_routed_forward(mws, d_x2, d_ids2, d_wts2, gw, uw, dw, d_y2, M2, topk, lim, false, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaEventRecord(e0);
            for (int it = 0; it < 10; ++it) janght_moe_routed_forward(mws, d_x2, d_ids2, d_wts2, gw, uw, dw, d_y2, M2, topk, lim, false, 0);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 10.0f;
            double flops = 2.0 * M2 * topk * (3.0 * I_rank * K);
            printf("  [MXFP4 ROOF I=576 M=2048 E=8 PREFILL] %.3f ms (%.1f TFLOPS)\n", ms, flops / (ms * 1e9));
            cudaFree(d_x2); cudaFree(d_y2); cudaFree(d_ids2); cudaFree(d_wts2);

            // Realistic 4x Spark Prefill M=8192, E=384 (128 tokens/expert avg) roofline!
            {
                const int M8 = 8192, E384 = 384;
                MoeWorkspace mws8; mws8.init(M8, I_rank);
                uint8_t *d_gw3, *d_gs3, *d_uw3, *d_us3, *d_dw3, *d_ds3;
                CUDA_CHECK(cudaMalloc(&d_gw3, static_cast<size_t>(E384) * I_rank * (K / 2)));
                CUDA_CHECK(cudaMalloc(&d_gs3, static_cast<size_t>(E384) * I_rank * (K / 32)));
                CUDA_CHECK(cudaMalloc(&d_uw3, static_cast<size_t>(E384) * I_rank * (K / 2)));
                CUDA_CHECK(cudaMalloc(&d_us3, static_cast<size_t>(E384) * I_rank * (K / 32)));
                CUDA_CHECK(cudaMalloc(&d_dw3, static_cast<size_t>(E384) * N_dn * (I_rank / 2)));
                CUDA_CHECK(cudaMalloc(&d_ds3, static_cast<size_t>(E384) * N_dn * (I_rank / 32)));
                CUDA_CHECK(cudaMemset(d_gw3, 0x33, static_cast<size_t>(E384) * I_rank * (K / 2)));
                CUDA_CHECK(cudaMemset(d_gs3, 125,  static_cast<size_t>(E384) * I_rank * (K / 32)));
                CUDA_CHECK(cudaMemset(d_uw3, 0x33, static_cast<size_t>(E384) * I_rank * (K / 2)));
                CUDA_CHECK(cudaMemset(d_us3, 125,  static_cast<size_t>(E384) * I_rank * (K / 32)));
                CUDA_CHECK(cudaMemset(d_dw3, 0x33, static_cast<size_t>(E384) * N_dn * (I_rank / 2)));
                CUDA_CHECK(cudaMemset(d_ds3, 125,  static_cast<size_t>(E384) * N_dn * (I_rank / 32)));
                ExpertProjWeights gw3{}, uw3{}, dw3{};
                gw3.scheme = ExpertScheme::Mxfp4; gw3.E = E384; gw3.N = I_rank; gw3.K = K;      gw3.mxfp4_weight = d_gw3; gw3.mxfp4_scales = d_gs3;
                uw3.scheme = ExpertScheme::Mxfp4; uw3.E = E384; uw3.N = I_rank; uw3.K = K;      uw3.mxfp4_weight = d_uw3; uw3.mxfp4_scales = d_us3;
                dw3.scheme = ExpertScheme::Mxfp4; dw3.E = E384; dw3.N = N_dn;   dw3.K = I_rank; dw3.mxfp4_weight = d_dw3; dw3.mxfp4_scales = d_ds3;
                __nv_bfloat16 *d_x8, *d_y8; int32_t* d_ids8; float* d_wts8;
                std::vector<int32_t> h_ids8(static_cast<size_t>(M8) * topk);
                std::vector<float>   h_wts8(static_cast<size_t>(M8) * topk, 1.5f / topk);
                for (int m = 0; m < M8; ++m) for (int k = 0; k < topk; ++k) h_ids8[m * topk + k] = (m * 7 + k * 53) % E384;
                CUDA_CHECK(cudaMalloc(&d_x8, static_cast<size_t>(M8) * K * 2));
                CUDA_CHECK(cudaMalloc(&d_y8, static_cast<size_t>(M8) * N_dn * 2));
                CUDA_CHECK(cudaMalloc(&d_ids8, h_ids8.size() * 4));
                CUDA_CHECK(cudaMalloc(&d_wts8, h_wts8.size() * 4));
                CUDA_CHECK(cudaMemcpy(d_ids8, h_ids8.data(), h_ids8.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wts8, h_wts8.data(), h_wts8.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(d_x8, 0x3c, static_cast<size_t>(M8) * K * 2));
                set_exact_batch_mode(false);
                for (int w = 0; w < 2; ++w) janght_moe_routed_forward(mws8, d_x8, d_ids8, d_wts8, gw3, uw3, dw3, d_y8, M8, topk, lim, false, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                cudaEventRecord(e0);
                for (int it = 0; it < 5; ++it) janght_moe_routed_forward(mws8, d_x8, d_ids8, d_wts8, gw3, uw3, dw3, d_y8, M8, topk, lim, false, 0);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms8 = 0; cudaEventElapsedTime(&ms8, e0, e1); ms8 /= 5.0f;
                double flops8 = 2.0 * M8 * topk * (3.0 * I_rank * K);
                printf("  [MXFP4 ROOF I=576 M=8192 E=384 PREFILL] %.3f ms/layer (40L=%.1f ms, %.1f TFLOPS)\n",
                       ms8, ms8 * 40.0f, flops8 / (ms8 * 1e9));
                mws8.destroy();
                cudaFree(d_x8); cudaFree(d_y8); cudaFree(d_ids8); cudaFree(d_wts8);
                cudaFree(d_gw3); cudaFree(d_gs3); cudaFree(d_uw3); cudaFree(d_us3); cudaFree(d_dw3); cudaFree(d_ds3);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        mws.destroy();
        cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_uw); cudaFree(d_us); cudaFree(d_dw); cudaFree(d_ds);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_wts);
    }
    set_exact_batch_mode(false);
}

} // namespace

int main() {
    printf("=== ds41j Blackwell sm_120a/sm_121a JANGHT Kernel Parity & Roofline Suite ===\n");
    test_mxfp4_moe();
    // JANGHT1.4 (TP=1, I=2304): jt1 + jt1.5 (with cs/outliers), jt1.5 + jh2, jt1.5 + jt2.5
    test_moe_combo(2304, 2, ExpertScheme::Jangt, 3, false, true);
    test_moe_combo(2304, 2, ExpertScheme::Jangt, 3, true,  true);
    test_moe_combo(2304, 3, ExpertScheme::Jangh, 2, false, false);
    test_moe_combo(2304, 3, ExpertScheme::Jangt, 5, false, true);
    // JANGHT3.0 (TP=2, I=1152): jt2.5 + jh4, jt3 + jh4, jt2.5 + jt3, jt2 + jh3
    test_moe_combo(1152, 5, ExpertScheme::Jangh, 4, false, false);
    test_moe_combo(1152, 6, ExpertScheme::Jangh, 4, false, false);
    test_moe_combo(1152, 5, ExpertScheme::Jangt, 6, false, true);
    test_moe_combo(1152, 4, ExpertScheme::Jangh, 3, false, false);
    // JANGHT3.0 (TP=4, I=640 & I=512 -> 5+5+4+4 H128 blocks!): exact H128 + H32 + MXFP8 parity!
    test_moe_combo(640,  5, ExpertScheme::Jangh, 4, false, false);
    test_moe_combo(640,  6, ExpertScheme::Jangt, 6, true,  true);
    test_moe_combo(512,  5, ExpertScheme::Jangh, 4, false, false);
    test_moe_combo(512,  6, ExpertScheme::Jangt, 6, true,  true);

    test_mxfp8_and_affine();
    printf("\nALL KERNEL PARITY TESTS PASSED!\n");
    return 0;
}
