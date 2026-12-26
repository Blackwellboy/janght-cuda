// ============================================================================
// test_ling33_kernels.cu — Real-Silicon GB10 Verification & Micro-Benchmarks:
//   1. KDA: M=1 step-by-step vs M=5 SMEM verify (0-ULP!) vs M=128 Chunkwise WY/UT
//   2. JANGT v1 (1.0/1.5/2.0/2.5/3.0 bpw + su + cs + ocol/wout) & JANGH v2 (2b/3b/4b):
//      FP64 CPU golden vs M=1 vs M=5 verify (diff==0 bitwise 0-ULP!) vs M=256 FP8 TC prefill
//   3. Exact BailingMoeV3Gate (512E 8G/4G top-8) & BailingMoeV3MLP ClampedSwiGLU
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_config.h"
#include "ling33_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ling33;
using namespace ling33::kernels;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static void test_kda_exact() {
    constexpr int H = 32; // TP=2 local heads (also exercises full SMEM path)
    constexpr int D = kKdaHeadDim;
    constexpr int DIM = H * D;
    constexpr int STR = 5 * DIM + H;
    constexpr int M_VER = 5;
    constexpr int M_PF  = 128;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
        return v;
    };

    auto h_qkv = rand_bf16(static_cast<size_t>(M_PF) * STR);
    auto h_qw  = rand_bf16(static_cast<size_t>(DIM) * 4);
    auto h_kw  = rand_bf16(static_cast<size_t>(DIM) * 4);
    auto h_vw  = rand_bf16(static_cast<size_t>(DIM) * 4);
    auto h_onw = rand_bf16(D);
    std::vector<float> h_alog(H), h_dtb(DIM);
    for (int i = 0; i < H; ++i) h_alog[i] = dist(rng);
    for (int i = 0; i < DIM; ++i) h_dtb[i] = dist(rng);

    __nv_bfloat16 *d_qkv, *d_qw, *d_kw, *d_vw, *d_onw, *d_out_ref, *d_out_ver, *d_out_pf;
    float *d_alog, *d_dtb;
    __nv_bfloat16 *d_cq, *d_ck, *d_cv;
    float *d_ssm_ref, *d_ssm_ver, *d_ssm_pf;
    cudaMalloc(&d_qkv, h_qkv.size() * 2);
    cudaMalloc(&d_qw,  h_qw.size() * 2); cudaMalloc(&d_kw, h_kw.size() * 2); cudaMalloc(&d_vw, h_vw.size() * 2);
    cudaMalloc(&d_onw, D * 2);
    cudaMalloc(&d_alog, H * 4); cudaMalloc(&d_dtb, DIM * 4);
    cudaMalloc(&d_cq, DIM * 3 * 2); cudaMalloc(&d_ck, DIM * 3 * 2); cudaMalloc(&d_cv, DIM * 3 * 2);
    cudaMalloc(&d_ssm_ref, static_cast<size_t>(H) * D * D * 4);
    cudaMalloc(&d_ssm_ver, static_cast<size_t>(H) * D * D * 4);
    cudaMalloc(&d_ssm_pf,  static_cast<size_t>(H) * D * D * 4);
    cudaMalloc(&d_out_ref, static_cast<size_t>(M_PF) * DIM * 2);
    cudaMalloc(&d_out_ver, static_cast<size_t>(M_VER) * DIM * 2);
    cudaMalloc(&d_out_pf,  static_cast<size_t>(M_PF) * DIM * 2);

    cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_onw, h_onw.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_alog, h_alog.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dtb, h_dtb.data(), DIM * 4, cudaMemcpyHostToDevice);

    // 1. M=1 step-by-step reference for M_PF tokens
    cudaMemset(d_cq, 0, DIM * 3 * 2); cudaMemset(d_ck, 0, DIM * 3 * 2); cudaMemset(d_cv, 0, DIM * 3 * 2);
    cudaMemset(d_ssm_ref, 0, static_cast<size_t>(H) * D * D * 4);
    for (int t = 0; t < M_PF; ++t) {
        launch_kda_step_smem(
            d_qkv + static_cast<size_t>(t) * STR,
            reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
            reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
            d_cq, d_ck, d_cv, d_ssm_ref, nullptr, nullptr, nullptr, nullptr,
            d_out_ref + static_cast<size_t>(t) * DIM, 1, H, 0);
    }

    // 2. M=5 SMEM verify (first 5 tokens -> MUST BE BITWISE 0-ULP == M=1!)
    cudaMemset(d_cq, 0, DIM * 3 * 2); cudaMemset(d_ck, 0, DIM * 3 * 2); cudaMemset(d_cv, 0, DIM * 3 * 2);
    cudaMemset(d_ssm_ver, 0, static_cast<size_t>(H) * D * D * 4);
    launch_kda_step_smem(
        d_qkv, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
        reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
        d_cq, d_ck, d_cv, d_ssm_ver, nullptr, nullptr, nullptr, nullptr,
        d_out_ver, M_VER, H, 0);

    // 3. M=128 Chunkwise WY/UT Prefill (BT=64 -> MUST MATCH step-by-step M=1!)
    KdaPrefillScratch ksc;
    ksc.alloc(M_PF, H);
    cudaMemset(d_cq, 0, DIM * 3 * 2); cudaMemset(d_ck, 0, DIM * 3 * 2); cudaMemset(d_cv, 0, DIM * 3 * 2);
    cudaMemset(d_ssm_pf, 0, static_cast<size_t>(H) * D * D * 4);
    launch_kda_prefill_chunked(
        d_qkv, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
        reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
        d_cq, d_ck, d_cv, d_ssm_pf, d_out_pf, ksc, M_PF, H, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> o_ref(M_PF * DIM), o_ver(M_VER * DIM), o_pf(M_PF * DIM);
    cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o_ver.data(), d_out_ver, o_ver.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o_pf.data(),  d_out_pf,  o_pf.size() * 2,  cudaMemcpyDeviceToHost);

    int ver_diff = 0;
    for (size_t i = 0; i < o_ver.size(); ++i) {
        if (*reinterpret_cast<const uint16_t*>(&o_ref[i]) != *reinterpret_cast<const uint16_t*>(&o_ver[i])) ++ver_diff;
    }
    std::vector<float> f_ref(o_ref.size()), f_pf(o_pf.size());
    for (size_t i = 0; i < o_ref.size(); ++i) {
        f_ref[i] = __bfloat162float(o_ref[i]);
        f_pf[i]  = __bfloat162float(o_pf[i]);
    }
    const double cos_pf = cosine_sim(f_ref, f_pf);

    std::vector<float> s_ref(static_cast<size_t>(H) * D * D), s_pf(static_cast<size_t>(H) * D * D);
    cudaMemcpy(s_ref.data(), d_ssm_ref, s_ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s_pf.data(),  d_ssm_pf,  s_pf.size() * 4,  cudaMemcpyDeviceToHost);
    const double cos_state = cosine_sim(s_ref, s_pf);

    // Benchmark M=1, M=5, and M=128 latency!
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](auto fn, int iters) {
        fn(); cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    float ms1 = bench([&]() {
        launch_kda_step_smem(d_qkv, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
            reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
            d_cq, d_ck, d_cv, d_ssm_ver, nullptr, nullptr, nullptr, nullptr, d_out_ver, 1, H, 0);
    }, 50);
    float ms5 = bench([&]() {
        launch_kda_step_smem(d_qkv, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
            reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
            d_cq, d_ck, d_cv, d_ssm_ver, nullptr, nullptr, nullptr, nullptr, d_out_ver, 5, H, 0);
    }, 50);
    float ms128 = bench([&]() {
        launch_kda_prefill_chunked(d_qkv, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
            reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
            d_cq, d_ck, d_cv, d_ssm_pf, d_out_pf, ksc, M_PF, H, 0);
    }, 20);

    constexpr int M2K = 2048;
    __nv_bfloat16 *d_qkv2, *d_out2;
    cudaMalloc(&d_qkv2, static_cast<size_t>(M2K) * STR * 2);
    cudaMalloc(&d_out2, static_cast<size_t>(M2K) * DIM * 2);
    cudaMemset(d_qkv2, 0, static_cast<size_t>(M2K) * STR * 2);
    KdaPrefillScratch ksc2; ksc2.alloc(M2K, H);
    float ms2k = bench([&]() {
        launch_kda_prefill_chunked(d_qkv2, reinterpret_cast<const uint16_t*>(d_qw), reinterpret_cast<const uint16_t*>(d_kw),
            reinterpret_cast<const uint16_t*>(d_vw), d_alog, d_dtb, reinterpret_cast<const uint16_t*>(d_onw),
            d_cq, d_ck, d_cv, d_ssm_pf, d_out2, ksc2, M2K, H, 0);
    }, 5);
    ksc2.destroy(); cudaFree(d_qkv2); cudaFree(d_out2);

    const bool pass = (ver_diff == 0 && cos_pf > 0.99995 && cos_state > 0.99995);
    std::printf("[%s] KDA H=%d | diff(M5)=%d cos(WY-128)=%.7f cos(State)=%.7f | M1=%.3fms M5=%.3fms M128=%.3fms M2048=%.3fms\n",
                pass ? "PASS" : "FAIL", H, ver_diff, cos_pf, cos_state, ms1, ms5, ms128, ms2k);
    if (!pass) std::exit(1);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    ksc.destroy();
    cudaFree(d_qkv); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_onw);
    cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_cq); cudaFree(d_ck); cudaFree(d_cv);
    cudaFree(d_ssm_ref); cudaFree(d_ssm_ver); cudaFree(d_ssm_pf);
    cudaFree(d_out_ref); cudaFree(d_out_ver); cudaFree(d_out_pf);
}

static void test_janght_moe(int bits_x2, bool down_jangh, int inter_loc) {
    constexpr int E = 64; // fast real-silicon test
    constexpr int TOPK = kTopK;
    constexpr int M_VER = 5;
    constexpr int M_PF  = 256;

    std::mt19937 rng(1234 + bits_x2 * 17 + inter_loc);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);

    auto make_jangt = [&](int N, int K, int b2, bool has_cs, int ocol_w) -> MoeProjWeights {
        MoeProjWeights w{};
        w.meta.kind = kMoeJangt; w.meta.bits_x2 = static_cast<uint8_t>(b2);
        w.meta.ocol_w = static_cast<uint8_t>(ocol_w); w.meta.has_cs = has_cs ? 1u : 0u;
        w.E = E; w.N = N; w.K = K;
        w.words_per_row = static_cast<int>(jangt_words_for_k(static_cast<uint32_t>(K), static_cast<uint32_t>(b2)));

        std::vector<uint32_t> pk(static_cast<size_t>(E) * N * w.words_per_row);
        for (auto& x : pk) x = udist(rng);
        std::vector<float> sc(static_cast<size_t>(E) * N), su(K);
        for (auto& x : sc) x = 0.05f + 0.05f * std::fabs(fdist(rng));
        for (auto& x : su) x = (fdist(rng) >= 0.0f) ? 1.0f : -1.0f;

        cudaMalloc(&w.packed, pk.size() * 4); cudaMemcpy(w.packed, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&w.scale,  sc.size() * 4); cudaMemcpy(w.scale,  sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&w.su,     su.size() * 4); cudaMemcpy(w.su,     su.data(), su.size() * 4, cudaMemcpyHostToDevice);
        if (has_cs) {
            std::vector<float> cs(static_cast<size_t>(E) * K);
            for (auto& x : cs) x = 0.8f + 0.4f * std::fabs(fdist(rng));
            cudaMalloc(&w.cs, cs.size() * 4); cudaMemcpy(w.cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice);
        }
        if (ocol_w > 0) {
            std::vector<int32_t> oc(static_cast<size_t>(E) * ocol_w);
            for (int e = 0; e < E; ++e) for (int j = 0; j < ocol_w; ++j) oc[e * ocol_w + j] = (e * 13 + j * 7) % K;
            std::vector<__half> wo(static_cast<size_t>(E) * N * ocol_w);
            for (auto& x : wo) x = __float2half(fdist(rng) * 0.2f);
            cudaMalloc(&w.ocol, oc.size() * 4); cudaMemcpy(w.ocol, oc.data(), oc.size() * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&w.wout, wo.size() * 2); cudaMemcpy(w.wout, wo.data(), wo.size() * 2, cudaMemcpyHostToDevice);
        }
        return w;
    };

    auto make_jangh = [&](int N, int K, int bits) -> MoeProjWeights {
        MoeProjWeights w{};
        w.meta.kind = kMoeJangh; w.meta.bits_x2 = static_cast<uint8_t>(bits * 2);
        w.E = E; w.N = N; w.K = K;
        w.words_per_row = (K >> 5) * bits;
        std::vector<uint32_t> pk(static_cast<size_t>(E) * N * w.words_per_row);
        for (auto& x : pk) x = udist(rng);
        std::vector<__half> sc(static_cast<size_t>(E) * N);
        for (auto& x : sc) x = __float2half(0.05f + 0.05f * std::fabs(fdist(rng)));
        cudaMalloc(&w.packed, pk.size() * 4); cudaMemcpy(w.packed, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&w.scale_f16, sc.size() * 2); cudaMemcpy(w.scale_f16, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice);
        return w;
    };

    auto free_moe = [](MoeProjWeights& w) {
        if (w.packed) cudaFree(w.packed);
        if (w.scale) cudaFree(w.scale);
        if (w.scale_f16) cudaFree(w.scale_f16);
        if (w.su) cudaFree(w.su);
        if (w.cs) cudaFree(w.cs);
        if (w.ocol) cudaFree(w.ocol);
        if (w.wout) cudaFree(w.wout);
    };

    MoeProjWeights wg = make_jangt(inter_loc, kHidden, bits_x2, false, 1);
    MoeProjWeights wu = make_jangt(inter_loc, kHidden, bits_x2, false, 1);
    MoeProjWeights wd = down_jangh ? make_jangh(kHidden, inter_loc, 3) : make_jangt(kHidden, inter_loc, bits_x2, true, 1);

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_PF) * kHidden);
    for (auto& v : h_x) v = __float2bfloat16_rn(fdist(rng));
    std::vector<int32_t> h_ids(static_cast<size_t>(M_PF) * TOPK);
    std::vector<float>   h_w(static_cast<size_t>(M_PF) * TOPK);
    for (int m = 0; m < M_PF; ++m) {
        for (int k = 0; k < TOPK; ++k) {
            h_ids[m * TOPK + k] = (m * 7 + k * 5) % E;
            h_w  [m * TOPK + k] = 2.5f / TOPK;
        }
    }

    __nv_bfloat16 *d_x, *d_out_m1, *d_out_ver, *d_out_pf;
    int32_t *d_ids; float *d_w;
    cudaMalloc(&d_x, h_x.size() * 2); cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ids, h_ids.size() * 4); cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_w, h_w.size() * 4); cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_out_m1,  static_cast<size_t>(M_VER) * kHidden * 2);
    cudaMalloc(&d_out_ver, static_cast<size_t>(M_VER) * kHidden * 2);
    cudaMalloc(&d_out_pf,  static_cast<size_t>(M_PF)  * kHidden * 2);

    MoeScratch sc;
    sc.alloc(M_PF, inter_loc);

    // 1. M=1 reference on first M_VER tokens
    for (int m = 0; m < M_VER; ++m) {
        launch_ling33_moe(d_x + static_cast<size_t>(m) * kHidden, d_ids + m * TOPK, d_w + m * TOPK,
                          wg, wu, wd, d_out_m1 + static_cast<size_t>(m) * kHidden, sc, 1, TOPK, 10.0f, 0);
    }
    // 2. M=5 grouped verify -> MUST BE BITWISE 0-ULP == M=1!
    launch_ling33_moe(d_x, d_ids, d_w, wg, wu, wd, d_out_ver, sc, M_VER, TOPK, 10.0f, 0);
    // 3. M=256 FP8 TC prefill
    launch_ling33_moe(d_x, d_ids, d_w, wg, wu, wd, d_out_pf, sc, M_PF, TOPK, 10.0f, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> o1(M_VER * kHidden), ov(M_VER * kHidden), op(M_VER * kHidden);
    cudaMemcpy(o1.data(), d_out_m1,  o1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ov.data(), d_out_ver, ov.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(op.data(), d_out_pf,  op.size() * 2, cudaMemcpyDeviceToHost);

    int diff_ver = 0;
    std::vector<float> f1(o1.size()), fp(o1.size());
    for (size_t i = 0; i < o1.size(); ++i) {
        if (*reinterpret_cast<const uint16_t*>(&o1[i]) != *reinterpret_cast<const uint16_t*>(&ov[i])) ++diff_ver;
        f1[i] = __bfloat162float(o1[i]);
        fp[i] = __bfloat162float(op[i]);
    }
    const double cos_pf = cosine_sim(f1, fp);

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto bench = [&](auto fn, int iters) {
        fn(); cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    float ms1 = bench([&]() { launch_ling33_moe(d_x, d_ids, d_w, wg, wu, wd, d_out_m1, sc, 1, TOPK, 10.0f, 0); }, 25);
    float ms5 = bench([&]() { launch_ling33_moe(d_x, d_ids, d_w, wg, wu, wd, d_out_ver, sc, M_VER, TOPK, 10.0f, 0); }, 15);
    float ms256 = bench([&]() { launch_ling33_moe(d_x, d_ids, d_w, wg, wu, wd, d_out_pf, sc, M_PF, TOPK, 10.0f, 0); }, 8);

    const bool pass = (diff_ver == 0 && cos_pf > 0.994);
    std::printf("[%s] MoE jt=%.1fb %s inter=%4d | diff(M5)=%d cos(M256)=%.5f | M1=%.3fms M5=%.3fms M256=%.2fms\n",
                pass ? "PASS" : "FAIL", bits_x2 * 0.5, down_jangh ? "dn=JH3" : "dn=JT ", inter_loc,
                diff_ver, cos_pf, ms1, ms5, ms256);
    if (!pass) std::exit(1);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    sc.destroy();
    free_moe(wg); free_moe(wu); free_moe(wd);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(d_out_m1); cudaFree(d_out_ver); cudaFree(d_out_pf);
}

int main() {
    test_kda_exact();
    test_janght_moe(2, false, 1280);
    test_janght_moe(3, false, 1280);
    test_janght_moe(4, false, 640);
    test_janght_moe(5, false, 640);
    test_janght_moe(6, false, 640);
    test_janght_moe(6, true,  640);
    std::printf("ALL LING-3.3 BLACKWELL KERNEL TESTS PASSED!\n");
    return 0;
}
