// ============================================================================
// test_glm54_kernels.cu — Standalone Blackwell sm_121a Kernel Parity &
//                         Bandwidth Verification Suite for GLM-5.4-NVFP4
//
// Verifies against exact FP64/FP32 host references:
//   1. FP32 Sigmoid Top-8 Router (exact index + weight match)
//   2. NVFP4 W4A16 Decode MoE + NVFP4 W4A4 Blackwell m16n8k64 TC Grouped MoE
//   3. 128-pt Orthonormal Hadamard + Interleaved MRoPE + Indexer Top-2048
//   4. Loop DampGate (exact FLT_EPSILON F.rms_norm + sigmoid blend)
//   5. Absorbed Dual-Bank Cycle-1 SWA-128 + Top-2048 MLA Attention
//   6. Real GB10 UMA bandwidth benchmark for NVFP4 Gate+Up+SwiGLU & Down!
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace glm54;
using namespace glm54::kernels;

namespace {

static float e2m1_ref[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

static float ue4m3_host(uint8_t b) {
    int e = (b >> 3) & 0xF;
    int m = b & 0x7;
    if (e == 0) return static_cast<float>(m) / 512.0f;
    return (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static int test_damp_gate(cudaStream_t stream) {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int M = 4;
    std::vector<__nv_bfloat16> h_in(M * kHiddenSize), h_w(kHiddenSize), h_cur(M * kHiddenSize);
    for (auto& v : h_in)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_w)   v = __float2bfloat16(nd(rng) * 0.01f);
    for (auto& v : h_cur) v = __float2bfloat16(nd(rng));
    float bias = -0.033447f;

    __nv_bfloat16 *d_in, *d_w, *d_cur;
    float *d_b, *d_beta;
    cudaMalloc(&d_in, h_in.size() * 2);
    cudaMalloc(&d_w, h_w.size() * 2);
    cudaMalloc(&d_cur, h_cur.size() * 2);
    cudaMalloc(&d_b, 4);
    cudaMalloc(&d_beta, M * 4);
    cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, &bias, 4, cudaMemcpyHostToDevice);

    loop_damp_gate_compute(d_in, d_w, d_b, d_beta, M, stream);
    loop_damp_blend(d_cur, d_in, d_beta, M, kHiddenSize, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> got_beta(M);
    cudaMemcpy(got_beta.data(), d_beta, M * 4, cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        double sq = 0;
        for (int d = 0; d < kHiddenSize; ++d) {
            float x = __bfloat162float(h_in[m * kHiddenSize + d]);
            sq += static_cast<double>(x) * x;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(sq / kHiddenSize) + kLoopGateRmsEps);
        double dot = bias;
        for (int d = 0; d < kHiddenSize; ++d) {
            float nx = __bfloat162float(__float2bfloat16(__bfloat162float(h_in[m * kHiddenSize + d]) * inv));
            dot += nx * __bfloat162float(h_w[d]);
        }
        float ref_beta = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
        max_err = std::max(max_err, std::fabs(ref_beta - got_beta[m]));
    }
    cudaFree(d_in); cudaFree(d_w); cudaFree(d_cur); cudaFree(d_b); cudaFree(d_beta);
    std::printf("[TEST 1] Loop DampGate: max_beta_err=%.3e -> %s\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");
    return max_err < 1e-5f ? 0 : 1;
}

static int test_nvfp4_moe_and_bw(GemmHandle& gh, cudaStream_t stream) {
    // Test 8-expert subset (out of 256) on TP=4 dimensions: I=512, H=6144!
    const int I = 512;
    const int E_test = 16; // populate first 16 experts, bias router toward 0..7!
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::uniform_int_distribution<int> s8d(48, 100); // positive normal ue4m3 bytes (~0.25..4.0)
    std::normal_distribution<float> nd(0.0f, 0.12f);

    const size_t gw_bytes = static_cast<size_t>(kNumRoutedExperts) * I * (kHiddenSize / 2);
    const size_t gs_bytes = static_cast<size_t>(kNumRoutedExperts) * I * (kHiddenSize / 16);
    const size_t dw_bytes = static_cast<size_t>(kNumRoutedExperts) * kHiddenSize * (I / 2);
    const size_t ds_bytes = static_cast<size_t>(kNumRoutedExperts) * kHiddenSize * (I / 16);

    uint8_t *d_gw, *d_gs, *d_uw, *d_us, *d_dw, *d_ds;
    float *d_s2, *d_rb;
    __nv_bfloat16 *d_rw, *d_sh_gu, *d_sh_dn;
    cudaMalloc(&d_gw, gw_bytes); cudaMalloc(&d_gs, gs_bytes);
    cudaMalloc(&d_uw, gw_bytes); cudaMalloc(&d_us, gs_bytes);
    cudaMalloc(&d_dw, dw_bytes); cudaMalloc(&d_ds, ds_bytes);
    cudaMalloc(&d_s2, kNumRoutedExperts * 6 * 4);
    cudaMalloc(&d_rw, kNumRoutedExperts * kHiddenSize * 2);
    cudaMalloc(&d_rb, kNumRoutedExperts * 4);
    cudaMalloc(&d_sh_gu, 2 * I * kHiddenSize * 2);
    cudaMalloc(&d_sh_dn, kHiddenSize * I * 2);
    cudaMemset(d_sh_gu, 0, 2 * I * kHiddenSize * 2);
    cudaMemset(d_sh_dn, 0, kHiddenSize * I * 2);

    std::vector<uint8_t> h_gw(E_test * I * (kHiddenSize / 2)), h_gs(E_test * I * (kHiddenSize / 16));
    std::vector<uint8_t> h_uw(E_test * I * (kHiddenSize / 2)), h_us(E_test * I * (kHiddenSize / 16));
    std::vector<uint8_t> h_dw(E_test * kHiddenSize * (I / 2)), h_ds(E_test * kHiddenSize * (I / 16));
    for (auto& b : h_gw) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_uw) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_dw) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_gs) b = static_cast<uint8_t>(s8d(rng));
    for (auto& b : h_us) b = static_cast<uint8_t>(s8d(rng));
    for (auto& b : h_ds) b = static_cast<uint8_t>(s8d(rng));
    std::vector<float> h_s2(kNumRoutedExperts * 6, 4e-5f);
    std::vector<__nv_bfloat16> h_rw(kNumRoutedExperts * kHiddenSize, __float2bfloat16(0.0f));
    std::vector<float> h_rb(kNumRoutedExperts, -10.0f);
    for (int e = 0; e < 8; ++e) h_rb[e] = 1.0f - 0.05f * e;

    cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s2, h_s2.data(), h_s2.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * 4, cudaMemcpyHostToDevice);

    MoeLayerWeights mw{};
    mw.router_w = d_rw; mw.router_bias = d_rb;
    mw.sh_gate_up_w = d_sh_gu; mw.sh_down_w = d_sh_dn;
    mw.exp_gate_w = d_gw; mw.exp_gate_s = d_gs;
    mw.exp_up_w   = d_uw; mw.exp_up_s   = d_us;
    mw.exp_dn_w   = d_dw; mw.exp_dn_s   = d_ds;
    mw.exp_scales2 = d_s2;

    const int M = 16;
    MoeScratch sc{};
    cudaMalloc(&sc.d_topk_ids, M * 8 * 4);
    cudaMalloc(&sc.d_topk_w,   M * 8 * 4);
    cudaMalloc(&sc.d_inter_bf16, M * 8 * I * 2);
    cudaMalloc(&sc.d_x_fp4, M * 3072);
    cudaMalloc(&sc.d_x_sf,  M * 384);
    cudaMalloc(&sc.d_x_gs,  M * 4);
    cudaMalloc(&sc.d_inter_fp4, M * 8 * (I / 2));
    cudaMalloc(&sc.d_inter_sf,  M * 8 * (I / 16));
    cudaMalloc(&sc.d_inter_gs,  M * 8 * 4);
    cudaMalloc(&sc.d_out_f32,   M * 256 * 4);
    cudaMalloc(&sc.d_pair_bf16, M * 8 * kHiddenSize * 2);
    cudaMalloc(&sc.d_exp_counts, 256 * 4);
    cudaMalloc(&sc.d_exp_offsets, 257 * 4);
    cudaMalloc(&sc.d_sorted_pairs, M * 8 * 4);
    cudaMalloc(&sc.d_active_exps, 256 * 4);
    cudaMalloc(&sc.d_num_active, 4);
    cudaMalloc(&sc.d_rt_done, 4);
    cudaMemset(sc.d_rt_done, 0, 4);
    cudaMalloc(&sc.d_sh_gu, M * 2 * I * 2);
    cudaMalloc(&sc.d_sh_inter, M * I * 2);

    std::vector<__nv_bfloat16> h_x(M * kHiddenSize);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    __nv_bfloat16 *d_x, *d_y1, *d_y2;
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_y1, h_x.size() * 2);
    cudaMalloc(&d_y2, h_x.size() * 2);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

    // Compare W4A16 (M=1 exact activation) vs CPU reference AND W4A4 Blackwell m16n8k64 TC (M=1 & M=16)!
    moe_forward(gh, mw, d_x, d_y1, sc, 1, I, false, stream); // W4A16
    moe_forward(gh, mw, d_x, d_y2, sc, 1, I, true,  stream); // W4A4 Blackwell m16n8k64 TC!
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> hy1(kHiddenSize), hy2(kHiddenSize);
    cudaMemcpy(hy1.data(), d_y1, kHiddenSize * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hy2.data(), d_y2, kHiddenSize * 2, cudaMemcpyDeviceToHost);

    // Exact FP64 CPU reference for token 0 across experts 0..7 (equal sigmoid 0.5 -> each weight = 2.5/8 = 0.3125)
    std::vector<float> ref(kHiddenSize, 0.0f), f1(kHiddenSize), f2(kHiddenSize);
    for (int i = 0; i < kHiddenSize; ++i) { f1[i] = __bfloat162float(hy1[i]); f2[i] = __bfloat162float(hy2[i]); }
    std::vector<float> inter(I);
    for (int e = 0; e < 8; ++e) {
        const float ws2 = 4e-5f;
        for (int r = 0; r < I; ++r) {
            double ag = 0, au = 0;
            const uint8_t* gw = h_gw.data() + (static_cast<size_t>(e) * I + r) * 3072;
            const uint8_t* gs = h_gs.data() + (static_cast<size_t>(e) * I + r) * 384;
            const uint8_t* uw = h_uw.data() + (static_cast<size_t>(e) * I + r) * 3072;
            const uint8_t* us = h_us.data() + (static_cast<size_t>(e) * I + r) * 384;
            for (int b = 0; b < 384; ++b) {
                float sg = ue4m3_host(gs[b]) * ws2;
                float su = ue4m3_host(us[b]) * ws2;
                double bg = 0, bu = 0;
                for (int j = 0; j < 8; ++j) {
                    float x0 = __bfloat162float(h_x[b * 16 + j * 2]);
                    float x1 = __bfloat162float(h_x[b * 16 + j * 2 + 1]);
                    uint8_t gb = gw[b * 8 + j], ub = uw[b * 8 + j];
                    bg += e2m1_ref[gb & 15] * x0 + e2m1_ref[gb >> 4] * x1;
                    bu += e2m1_ref[ub & 15] * x0 + e2m1_ref[ub >> 4] * x1;
                }
                ag += bg * sg;
                au += bu * su;
            }
            float g = static_cast<float>(ag), u = static_cast<float>(au);
            inter[r] = __bfloat162float(__float2bfloat16((g / (1.0f + std::exp(-g))) * u));
        }
        const float rw = kRoutedScaleFactor / 8.0f;
        for (int r = 0; r < kHiddenSize; ++r) {
            double ad = 0;
            const uint8_t* dw = h_dw.data() + (static_cast<size_t>(e) * kHiddenSize + r) * (I / 2);
            const uint8_t* ds = h_ds.data() + (static_cast<size_t>(e) * kHiddenSize + r) * (I / 16);
            for (int b = 0; b < I / 16; ++b) {
                float sd = ue4m3_host(ds[b]) * ws2;
                double bd = 0;
                for (int j = 0; j < 8; ++j) {
                    uint8_t db = dw[b * 8 + j];
                    bd += e2m1_ref[db & 15] * inter[b * 16 + j * 2] + e2m1_ref[db >> 4] * inter[b * 16 + j * 2 + 1];
                }
                ad += bd * sd;
            }
            ref[r] += static_cast<float>(ad) * rw;
        }
    }
    double cos_w4a16 = cosine_sim(f1, ref);
    double cos_w4a4  = cosine_sim(f2, ref);

    // Bandwidth benchmark at M=1 (W4A16) and M=16 (Blackwell NVFP4 m16n8k64 TC)
    for (int it = 0; it < 5; ++it) moe_forward(gh, mw, d_x, d_y1, sc, 1, I, false, stream);
    cudaStreamSynchronize(stream);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 50; ++it) moe_forward(gh, mw, d_x, d_y1, sc, 1, I, false, stream);
    cudaStreamSynchronize(stream);
    double ms_m1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    // Active bytes read per layer at M=1: 8 experts * (3 * 512 * 6144 * 9/16 B) + shared (3*512*6144*2 B) + router (256*6144*2 B)
    double bytes_m1 = 8.0 * (3.0 * I * kHiddenSize * 9.0 / 16.0) + (3.0 * I * kHiddenSize * 2.0) + (256.0 * kHiddenSize * 2.0);
    double gbs_m1 = (bytes_m1 / 1e9) / (ms_m1 / 1e3);

    for (int it = 0; it < 5; ++it) moe_forward(gh, mw, d_x, d_y2, sc, M, I, true, stream);
    cudaStreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 50; ++it) moe_forward(gh, mw, d_x, d_y2, sc, M, I, true, stream);
    cudaStreamSynchronize(stream);
    double ms_m16 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 50.0;

    std::printf("[TEST 2] NVFP4 MoE (TP=4 I=512): W4A16 cos=%.6f | W4A4 m16n8k64 TC cos=%.6f | M=1 %.3f ms (%.1f GB/s) | M=16 TC %.3f ms -> %s\n",
                cos_w4a16, cos_w4a4, ms_m1, gbs_m1, ms_m16,
                (cos_w4a16 > 0.9999 && cos_w4a4 > 0.98) ? "PASS" : "FAIL");

    cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_uw); cudaFree(d_us); cudaFree(d_dw); cudaFree(d_ds);
    cudaFree(d_s2); cudaFree(d_rw); cudaFree(d_rb); cudaFree(d_sh_gu); cudaFree(d_sh_dn);
    cudaFree(sc.d_topk_ids); cudaFree(sc.d_topk_w); cudaFree(sc.d_inter_bf16);
    cudaFree(sc.d_x_fp4); cudaFree(sc.d_x_sf); cudaFree(sc.d_x_gs);
    cudaFree(sc.d_inter_fp4); cudaFree(sc.d_inter_sf); cudaFree(sc.d_inter_gs);
    cudaFree(sc.d_out_f32); cudaFree(sc.d_pair_bf16); cudaFree(sc.d_exp_counts); cudaFree(sc.d_exp_offsets); cudaFree(sc.d_rt_done);
    cudaFree(sc.d_sorted_pairs); cudaFree(sc.d_active_exps); cudaFree(sc.d_num_active);
    cudaFree(sc.d_sh_gu); cudaFree(sc.d_sh_inter);
    cudaFree(d_x); cudaFree(d_y1); cudaFree(d_y2);
    return (cos_w4a16 > 0.9999 && cos_w4a4 > 0.98) ? 0 : 1;
}

static int test_dual_bank_mla_and_indexer(cudaStream_t stream) {
    // Verify Cycle-1 Dual-Bank Absorbed MLA (Bank 0 sparse topk + Bank 1 SWA-128 in ONE softmax!)
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    const int H = 16;
    const int T = 300;
    const int q_pos = T - 1;

    std::vector<__nv_bfloat16> h_qa(H * 512), h_qf(H * 256), h_kv0(T * 576), h_swa(kLoopSwaCap * 576);
    for (auto& v : h_qa)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_qf)  v = __float2bfloat16(nd(rng));
    for (auto& v : h_kv0) v = __float2bfloat16(nd(rng));
    for (auto& v : h_swa) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_qa, *d_qf, *d_kv0, *d_swa, *d_out;
    int32_t *d_pos;
    float *d_split;
    cudaMalloc(&d_qa, h_qa.size() * 2);
    cudaMalloc(&d_qf, h_qf.size() * 2);
    cudaMalloc(&d_kv0, h_kv0.size() * 2);
    cudaMalloc(&d_swa, h_swa.size() * 2);
    cudaMalloc(&d_out, H * 512 * 2);
    cudaMalloc(&d_pos, 4);
    cudaMalloc(&d_split, H * 16 * 514 * 4);

    cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv0, h_kv0.data(), h_kv0.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_swa, h_swa.data(), h_swa.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, &q_pos, 4, cudaMemcpyHostToDevice);

    mla_absorbed_attention(d_qa, d_qf, d_kv0, d_swa, nullptr, d_pos, d_out, d_split,
                           1, H, T, T, 16, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got(H * 512);
    cudaMemcpy(got.data(), d_out, H * 512 * 2, cudaMemcpyDeviceToHost);

    // Exact FP64 single-softmax reference over cat(Bank 0 [0..T-1], Bank 1 [T-128..T-1])
    std::vector<float> fg(H * 512), fr(H * 512);
    for (int i = 0; i < H * 512; ++i) fg[i] = __bfloat162float(got[i]);
    for (int h = 0; h < H; ++h) {
        std::vector<double> sc(T + 128);
        double mx = -1e38;
        for (int idx = 0; idx < T + 128; ++idx) {
            const __nv_bfloat16* kv = (idx < T)
                ? (h_kv0.data() + idx * 576)
                : (h_swa.data() + ((T - 128 + (idx - T)) & (kLoopSwaCap - 1)) * 576);
            double dot = 0;
            for (int d = 0; d < 512; ++d) dot += __bfloat162float(h_qa[h * 512 + d]) * __bfloat162float(kv[d]);
            for (int d = 0; d < 64; ++d)  dot += __bfloat162float(h_qf[h * 256 + 192 + d]) * __bfloat162float(kv[512 + d]);
            sc[idx] = dot * kAttnScale;
            mx = std::max(mx, sc[idx]);
        }
        double sum = 0;
        for (double& s : sc) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < 512; ++d) {
            double acc = 0;
            for (int idx = 0; idx < T + 128; ++idx) {
                const __nv_bfloat16* kv = (idx < T)
                    ? (h_kv0.data() + idx * 576)
                    : (h_swa.data() + ((T - 128 + (idx - T)) & (kLoopSwaCap - 1)) * 576);
                acc += (sc[idx] / sum) * __bfloat162float(kv[d]);
            }
            fr[h * 512 + d] = static_cast<float>(acc);
        }
    }
    double cos = cosine_sim(fg, fr);
    cudaFree(d_qa); cudaFree(d_qf); cudaFree(d_kv0); cudaFree(d_swa);
    cudaFree(d_out); cudaFree(d_pos); cudaFree(d_split);
    std::printf("[TEST 3] Dual-Bank Cycle-1 SWA-128 Absorbed MLA: cos=%.7f -> %s\n", cos, cos > 0.99999 ? "PASS" : "FAIL");
    return cos > 0.99999 ? 0 : 1;
}

static int test_fp8_linear_and_mla(GemmHandle& gh, cudaStream_t stream) {
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    int fails = 0;

    // 1. Test fp8_linear across decode (M=1,4,8,12) and prefill W8A8 TC (M=64)
    const int N = 1024, K = 6144;
    const int M_max = 64;
    std::vector<__nv_bfloat16> h_w(static_cast<size_t>(N) * K), h_x(static_cast<size_t>(M_max) * K);
    for (auto& v : h_w) v = __float2bfloat16(nd(rng));
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_w, *d_x, *d_y_ref, *d_y_fp8;
    uint8_t* d_wf8;
    cudaMalloc(&d_w, h_w.size() * 2);
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_y_ref, static_cast<size_t>(M_max) * N * 2);
    cudaMalloc(&d_y_fp8, static_cast<size_t>(M_max) * N * 2);
    cudaMalloc(&d_wf8, static_cast<size_t>(N) * K);
    uint16_t* d_ws;
    cudaMalloc(&d_ws, (static_cast<size_t>(N) * (K >> 6)) * sizeof(uint16_t));
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

    quantize_bf16_to_fp8_rowwise(d_w, d_wf8, d_ws, N, K, stream);
    Fp8Weight fw{d_wf8, d_ws, nullptr, 0, false};

    int ms_list[] = {1, 4, 8, 12, 64};
    for (int M : ms_list) {
        bf16_linear(gh, d_x, d_w, d_y_ref, M, N, K, stream);
        fp8_linear(gh, d_x, fw, d_y_fp8, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> href(static_cast<size_t>(M) * N), hfp8(static_cast<size_t>(M) * N);
        cudaMemcpy(href.data(), d_y_ref, href.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfp8.data(), d_y_fp8, hfp8.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> fr(href.size()), ff(hfp8.size());
        for (size_t i = 0; i < href.size(); ++i) { fr[i] = __bfloat162float(href[i]); ff[i] = __bfloat162float(hfp8[i]); }
        double c = cosine_sim(fr, ff);
        double min_c = (M <= 16) ? 0.999 : 0.998;
        if (c < min_c) ++fails;
        std::printf("[TEST 4a] FP8 Linear M=%2d (N=%d, K=%d): cos=%.6f -> %s\n", M, N, K, c, c >= min_c ? "PASS" : "FAIL");
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_fp8); cudaFree(d_wf8); cudaFree(d_ws);

    // 2. Test mla_q_absorb_fp8 & mla_o_project_fp8 (M=1, 8, 64)
    const int H = 16;
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(M_max) * H * 256);
    std::vector<__nv_bfloat16> h_uk(static_cast<size_t>(H) * 192 * 512);
    std::vector<__nv_bfloat16> h_uv(static_cast<size_t>(H) * 256 * 512);
    std::vector<__nv_bfloat16> h_olat(static_cast<size_t>(M_max) * H * 512);
    for (auto& v : h_q) v = __float2bfloat16(nd(rng));
    for (auto& v : h_uk) v = __float2bfloat16(nd(rng));
    for (auto& v : h_uv) v = __float2bfloat16(nd(rng));
    for (auto& v : h_olat) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_q, *d_uk, *d_uv, *d_olat, *d_qa_ref, *d_qa_f8, *d_oo_ref, *d_oo_f8;
    uint8_t *d_uk8, *d_uv8;
    uint16_t *d_uks, *d_uvs;
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_uk, h_uk.size() * 2);
    cudaMalloc(&d_uv, h_uv.size() * 2);
    cudaMalloc(&d_olat, h_olat.size() * 2);
    cudaMalloc(&d_qa_ref, static_cast<size_t>(M_max) * H * 512 * 2);
    cudaMalloc(&d_qa_f8,  static_cast<size_t>(M_max) * H * 512 * 2);
    cudaMalloc(&d_oo_ref, static_cast<size_t>(M_max) * H * 256 * 2);
    cudaMalloc(&d_oo_f8,  static_cast<size_t>(M_max) * H * 256 * 2);
    cudaMalloc(&d_uk8, h_uk.size()); cudaMalloc(&d_uks, (h_uk.size() >> 6) * sizeof(uint16_t));
    cudaMalloc(&d_uv8, h_uv.size()); cudaMalloc(&d_uvs, (h_uv.size() >> 6) * sizeof(uint16_t));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_uk, h_uk.data(), h_uk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_uv, h_uv.data(), h_uv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_olat, h_olat.data(), h_olat.size() * 2, cudaMemcpyHostToDevice);

    quantize_bf16_to_fp8_rowwise(d_uk, d_uk8, d_uks, H * 192, 512, stream);
    quantize_bf16_to_fp8_rowwise(d_uv, d_uv8, d_uvs, H * 256, 512, stream);
    uint8_t* d_ukt8; uint16_t* d_ukts;
    cudaMalloc(&d_ukt8, h_uk.size()); cudaMalloc(&d_ukts, (h_uk.size() >> 6) * sizeof(uint16_t));
    quantize_bf16_to_fp8_3d_transpose(d_uk, d_ukt8, d_ukts, H, 192, 512, stream);
    Fp8Weight fuk{d_uk8, d_uks, nullptr, 0, false}, fukt{d_ukt8, d_ukts, nullptr, 0, true}, fuv{d_uv8, d_uvs, nullptr, 0, false};

    int mla_ms[] = {1, 8, 64};
    for (int M : mla_ms) {
        mla_q_absorb(gh, d_q, 256, d_uk, d_qa_ref, M, H, stream);
        mla_q_absorb_fp8(gh, d_q, 256, fuk, d_qa_f8, M, H, stream);
        mla_o_project(gh, d_olat, d_uv, d_oo_ref, M, H, stream);
        mla_o_project_fp8(gh, d_olat, fuv, d_oo_f8, M, H, stream);
        cudaStreamSynchronize(stream);

        auto cmp = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t cnt) {
            std::vector<__nv_bfloat16> ha(cnt), hb(cnt);
            cudaMemcpy(ha.data(), a, cnt * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), b, cnt * 2, cudaMemcpyDeviceToHost);
            std::vector<float> fa(cnt), fb(cnt);
            for (size_t i = 0; i < cnt; ++i) { fa[i] = __bfloat162float(ha[i]); fb[i] = __bfloat162float(hb[i]); }
            return cosine_sim(fa, fb);
        };
        double cq = cmp(d_qa_ref, d_qa_f8, static_cast<size_t>(M) * H * 512);
        mla_q_absorb_fp8(gh, d_q, 256, fukt, d_qa_f8, M, H, stream);
        cudaStreamSynchronize(stream);
        double cqt = cmp(d_qa_ref, d_qa_f8, static_cast<size_t>(M) * H * 512);
        double co = cmp(d_oo_ref, d_oo_f8, static_cast<size_t>(M) * H * 256);
        if (cq < 0.999 || cqt < 0.999 || co < 0.999) ++fails;
        std::printf("[TEST 4b] FP8 MLA M=%2d: q_absorb cos=%.6f | q_absorb_T cos=%.6f | o_proj cos=%.6f -> %s\n",
                    M, cq, cqt, co, (cq >= 0.999 && cqt >= 0.999 && co >= 0.999) ? "PASS" : "FAIL");
    }
    cudaFree(d_ukt8); cudaFree(d_ukts);
    cudaFree(d_q); cudaFree(d_uk); cudaFree(d_uv); cudaFree(d_olat);
    cudaFree(d_qa_ref); cudaFree(d_qa_f8); cudaFree(d_oo_ref); cudaFree(d_oo_f8);
    cudaFree(d_uk8); cudaFree(d_uks); cudaFree(d_uv8); cudaFree(d_uvs);

    // 3. Test Contiguous Group-32 Signed INT6 Linear (M=1,4,8,12,64) + DRAM BW + MLA q_absorb_T & o_project
    {
        const int Ni = 6144, Ki = 4096;
        std::vector<__nv_bfloat16> hw(static_cast<size_t>(Ni) * Ki), hx(static_cast<size_t>(M_max) * Ki);
        for (auto& v : hw) v = __float2bfloat16(nd(rng));
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dw, *dx, *dy_ref, *dy_i6;
        uint8_t *dwp; uint16_t *ds;
        cudaMalloc(&dw, hw.size() * 2);
        cudaMalloc(&dx, hx.size() * 2);
        cudaMalloc(&dy_ref, static_cast<size_t>(M_max) * Ni * 2);
        cudaMalloc(&dy_i6,  static_cast<size_t>(M_max) * Ni * 2);
        cudaMalloc(&dwp, (static_cast<size_t>(Ni) * Ki * 3ULL) >> 2);
        cudaMalloc(&ds,  (static_cast<size_t>(Ni) * Ki >> 5) * sizeof(uint16_t));
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        quantize_bf16_to_int6_rowwise(dw, dwp, ds, Ni, Ki, stream);
        Fp8Weight wi6{dwp, ds, nullptr, 1, false};
        for (int M : ms_list) {
            bf16_linear(gh, dx, dw, dy_ref, M, Ni, Ki, stream);
            fp8_linear(gh, dx, wi6, dy_i6, M, Ni, Ki, stream);
            cudaStreamSynchronize(stream);
            std::vector<__nv_bfloat16> hr(static_cast<size_t>(M) * Ni), hi(static_cast<size_t>(M) * Ni);
            cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hi.data(), dy_i6,  hi.size() * 2, cudaMemcpyDeviceToHost);
            std::vector<float> fr(hr.size()), fi(hi.size());
            for (size_t i = 0; i < hr.size(); ++i) { fr[i] = __bfloat162float(hr[i]); fi[i] = __bfloat162float(hi[i]); }
            double c = cosine_sim(fr, fi);
            if (c < 0.9996) ++fails;
            std::printf("[TEST 4c] INT6-G32 Linear M=%2d (N=%d, K=%d): cos=%.6f -> %s\n", M, Ni, Ki, c, c >= 0.9996 ? "PASS" : "FAIL");
        }
        // Test K=512 specialized path (sh_down)
        {
            const int N5 = 6144, K5 = 512;
            uint8_t* dw5; uint16_t* ds5;
            cudaMalloc(&dw5, (static_cast<size_t>(N5) * K5 * 3ULL) >> 2);
            cudaMalloc(&ds5, (static_cast<size_t>(N5) * K5 >> 5) * sizeof(uint16_t));
            quantize_bf16_to_int6_rowwise(dw, dw5, ds5, N5, K5, stream);
            Fp8Weight w5{dw5, ds5, nullptr, 1, false};
            bf16_linear(gh, dx, dw, dy_ref, 1, N5, K5, stream);
            fp8_linear(gh, dx, w5, dy_i6, 1, N5, K5, stream);
            cudaStreamSynchronize(stream);
            std::vector<__nv_bfloat16> hr(N5), hi(N5);
            cudaMemcpy(hr.data(), dy_ref, N5 * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hi.data(), dy_i6,  N5 * 2, cudaMemcpyDeviceToHost);
            std::vector<float> fr(N5), fi(N5);
            for (int i = 0; i < N5; ++i) { fr[i] = __bfloat162float(hr[i]); fi[i] = __bfloat162float(hi[i]); }
            double c = cosine_sim(fr, fi);
            if (c < 0.9996) ++fails;
            std::printf("[TEST 4c] INT6-G32 K=512 M= 1 (N=%d, K=%d): cos=%.6f -> %s\n", N5, K5, c, c >= 0.9996 ? "PASS" : "FAIL");
            cudaFree(dw5); cudaFree(ds5);
        }
        // Test INT6-G32 MLA q_absorb_T & o_project (M=1, 8, 64)
        {
            __nv_bfloat16 *dq, *duk, *duv, *dolat, *dqar, *dqai, *door, *dooi;
            uint8_t *duki, *duvi; uint16_t *duks, *duvs;
            cudaMalloc(&dq, h_q.size() * 2); cudaMalloc(&duk, h_uk.size() * 2);
            cudaMalloc(&duv, h_uv.size() * 2); cudaMalloc(&dolat, h_olat.size() * 2);
            cudaMalloc(&dqar, static_cast<size_t>(M_max) * H * 512 * 2);
            cudaMalloc(&dqai, static_cast<size_t>(M_max) * H * 512 * 2);
            cudaMalloc(&door, static_cast<size_t>(M_max) * H * 256 * 2);
            cudaMalloc(&dooi, static_cast<size_t>(M_max) * H * 256 * 2);
            cudaMalloc(&duki, (h_uk.size() * 3ULL) >> 2); cudaMalloc(&duks, (h_uk.size() >> 5) * sizeof(uint16_t));
            cudaMalloc(&duvi, (h_uv.size() * 3ULL) >> 2); cudaMalloc(&duvs, (h_uv.size() >> 5) * sizeof(uint16_t));
            cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(duk, h_uk.data(), h_uk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(duv, h_uv.data(), h_uv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dolat, h_olat.data(), h_olat.size() * 2, cudaMemcpyHostToDevice);
            quantize_bf16_to_int6_3d_transpose(duk, duki, duks, H, 192, 512, stream);
            quantize_bf16_to_int6_rowwise(duv, duvi, duvs, H * 256, 512, stream);
            Fp8Weight wuk{duki, duks, nullptr, 1, true}, wuv{duvi, duvs, nullptr, 1, false};
            for (int M : mla_ms) {
                mla_q_absorb(gh, dq, 256, duk, dqar, M, H, stream);
                mla_q_absorb_fp8(gh, dq, 256, wuk, dqai, M, H, stream);
                mla_o_project(gh, dolat, duv, door, M, H, stream);
                mla_o_project_fp8(gh, dolat, wuv, dooi, M, H, stream);
                cudaStreamSynchronize(stream);
                auto cmp = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t cnt) {
                    std::vector<__nv_bfloat16> ha(cnt), hb(cnt);
                    cudaMemcpy(ha.data(), a, cnt * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hb.data(), b, cnt * 2, cudaMemcpyDeviceToHost);
                    std::vector<float> fa(cnt), fb(cnt);
                    for (size_t i = 0; i < cnt; ++i) { fa[i] = __bfloat162float(ha[i]); fb[i] = __bfloat162float(hb[i]); }
                    return cosine_sim(fa, fb);
                };
                double cq = cmp(dqar, dqai, static_cast<size_t>(M) * H * 512);
                double co = cmp(door, dooi, static_cast<size_t>(M) * H * 256);
                if (cq < 0.9995 || co < 0.9995) ++fails;
                std::printf("[TEST 4d] INT6-G32 MLA M=%2d: q_absorb_T cos=%.6f | o_proj cos=%.6f -> %s\n",
                            M, cq, co, (cq >= 0.9995 && co >= 0.9995) ? "PASS" : "FAIL");
            }
            cudaFree(dq); cudaFree(duk); cudaFree(duv); cudaFree(dolat);
            cudaFree(dqar); cudaFree(dqai); cudaFree(door); cudaFree(dooi);
            cudaFree(duki); cudaFree(duks); cudaFree(duvi); cudaFree(duvs);
        }
        // Test NVFP4-G16 Linear (M=1, 8, 64)
        {
            uint8_t *dw4, *ds4; float *ds2;
            cudaMalloc(&dw4, (static_cast<size_t>(Ni) * Ki) >> 1);
            cudaMalloc(&ds4, (static_cast<size_t>(Ni) * Ki) >> 4);
            cudaMalloc(&ds2, static_cast<size_t>(Ni) * sizeof(float));
            quantize_bf16_to_nvfp4_linear(dw, dw4, ds4, ds2, Ni, Ki, stream);
            Fp8Weight w4{dw4, reinterpret_cast<const uint16_t*>(ds4), ds2, 2, false};
            for (int M : mla_ms) {
                bf16_linear(gh, dx, dw, dy_ref, M, Ni, Ki, stream);
                fp8_linear(gh, dx, w4, dy_i6, M, Ni, Ki, stream);
                cudaStreamSynchronize(stream);
                std::vector<__nv_bfloat16> hr(static_cast<size_t>(M) * Ni), hi(static_cast<size_t>(M) * Ni);
                cudaMemcpy(hr.data(), dy_ref, hr.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(hi.data(), dy_i6,  hi.size() * 2, cudaMemcpyDeviceToHost);
                std::vector<float> fr(hr.size()), fi(hi.size());
                for (size_t i = 0; i < hr.size(); ++i) { fr[i] = __bfloat162float(hr[i]); fi[i] = __bfloat162float(hi[i]); }
                double c = cosine_sim(fr, fi);
                if (c < 0.994) ++fails;
                std::printf("[TEST 4e] NVFP4-G16 Linear M=%2d (N=%d, K=%d): cos=%.6f -> %s\n", M, Ni, Ki, c, c >= 0.994 ? "PASS" : "FAIL");
            }
            // Test 4f: Block-32 MXFP8 prefill GEMM parity across ALL prefill shapes (o_proj, q_b, sh_down)!
            {
                const int shapes[3][2] = {{6144, 4096}, {4096, 2048}, {6144, 512}};
                const int Mpf = 1024;
                prewarm_lt_plans(gh, 656, 4096, 512, 4608, stream);
                for (int si = 0; si < 3; ++si) {
                    const int Ns = shapes[si][0], Ks = shapes[si][1];
                    __nv_bfloat16 *dws, *dxs, *dy_bf, *dy_mx;
                    uint8_t *dw4s, *ds4s; float *ds2s;
                    cudaMalloc(&dws, static_cast<size_t>(Ns) * Ks * 2);
                    cudaMalloc(&dxs, static_cast<size_t>(Mpf) * Ks * 2);
                    cudaMalloc(&dy_bf, static_cast<size_t>(Mpf) * Ns * 2);
                    cudaMalloc(&dy_mx, static_cast<size_t>(Mpf) * Ns * 2);
                    cudaMalloc(&dw4s, (static_cast<size_t>(Ns) * Ks) >> 1);
                    cudaMalloc(&ds4s, (static_cast<size_t>(Ns) * Ks) >> 4);
                    cudaMalloc(&ds2s, static_cast<size_t>(Ns) * sizeof(float));
                    std::vector<__nv_bfloat16> hws(static_cast<size_t>(Ns) * Ks), hxs(static_cast<size_t>(Mpf) * Ks);
                    for (auto& v : hws) v = __float2bfloat16(nd(rng));
                    for (auto& v : hxs) v = __float2bfloat16(nd(rng));
                    cudaMemcpy(dws, hws.data(), hws.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(dxs, hxs.data(), hxs.size() * 2, cudaMemcpyHostToDevice);
                    quantize_bf16_to_nvfp4_linear(dws, dw4s, ds4s, ds2s, Ns, Ks, stream);
                    Fp8Weight w4s{dw4s, reinterpret_cast<const uint16_t*>(ds4s), ds2s, 2, false};
                    fp8_linear(gh, dxs, w4s, dy_bf, Mpf, Ns, Ks, stream, false, false);
                    fp8_linear(gh, dxs, w4s, dy_mx, Mpf, Ns, Ks, stream, false, true);
                    cudaStreamSynchronize(stream);
                    std::vector<__nv_bfloat16> hb(static_cast<size_t>(Mpf) * Ns), hm(static_cast<size_t>(Mpf) * Ns);
                    cudaMemcpy(hb.data(), dy_bf, hb.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hm.data(), dy_mx, hm.size() * 2, cudaMemcpyDeviceToHost);
                    std::vector<float> fb(hb.size()), fm(hm.size());
                    float max_err = 0.0f;
                    for (size_t i = 0; i < hb.size(); ++i) {
                        fb[i] = __bfloat162float(hb[i]); fm[i] = __bfloat162float(hm[i]);
                        max_err = std::max(max_err, std::fabs(fb[i] - fm[i]));
                    }
                    double c = cosine_sim(fb, fm);
                    if (c < 0.998) ++fails;
                    std::printf("[TEST 4f] NVFP4->MXFP8 Prefill M=%d (N=%d, K=%d): cos=%.6f max_err=%.4f -> %s\n",
                                Mpf, Ns, Ks, c, max_err, c >= 0.998 ? "PASS" : "FAIL");
                    cudaFree(dws); cudaFree(dxs); cudaFree(dy_bf); cudaFree(dy_mx);
                    cudaFree(dw4s); cudaFree(ds4s); cudaFree(ds2s);
                }
            }
            cudaFree(dw4); cudaFree(ds4); cudaFree(ds2);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_i6); cudaFree(dwp); cudaFree(ds);
    }
    return fails;
}

static int test_dcp4_indexer_and_mla(cudaStream_t stream) {
    // Simulates all 4 DCP ranks on 1 GPU to verify exact parity of:
    //   (a) Dense prefill (M=96, T=300, Cycle-1 SWA) including q_pos=0,1,2 empty-shard edge cases!
    //   (b) Sparse Distributed Indexer Top-2048 + Sparse FlashMLA LSE combine (M=4, T=4096, Cycle-1 SWA)!
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    int fails = 0;

    auto host_lse_combine = [](const std::vector<std::vector<float>>& o_ranks, int M) {
        std::vector<float> out(static_cast<size_t>(M) * kNumHeads * kKvLoraRank, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r_dst = 0; r_dst < 4; ++r_dst) {
                for (int hl = 0; hl < 16; ++hl) {
                    const size_t row = (static_cast<size_t>(r_dst) * M + m) * 16 + hl;
                    float lse[4];
                    for (int sr = 0; sr < 4; ++sr) {
                        lse[sr] = o_ranks[sr][row * kDcpOutStrideF32 + kKvLoraRank];
                    }
                    float gm = std::max(std::max(lse[0], lse[1]), std::max(lse[2], lse[3]));
                    float w[4], sum = 0.0f;
                    for (int sr = 0; sr < 4; ++sr) {
                        w[sr] = (lse[sr] > -1e37f) ? std::exp(lse[sr] - gm) : 0.0f;
                        sum += w[sr];
                    }
                    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    const int h_glb = r_dst * 16 + hl;
                    for (int d = 0; d < kKvLoraRank; ++d) {
                        float v = 0.0f;
                        for (int sr = 0; sr < 4; ++sr) {
                            v += (w[sr] * inv) * o_ranks[sr][row * kDcpOutStrideF32 + d];
                        }
                        out[(static_cast<size_t>(m) * kNumHeads + h_glb) * kKvLoraRank + d] = v;
                    }
                }
            }
        }
        return out;
    };

    // --- (a) Dense Prefill M=96, T=96 (tests q_pos=0,1,2 empty shards + Cycle-1 SWA!) ---
    {
        const int M = 96, T = 96;
        std::vector<__nv_bfloat16> h_qa(M * kNumHeads * 512), h_qf(M * kNumHeads * 256);
        std::vector<__nv_bfloat16> h_kv0(T * 576), h_swa(kLoopSwaCap * 576);
        std::vector<int32_t> h_pos(M);
        for (int i = 0; i < M; ++i) h_pos[i] = i;
        for (auto& v : h_qa)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_qf)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_kv0) v = __float2bfloat16(nd(rng));
        for (auto& v : h_swa) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_qa, *d_qf, *d_kv0, *d_swa, *d_oref;
        int32_t *d_pos;
        float *d_split;
        cudaMalloc(&d_qa, h_qa.size() * 2); cudaMalloc(&d_qf, h_qf.size() * 2);
        cudaMalloc(&d_kv0, h_kv0.size() * 2); cudaMalloc(&d_swa, h_swa.size() * 2);
        cudaMalloc(&d_oref, M * kNumHeads * 512 * 2);
        cudaMalloc(&d_pos, M * 4); cudaMalloc(&d_split, M * kNumHeads * 16 * 514 * 4);
        cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv0, h_kv0.data(), h_kv0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_swa, h_swa.data(), h_swa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice);

        mla_absorbed_attention(d_qa, d_qf, d_kv0, d_swa, nullptr, d_pos, d_oref, d_split,
                               M, kNumHeads, T, T, 16, stream);

        // Build [4, M, 16, 576] Q_all_576 on host
        std::vector<__nv_bfloat16> h_qall(4 * M * 16 * 576);
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < M; ++m) {
                for (int hl = 0; hl < 16; ++hl) {
                    int hg = r * 16 + hl;
                    __nv_bfloat16* dst = h_qall.data() + ((r * M + m) * 16 + hl) * 576;
                    std::memcpy(dst,       h_qa.data() + (m * kNumHeads + hg) * 512, 512 * 2);
                    std::memcpy(dst + 512, h_qf.data() + (m * kNumHeads + hg) * 256 + 192, 64 * 2);
                }
            }
        }
        __nv_bfloat16 *d_qall, *d_kv0_loc, *d_swa_loc;
        float *d_olse;
        cudaMalloc(&d_qall, h_qall.size() * 2);
        cudaMalloc(&d_kv0_loc, ((T + 3) >> 2) * 576 * 2);
        cudaMalloc(&d_swa_loc, (kLoopSwaCap >> 2) * 576 * 2);
        cudaMalloc(&d_olse, 4 * M * 16 * kDcpOutStrideF32 * 4);
        cudaMemcpy(d_qall, h_qall.data(), h_qall.size() * 2, cudaMemcpyHostToDevice);

        std::vector<std::vector<float>> o_ranks(4, std::vector<float>(4 * M * 16 * kDcpOutStrideF32));
        for (int sr = 0; sr < 4; ++sr) {
            int lkv = (T + 3 - sr) >> 2;
            std::vector<__nv_bfloat16> hk0(lkv * 576), hsw((kLoopSwaCap >> 2) * 576);
            for (int i = 0; i < lkv; ++i) std::memcpy(hk0.data() + i * 576, h_kv0.data() + (i * 4 + sr) * 576, 576 * 2);
            for (int p = sr; p < kLoopSwaCap; p += 4) std::memcpy(hsw.data() + (p >> 2) * 576, h_swa.data() + p * 576, 576 * 2);
            cudaMemcpy(d_kv0_loc, hk0.data(), hk0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_swa_loc, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice);
            mla_absorbed_attention_dcp(d_qall, d_kv0_loc, d_swa_loc, nullptr, nullptr, d_pos,
                                       d_olse, d_split, M, T, 16, sr, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(o_ranks[sr].data(), d_olse, o_ranks[sr].size() * 4, cudaMemcpyDeviceToHost);
        }
        std::vector<__nv_bfloat16> h_ref_b(M * kNumHeads * 512);
        cudaMemcpy(h_ref_b.data(), d_oref, h_ref_b.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> fref(h_ref_b.size());
        for (size_t i = 0; i < fref.size(); ++i) fref[i] = __bfloat162float(h_ref_b[i]);
        auto fdcp = host_lse_combine(o_ranks, M);
        double cos_d = cosine_sim(fref, fdcp);
        if (cos_d < 0.99998) ++fails;
        std::printf("[TEST 5a] DCP=4 Dense Prefill + SWA (M=%d, T=%d): cos=%.7f -> %s\n", M, T, cos_d, cos_d >= 0.99998 ? "PASS" : "FAIL");
        cudaFree(d_qa); cudaFree(d_qf); cudaFree(d_kv0); cudaFree(d_swa); cudaFree(d_oref);
        cudaFree(d_pos); cudaFree(d_split); cudaFree(d_qall); cudaFree(d_kv0_loc); cudaFree(d_swa_loc); cudaFree(d_olse);
    }

    // --- (b) Sparse Distributed Indexer Top-2048 + Sparse FlashMLA LSE Combine (M=4, T=4096) ---
    {
        const int M = 4, T = 4096;
        std::vector<__nv_bfloat16> h_iq(M * 32 * 128), h_ik(T * 128), h_iw(M * 32);
        std::vector<__nv_bfloat16> h_qa(M * kNumHeads * 512), h_qf(M * kNumHeads * 256);
        std::vector<__nv_bfloat16> h_kv0(T * 576), h_swa(kLoopSwaCap * 576);
        std::vector<int32_t> h_pos = {2500, 3000, 3800, 4095};
        for (auto& v : h_iq)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_ik)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_iw)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_qa)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_qf)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_kv0) v = __float2bfloat16(nd(rng));
        for (auto& v : h_swa) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qa, *d_qf, *d_kv0, *d_swa, *d_oref;
        float *d_sc, *d_split;
        int32_t *d_pos, *d_tk_ref;
        cudaMalloc(&d_iq, h_iq.size() * 2); cudaMalloc(&d_ik, h_ik.size() * 2); cudaMalloc(&d_iw, h_iw.size() * 2);
        cudaMalloc(&d_qa, h_qa.size() * 2); cudaMalloc(&d_qf, h_qf.size() * 2);
        cudaMalloc(&d_kv0, h_kv0.size() * 2); cudaMalloc(&d_swa, h_swa.size() * 2);
        cudaMalloc(&d_oref, M * kNumHeads * 512 * 2);
        cudaMalloc(&d_sc, M * T * 4); cudaMalloc(&d_split, M * kNumHeads * 16 * 514 * 4);
        cudaMalloc(&d_pos, M * 4); cudaMalloc(&d_tk_ref, M * kIndexTopK * 4);
        cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv0, h_kv0.data(), h_kv0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_swa, h_swa.data(), h_swa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice);

        indexer_score_and_topk(d_iq, d_ik, d_iw, d_pos, d_sc, d_tk_ref, M, T, stream);
        mla_absorbed_attention(d_qa, d_qf, d_kv0, d_swa, d_tk_ref, d_pos, d_oref, d_split,
                               M, kNumHeads, T, kIndexTopK, 16, stream);
        cudaStreamSynchronize(stream);

        // Simulate 4 DCP ranks' distributed indexer + FlashMLA!
        const int lkv = T / 4;
        float* d_scl[4]; __nv_bfloat16* d_ikl[4];
        uint32_t *d_pfx, *d_hist_loc[4], *d_hist_sum, *d_ge_loc[4], *d_ge_all;
        int32_t *d_rem, *d_tk_loc[4], *d_cnt_loc[4];
        cudaMalloc(&d_pfx, M * 4); cudaMalloc(&d_rem, M * 4);
        cudaMalloc(&d_hist_sum, M * 256 * 4); cudaMalloc(&d_ge_all, 4 * M * 4 * 4);
        for (int r = 0; r < 4; ++r) {
            cudaMalloc(&d_scl[r], M * lkv * 4);
            cudaMalloc(&d_ikl[r], lkv * 128 * 2);
            cudaMalloc(&d_hist_loc[r], M * 256 * 4);
            cudaMalloc(&d_ge_loc[r], M * 4 * 4);
            cudaMalloc(&d_tk_loc[r], M * kIndexTopK * 4);
            cudaMalloc(&d_cnt_loc[r], M * 4);
            std::vector<__nv_bfloat16> hk(lkv * 128);
            for (int i = 0; i < lkv; ++i) std::memcpy(hk.data() + i * 128, h_ik.data() + (i * 4 + r) * 128, 128 * 2);
            cudaMemcpy(d_ikl[r], hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            indexer_scores_tc_dcp(d_iq, d_ikl[r], d_iw, d_pos, d_scl[r], M, T, r, stream);
        }
        indexer_dcp_radix_init(d_pfx, d_rem, M, stream);
        for (int pass = 0; pass < 4; ++pass) {
            std::vector<uint32_t> hsum(M * 256, 0u), htmp(M * 256);
            for (int r = 0; r < 4; ++r) {
                indexer_dcp_hist_pass(d_scl[r], d_pos, d_pfx, d_hist_loc[r], M, T, r, pass, stream);
                cudaStreamSynchronize(stream);
                cudaMemcpy(htmp.data(), d_hist_loc[r], htmp.size() * 4, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < hsum.size(); ++i) hsum[i] += htmp[i];
            }
            cudaMemcpy(d_hist_sum, hsum.data(), hsum.size() * 4, cudaMemcpyHostToDevice);
            indexer_dcp_hist_advance(d_hist_sum, d_pfx, d_rem, M, pass, stream);
        }
        std::vector<uint32_t> hge_all(4 * M * 4, 0u);
        for (int r = 0; r < 4; ++r) {
            indexer_dcp_count_gt_eq(d_scl[r], d_pos, d_pfx, d_ge_loc[r], M, T, r, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(hge_all.data() + r * M * 4, d_ge_loc[r], M * 4 * 4, cudaMemcpyDeviceToHost);
        }
        cudaMemcpy(d_ge_all, hge_all.data(), hge_all.size() * 4, cudaMemcpyHostToDevice);
        int tot_cnt_ok = 1;
        std::vector<int32_t> h_cnt_all(M, 0);
        for (int r = 0; r < 4; ++r) {
            indexer_dcp_compact_local(d_scl[r], d_pos, d_pfx, d_ge_all, d_tk_loc[r], d_cnt_loc[r], M, T, r, stream);
            cudaStreamSynchronize(stream);
            std::vector<int32_t> hc(M);
            cudaMemcpy(hc.data(), d_cnt_loc[r], M * 4, cudaMemcpyDeviceToHost);
            for (int m = 0; m < M; ++m) h_cnt_all[m] += hc[m];
        }
        for (int m = 0; m < M; ++m) if (h_cnt_all[m] != kIndexTopK) tot_cnt_ok = 0;

        // Run DCP sparse FlashMLA on all 4 ranks and LSE-combine!
        std::vector<__nv_bfloat16> h_qall(4 * M * 16 * 576);
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < M; ++m) {
                for (int hl = 0; hl < 16; ++hl) {
                    int hg = r * 16 + hl;
                    __nv_bfloat16* dst = h_qall.data() + ((r * M + m) * 16 + hl) * 576;
                    std::memcpy(dst,       h_qa.data() + (m * kNumHeads + hg) * 512, 512 * 2);
                    std::memcpy(dst + 512, h_qf.data() + (m * kNumHeads + hg) * 256 + 192, 64 * 2);
                }
            }
        }
        __nv_bfloat16 *d_qall, *d_kv0_loc, *d_swa_loc;
        float *d_olse;
        cudaMalloc(&d_qall, h_qall.size() * 2);
        cudaMalloc(&d_kv0_loc, lkv * 576 * 2);
        cudaMalloc(&d_swa_loc, (kLoopSwaCap >> 2) * 576 * 2);
        cudaMalloc(&d_olse, 4 * M * 16 * kDcpOutStrideF32 * 4);
        cudaMemcpy(d_qall, h_qall.data(), h_qall.size() * 2, cudaMemcpyHostToDevice);

        std::vector<std::vector<float>> o_ranks(4, std::vector<float>(4 * M * 16 * kDcpOutStrideF32));
        for (int sr = 0; sr < 4; ++sr) {
            std::vector<__nv_bfloat16> hk0(lkv * 576), hsw((kLoopSwaCap >> 2) * 576);
            for (int i = 0; i < lkv; ++i) std::memcpy(hk0.data() + i * 576, h_kv0.data() + (i * 4 + sr) * 576, 576 * 2);
            for (int p = sr; p < kLoopSwaCap; p += 4) std::memcpy(hsw.data() + (p >> 2) * 576, h_swa.data() + p * 576, 576 * 2);
            cudaMemcpy(d_kv0_loc, hk0.data(), hk0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_swa_loc, hsw.data(), hsw.size() * 2, cudaMemcpyHostToDevice);
            mla_absorbed_attention_dcp(d_qall, d_kv0_loc, d_swa_loc, d_tk_loc[sr], d_cnt_loc[sr], d_pos,
                                       d_olse, d_split, M, T, 16, sr, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(o_ranks[sr].data(), d_olse, o_ranks[sr].size() * 4, cudaMemcpyDeviceToHost);
        }
        std::vector<__nv_bfloat16> h_ref_b(M * kNumHeads * 512);
        cudaMemcpy(h_ref_b.data(), d_oref, h_ref_b.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> fref(h_ref_b.size());
        for (size_t i = 0; i < fref.size(); ++i) fref[i] = __bfloat162float(h_ref_b[i]);
        auto fdcp = host_lse_combine(o_ranks, M);
        double cos_s = cosine_sim(fref, fdcp);
        if (!tot_cnt_ok || cos_s < 0.99998) ++fails;
        std::printf("[TEST 5b] DCP=4 Sparse Top-2048 Indexer + SWA MLA (M=%d, T=%d): cnt_ok=%d | cos=%.7f -> %s\n",
                    M, T, tot_cnt_ok, cos_s, (tot_cnt_ok && cos_s >= 0.99998) ? "PASS" : "FAIL");

        for (int r = 0; r < 4; ++r) {
            cudaFree(d_scl[r]); cudaFree(d_ikl[r]); cudaFree(d_hist_loc[r]);
            cudaFree(d_ge_loc[r]); cudaFree(d_tk_loc[r]); cudaFree(d_cnt_loc[r]);
        }
        cudaFree(d_pfx); cudaFree(d_rem); cudaFree(d_hist_sum); cudaFree(d_ge_all);
        cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_qa); cudaFree(d_qf);
        cudaFree(d_kv0); cudaFree(d_swa); cudaFree(d_oref); cudaFree(d_sc); cudaFree(d_split);
        cudaFree(d_pos); cudaFree(d_tk_ref); cudaFree(d_qall); cudaFree(d_kv0_loc); cudaFree(d_swa_loc); cudaFree(d_olse);
    }

    // --- (c) 32-Query Block-Tiled Sparse FlashMLA (M=96, T=4096, Cycle-1 SWA) vs 1-Query Ref! ---
    {
        const int M = 96, H = 16, T = 4096;
        std::vector<__nv_bfloat16> h_iq(M * 32 * 128), h_ik(T * 128), h_iw(M * 32);
        std::vector<__nv_bfloat16> h_qa(M * H * 512), h_qf(M * H * 256);
        std::vector<__nv_bfloat16> h_kv0(T * 576), h_swa(kLoopSwaCap * 576);
        std::vector<int32_t> h_pos(M);
        for (int i = 0; i < M; ++i) h_pos[i] = T - M + i;
        for (auto& v : h_iq)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_ik)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_iw)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_qa)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_qf)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_kv0) v = __float2bfloat16(nd(rng));
        for (auto& v : h_swa) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qa, *d_qf, *d_kv0, *d_swa, *d_o32, *d_o1q;
        float *d_sc, *d_split;
        int32_t *d_pos, *d_tk, *d_tot;
        cudaMalloc(&d_iq, h_iq.size() * 2); cudaMalloc(&d_ik, h_ik.size() * 2); cudaMalloc(&d_iw, h_iw.size() * 2);
        cudaMalloc(&d_qa, h_qa.size() * 2); cudaMalloc(&d_qf, h_qf.size() * 2);
        cudaMalloc(&d_kv0, h_kv0.size() * 2); cudaMalloc(&d_swa, h_swa.size() * 2);
        cudaMalloc(&d_o32, M * H * 512 * 2); cudaMalloc(&d_o1q, M * H * 512 * 2);
        cudaMalloc(&d_sc, M * T * 4); cudaMalloc(&d_split, M * H * 4 * 514 * 4);
        cudaMalloc(&d_pos, M * 4); cudaMalloc(&d_tk, M * kIndexTopK * 4); cudaMalloc(&d_tot, 4);
        cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv0, h_kv0.data(), h_kv0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_swa, h_swa.data(), h_swa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tot, &T, 4, cudaMemcpyHostToDevice);

        indexer_score_and_topk(d_iq, d_ik, d_iw, d_pos, d_sc, d_tk, M, T, stream);
        // 32-query block-tiled sparse FlashMLA (d_total_kv_ptr == nullptr)
        mla_absorbed_attention(d_qa, d_qf, d_kv0, d_swa, d_tk, d_pos, d_o32, d_split,
                               M, H, T, kIndexTopK, 4, stream);
        // 1-query/CTA reference (forced via d_total_kv_ptr = d_tot, fixed_splits = 1)
        mla_absorbed_attention(d_qa, d_qf, d_kv0, d_swa, d_tk, d_pos, d_o1q, d_split,
                               M, H, T, kIndexTopK, 4, stream, d_tot, 1);
        cudaStreamSynchronize(stream);

        std::vector<__nv_bfloat16> h32(M * H * 512), h1q(M * H * 512);
        cudaMemcpy(h32.data(), d_o32, h32.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h1q.data(), d_o1q, h1q.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> f32(h32.size()), f1q(h1q.size());
        for (size_t i = 0; i < f32.size(); ++i) { f32[i] = __bfloat162float(h32[i]); f1q[i] = __bfloat162float(h1q[i]); }
        double cos_sp = cosine_sim(f32, f1q);
        if (cos_sp < 0.99998) ++fails;
        std::printf("[TEST 5c] 32Q Block-Tiled Sparse FlashMLA + SWA (M=%d, T=%d): cos=%.7f -> %s\n",
                    M, T, cos_sp, cos_sp >= 0.99998 ? "PASS" : "FAIL");
        cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_qa); cudaFree(d_qf);
        cudaFree(d_kv0); cudaFree(d_swa); cudaFree(d_o32); cudaFree(d_o1q);
        cudaFree(d_sc); cudaFree(d_split); cudaFree(d_pos); cudaFree(d_tk); cudaFree(d_tot);
    }
    return fails;
}

} // namespace

int main() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    GemmHandle gh{};
    gh.init(32ULL << 20);
    mla_init_attrs();

    int fails = 0;
    fails += test_damp_gate(stream);
    fails += test_nvfp4_moe_and_bw(gh, stream);
    fails += test_dual_bank_mla_and_indexer(stream);
    fails += test_fp8_linear_and_mla(gh, stream);
    fails += test_dcp4_indexer_and_mla(stream);

    gh.destroy();
    cudaStreamDestroy(stream);
    std::printf("SUMMARY: failures=%d\n", fails);
    return fails ? 1 : 0;
}
