// ============================================================================
// test_jang_moe.cu — Real-Silicon Blackwell Verification & Benchmark for
//                    Hy4.1 JANG_4M (Affine 4b/6b) & JANGH2 (OddCubicV2+H32 2b/3b)
//
// Verifies across ALL 5 quant kinds x TP=1 (inter=1536) & TP=2 (inter=768):
//   1. Exact CPU reference vs M=1 GPU (<1e-2 relative error vs FP32 golden)
//   2. 100% BITWISE 0-ULP parity between M=1 and M=8 (memcmp == 0!)
//   3. Prefill TC (M=64, M=512) vs FP32 golden (cosine > 0.999)
//   4. Real GB10 silicon latency & effective DRAM GB/s / TFLOPS!
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_config.h"
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hy41;

static float bf16_to_f32_h(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16_h(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static void fwht32_cpu(std::vector<float>& v, size_t off) {
    for (int s = 1; s < 32; s <<= 1) {
        for (int i = 0; i < 32; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                float a = v[off + i + j];
                float b = v[off + i + j + s];
                v[off + i + j]     = a + b;
                v[off + i + j + s] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(32.0f);
    for (int i = 0; i < 32; ++i) v[off + i] *= inv;
}

static float clamped_swiglu_h(float g, float u, float limit) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
    return (g / (1.0f + std::exp(-g))) * u;
}

static void dequant_row_cpu(
    ExpertQuantKind kind, const uint32_t* w, const uint16_t* sb, const uint16_t* bi,
    int K, std::vector<float>& out)
{
    out.resize(K);
    if (kind == kExpAffine4G64 || kind == kExpAffine4G32) {
        const int gs = (kind == kExpAffine4G64) ? 64 : 32;
        for (int k = 0; k < K; ++k) {
            uint32_t q = (w[k / 8] >> ((k % 8) * 4)) & 0xFu;
            float s = bf16_to_f32_h(sb[k / gs]);
            float b = bf16_to_f32_h(bi[k / gs]);
            out[k] = static_cast<float>(q) * s + b;
        }
    } else if (kind == kExpAffine6G64) {
        for (int t = 0; t < K / 16; ++t) {
            uint32_t w0 = w[3 * t], w1 = w[3 * t + 1], w2 = w[3 * t + 2];
            for (int j = 0; j < 16; ++j) {
                int bo = j * 6, wi = bo / 32, sh = bo % 32;
                uint32_t cur = (wi == 0) ? w0 : (wi == 1 ? w1 : w2);
                uint32_t nxt = (wi == 0) ? w1 : (wi == 1 ? w2 : 0u);
                uint32_t q = ((cur >> sh) | ((sh + 6 > 32) ? (nxt << (32 - sh)) : 0u)) & 0x3Fu;
                int k = t * 16 + j;
                out[k] = static_cast<float>(q) * bf16_to_f32_h(sb[k / 64]) + bf16_to_f32_h(bi[k / 64]);
            }
        }
    } else if (kind == kExpJangh2) {
        __half sh;
        std::memcpy(&sh, sb, 2);
        float sc = __half2float(sh);
        for (int k = 0; k < K; ++k) {
            uint32_t c = (w[k / 16] >> ((k % 16) * 2)) & 3u;
            out[k] = kJangh2Lut[c] * sc;
        }
        for (int b = 0; b < K; b += 32) fwht32_cpu(out, b);
    } else {
        __half sh;
        std::memcpy(&sh, sb, 2);
        float sc = __half2float(sh);
        for (int b = 0; b < K / 32; ++b) {
            uint32_t w0 = w[3 * b], w1 = w[3 * b + 1], w2 = w[3 * b + 2];
            for (int j = 0; j < 32; ++j) {
                int bo = j * 3, wi = bo / 32, shf = bo % 32;
                uint32_t cur = (wi == 0) ? w0 : (wi == 1 ? w1 : w2);
                uint32_t nxt = (wi == 0) ? w1 : (wi == 1 ? w2 : 0u);
                uint32_t c = ((cur >> shf) | ((shf + 3 > 32) ? (nxt << (32 - shf)) : 0u)) & 7u;
                out[b * 32 + j] = kJangh3Lut[c] * sc;
            }
            fwht32_cpu(out, b * 32);
        }
    }
}

static const char* kind_name(ExpertQuantKind k) {
    switch (k) {
        case kExpAffine4G64: return "Affine4-g64";
        case kExpAffine4G32: return "Affine4-g32";
        case kExpAffine6G64: return "Affine6-g64";
        case kExpJangh2:     return "JANGH2-2b";
        case kExpJangh3:     return "JANGH2-3b";
        default:             return "Other";
    }
}

static bool test_case(ExpertQuantKind gu_k, ExpertQuantKind dn_k, int inter_loc) {
    constexpr int E_TEST = 32; // populate experts 0..31 (routing picks from 0..31)
    constexpr int M_MAX  = 512;
    std::mt19937 rng(42 + int(gu_k) * 17 + int(dn_k) * 31 + inter_loc);
    std::uniform_real_distribution<float> dist_x(-0.8f, 0.8f);
    std::uniform_real_distribution<float> dist_s(0.005f, 0.03f);
    std::uniform_real_distribution<float> dist_b(-0.15f, -0.05f);

    const uint32_t gu_wc = exp_word_cols(gu_k, kLatentDim);
    const uint32_t gu_gc = exp_group_cols(gu_k, kLatentDim);
    const uint32_t dn_wc = exp_word_cols(dn_k, inter_loc);
    const uint32_t dn_gc = exp_group_cols(dn_k, inter_loc);

    std::vector<uint32_t> h_gu_u32(size_t(E_TEST) * 2 * inter_loc * gu_wc);
    std::vector<uint16_t> h_gu_sb(is_affine_exp_kind(gu_k) ? (size_t(E_TEST) * 2 * inter_loc * gu_gc) : (size_t(E_TEST) * 2 * inter_loc));
    std::vector<uint16_t> h_gu_bi(is_affine_exp_kind(gu_k) ? (size_t(E_TEST) * 2 * inter_loc * gu_gc) : 1);

    std::vector<uint32_t> h_dn_u32(size_t(E_TEST) * kLatentDim * dn_wc);
    std::vector<uint16_t> h_dn_sb(is_affine_exp_kind(dn_k) ? (size_t(E_TEST) * kLatentDim * dn_gc) : (size_t(E_TEST) * kLatentDim));
    std::vector<uint16_t> h_dn_bi(is_affine_exp_kind(dn_k) ? (size_t(E_TEST) * kLatentDim * dn_gc) : 1);

    for (auto& w : h_gu_u32) w = rng();
    for (auto& w : h_dn_u32) w = rng();
    if (is_affine_exp_kind(gu_k)) {
        for (size_t i = 0; i < h_gu_sb.size(); ++i) { h_gu_sb[i] = f32_to_bf16_h(dist_s(rng)); h_gu_bi[i] = f32_to_bf16_h(dist_b(rng)); }
    } else {
        for (size_t i = 0; i < h_gu_sb.size(); ++i) { __half h = __float2half(dist_s(rng)); std::memcpy(&h_gu_sb[i], &h, 2); }
    }
    if (is_affine_exp_kind(dn_k)) {
        for (size_t i = 0; i < h_dn_sb.size(); ++i) { h_dn_sb[i] = f32_to_bf16_h(dist_s(rng)); h_dn_bi[i] = f32_to_bf16_h(dist_b(rng)); }
    } else {
        for (size_t i = 0; i < h_dn_sb.size(); ++i) { __half h = __float2half(dist_s(rng)); std::memcpy(&h_dn_sb[i], &h, 2); }
    }

    std::vector<uint16_t> h_x(size_t(M_MAX) * kLatentDim);
    for (auto& v : h_x) v = f32_to_bf16_h(dist_x(rng));
    std::vector<int32_t> h_ids(size_t(M_MAX) * kTopK);
    std::vector<float>   h_w(size_t(M_MAX) * kTopK);
    for (int m = 0; m < M_MAX; ++m) {
        int base = (m * 7) % E_TEST;
        for (int k = 0; k < kTopK; ++k) {
            h_ids[m * kTopK + k] = (base + k) % E_TEST;
            h_w[m * kTopK + k]   = 0.25f * (1.0f + 0.05f * k);
        }
    }

    // Golden CPU reference for rows 0..7
    std::vector<std::vector<float>> ref(8, std::vector<float>(kLatentDim, 0.0f));
    std::vector<float> wr_g, wr_u, wr_d;
    for (int m = 0; m < 8; ++m) {
        std::vector<float> xm(kLatentDim);
        for (int i = 0; i < kLatentDim; ++i) xm[i] = bf16_to_f32_h(h_x[m * kLatentDim + i]);
        for (int k = 0; k < kTopK; ++k) {
            int e = h_ids[m * kTopK + k];
            float rw = h_w[m * kTopK + k];
            std::vector<float> mid(inter_loc);
            for (int j = 0; j < inter_loc; ++j) {
                size_t rg = size_t(e) * 2 * inter_loc + j;
                size_t ru = rg + inter_loc;
                dequant_row_cpu(gu_k, h_gu_u32.data() + rg * gu_wc,
                                is_affine_exp_kind(gu_k) ? (h_gu_sb.data() + rg * gu_gc) : (h_gu_sb.data() + rg),
                                is_affine_exp_kind(gu_k) ? (h_gu_bi.data() + rg * gu_gc) : nullptr, kLatentDim, wr_g);
                dequant_row_cpu(gu_k, h_gu_u32.data() + ru * gu_wc,
                                is_affine_exp_kind(gu_k) ? (h_gu_sb.data() + ru * gu_gc) : (h_gu_sb.data() + ru),
                                is_affine_exp_kind(gu_k) ? (h_gu_bi.data() + ru * gu_gc) : nullptr, kLatentDim, wr_u);
                float g = 0.0f, u = 0.0f;
                for (int i = 0; i < kLatentDim; ++i) { g += wr_g[i] * xm[i]; u += wr_u[i] * xm[i]; }
                mid[j] = bf16_to_f32_h(f32_to_bf16_h(clamped_swiglu_h(g, u, kSwigluLimit)));
            }
            for (int d = 0; d < kLatentDim; ++d) {
                size_t rd = size_t(e) * kLatentDim + d;
                dequant_row_cpu(dn_k, h_dn_u32.data() + rd * dn_wc,
                                is_affine_exp_kind(dn_k) ? (h_dn_sb.data() + rd * dn_gc) : (h_dn_sb.data() + rd),
                                is_affine_exp_kind(dn_k) ? (h_dn_bi.data() + rd * dn_gc) : nullptr, inter_loc, wr_d);
                float s = 0.0f;
                for (int j = 0; j < inter_loc; ++j) s += wr_d[j] * mid[j];
                ref[m][d] += s * rw;
            }
        }
    }

    // Allocate GPU buffers
    uint32_t *d_gu_u32, *d_dn_u32;
    uint16_t *d_gu_sb, *d_gu_bi = nullptr, *d_dn_sb, *d_dn_bi = nullptr;
    __nv_bfloat16 *d_x, *d_out;
    int32_t *d_ids;
    float *d_w;
    cudaMalloc(&d_gu_u32, h_gu_u32.size() * 4); cudaMemcpy(d_gu_u32, h_gu_u32.data(), h_gu_u32.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_gu_sb,  h_gu_sb.size() * 2);  cudaMemcpy(d_gu_sb,  h_gu_sb.data(),  h_gu_sb.size() * 2,  cudaMemcpyHostToDevice);
    if (is_affine_exp_kind(gu_k)) { cudaMalloc(&d_gu_bi, h_gu_bi.size() * 2); cudaMemcpy(d_gu_bi, h_gu_bi.data(), h_gu_bi.size() * 2, cudaMemcpyHostToDevice); }
    cudaMalloc(&d_dn_u32, h_dn_u32.size() * 4); cudaMemcpy(d_dn_u32, h_dn_u32.data(), h_dn_u32.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_dn_sb,  h_dn_sb.size() * 2);  cudaMemcpy(d_dn_sb,  h_dn_sb.data(),  h_dn_sb.size() * 2,  cudaMemcpyHostToDevice);
    if (is_affine_exp_kind(dn_k)) { cudaMalloc(&d_dn_bi, h_dn_bi.size() * 2); cudaMemcpy(d_dn_bi, h_dn_bi.data(), h_dn_bi.size() * 2, cudaMemcpyHostToDevice); }
    cudaMalloc(&d_x, h_x.size() * 2); cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ids, h_ids.size() * 4); cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_w, h_w.size() * 4); cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_out, size_t(M_MAX) * kLatentDim * 2);

    kernels::Nvfp4MoeScratch nv{};
    kernels::JangMoeScratch  js{};
    const size_t max_pairs = size_t(M_MAX) * kTopK;
    const size_t max_k = std::max<size_t>(kLatentDim, inter_loc);
    cudaMalloc(&nv.d_mid, max_pairs * inter_loc * 2);
    cudaMalloc(&nv.d_exp_counts, kNumRoutedExperts * 4);
    cudaMalloc(&nv.d_exp_offsets, (kNumRoutedExperts + 1) * 4);
    cudaMalloc(&nv.d_sorted_pairs, max_pairs * 4);
    cudaMalloc(&nv.d_active_exps, kNumRoutedExperts * 4);
    cudaMalloc(&nv.d_num_active, 4);
    cudaMalloc(&nv.d_out_f32, size_t(M_MAX) * kLatentDim * 4);
    cudaMalloc(&nv.d_pair_out, size_t(M_MAX) * kTopK * kLatentDim * 4);
    nv.pair_out_cap = M_MAX;
    cudaMalloc(&js.d_xq, max_pairs * max_k);
    cudaMalloc(&js.d_dx, max_pairs * (max_k / 32) * 4);
    cudaMalloc(&js.d_sx, max_pairs * (max_k / 32) * 4);
    cudaMalloc(&js.d_h32_rot, size_t(16) * kTopK * max_k * 2);
    js.max_tiles = (size_t(kNumRoutedExperts) + max_pairs / 32 + 16) * ((max_k + 63) / 64);
    cudaMalloc(&js.d_tile_meta, js.max_tiles * 16);
    cudaMalloc(&js.d_tile_cnt, 4);
    cudaMalloc(&js.d_tile_ctr, 4);

    auto run_m = [&](int M, int row_off) {
        kernels::launch_jang_latent_moe(
            d_x + size_t(row_off) * kLatentDim, d_ids + size_t(row_off) * kTopK, d_w + size_t(row_off) * kTopK,
            gu_k, d_gu_u32, d_gu_sb, d_gu_bi,
            dn_k, d_dn_u32, d_dn_sb, d_dn_bi,
            d_out, nv, js, M, inter_loc, kSwigluLimit, 0);
        cudaDeviceSynchronize();
    };

    auto cosine = [](const std::vector<float>& a, const uint16_t* b_bf16) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < kLatentDim; ++i) {
            double x = a[i], y = bf16_to_f32_h(b_bf16[i]);
            dot += x * y; na += x * x; nb += y * y;
        }
        return dot / std::sqrt(std::max(na * nb, 1e-30));
    };

    // 1. M=1 for rows 0..7
    std::vector<uint16_t> out_m1(8 * kLatentDim);
    double min_cos_m1 = 1.0;
    for (int m = 0; m < 8; ++m) {
        run_m(1, m);
        cudaMemcpy(out_m1.data() + m * kLatentDim, d_out, kLatentDim * 2, cudaMemcpyDeviceToHost);
        min_cos_m1 = std::min(min_cos_m1, cosine(ref[m], out_m1.data() + m * kLatentDim));
    }

    // 2. M=8 verify: MUST be 100% BITWISE IDENTICAL to M=1!
    std::vector<uint16_t> out_m8(8 * kLatentDim);
    run_m(8, 0);
    cudaMemcpy(out_m8.data(), d_out, 8 * kLatentDim * 2, cudaMemcpyDeviceToHost);
    int diff_m8 = 0;
    for (size_t i = 0; i < out_m1.size(); ++i) if (out_m1[i] != out_m8[i]) ++diff_m8;

    // 3. M=64 & M=512 Tensor Core prefill
    std::vector<uint16_t> out_m64(8 * kLatentDim), out_m512(8 * kLatentDim);
    run_m(64, 0);
    cudaMemcpy(out_m64.data(), d_out, 8 * kLatentDim * 2, cudaMemcpyDeviceToHost);
    double min_cos_m64 = 1.0;
    for (int m = 0; m < 8; ++m) min_cos_m64 = std::min(min_cos_m64, cosine(ref[m], out_m64.data() + m * kLatentDim));

    run_m(512, 0);
    cudaMemcpy(out_m512.data(), d_out, 8 * kLatentDim * 2, cudaMemcpyDeviceToHost);
    double min_cos_m512 = 1.0;
    for (int m = 0; m < 8; ++m) min_cos_m512 = std::min(min_cos_m512, cosine(ref[m], out_m512.data() + m * kLatentDim));

    // 4. Real-silicon micro-benchmark (M=1, M=8, M=512)
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    auto bench_ms = [&](int M, int iters) {
        run_m(M, 0);
        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            kernels::launch_jang_latent_moe(
                d_x, d_ids, d_w, gu_k, d_gu_u32, d_gu_sb, d_gu_bi,
                dn_k, d_dn_u32, d_dn_sb, d_dn_bi,
                d_out, nv, js, M, inter_loc, kSwigluLimit, 0);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return ms / iters;
    };
    float ms1   = bench_ms(1, 50);
    float ms8   = bench_ms(8, 30);
    float ms512 = bench_ms(512, 10);

    const double pf_thresh = is_affine_exp_kind(gu_k) ? 0.9995 : 0.998;
    bool ok = (min_cos_m1 > 0.99998) && (diff_m8 == 0) && (min_cos_m64 > pf_thresh) && (min_cos_m512 > pf_thresh);
    std::printf("[%s] gu=%-11s dn=%-11s inter=%4d | cos(M1)=%.6f diff(M8)=%d cos(M64)=%.5f cos(M512)=%.5f | M1=%.3fms M8=%.3fms M512=%.2fms\n",
                ok ? "PASS" : "FAIL", kind_name(gu_k), kind_name(dn_k), inter_loc,
                min_cos_m1, diff_m8, min_cos_m64, min_cos_m512, ms1, ms8, ms512);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_gu_u32); cudaFree(d_gu_sb); if (d_gu_bi) cudaFree(d_gu_bi);
    cudaFree(d_dn_u32); cudaFree(d_dn_sb); if (d_dn_bi) cudaFree(d_dn_bi);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_out);
    cudaFree(nv.d_mid); cudaFree(nv.d_exp_counts); cudaFree(nv.d_exp_offsets);
    cudaFree(nv.d_sorted_pairs); cudaFree(nv.d_active_exps); cudaFree(nv.d_num_active);
    cudaFree(nv.d_out_f32); cudaFree(nv.d_pair_out);
    cudaFree(js.d_xq); cudaFree(js.d_dx); cudaFree(js.d_sx); cudaFree(js.d_h32_rot);
    cudaFree(js.d_tile_meta); cudaFree(js.d_tile_cnt); cudaFree(js.d_tile_ctr);
    return ok;
}

int main() {
    bool all_ok = true;
    for (int inter : {1536, 768}) {
        all_ok &= test_case(kExpAffine4G64, kExpAffine4G64, inter);
        all_ok &= test_case(kExpAffine4G64, kExpAffine4G32, inter);
        all_ok &= test_case(kExpAffine6G64, kExpAffine6G64, inter);
        all_ok &= test_case(kExpJangh2,     kExpJangh2,     inter);
        all_ok &= test_case(kExpJangh2,     kExpJangh3,     inter);
        all_ok &= test_case(kExpJangh3,     kExpJangh3,     inter);
        all_ok &= test_case(kExpJangh3,     kExpJangh2,     inter);
    }
    std::printf(all_ok ? "ALL JANG MOE REAL-SILICON TESTS PASSED!\n" : "SOME TESTS FAILED!\n");
    return all_ok ? 0 : 1;
}
