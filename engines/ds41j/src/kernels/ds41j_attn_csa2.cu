// ============================================================================
// ds41j_attn_csa2.cu — Exact DeepSeek-V4.1-Flash-1214 mHC, YaRN 1M RoPE,
//                      890 B/tok (~905 MiB @ 1M) Paged FP4 KV Cache,
//                      2:1 Pending-Carry Compressor, 2-Level CSA2 Indexer,
//                      and Online-Softmax Sparse+SWA FlashAttention
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_attn.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ds41j {
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fp4_e2m1_decode(uint32_t nibble) {
    // Exact IEEE E2M1 table: 0, 0.5, 1, 1.5, 2, 3, 4, 6 with sign bit 3
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t fp4_e2m1_encode(float v) {
    uint32_t sign = (v < 0.0f) ? 8u : 0u;
    float mag = fabsf(v);
    // Exact IEEE ties-to-even midpoints matching golden_teacher_1214.py:395-406!
    uint32_t code = (mag > 0.25f) + (mag >= 0.75f) + (mag > 1.25f) +
                    (mag >= 1.75f) + (mag > 2.5f) + (mag >= 3.5f) + (mag > 5.0f);
    return sign | code;
}

__device__ __forceinline__ float ue8m0_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint8_t ceil_pow2_u8(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int ceiled = exp + (mant != 0 ? 1 : 0);
    int b = ceiled + 127;
    if (b < 1) b = 1;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

__device__ __forceinline__ float fp8_e4m3_f32(uint8_t b) {
    __nv_fp8_e4m3 f8;
    memcpy(&f8, &b, 1);
    return static_cast<float>(f8);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f8);
}

// ============================================================================
// 1. mHC Hyper-Connections (4 streams, Sinkhorn-20) & Norms & RoPE & Engram Gate
// ============================================================================

__global__ void __launch_bounds__(256, 4) k_mhc_expand_embed(
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ h4,
    float* __restrict__ pre_mix,
    int M
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    if (d < kHiddenSize) {
        __nv_bfloat16 v = emb[static_cast<size_t>(m) * kHiddenSize + d];
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            h4[(static_cast<size_t>(m) * kHcMult + s) * kHiddenSize + d] = v;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < kHcMult) {
        pre_mix[m * kHcMult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
    }
}

// 1 CTA (256 threads = 8 warps) per token m:
//  - Computes rsqrt of h4_flat [20480]
//  - Computes mixes[24] = (h4_flat @ hc_fn^T) * rsqrt
//  - Runs exact Sinkhorn-20 -> out_pre[4], out_post[4], out_comb[16]
//  - Collapses x_raw = sum_s prev_pre[s] * h4[s] -> RMSNorm(norm_w, 1e-20) -> out_x!
__global__ void __launch_bounds__(256, 2) k_mhc_pre_and_norm(
    const __nv_bfloat16* __restrict__ h4,       // [M, 4, 5120]
    const float* __restrict__ prev_pre,         // [M, 4]
    const float* __restrict__ hc_fn,            // [24, 20480]
    const float* __restrict__ hc_scale,         // [3]
    const float* __restrict__ hc_base,          // [24]
    const __nv_bfloat16* __restrict__ norm_w,   // [5120]
    float* __restrict__ out_pre,                // [M, 4]
    float* __restrict__ out_post,               // [M, 4]
    float* __restrict__ out_comb,               // [M, 16]
    __nv_bfloat16* __restrict__ out_x,          // [M, 5120]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * kHiddenSize);
    __shared__ float s_wsum[8];
    __shared__ float s_mix[24];
    __shared__ float s_prev[4];
    __shared__ float s_xcol[kHiddenSize];       // 20 KiB SMEM for collapsed x!

    if (tid < 4) s_prev[tid] = prev_pre[m * 4 + tid];
    __syncthreads();

    // Pass 1: Compute sum-of-squares of h4_flat [20480] AND collapse prev_pre * h4 into s_xcol [5120]!
    float sq_h = 0.0f;
    float sq_x = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        float h0 = __bfloat162float(hm[0 * kHiddenSize + d]);
        float h1 = __bfloat162float(hm[1 * kHiddenSize + d]);
        float h2 = __bfloat162float(hm[2 * kHiddenSize + d]);
        float h3 = __bfloat162float(hm[3 * kHiddenSize + d]);
        sq_h += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
        // Exact BF16 intermediate collapse matching golden_teacher_1214.py & TREX f689af5a6!
        float col = __bfloat162float(__float2bfloat16(
            s_prev[0] * h0 + s_prev[1] * h1 + s_prev[2] * h2 + s_prev[3] * h3));
        s_xcol[d] = col;
        sq_x += col * col;
    }
    sq_h = warp_sum_f32(sq_h);
    sq_x = warp_sum_f32(sq_x);
    if (lane == 0) s_wsum[warp] = sq_h;
    __syncthreads();
    if (warp == 0) {
        float tot_h = (lane < 8) ? s_wsum[lane] : 0.0f;
        tot_h = warp_sum_f32(tot_h);
        if (lane == 0) s_wsum[0] = rsqrtf(tot_h / static_cast<float>(kHcMult * kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float rsqrt_h = s_wsum[0];

    if (lane == 0) s_wsum[warp] = sq_x;
    __syncthreads();
    if (warp == 0) {
        float tot_x = (lane < 8) ? s_wsum[lane] : 0.0f;
        tot_x = warp_sum_f32(tot_x);
        if (lane == 0) s_wsum[0] = rsqrtf(tot_x / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float rsqrt_x = s_wsum[0];

    // Write normed x_in
    __nv_bfloat16* xm = out_x + static_cast<size_t>(m) * kHiddenSize;
    for (int d = tid; d < kHiddenSize; d += 256) {
        xm[d] = __float2bfloat16(s_xcol[d] * rsqrt_x * __bfloat162float(norm_w[d]));
    }

    // Pass 2: 8 warps compute mixes[0..23] = (h4_flat @ hc_fn[row]) * rsqrt_h (3 rows/warp)
    const int H4 = kHcMult * kHiddenSize;
    for (int r = warp; r < 24; r += 8) {
        const float* fnr = hc_fn + static_cast<size_t>(r) * H4;
        float dot = 0.0f;
        for (int i = lane * 4; i < H4; i += 128) {
            uint2 hv = *reinterpret_cast<const uint2*>(hm + i);
            float4 fv = *reinterpret_cast<const float4*>(fnr + i);
            dot = fmaf(__uint_as_float(hv.x << 16),          fv.x, dot);
            dot = fmaf(__uint_as_float(hv.x & 0xffff0000u),  fv.y, dot);
            dot = fmaf(__uint_as_float(hv.y << 16),          fv.z, dot);
            dot = fmaf(__uint_as_float(hv.y & 0xffff0000u),  fv.w, dot);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) s_mix[r] = dot * rsqrt_h;
    }
    __syncthreads();

    // Exact Sinkhorn-20 on thread 0 (tiny 4x4 matrix!)
    if (tid == 0) {
        const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
        for (int i = 0; i < 4; ++i) {
            out_pre[m * 4 + i]  = 1.0f / (1.0f + expf(-(s_mix[i] * sc0 + hc_base[i]))) + kHcEps;
            out_post[m * 4 + i] = 2.0f / (1.0f + expf(-(s_mix[4 + i] * sc1 + hc_base[4 + i])));
        }
        float comb[4][4];
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = s_mix[8 + r * 4 + c] * sc2 + hc_base[8 + r * 4 + c];
                if (comb[r][c] > mx) mx = comb[r][c];
            }
            float sm = 0.0f;
            for (int c = 0; c < 4; ++c) { comb[r][c] = expf(comb[r][c] - mx); sm += comb[r][c]; }
            for (int c = 0; c < 4; ++c) comb[r][c] = comb[r][c] / sm + kHcEps;
        }
        // First col norm
        for (int c = 0; c < 4; ++c) {
            float sm = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + kHcEps;
            for (int r = 0; r < 4; ++r) comb[r][c] /= sm;
        }
        for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
            for (int r = 0; r < 4; ++r) {
                float sm = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + kHcEps;
                for (int c = 0; c < 4; ++c) comb[r][c] /= sm;
            }
            for (int c = 0; c < 4; ++c) {
                float sm = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + kHcEps;
                for (int r = 0; r < 4; ++r) comb[r][c] /= sm;
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                out_comb[m * 16 + r * 4 + c] = comb[r][c];
    }
}

__global__ void __launch_bounds__(256, 4) k_mhc_post_combine(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ h4_out,
    int M
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= kHiddenSize) return;
    const __nv_bfloat16* hi = h4_in + static_cast<size_t>(m) * (4 * kHiddenSize);
    __nv_bfloat16* ho = h4_out + static_cast<size_t>(m) * (4 * kHiddenSize);
    const float br = __bfloat162float(branch[static_cast<size_t>(m) * kHiddenSize + d]);
    const float h0 = __bfloat162float(hi[0 * kHiddenSize + d]);
    const float h1 = __bfloat162float(hi[1 * kHiddenSize + d]);
    const float h2 = __bfloat162float(hi[2 * kHiddenSize + d]);
    const float h3 = __bfloat162float(hi[3 * kHiddenSize + d]);
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    // Notice golden_teacher_1214.py: h = post * branch + sum_r comb[r, s] * residual[r]
    // Wait: check exact dim in golden_teacher: comb is [B, S, 4, 4], residual is [B, S, 4, 5120]
    // torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2) -> sum over dim 2 (first axis r of comb[r, c]!)
    // i.e. output stream c = sum_r comb[r, c] * residual[r]!
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = pm[s] * br +
                  cm[0 * 4 + s] * h0 + cm[1 * 4 + s] * h1 +
                  cm[2 * 4 + s] * h2 + cm[3 * 4 + s] * h3;
        ho[s * kHiddenSize + d] = __float2bfloat16(v);
    }
}

__global__ void __launch_bounds__(256, 4) k_mhc_collapse_norm(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_x_pre,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (4 * kHiddenSize);
    __shared__ float s_x[kHiddenSize];
    __shared__ float s_w[8];
    const float p0 = pre_mix[m * 4 + 0], p1 = pre_mix[m * 4 + 1],
                p2 = pre_mix[m * 4 + 2], p3 = pre_mix[m * 4 + 3];
    float sq = 0.0f;
    __nv_bfloat16* xpm = out_x_pre ? (out_x_pre + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    for (int d = tid; d < kHiddenSize; d += 256) {
        __nv_bfloat16 cb = __float2bfloat16(
            p0 * __bfloat162float(hm[0 * kHiddenSize + d]) +
            p1 * __bfloat162float(hm[1 * kHiddenSize + d]) +
            p2 * __bfloat162float(hm[2 * kHiddenSize + d]) +
            p3 * __bfloat162float(hm[3 * kHiddenSize + d]));
        if (xpm) xpm[d] = cb;
        float c = __bfloat162float(cb);
        s_x[d] = c;
        sq += c * c;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    __nv_bfloat16* om = out_x + static_cast<size_t>(m) * kHiddenSize;
    for (int d = tid; d < kHiddenSize; d += 256) {
        om[d] = __float2bfloat16(s_x[d] * rsq * __bfloat162float(norm_w[d]));
    }
}

__global__ void __launch_bounds__(256, 4) k_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(m) * D;
    __shared__ float s_w[8];
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    for (int d = tid; d < D; d += 256) {
        yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * rsq * __bfloat162float(w[d]));
    }
}

__global__ void k_build_rope_tables(
    float* __restrict__ ord_cos, float* __restrict__ ord_sin,
    float* __restrict__ yarn_cos, float* __restrict__ yarn_sin,
    int max_pos
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= max_pos) return;
    constexpr int half = kQkRopeHeadDim / 2; // 32
    const double two_pi = 6.283185307179586476925286766559;
    const double low  = floor((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaFast * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double high = ceil ((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaSlow * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double lo = fmax(low, 0.0);
    const double hi = fmin(high, static_cast<double>(kQkRopeHeadDim - 1));
    const double span = fmax(hi - lo, 0.001);

    for (int i = 0; i < half; ++i) {
        double freq_ord = 1.0 / pow(static_cast<double>(kRopeTheta), (2.0 * i) / kQkRopeHeadDim);
        double ang_ord = static_cast<double>(p) * freq_ord;
        ord_cos[static_cast<size_t>(p) * half + i] = static_cast<float>(cos(ang_ord));
        ord_sin[static_cast<size_t>(p) * half + i] = static_cast<float>(sin(ang_ord));

        double base_f = 1.0 / pow(static_cast<double>(kCompressRopeTheta), (2.0 * i) / kQkRopeHeadDim);
        double smooth = 1.0 - fmin(fmax((static_cast<double>(i) - lo) / span, 0.0), 1.0);
        double freq_y = base_f / static_cast<double>(kYarnFactor) * (1.0 - smooth) + base_f * smooth;
        double ang_y = static_cast<double>(p) * freq_y;
        yarn_cos[static_cast<size_t>(p) * half + i] = static_cast<float>(cos(ang_y));
        yarn_sin[static_cast<size_t>(p) * half + i] = static_cast<float>(sin(ang_y));
    }
}

// Trailing-64 interleaved-pair RoPE (matching apply_rotary_emb: complex(x[2i], x[2i+1]))
__global__ void __launch_bounds__(256, 4) k_rope_apply_inplace(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int M, int n_heads, int head_dim, int inverse
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = kQkRopeHeadDim / 2; // 32
    const int total = M * n_heads * half;
    if (idx >= total) return;
    const int i = idx % half;
    const int tmp = idx / half;
    const int h = tmp % n_heads;
    const int m = tmp / n_heads;
    const int pos = d_pos ? d_pos[m] : m;
    const float c = cos_tab[static_cast<size_t>(pos) * half + i];
    const float s_raw = sin_tab[static_cast<size_t>(pos) * half + i];
    const float s = inverse ? -s_raw : s_raw;

    __nv_bfloat16* ptr = x + (static_cast<size_t>(m) * n_heads + h) * head_dim + (head_dim - kQkRopeHeadDim) + i * 2;
    float x0 = __bfloat162float(ptr[0]);
    float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256, 4) k_act_quant_dequant_fp8_inplace(
    __nv_bfloat16* __restrict__ x, int M, int D
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;
    if (warp_id >= M * n_blk) return;
    const int m = warp_id / n_blk;
    const int b = warp_id - m * n_blk;
    __nv_bfloat16* p = x + static_cast<size_t>(m) * D + (b << 5) + lane;
    float v = __bfloat162float(*p);
    float amax = warp_max_f32(fabsf(v));
    uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    float sc = ue8m0_f32(sc_u8);
    float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
    *p = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
}

__global__ void __launch_bounds__(256, 4) k_engram_gate_add_h4(
    __nv_bfloat16* __restrict__ h4,             // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ kv_25600, // [M, 25600]
    const __nv_bfloat16* __restrict__ q_weight, // [4, 5120]
    const __nv_bfloat16* __restrict__ k_weight, // [4, 5120]
    const uint8_t* __restrict__ row_image_mask, // nullable
    int M
) {
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || s >= 4) return;
    if (row_image_mask && row_image_mask[m] != 0u) return;
    const int tid = threadIdx.x;

    __nv_bfloat16* hs = h4 + (static_cast<size_t>(m) * 4 + s) * kHiddenSize;
    const __nv_bfloat16* ks = kv_25600 + static_cast<size_t>(m) * kEngramKvOutDim + static_cast<size_t>(s) * kHiddenSize;
    const __nv_bfloat16* val = kv_25600 + static_cast<size_t>(m) * kEngramKvOutDim + 4ULL * kHiddenSize;
    const __nv_bfloat16* qw = q_weight + static_cast<size_t>(s) * kHiddenSize;
    const __nv_bfloat16* kw = k_weight + static_cast<size_t>(s) * kHiddenSize;

    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    for (int d = tid; d < kHiddenSize; d += 256) {
        double hv = static_cast<double>(__bfloat162float(hs[d]));
        double kv = static_cast<double>(__bfloat162float(ks[d]));
        double w  = static_cast<double>(__bfloat162float(qw[d])) * static_cast<double>(__bfloat162float(kw[d]));
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot  += hv * w * kv;
    }
    __shared__ double sm_h[256], sm_k[256], sm_d[256];
    sm_h[tid] = h_sq; sm_k[tid] = k_sq; sm_d[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { sm_h[tid] += sm_h[tid + st]; sm_k[tid] += sm_k[tid + st]; sm_d[tid] += sm_d[tid + st]; }
        __syncthreads();
    }
    const double rstd = (1.0 / sqrt(sm_h[0] / kHiddenSize + static_cast<double>(kRmsNormEps))) *
                        (1.0 / sqrt(sm_k[0] / kHiddenSize + static_cast<double>(kRmsNormEps)));
    const double d_sc = sm_d[0] * rstd / sqrt(static_cast<double>(kHiddenSize));
    const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_sc)), 1e-6f));
    const float gate = 1.0f / (1.0f + expf(-((d_sc < 0.0) ? -mag : mag)));
    for (int d = tid; d < kHiddenSize; d += 256) {
        hs[d] = __float2bfloat16(__bfloat162float(hs[d]) + gate * __bfloat162float(val[d]));
    }
}

// ============================================================================
// 2. CSA2 SWA Ring Commit, 2:1 Carry-Exact Compressor, FP4 Store
// ============================================================================

// Restore overwritten SWA ring slots `[old_seq + n_commit .. old_seq + M - 1]` from `d_snap_win_ring`!
__global__ void k_restore_swa_ring_tail(
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ snap_ring,
    int slot, int start_restore_pos, int count_restore
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kNumLayers * count_restore * kHeadDim;
    if (idx >= total) return;
    const int d = idx % kHeadDim;
    const int tmp = idx / kHeadDim;
    const int r = tmp % count_restore;
    const int layer = tmp / count_restore;
    const int ring_slot = (start_restore_pos + r) & (kSwaWindow - 1);
    const size_t off = ((static_cast<size_t>(slot) * kNumLayers + layer) * kSwaWindow + ring_slot) * kHeadDim + d;
    win_ring[off] = snap_ring[off];
}

__global__ void k_save_verify_carry_rows(
    const __nv_bfloat16* __restrict__ ckv_in,
    const __nv_bfloat16* __restrict__ csc_in,
    float* __restrict__ ver_ckv,                  // [3, 16, 512]
    float* __restrict__ ver_csc,
    int kv_src_idx, int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * kHeadDim) return;
    const int m = idx / kHeadDim;
    const int d = idx - m * kHeadDim;
    const size_t dst = (static_cast<size_t>(kv_src_idx) * kMaxVerifyRows + m) * kHeadDim + d;
    ver_ckv[dst] = __bfloat162float(ckv_in[idx]);
    ver_csc[dst] = __bfloat162float(csc_in[idx]);
}

__global__ void k_kv_commit_swa_ring(
    const __nv_bfloat16* __restrict__ kv_win,
    __nv_bfloat16* __restrict__ win_ring,       // [max_slots, 40, 128, 512]
    int slot, int layer_id, int start_pos, int M
) {
    // Only need the final min(M, 128) rows (earlier rows are overwritten within the same ring!)
    const int n_write = min(M, kSwaWindow);
    const int m_off = M - n_write;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_write * kHeadDim) return;
    const int r = idx / kHeadDim;
    const int d = idx - r * kHeadDim;
    const int m = m_off + r;
    const int ring_slot = (start_pos + m) & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim + d;
    win_ring[dst] = kv_win[static_cast<size_t>(m) * kHeadDim + d];
}

// 2:1 softmax-gated pooling across consecutive pairs (with exact odd-token carry!) + RMSNorm
// Emits `n_out` latent [512] BF16 vectors into `out_latent` and updates `carry_*` if trailing token is odd.
__global__ void __launch_bounds__(256, 4) k_compress_ratio2_pool(
    const __nv_bfloat16* __restrict__ ckv_in,     // [M, 512]
    const __nv_bfloat16* __restrict__ cscore_in,  // [M, 512]
    const __nv_bfloat16* __restrict__ norm_w,     // [512]
    float* __restrict__ carry_ckv,                // [512]
    float* __restrict__ carry_cscore,             // [512]
    int32_t* __restrict__ carry_pos,              // [1]
    __nv_bfloat16* __restrict__ out_latent,       // [n_out, 512]
    int start_pos, int M, int has_carry_in, int n_out
) {
    // Each CTA handles 1 output compressed entry `o` in [0..n_out-1]; extra CTA `o == n_out` saves trailing odd carry!
    const int o = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (o == n_out) {
        // Trailing odd token -> save into carry buffer!
        const int last_m = M - 1;
        for (int d = tid; d < kHeadDim; d += 256) {
            carry_ckv[d]    = __bfloat162float(ckv_in[static_cast<size_t>(last_m) * kHeadDim + d]);
            carry_cscore[d] = __bfloat162float(cscore_in[static_cast<size_t>(last_m) * kHeadDim + d]);
        }
        if (tid == 0) carry_pos[0] = start_pos + last_m;
        return;
    }

    // Output entry `o` combines pair (tok_a, tok_b)
    // If has_carry_in == 1: o==0 combines (carry, m=0); o>=1 combines (m=2*o-1, m=2*o)
    // If has_carry_in == 0: o>=0 combines (m=2*o, m=2*o+1)
    __shared__ float s_p[kHeadDim];
    __shared__ float s_w[8];
    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += 256) {
        float ka, sa, kb, sb;
        if (has_carry_in && o == 0) {
            ka = carry_ckv[d];
            sa = carry_cscore[d];
            kb = __bfloat162float(ckv_in[d]);
            sb = __bfloat162float(cscore_in[d]);
        } else {
            int ma = has_carry_in ? (2 * o - 1) : (2 * o);
            int mb = ma + 1;
            ka = __bfloat162float(ckv_in[static_cast<size_t>(ma) * kHeadDim + d]);
            sa = __bfloat162float(cscore_in[static_cast<size_t>(ma) * kHeadDim + d]);
            kb = __bfloat162float(ckv_in[static_cast<size_t>(mb) * kHeadDim + d]);
            sb = __bfloat162float(cscore_in[static_cast<size_t>(mb) * kHeadDim + d]);
        }
        float mx = fmaxf(sa, sb);
        float ea = expf(sa - mx);
        float eb = expf(sb - mx);
        float inv = 1.0f / (ea + eb);
        float pooled = __bfloat162float(__float2bfloat16((ka * ea + kb * eb) * inv));
        s_p[d] = pooled;
        sq += pooled * pooled;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    __nv_bfloat16* dst = out_latent + static_cast<size_t>(o) * kHeadDim;
    for (int d = tid; d < kHeadDim; d += 256) {
        dst[d] = __float2bfloat16(s_p[d] * rsq * __bfloat162float(norm_w[d]));
    }
}

// Store compressed KV (512 BF16 -> RoPE -> 256B FP4 E2M1 + 32B FP8 E4M3 scales per 16)
// AND Indexer K (128 BF16 -> RoPE -> 64B FP4 E2M1 + 4B UE8M0 scales per 32) into paged pool!
__global__ void __launch_bounds__(256, 4) k_store_paged_fp4_kv_and_ik(
    const __nv_bfloat16* __restrict__ latent,   // [n_out, 512] (unrotated)
    const __nv_bfloat16* __restrict__ ik_in,    // [n_out, 128] (unrotated)
    const float* __restrict__ yarn_cos,
    const float* __restrict__ yarn_sin,
    const int32_t* __restrict__ page_table,     // [max_pages_per_src] for this (slot, kv_src_idx)
    uint8_t* __restrict__ comp_kv_pool,         // [total_pages, 64, 288]
    uint8_t* __restrict__ idx_k_pool,           // [total_pages, 64, 68]
    int comp_start, int ratio, int n_out
) {
    const int o = blockIdx.x;
    if (o >= n_out) return;
    const int tid = threadIdx.x;
    const int comp_idx = comp_start + o;
    const int pid = page_table[comp_idx >> 6];
    const int off = comp_idx & 63;
    const int rope_pos = comp_idx * ratio;

    __shared__ float s_kv[kHeadDim];            // 512 floats
    __shared__ float s_ik[kIndexHeadDim];       // 128 floats

    // Load + apply trailing-64 YaRN RoPE to latent & ik
    for (int d = tid; d < kHeadDim; d += 256) s_kv[d] = __bfloat162float(latent[static_cast<size_t>(o) * kHeadDim + d]);
    if (tid < kIndexHeadDim) s_ik[tid] = __bfloat162float(ik_in[static_cast<size_t>(o) * kIndexHeadDim + tid]);
    __syncthreads();

    if (tid < 32) {
        const float c = yarn_cos[static_cast<size_t>(rope_pos) * 32 + tid];
        const float s = yarn_sin[static_cast<size_t>(rope_pos) * 32 + tid];
        {
            int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
            float a = s_kv[j], b = s_kv[j + 1];
            s_kv[j] = a * c - b * s; s_kv[j + 1] = a * s + b * c;
        }
        {
            int j = (kIndexHeadDim - kQkRopeHeadDim) + tid * 2;
            float a = s_ik[j], b = s_ik[j + 1];
            s_ik[j] = a * c - b * s; s_ik[j + 1] = a * s + b * c;
        }
    }
    __syncthreads();

    // Pack compressed KV: 32 blocks of 16 -> 256B FP4 + 32B FP8 E4M3 scales
    uint8_t* kv_dst = comp_kv_pool + (static_cast<size_t>(pid) * 64 + off) * kKvEntryBytes;
    if (tid < 32) {
        const int g = tid;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_kv[g * 16 + i]));
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f)); // 6 * 2^-9
        uint8_t sc_u8 = f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        float sc = fp8_e4m3_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        kv_dst[256 + g] = sc_u8;
        for (int i = 0; i < 8; ++i) {
            uint32_t lo = fp4_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 0] * inv_sc, -6.0f), 6.0f));
            uint32_t hi = fp4_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 1] * inv_sc, -6.0f), 6.0f));
            kv_dst[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    // Pack Indexer K: 4 blocks of 32 -> 64B FP4 + 4B UE8M0 scales
    uint8_t* ik_dst = idx_k_pool + (static_cast<size_t>(pid) * 64 + off) * kIndexKeyBytes;
    if (tid >= 32 && tid < 36) {
        const int g = tid - 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_ik[g * 32 + i]));
        uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
        float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        ik_dst[64 + g] = sc_u8;
        for (int i = 0; i < 16; ++i) {
            uint32_t lo = fp4_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 0] * inv_sc, -6.0f), 6.0f));
            uint32_t hi = fp4_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 1] * inv_sc, -6.0f), 6.0f));
            ik_dst[g * 16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// ============================================================================
// 3. CSA2 Indexer Scoring, Layer-20 Candidate Blocks, & Top-512 Selection
// ============================================================================

// FP4 quant-dequant iq [M, 32, 128] (block=32, UE8M0) in-place matching golden_teacher_1214.py!
__global__ void __launch_bounds__(256, 4) k_fp4_quant_dequant_ue8m0_inplace(__nv_bfloat16* x, int total_blocks) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;
    __nv_bfloat16* p = x + static_cast<size_t>(warp_id) * 32 + lane;
    float v = __bfloat162float(*p);
    float amax = warp_max_f32(fabsf(v));
    uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
    float sc = ue8m0_f32(sc_u8);
    float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    float q = fp4_e2m1_decode(fp4_e2m1_encode(fminf(fmaxf(v * inv_sc, -6.0f), 6.0f)));
    *p = __float2bfloat16(q * sc);
}

// ============================================================================
// Wave-2 Multi-Query Blackwell BF16 Tensor Core CSA2 Indexer Scorer
// - 1 CTA (128 threads = 4 warps) processes BN=32 keys across ALL b_rows<=8 queries!
// - Loads & dequantizes each 68B FP4 index_k entry ONCE for all b_rows queries
//   -> 8x less DRAM traffic + 32x faster Blackwell mma.m16n8k16.bf16 compute!
// - Handles BOTH Full (L2/L8/L14/L20) and L20 Candidate Blocks (L24/28/32/36)!
// ============================================================================
template <bool CandMode>
__global__ void __launch_bounds__(128, 4) k_csa2_index_score_tc(
    const __nv_bfloat16* __restrict__ iq,         // [b_rows, 32, 128]
    const __nv_bfloat16* __restrict__ iw,         // [b_rows, 32]
    const int32_t* __restrict__ page_table,       // [max_pages_per_src]
    const uint8_t* __restrict__ idx_k_pool,       // [total_pages, 64, 68]
    const int32_t* __restrict__ cand_blocks,      // [b_rows, 2048] (CandMode only)
    const int32_t* __restrict__ cand_count,       // [b_rows]       (CandMode only)
    float* __restrict__ out_scores,               // [b_rows, score_stride]
    int b_rows, int base_pos, int ratio, int c_len_max, int score_stride
) {
    constexpr int BN = 32;
    constexpr int D_STRIDE = 136;                 // 128 + 8 BF16 padding (zero SMEM bank conflicts!)
    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3
    const int lane = tid & 31;                    // 0..31
    const int wm   = warp >> 1;                   // 0..1 (16 heads/warp)
    const int wn   = warp & 1;                    // 0..1 (16 keys/warp = 2 x m16n8k16)
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int k0_blk = blockIdx.x * BN;

    __shared__ alignas(16) __nv_bfloat16 s_ik[BN][D_STRIDE]; // 8.7 KiB
    __shared__ alignas(16) __nv_bfloat16 s_iq[32][D_STRIDE]; // 8.7 KiB
    __shared__ float s_iw[32];
    __shared__ float s_out[BN];

    // Helper: dequantize 32 FP4 index_k entries into s_ik[0..31][0..127] (4 warps x 8 keys/warp)
    auto load_ik_tile = [&](int q_for_cand) {
        for (int kb = warp; kb < BN; kb += 4) {
            int cidx = -1;
            if constexpr (!CandMode) {
                int cand_t = k0_blk + kb;
                if (cand_t < c_len_max) cidx = cand_t;
            } else {
                int ci = k0_blk + kb;
                int tot_c = cand_count[q_for_cand] * kCandidateBlockSize;
                if (ci < tot_c) {
                    int blk = cand_blocks[q_for_cand * kCandidateTopKBlocks + (ci >> 3)];
                    int ct = (blk >= 0) ? ((blk << 3) + (ci & 7)) : -1;
                    if (ct >= 0 && ct < c_len_max) cidx = ct;
                }
            }
            if (cidx >= 0) {
                const int pid = page_table[cidx >> 6];
                const int off = cidx & 63;
                const uint8_t* ik_ptr = idx_k_pool + (static_cast<size_t>(pid) * 64 + off) * kIndexKeyBytes;
                const float sc = ue8m0_f32(__ldg(ik_ptr + 64 + (lane >> 3)));
                const uint8_t b0 = __ldg(ik_ptr + lane * 2 + 0);
                const uint8_t b1 = __ldg(ik_ptr + lane * 2 + 1);
                __nv_bfloat16* dst = &s_ik[kb][lane * 4];
                dst[0] = __float2bfloat16(fp4_e2m1_decode(b0 & 0xFu) * sc);
                dst[1] = __float2bfloat16(fp4_e2m1_decode(b0 >> 4)   * sc);
                dst[2] = __float2bfloat16(fp4_e2m1_decode(b1 & 0xFu) * sc);
                dst[3] = __float2bfloat16(fp4_e2m1_decode(b1 >> 4)   * sc);
            } else {
                *reinterpret_cast<uint2*>(&s_ik[kb][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    };

    // In Full mode, ALL b_rows queries share the EXACT SAME 32 keys -> load s_ik ONCE!!
    if constexpr (!CandMode) {
        load_ik_tile(0);
    }

    const float w_scale = 1.0f / 64.0f;

    for (int q = 0; q < b_rows; ++q) {
        if constexpr (CandMode) {
            load_ik_tile(q);
        }

        // Load iq[q, 0..31, 0..127] (32 * 16 uint4s = 512 uint4s -> 4 per thread!)
        const __nv_bfloat16* iqm = iq + static_cast<size_t>(q) * (32 * 128);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int h = idx >> 4;               // 0..31
            const int c8 = idx & 15;              // 0..15 (8 BF16s per uint4)
            *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
                __ldg(reinterpret_cast<const uint4*>(iqm + h * 128 + c8 * 8));
        }
        if (tid < 32) {
            s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(q) * 32 + tid)) * w_scale;
            s_out[tid] = 0.0f;
        }
        __syncthreads();

        // Blackwell BF16 Tensor Core GEMM: D[32 heads, 32 keys] = iq[32, 128] @ ik[32, 128]^T
        // Warp (wm, wn) owns heads [wm*16 .. wm*16+15] and keys [wn*16 .. wn*16+15] (2 x m16n8k16)
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        const int h0 = wm * 16 + g;
        const int h1 = h0 + 8;
        const int n0 = wn * 16 + g;
        const int n1 = n0 + 8;

#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_iq[h0][ks + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_iq[h1][ks + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_iq[h0][ks + t * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_iq[h1][ks + t * 2 + 8]);

            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_ik[n0][ks + t * 2]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_ik[n0][ks + t * 2 + 8]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_ik[n1][ks + t * 2]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_ik[n1][ks + t * 2 + 8]);

            mma_m16n8k16_bf16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
            mma_m16n8k16_bf16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
        }

        // Apply ReLU(d) * iw[h] and warp-reduce over g (8 heads in group) before atomicAdd to s_out!
        const float w_h0 = s_iw[h0];
        const float w_h1 = s_iw[h1];
        float c0 = fmaf(fmaxf(d0_0, 0.0f), w_h0, fmaxf(d0_2, 0.0f) * w_h1);
        float c1 = fmaf(fmaxf(d0_1, 0.0f), w_h0, fmaxf(d0_3, 0.0f) * w_h1);
        float c2 = fmaf(fmaxf(d1_0, 0.0f), w_h0, fmaxf(d1_2, 0.0f) * w_h1);
        float c3 = fmaf(fmaxf(d1_1, 0.0f), w_h0, fmaxf(d1_3, 0.0f) * w_h1);

        // Reduce across g = 0..7 (lanes separated by stride 4!)
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            c0 += __shfl_xor_sync(0xffffffffu, c0, off);
            c1 += __shfl_xor_sync(0xffffffffu, c1, off);
            c2 += __shfl_xor_sync(0xffffffffu, c2, off);
            c3 += __shfl_xor_sync(0xffffffffu, c3, off);
        }
        if (g == 0) {
            atomicAdd(&s_out[wn * 16 + t * 2 + 0], c0);
            atomicAdd(&s_out[wn * 16 + t * 2 + 1], c1);
            atomicAdd(&s_out[wn * 16 + 8 + t * 2 + 0], c2);
            atomicAdd(&s_out[wn * 16 + 8 + t * 2 + 1], c3);
        }
        __syncthreads();

        if (tid < BN) {
            const int ci = k0_blk + tid;
            if (ci < score_stride) {
                bool valid = false;
                if constexpr (!CandMode) {
                    const int valid_len = (base_pos + q + 1) / ratio;
                    valid = (ci < valid_len && ci < c_len_max);
                } else {
                    const int tot_c = cand_count[q] * kCandidateBlockSize;
                    if (ci < tot_c) {
                        int blk = cand_blocks[q * kCandidateTopKBlocks + (ci >> 3)];
                        int ct = (blk >= 0) ? ((blk << 3) + (ci & 7)) : -1;
                        valid = (ct >= 0 && ct < base_pos + q + 1 && ct < c_len_max);
                    }
                }
                out_scores[static_cast<size_t>(q) * score_stride + ci] = valid ? s_out[tid] : -1e30f;
            }
        }
        __syncthreads();
    }
}

// Fast 1-CTA exact Top-K selector (K=512 for indices, or K=2048 for L20 candidate blocks!)
// Uses 2-pass 11-bit histogram radix threshold + exact tie-break fill -> O(N) even at N=1,048,576!
__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(256, 2) k_radix_topk_select(
    const float* __restrict__ scores,             // [b_rows, score_stride]
    int32_t* __restrict__ out_idx,                // [b_rows, K_out]
    const int32_t* __restrict__ cand_blocks,      // optional [b_rows, 2048] (remap ci -> t!)
    int b_rows, int score_stride, int valid_cap, int K_out,
    int base_pos, int ratio, bool map_from_cand
) {
    const int q = blockIdx.x;
    if (q >= b_rows) return;
    const int tid = threadIdx.x;

    const int n_valid = map_from_cand ? valid_cap : min(score_stride, (base_pos + q + 1) / ratio);
    int32_t* dst = out_idx + static_cast<size_t>(q) * K_out;

    if (n_valid <= K_out) {
        // Trivial case (seq_len <= 512 or <= 1024 for r=2): emit all valid entries directly!
        for (int i = tid; i < K_out; i += 256) {
            if (i < n_valid) {
                if (map_from_cand) {
                    int blk = cand_blocks[q * kCandidateTopKBlocks + (i >> 3)];
                    int t = (blk >= 0) ? ((blk << 3) + (i & 7)) : -1;
                    dst[i] = (t >= 0 && t < (base_pos + q + 1)) ? t : -1;
                } else {
                    dst[i] = i;
                }
            } else {
                dst[i] = -1;
            }
        }
        return;
    }

    // 3-pass 11+11+10-bit exact O(N) radix threshold finder (zero O(N log N) sort!)
    const float* srow = scores + static_cast<size_t>(q) * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_out_cnt;

    if (tid == 0) { s_prefix = 0u; s_k_rem = static_cast<uint32_t>(K_out); }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {2047u, 2047u, 1023u};
    const uint32_t pmasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; ++pass) {
        const int bins = (pass < 2) ? 2048 : 1024;
        for (int i = tid; i < bins; i += 256) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        const uint32_t pm  = pmasks[pass];
        const int sh       = shifts[pass];
        const uint32_t mk  = masks[pass];

        for (int i = tid; i < n_valid; i += 256) {
            uint32_t key = float_to_sortable_u32(srow[i]);
            if (pass == 0 || (key & pm) == pfx) {
                atomicAdd(&s_hist[(key >> sh) & mk], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t target = s_k_rem;
            int chosen = 0;
            for (int b = bins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= target) {
                    chosen = b;
                    s_k_rem = target - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pfx | (static_cast<uint32_t>(chosen) << sh);
        }
        __syncthreads();
    }

    // Collect all elements strictly > threshold, then fill remaining ties in ascending index order!
    const uint32_t thresh = s_prefix;
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    for (int i = tid; i < n_valid; i += 256) {
        uint32_t key = float_to_sortable_u32(srow[i]);
        if (key > thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(K_out)) {
                int val = i;
                if (map_from_cand) {
                    int blk = cand_blocks[q * kCandidateTopKBlocks + (i >> 3)];
                    val = (blk >= 0) ? ((blk << 3) + (i & 7)) : -1;
                }
                dst[pos] = val;
            }
        }
    }
    __syncthreads();

    // Fill exact tie slots on thread 0 (canonical ascending index order!)
    if (tid == 0) {
        uint32_t cnt = s_out_cnt;
        for (int i = 0; i < n_valid && cnt < static_cast<uint32_t>(K_out); ++i) {
            if (float_to_sortable_u32(srow[i]) == thresh) {
                int val = i;
                if (map_from_cand) {
                    int blk = cand_blocks[q * kCandidateTopKBlocks + (i >> 3)];
                    val = (blk >= 0) ? ((blk << 3) + (i & 7)) : -1;
                }
                dst[cnt++] = val;
            }
        }
        while (cnt < static_cast<uint32_t>(K_out)) dst[cnt++] = -1;
    }
}

// Compute max score per 8-entry block for Layer 20 candidate block selection!
// Matches select_candidate_blocks_exact: forces last valid block `last = (valid_len - 1) / 8` to +FLT_MAX!
__global__ void __launch_bounds__(256, 4) k_block_max_8(
    const float* __restrict__ scores,             // [b_rows, c_len_max]
    float* __restrict__ blk_scores,               // [b_rows, n_blks]
    int b_rows, int base_pos, int c_len_max, int n_blks
) {
    const int q = blockIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= b_rows || b >= n_blks) return;
    const int valid_len = min(c_len_max, base_pos + q + 1);
    const int last_blk = (valid_len > 0) ? ((valid_len - 1) >> 3) : -1;
    if (b == last_blk) {
        blk_scores[static_cast<size_t>(q) * n_blks + b] = 1e30f;
        return;
    }
    const float* sr = scores + static_cast<size_t>(q) * c_len_max;
    float mx = -1e30f;
    const int t0 = b * 8;
    const int t1 = min(t0 + 8, valid_len);
    for (int t = t0; t < t1; ++t) mx = fmaxf(mx, sr[t]);
    blk_scores[static_cast<size_t>(q) * n_blks + b] = mx;
}

__global__ void k_fill_i32(int32_t* dst, int n, int32_t val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// Fast exact small-context topk fill when c_len_max <= 512 (0-ULP identical, skips indexer GEMMs!)
__global__ void k_csa2_fast_small_topk(
    int32_t* __restrict__ topk_comp,
    int32_t* __restrict__ cand_count,
    int M, int start_pos, int ratio, int c_len_max, int layer_id
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int valid_len = min(c_len_max, (start_pos + m + 1) / ratio);
    int32_t* dst = topk_comp + static_cast<size_t>(m) * kIndexTopK;
    for (int i = tid; i < kIndexTopK; i += 256) {
        dst[i] = (i < valid_len) ? i : -1;
    }
    if (tid == 0 && layer_id == kCandidateSourceLayer && cand_count) {
        cand_count[m] = 0;
    }
}

// ============================================================================
// 4. Wave-2 MQA-Shared-KV Blackwell BF16 Tensor Core Sparse+SWA FlashAttention!
//    - Grid: dim3(M, heads_local / 16), Block: 128 threads (4 warps)
//    - Loads Q[16 heads, 512] ONCE into SMEM (16 KiB)
//    - Streams SWA (<=128) & FP4 TopK (<=512) keys in tiles of BN=16 into SMEM
//      (16 KiB), sharing EVERY KV fetch & FP4 dequant across 16 heads in SMEM
//      (and all 64/32 heads of query m via GB10's 24 MiB L2 -> 64x less DRAM traffic!)
//    - Executes BOTH Q@K^T and P@V on Blackwell mma.m16n8k16.bf16 Tensor Cores!
//    - Exact FP32 online softmax with `attn_sink`!
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_csa2_sparse_flash_attn(
    const __nv_bfloat16* __restrict__ q,          // [M, heads_local, 512]
    const __nv_bfloat16* __restrict__ win_ring,   // [max_slots, 40, 128, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur, // [M, 512]
    const int32_t* __restrict__ page_table,       // nullable (if ratio==0)
    const uint8_t* __restrict__ comp_kv_pool,     // [total_pages, 64, 288]
    const int32_t* __restrict__ topk_comp,        // [M, 512] (nullable if ratio==0)
    const float* __restrict__ attn_sink,          // [heads_local]
    __nv_bfloat16* __restrict__ out,              // [M, heads_local, 512]
    int slot, int layer_id, int start_pos, int M, int heads_local, int ratio
) {
    constexpr int BM = 16;                        // 16 heads per CTA
    constexpr int BN = 16;                        // 16 keys per tile
    constexpr int D_STRIDE = 520;                 // 512 + 8 BF16 padding (zero bank conflicts!)
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * BM;
    if (m >= M || h_base >= heads_local) return;

    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3
    const int lane = tid & 31;                    // 0..31
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int q_pos = start_pos + m;
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    __shared__ alignas(16) __nv_bfloat16 s_q[BM][D_STRIDE];  // 16.6 KiB
    __shared__ alignas(16) __nv_bfloat16 s_kv[BN][D_STRIDE]; // 16.6 KiB
    __shared__ float s_part[4][BM][BN];                      // 4.0 KiB (4 K-splits of Q@K^T)
    __shared__ alignas(16) __nv_bfloat16 s_p[BM][BN + 8];    // 0.75 KiB
    __shared__ float s_max[BM];
    __shared__ float s_sum[BM];
    __shared__ float s_alpha[BM];
    __shared__ uint8_t s_valid[BN];

    // 1. Load Q[m, h_base..h_base+15, 0..511] into s_q (16 * 64 uint4s = 1024 -> 8 per thread!)
    const __nv_bfloat16* q_m = q + (static_cast<size_t>(m) * heads_local + h_base) * kHeadDim;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int hr = idx >> 6;                  // 0..15
        const int c8 = idx & 63;                  // 0..63
        *reinterpret_cast<uint4*>(&s_q[hr][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_m + hr * kHeadDim + c8 * 8));
    }
    if (tid < BM) {
        s_max[tid] = attn_sink[h_base + tid];
        s_sum[tid] = 1.0f;
    }
    __syncthreads();

    // Output accumulator in registers: each of 4 warps owns 128 output dims = 16 tiles of 8 dims!
    float o_acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    // Core tile processor: consumes s_kv[0..BN-1][0..511] & s_valid[0..BN-1]
    auto process_kv_tile = [&]() {
        // A. Q[16, 512] @ K[16, 512]^T split across 4 warps along K (128 dims/warp = 8 k-steps)
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        const int k_lo = warp * 128;
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int kc = k_lo + ks + t * 2;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g    ][kc]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][kc]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g    ][kc + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][kc + 8]);

            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g    ][kc]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g    ][kc + 8]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kc]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kc + 8]);

            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0_0, b0_1);
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b1_0, b1_1);
        }
        s_part[warp][g    ][t * 2 + 0]     = s0_0;
        s_part[warp][g    ][t * 2 + 1]     = s0_1;
        s_part[warp][g + 8][t * 2 + 0]     = s0_2;
        s_part[warp][g + 8][t * 2 + 1]     = s0_3;
        s_part[warp][g    ][8 + t * 2 + 0] = s1_0;
        s_part[warp][g    ][8 + t * 2 + 1] = s1_1;
        s_part[warp][g + 8][8 + t * 2 + 0] = s1_2;
        s_part[warp][g + 8][8 + t * 2 + 1] = s1_3;
        __syncthreads();

        // B. Exact online softmax per head (16 threads = 1 thread per head!)
        if (tid < BM) {
            const int h = tid;
            float sc[BN];
            float nm = s_max[h];
#pragma unroll
            for (int k = 0; k < BN; ++k) {
                if (s_valid[k]) {
                    float v = (s_part[0][h][k] + s_part[1][h][k] + s_part[2][h][k] + s_part[3][h][k]) * sm_scale;
                    sc[k] = v;
                    nm = fmaxf(nm, v);
                } else {
                    sc[k] = -1e30f;
                }
            }
            const float al = expf(s_max[h] - nm);
            float se = s_sum[h] * al;
#pragma unroll
            for (int k = 0; k < BN; ++k) {
                float w = s_valid[k] ? expf(sc[k] - nm) : 0.0f;
                se += w;
                s_p[h][k] = __float2bfloat16(w);
            }
            s_max[h] = nm;
            s_sum[h] = se;
            s_alpha[h] = al;
        }
        __syncthreads();

        // C. Rescale O_acc & execute P[16, 16] @ V[16, 512] on Blackwell BF16 Tensor Cores!
        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g    ][t * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][t * 2 + 8]);

        const int d_warp = warp * 128;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] *= al_lo;
            o_acc[di][1] *= al_lo;
            o_acc[di][2] *= al_hi;
            o_acc[di][3] *= al_hi;

            const int col = d_warp + di * 8 + g;
            const uint32_t b0 = pack_bf16x2(s_kv[t * 2 + 0][col], s_kv[t * 2 + 1][col]);
            const uint32_t b1 = pack_bf16x2(s_kv[t * 2 + 8][col], s_kv[t * 2 + 9][col]);
            mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3],
                              pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    };

    // 2. SWA Window tiles: [max(0, q_pos - 127) .. q_pos] in chunks of BN=16
    const int win_lo = max(0, q_pos - kSwaWindow + 1);
    const int win_cnt = q_pos - win_lo + 1;
    const __nv_bfloat16* ring_base = win_ring + (static_cast<size_t>(slot) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim);

    for (int wb = 0; wb < win_cnt; wb += BN) {
        if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
        // 16 keys * 64 uint4s = 1024 uint4s -> 8 per thread!
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int kb = idx >> 6;              // 0..15
            const int c8 = idx & 63;              // 0..63
            if (wb + kb < win_cnt) {
                const int kp = win_lo + wb + kb;
                const __nv_bfloat16* kptr = (kp >= start_pos && kp < start_pos + M)
                    ? (kv_win_cur + static_cast<size_t>(kp - start_pos) * kHeadDim + c8 * 8)
                    : (ring_base + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim + c8 * 8);
                *reinterpret_cast<uint4*>(&s_kv[kb][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(kptr));
            } else {
                *reinterpret_cast<uint4*>(&s_kv[kb][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        process_kv_tile();
    }

    // 3. CSA2 Sparse Compressed FP4 KV tiles: topk_comp[m, 0..511] in chunks of BN=16
    if (ratio > 0 && topk_comp != nullptr && page_table != nullptr) {
        const int32_t* tlist = topk_comp + static_cast<size_t>(m) * kIndexTopK;
        const int valid_comp = (q_pos + 1) / ratio;
        const int max_ti = min(kIndexTopK, valid_comp);

        for (int tb = 0; tb < max_ti; tb += BN) {
            // 4 warps dequantize 16 compressed FP4 entries (4 entries/warp, 16 elems/lane!)
            for (int kb = warp; kb < BN; kb += 4) {
                const int ti = tb + kb;
                const int cidx = (ti < kIndexTopK) ? tlist[ti] : -1;
                const bool ok = (cidx >= 0 && cidx < valid_comp);
                if (lane == 0) s_valid[kb] = ok ? 1u : 0u;
                __nv_bfloat16* dst = &s_kv[kb][lane * 16];
                if (ok) {
                    const int pid = page_table[cidx >> 6];
                    const int off = cidx & 63;
                    const uint8_t* eptr = comp_kv_pool + (static_cast<size_t>(pid) * 64 + off) * kKvEntryBytes;
                    const float sc = fp8_e4m3_f32(__ldg(eptr + 256 + lane));
                    const uint2 pk = *reinterpret_cast<const uint2*>(eptr + lane * 8);
                    const uint32_t p0 = pk.x, p1 = pk.y;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t b0 = (p0 >> (i * 8)) & 0xFFu;
                        uint32_t b1 = (p1 >> (i * 8)) & 0xFFu;
                        dst[i * 2 + 0]     = __float2bfloat16(fp4_e2m1_decode(b0 & 0xFu) * sc);
                        dst[i * 2 + 1]     = __float2bfloat16(fp4_e2m1_decode(b0 >> 4)   * sc);
                        dst[8 + i * 2 + 0] = __float2bfloat16(fp4_e2m1_decode(b1 & 0xFu) * sc);
                        dst[8 + i * 2 + 1] = __float2bfloat16(fp4_e2m1_decode(b1 >> 4)   * sc);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst + 0) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            // Skip entire tile if all 16 entries were invalid (-1)
            bool any_v = false;
#pragma unroll
            for (int k = 0; k < BN; ++k) any_v |= (s_valid[k] != 0u);
            if (any_v) process_kv_tile();
        }
    }

    // 4. Write normalized BF16 output [M, heads_local, 512]
    const float inv_lo = 1.0f / s_sum[g];
    const float inv_hi = 1.0f / s_sum[g + 8];
    __nv_bfloat16* out_lo = out + (static_cast<size_t>(m) * heads_local + h_base + g) * kHeadDim + warp * 128;
    __nv_bfloat16* out_hi = out + (static_cast<size_t>(m) * heads_local + h_base + g + 8) * kHeadDim + warp * 128;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        const int col = di * 8 + t * 2;
        out_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
        out_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
        out_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
        out_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
    }
}

} // namespace

// ============================================================================
// Public Kernel Wrappers in ds41j::kernels
// ============================================================================
namespace kernels {

void mhc_expand_embed(const __nv_bfloat16* emb, __nv_bfloat16* h4, float* pre_mix, int M, cudaStream_t s) {
    if (M <= 0) return;
    dim3 g((kHiddenSize + 255) / 256, M, 1);
    k_mhc_expand_embed<<<g, 256, 0, s>>>(emb, h4, pre_mix, M);
}

void mhc_pre_and_norm(
    const __nv_bfloat16* h4, const float* prev_pre, const HcWeights& hc, const __nv_bfloat16* norm_w,
    float* out_pre, float* out_post, float* out_comb, __nv_bfloat16* out_x, int M, cudaStream_t s
) {
    if (M <= 0) return;
    k_mhc_pre_and_norm<<<M, 256, 0, s>>>(h4, prev_pre, hc.fn, hc.scale, hc.base, norm_w, out_pre, out_post, out_comb, out_x, M);
}

void mhc_post_combine(
    const __nv_bfloat16* h4_in, const __nv_bfloat16* branch,
    const float* post, const float* comb, __nv_bfloat16* h4_out, int M, cudaStream_t s
) {
    if (M <= 0) return;
    dim3 g((kHiddenSize + 255) / 256, M, 1);
    k_mhc_post_combine<<<g, 256, 0, s>>>(h4_in, branch, post, comb, h4_out, M);
}

void mhc_collapse_norm(
    const __nv_bfloat16* h4, const float* pre_mix, const __nv_bfloat16* final_norm_w,
    __nv_bfloat16* out_x, int M, cudaStream_t s, __nv_bfloat16* out_x_pre
) {
    if (M <= 0) return;
    k_mhc_collapse_norm<<<M, 256, 0, s>>>(h4, pre_mix, final_norm_w, out_x, out_x_pre, M);
}

void rms_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   int M, int D, float eps, cudaStream_t s) {
    if (M <= 0) return;
    k_rms_norm_bf16<<<M, 256, 0, s>>>(x, w, out, M, D, eps);
}

void rope_build_tables(float* d_ord_cos, float* d_ord_sin, float* d_yarn_cos, float* d_yarn_sin,
                       int max_pos, cudaStream_t s) {
    k_build_rope_tables<<<(max_pos + 255) / 256, 256, 0, s>>>(d_ord_cos, d_ord_sin, d_yarn_cos, d_yarn_sin, max_pos);
}

void rope_apply_inplace(__nv_bfloat16* x, const int32_t* d_pos,
                        const float* cos_tab, const float* sin_tab,
                        int M, int n_heads, int head_dim, cudaStream_t s, bool inverse) {
    int total = M * n_heads * (kQkRopeHeadDim / 2);
    k_rope_apply_inplace<<<(total + 255) / 256, 256, 0, s>>>(x, d_pos, cos_tab, sin_tab, M, n_heads, head_dim, inverse ? 1 : 0);
}

void act_quant_dequant_fp8_inplace(__nv_bfloat16* x, int M, int D, cudaStream_t s) {
    int warps = M * (D >> 5);
    k_act_quant_dequant_fp8_inplace<<<(warps + 7) / 8, 256, 0, s>>>(x, M, D);
}

void engram_gate_add_h4(
    __nv_bfloat16* h4, const __nv_bfloat16* kv_25600,
    const __nv_bfloat16* q_weight, const __nv_bfloat16* k_weight,
    const uint8_t* row_image_mask, int M, cudaStream_t s
) {
    if (M <= 0) return;
    dim3 g(4, M, 1);
    k_engram_gate_add_h4<<<g, 256, 0, s>>>(h4, kv_25600, q_weight, k_weight, row_image_mask, M);
}

} // namespace kernels

// ============================================================================
// KvPool & CSA2 Attention Host Methods
// ============================================================================
namespace attn {

KvPool::~KvPool() { destroy(); }

bool KvPool::init(int max_slots, int kv_pool_tokens, int max_model_len) {
    destroy();
    max_slots_ = max_slots;
    // 2.5 compressed entries per token -> total_entries = ceil(kv_pool_tokens * 2.5)
    const size_t total_entries = (static_cast<size_t>(kv_pool_tokens) * 5ULL + 1ULL) / 2ULL;
    total_pages_ = static_cast<int>((total_entries + kPageEntries - 1) / kPageEntries) + max_slots * 4;
    max_pages_per_src_ = (max_model_len + kPageEntries - 1) / kPageEntries + 2;

    auto alloc_z = [&](auto** p, size_t nb) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(p), nb) != cudaSuccess) return false;
        if (cudaMemset(*p, 0, nb) != cudaSuccess) return false;
        allocated_bytes_ += nb;
        return true;
    };

    const size_t comp_bytes = static_cast<size_t>(total_pages_) * kPageKvBytes;
    const size_t ik_bytes   = static_cast<size_t>(total_pages_) * kPageIkBytes;
    const size_t win_bytes  = static_cast<size_t>(max_slots_) * kNumLayers * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
    const size_t pt_bytes   = static_cast<size_t>(max_slots_) * 4ULL * max_pages_per_src_ * sizeof(int32_t);
    const size_t carry_b    = static_cast<size_t>(max_slots_) * 3ULL * kHeadDim * sizeof(float);
    const size_t cpos_b     = static_cast<size_t>(max_slots_) * 3ULL * sizeof(int32_t);
    const size_t ver_b      = 3ULL * kMaxVerifyRows * kHeadDim * sizeof(float);

    if (!alloc_z(&d_comp_kv_, comp_bytes) ||
        !alloc_z(&d_idx_k_, ik_bytes) ||
        !alloc_z(&d_win_ring_, win_bytes) ||
        !alloc_z(&d_snap_win_ring_, win_bytes) ||
        !alloc_z(&d_page_tables_, pt_bytes) ||
        !alloc_z(&d_carry_ckv_, carry_b) ||
        !alloc_z(&d_carry_cscore_, carry_b) ||
        !alloc_z(&d_carry_pos_, cpos_b) ||
        !alloc_z(&d_snap_ckv_, carry_b) ||
        !alloc_z(&d_snap_cscore_, carry_b) ||
        !alloc_z(&d_snap_cpos_, cpos_b) ||
        !alloc_z(&d_ver_ckv_, ver_b) ||
        !alloc_z(&d_ver_cscore_, ver_b)) {
        destroy();
        return false;
    }
    if (cudaHostAlloc(&h_page_tables_, pt_bytes, cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    std::memset(h_page_tables_, 0xFF, pt_bytes);
    cudaMemset(d_page_tables_, 0xFF, pt_bytes);
    cudaMemset(d_carry_pos_, 0xFF, cpos_b);
    cudaMemset(d_snap_cpos_, 0xFF, cpos_b);

    slots_.assign(max_slots_, SlotKvState{});
    page_refcnt_.assign(total_pages_, 0u);
    free_pages_.resize(total_pages_);
    for (int i = 0; i < total_pages_; ++i) free_pages_[i] = total_pages_ - 1 - i;

    std::printf("[KvPool] Allocated %.1f MiB total for %d tokens (%d pages, max_slots=%d, %.0f B/tok paged)\n",
                allocated_bytes_ / (1024.0 * 1024.0), kv_pool_tokens, total_pages_, max_slots_,
                static_cast<double>(comp_bytes + ik_bytes) / std::max(1, kv_pool_tokens));
    return true;
}

void KvPool::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_comp_kv_); freep(d_idx_k_);
    freep(d_win_ring_); freep(d_snap_win_ring_);
    freep(d_page_tables_);
    freep(d_carry_ckv_); freep(d_carry_cscore_); freep(d_carry_pos_);
    freep(d_snap_ckv_); freep(d_snap_cscore_); freep(d_snap_cpos_);
    freep(d_ver_ckv_); freep(d_ver_cscore_);
    if (h_page_tables_) { cudaFreeHost(h_page_tables_); h_page_tables_ = nullptr; }
    allocated_bytes_ = 0;
    slots_.clear(); free_pages_.clear(); page_refcnt_.clear();
}

int KvPool::alloc_page() {
    if (free_pages_.empty()) return -1;
    int pid = free_pages_.back();
    free_pages_.pop_back();
    page_refcnt_[pid] = 1u;
    return pid;
}

void KvPool::release_page(int pid) {
    if (pid < 0 || pid >= total_pages_) return;
    if (page_refcnt_[pid] > 0 && --page_refcnt_[pid] == 0u) {
        free_pages_.push_back(pid);
    }
}

int KvPool::used_tokens_approx() const noexcept {
    int used_pages = total_pages_ - static_cast<int>(free_pages_.size());
    return static_cast<int>((static_cast<uint64_t>(used_pages) * kPageEntries * 2ULL) / 5ULL);
}

void KvPool::sync_page_table(int s, cudaStream_t stream) {
    const size_t stride = static_cast<size_t>(max_pages_per_src_);
    int32_t* h_base = h_page_tables_ + static_cast<size_t>(s) * 4ULL * stride;
    int32_t* d_base = d_page_tables_ + static_cast<size_t>(s) * 4ULL * stride;
    for (int src = 0; src < 4; ++src) {
        const auto& pv = slots_[s].pages[src];
        if (!pv.empty()) std::memcpy(h_base + src * stride, pv.data(), pv.size() * sizeof(int32_t));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_base, h_base, 4ULL * stride * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

bool KvPool::ensure_capacity(int s, int target_seq_len, cudaStream_t stream) {
    auto& st = slots_[s];
    bool changed = false;
    for (int src = 0; src < 4; ++src) {
        const int ratio = kKvCompressRatios[src];
        const int need_entries = target_seq_len / ratio + 1;
        const int need_pages = (need_entries + kPageEntries - 1) / kPageEntries;
        // Copy-on-write tail page if shared by prefix cache!
        if (!st.pages[src].empty()) {
            int tail_idx = st.comp_len[src] / kPageEntries;
            if (tail_idx < static_cast<int>(st.pages[src].size()) && page_refcnt_[st.pages[src][tail_idx]] > 1u) {
                int old_pid = st.pages[src][tail_idx];
                int new_pid = alloc_page();
                if (new_pid < 0) return false;
                CUDA_CHECK(cudaMemcpyAsync(d_comp_kv_ + static_cast<size_t>(new_pid) * kPageKvBytes,
                                           d_comp_kv_ + static_cast<size_t>(old_pid) * kPageKvBytes,
                                           kPageKvBytes, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_ + static_cast<size_t>(new_pid) * kPageIkBytes,
                                           d_idx_k_ + static_cast<size_t>(old_pid) * kPageIkBytes,
                                           kPageIkBytes, cudaMemcpyDeviceToDevice, stream));
                release_page(old_pid);
                st.pages[src][tail_idx] = new_pid;
                changed = true;
            }
        }
        while (static_cast<int>(st.pages[src].size()) < need_pages) {
            int pid = alloc_page();
            if (pid < 0) return false;
            st.pages[src].push_back(pid);
            changed = true;
        }
    }
    if (changed) sync_page_table(s, stream);
    return true;
}

void KvPool::free_slot(int s, cudaStream_t stream) {
    (void)stream;
    auto& st = slots_[s];
    for (int src = 0; src < 4; ++src) {
        for (int pid : st.pages[src]) release_page(pid);
        st.pages[src].clear();
        st.comp_len[src] = 0;
    }
    st.seq_len = 0;
    st.snap_seq_len = -1;
    for (int i = 0; i < 3; ++i) { st.carry_valid[i] = 0; st.carry_pos[i] = -1; }
}

bool KvPool::fork_prefix(int src_slot, int dst_slot, int prefix_len, cudaStream_t stream) {
    if (src_slot == dst_slot) return true;
    free_slot(dst_slot, stream);
    const auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];
    if (prefix_len > src.seq_len) return false;

    dst.seq_len = prefix_len;
    for (int k = 0; k < 4; ++k) {
        int clen = prefix_len / kKvCompressRatios[k];
        dst.comp_len[k] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        dst.pages[k].reserve(np);
        for (int p = 0; p < np; ++p) {
            int pid = src.pages[k][p];
            page_refcnt_[pid]++;
            dst.pages[k].push_back(pid);
        }
    }
    // Copy exact SWA ring (128 tokens x 40L = 5 MiB -> < 0.03 ms D2D!)
    const size_t ring_bytes = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        d_win_ring_ + static_cast<size_t>(dst_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        d_win_ring_ + static_cast<size_t>(src_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        ring_bytes, cudaMemcpyDeviceToDevice, stream));

    // Copy exact odd-token pending carry if prefix_len == src.seq_len and odd!
    const size_t c_elems = 3ULL * kHeadDim;
    if (prefix_len == src.seq_len) {
        for (int i = 0; i < 3; ++i) {
            dst.carry_valid[i] = src.carry_valid[i];
            dst.carry_pos[i] = src.carry_pos[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + dst_slot * c_elems, d_carry_ckv_ + src_slot * c_elems,
                                   c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + dst_slot * c_elems, d_carry_cscore_ + src_slot * c_elems,
                                   c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + dst_slot * 3, d_carry_pos_ + src_slot * 3,
                                   3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    } else {
        for (int i = 0; i < 3; ++i) { dst.carry_valid[i] = 0; dst.carry_pos[i] = -1; }
    }
    sync_page_table(dst_slot, stream);
    return true;
}

void KvPool::capture_checkpoint(int s, KvCheckpoint& out, cudaStream_t stream) {
    const auto& st = slots_[s];
    out.seq_len = st.seq_len;
    for (int k = 0; k < 4; ++k) out.comp_len[k] = st.comp_len[k];
    for (int i = 0; i < 3; ++i) { out.carry_valid[i] = st.carry_valid[i]; out.carry_pos[i] = st.carry_pos[i]; }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t c_elems = 3ULL * kHeadDim;
    out.win_ring_host.resize(ring_elems);
    out.carry_ckv_host.resize(c_elems);
    out.carry_cscore_host.resize(c_elems);
    CUDA_CHECK(cudaMemcpyAsync(out.win_ring_host.data(), d_win_ring_ + static_cast<size_t>(s) * ring_elems,
                               ring_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.carry_ckv_host.data(), d_carry_ckv_ + static_cast<size_t>(s) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.carry_cscore_host.data(), d_carry_cscore_ + static_cast<size_t>(s) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool KvPool::fork_from_checkpoint(int src_slot, int dst_slot, const KvCheckpoint& ckpt, cudaStream_t stream) {
    if (src_slot == dst_slot) return false;
    free_slot(dst_slot, stream);
    const auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];
    if (ckpt.seq_len > src.seq_len) return false;

    dst.seq_len = ckpt.seq_len;
    for (int k = 0; k < 4; ++k) {
        int clen = ckpt.comp_len[k];
        dst.comp_len[k] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        if (np > static_cast<int>(src.pages[k].size())) return false;
        dst.pages[k].reserve(np);
        for (int p = 0; p < np; ++p) {
            int pid = src.pages[k][p];
            page_refcnt_[pid]++;
            dst.pages[k].push_back(pid);
        }
    }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t c_elems = 3ULL * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + static_cast<size_t>(dst_slot) * ring_elems,
                               ckpt.win_ring_host.data(), ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < 3; ++i) {
        dst.carry_valid[i] = ckpt.carry_valid[i];
        dst.carry_pos[i]   = ckpt.carry_pos[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_ckv_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_cscore_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(dst_slot) * 3,
                               ckpt.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    sync_page_table(dst_slot, stream);
    return true;
}

void KvPool::snapshot_slot(int s, cudaStream_t stream) {
    auto& st = slots_[s];
    st.snap_seq_len = st.seq_len;
    for (int k = 0; k < 4; ++k) st.snap_comp_len[k] = st.comp_len[k];
    for (int i = 0; i < 3; ++i) { st.snap_carry_valid[i] = st.carry_valid[i]; st.snap_carry_pos[i] = st.carry_pos[i]; }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_snap_win_ring_ + s * ring_elems, d_win_ring_ + s * ring_elems,
                               ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    const size_t c_elems = 3ULL * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_snap_ckv_ + s * c_elems, d_carry_ckv_ + s * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_snap_cscore_ + s * c_elems, d_carry_cscore_ + s * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_snap_cpos_ + s * 3, d_carry_pos_ + s * 3, 12, cudaMemcpyDeviceToDevice, stream));
}

void KvPool::rollback_slot(int s, int new_seq_len, cudaStream_t stream) {
    auto& st = slots_[s];
    if (new_seq_len == st.snap_seq_len) {
        st.seq_len = st.snap_seq_len;
        for (int k = 0; k < 4; ++k) st.comp_len[k] = st.snap_comp_len[k];
        for (int i = 0; i < 3; ++i) { st.carry_valid[i] = st.snap_carry_valid[i]; st.carry_pos[i] = st.snap_carry_pos[i]; }
        const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
        CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + s * ring_elems, d_snap_win_ring_ + s * ring_elems,
                                   ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        const size_t c_elems = 3ULL * kHeadDim;
        CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + s * c_elems, d_snap_ckv_ + s * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + s * c_elems, d_snap_cscore_ + s * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + s * 3, d_snap_cpos_ + s * 3, 12, cudaMemcpyDeviceToDevice, stream));
    } else {
        // Truncate committed lengths to new_seq_len (caller replays carry if odd!)
        st.seq_len = new_seq_len;
        for (int k = 0; k < 4; ++k) {
            st.comp_len[k] = new_seq_len / kKvCompressRatios[k];
            int keep_pages = (st.comp_len[k] + kPageEntries - 1) / kPageEntries;
            while (static_cast<int>(st.pages[k].size()) > keep_pages) {
                release_page(st.pages[k].back());
                st.pages[k].pop_back();
            }
        }
        sync_page_table(s, stream);
    }
}

void KvPool::commit_verify_partial(int s, int old_seq_len, int M, int n_commit, cudaStream_t stream) {
    auto& st = slots_[s];
    const int new_seq = old_seq_len + n_commit;
    st.seq_len = new_seq;
    if (n_commit == M) return; // Everything accepted -> zero rollback needed!

    // 1. Restore only the `(M - n_commit)` SWA ring entries overwritten by rejected draft tokens!
    const int count_restore = M - n_commit;
    const int total = kNumLayers * count_restore * kHeadDim;
    k_restore_swa_ring_tail<<<(total + 255) / 256, 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, s, new_seq, count_restore);

    // 2. Truncate compressed entry counts to exact `new_seq / ratio`
    for (int k = 0; k < 4; ++k) {
        st.comp_len[k] = new_seq / kKvCompressRatios[k];
        int keep_pages = (st.comp_len[k] + kPageEntries - 1) / kPageEntries;
        while (static_cast<int>(st.pages[k].size()) > keep_pages) {
            release_page(st.pages[k].back());
            st.pages[k].pop_back();
        }
    }
    sync_page_table(s, stream);

    // 3. Exact odd-token carry recovery from `d_ver_ckv/cscore` row `m = n_commit - 1`!
    const bool is_odd = ((new_seq & 1) != 0);
    const int row_m = n_commit - 1;
    for (int src = 0; src < 3; ++src) {
        st.carry_valid[src] = is_odd ? 1 : 0;
        st.carry_pos[src]   = is_odd ? (new_seq - 1) : -1;
        if (is_odd && row_m >= 0 && row_m < kMaxVerifyRows) {
            float* dst_ckv = d_carry_ckv_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            float* dst_csc = d_carry_cscore_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            const float* src_ckv = d_ver_ckv_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            const float* src_csc = d_ver_cscore_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            CUDA_CHECK(cudaMemcpyAsync(dst_ckv, src_ckv, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_csc, src_csc, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + s * 3, st.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

bool AttnWorkspace::init(int max_m, int max_ctx_tokens, int heads_per_rank) {
    destroy();
    max_M = max_m;
    max_ctx = max_ctx_tokens;
    heads_local = heads_per_rank;
    idx_score_batch = 8; // 8 x 1M x 4B = 32 MiB transient even at full 1M context!

    CUDA_CHECK(cudaMalloc(&d_topk_comp,   static_cast<size_t>(max_M) * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_blocks, static_cast<size_t>(max_M) * kCandidateTopKBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_count,  static_cast<size_t>(max_M) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_scores,  static_cast<size_t>(idx_score_batch) * std::max(max_ctx, 16384) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_scores,  static_cast<size_t>(idx_score_batch) * ((max_ctx + 7) / 8) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_comp_latent, static_cast<size_t>(max_M) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_comp_ckv,    static_cast<size_t>(max_M) * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_comp_cscore, static_cast<size_t>(max_M) * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx_k_cur,   static_cast<size_t>(max_M) * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_q,       static_cast<size_t>(max_M) * kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_w,       static_cast<size_t>(max_M) * kIndexHeads * sizeof(__nv_bfloat16)));
    return true;
}

void AttnWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_comp); freep(d_cand_blocks); freep(d_cand_count);
    freep(d_idx_scores); freep(d_blk_scores);
    freep(d_comp_latent); freep(d_comp_ckv); freep(d_comp_cscore);
    freep(d_idx_k_cur); freep(d_idx_q); freep(d_idx_w);
}

void kv_commit_swa_ring(KvPool& pool, int slot, int layer_id,
                        const __nv_bfloat16* kv_win, int start_pos, int M, cudaStream_t s) {
    const int n_write = std::min(M, kSwaWindow);
    const int total = n_write * kHeadDim;
    k_kv_commit_swa_ring<<<(total + 255) / 256, 256, 0, s>>>(kv_win, pool.d_win_ring(), slot, layer_id, start_pos, M);
}

void kv_compress_and_store(
    KvPool& pool, AttnWorkspace& aws,
    int slot, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const LayerWeights& lw,
    const float* yarn_cos, const float* yarn_sin,
    cublasLtHandle_t lt,
    int start_pos, int M,
    cudaStream_t s
) {
    auto& st = pool.slot(slot);
    const int comp_start = st.comp_len[kv_src_idx];
    int n_out = 0;

    if (ratio == 1) {
        // Direct 1:1 compression: latent = rms_norm(x @ comp_wkv^T, comp_norm)
        kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),
                             aws.d_comp_latent, M, kHeadDim, kHiddenSize, s);
        kernels::rms_norm_bf16(aws.d_comp_latent, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                               aws.d_comp_latent, M, kHeadDim, kRmsNormEps, s);
        n_out = M;
    } else {
        // Exact 2:1 softmax-gated pooling with odd-token pending carry!
        __nv_bfloat16* ckv_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_ckv);
        __nv_bfloat16* csc_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_cscore);
        kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),   ckv_bf, M, kHeadDim, kHiddenSize, s);
        kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wgate), csc_bf, M, kHeadDim, kHiddenSize, s);
        if (M <= kMaxVerifyRows && kv_src_idx >= 0 && kv_src_idx < 3 && pool.d_ver_ckv()) {
            int tot = M * kHeadDim;
            k_save_verify_carry_rows<<<(tot + 255) / 256, 256, 0, s>>>(
                ckv_bf, csc_bf, pool.d_ver_ckv(), pool.d_ver_cscore(), kv_src_idx, M);
        }

        const int has_carry = st.carry_valid[kv_src_idx];
        const int tot_avail = has_carry + M;
        n_out = tot_avail / 2;
        const int save_carry = tot_avail & 1;

        float* c_ckv = pool.d_carry_ckv()    + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
        float* c_csc = pool.d_carry_cscore() + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
        int32_t* c_pos = pool.d_carry_pos()  + static_cast<size_t>(slot) * 3 + kv_src_idx;

        if (n_out + save_carry > 0) {
            k_compress_ratio2_pool<<<n_out + save_carry, 256, 0, s>>>(
                ckv_bf, csc_bf, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                c_ckv, c_csc, c_pos, aws.d_comp_latent,
                start_pos, M, has_carry, n_out);
        }
        st.carry_valid[kv_src_idx] = save_carry;
        st.carry_pos[kv_src_idx]   = save_carry ? (start_pos + M - 1) : -1;
    }

    if (n_out > 0) {
        // Compute Indexer K = rms_norm(latent @ idx_wk^T, idx_k_norm)
        kernels::bf16_linear(lt, aws.d_comp_latent, static_cast<const __nv_bfloat16*>(lw.idx_wk),
                             aws.d_idx_k_cur, n_out, kIndexHeadDim, kHeadDim, s);
        kernels::rms_norm_bf16(aws.d_idx_k_cur, static_cast<const __nv_bfloat16*>(lw.idx_k_norm),
                               aws.d_idx_k_cur, n_out, kIndexHeadDim, kRmsNormEps, s);

        // Apply YaRN RoPE & store FP4 E2M1 compressed KV + Indexer K into paged pool!
        const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
        k_store_paged_fp4_kv_and_ik<<<n_out, 256, 0, s>>>(
            aws.d_comp_latent, aws.d_idx_k_cur, yarn_cos, yarn_sin,
            pt, pool.d_comp_kv(), pool.d_idx_k(), comp_start, ratio, n_out);
        st.comp_len[kv_src_idx] += n_out;
    }
}

void csa2_run_indexer(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* qr_norm,
    const LayerWeights& lw,
    const float* yarn_cos, const float* yarn_sin,
    int start_pos, int M,
    cudaStream_t s
) {
    const int c_len_max = pool.slot(slot).comp_len[kv_src_idx];
    if (c_len_max <= 0) {
        CUDA_CHECK(cudaMemsetAsync(aws.d_topk_comp, 0xFF, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t), s));
        return;
    }
    if (c_len_max <= kIndexTopK) {
        k_csa2_fast_small_topk<<<M, 256, 0, s>>>(
            aws.d_topk_comp, aws.d_cand_count, M, start_pos, ratio, c_len_max, layer_id);
        return;
    }

    // 1. Project iq = qr_norm @ idx_wq_b^T -> YaRN RoPE -> FP4 quant-dequant (UE8M0, block=32)
    kernels::mxfp8_linear(mws, qr_norm, lw.idx_wq_b, aws.d_idx_q, M, s);
    // Apply YaRN RoPE to iq [M, 32, 128] at positions start_pos..start_pos+M-1
    {
        // Build temporary contiguous pos or use offset: shift cos_tab/sin_tab by start_pos * 32!
        kernels::rope_apply_inplace(aws.d_idx_q, nullptr,
                                    yarn_cos + static_cast<size_t>(start_pos) * 32,
                                    yarn_sin + static_cast<size_t>(start_pos) * 32,
                                    M, kIndexHeads, kIndexHeadDim, s);
        int tot_blks = M * kIndexHeads * (kIndexHeadDim / 32);
        k_fp4_quant_dequant_ue8m0_inplace<<<(tot_blks + 7) / 8, 256, 0, s>>>(aws.d_idx_q, tot_blks);
    }

    // 2. Project iw = x_norm @ idx_weights_proj^T [M, 32]
    kernels::bf16_linear(mws.lt_handle, x_norm, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj),
                         aws.d_idx_w, M, kIndexHeads, kHiddenSize, s);

    const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
    const bool use_l20_candidates = (layer_id > kCandidateSourceLayer && c_len_max > kCandidateTopKBlocks * kCandidateBlockSize);

    // Process in bounded batches of `aws.idx_score_batch` (=8) rows -> <= 32 MiB transient even at 1M context!
    for (int off = 0; off < M; off += aws.idx_score_batch) {
        const int b = std::min(aws.idx_score_batch, M - off);
        const __nv_bfloat16* iqb = aws.d_idx_q + static_cast<size_t>(off) * (kIndexHeads * kIndexHeadDim);
        const __nv_bfloat16* iwb = aws.d_idx_w + static_cast<size_t>(off) * kIndexHeads;
        int32_t* topk_b = aws.d_topk_comp + static_cast<size_t>(off) * kIndexTopK;

        if (use_l20_candidates) {
            // Fast O(1) constant-cost Blackwell TC scoring over <= 16,384 L20 candidate entries!
            int grid_x = (16384 + 31) / 32;
            k_csa2_index_score_tc<true><<<grid_x, 128, 0, s>>>(
                iqb, iwb, pt, pool.d_idx_k(),
                aws.d_cand_blocks + static_cast<size_t>(off) * kCandidateTopKBlocks,
                aws.d_cand_count + off,
                aws.d_idx_scores, b, start_pos + off, 1, c_len_max, 16384);
            k_radix_topk_select<<<b, 256, 0, s>>>(
                aws.d_idx_scores, topk_b,
                aws.d_cand_blocks + static_cast<size_t>(off) * kCandidateTopKBlocks,
                b, 16384, 16384, kIndexTopK, start_pos + off, 1, /*map_from_cand=*/true);
        } else {
            int grid_x = (c_len_max + 31) / 32;
            k_csa2_index_score_tc<false><<<grid_x, 128, 0, s>>>(
                iqb, iwb, pt, pool.d_idx_k(),
                nullptr, nullptr,
                aws.d_idx_scores, b, start_pos + off, ratio, c_len_max, c_len_max);

            if (layer_id == kCandidateSourceLayer && c_len_max > kCandidateTopKBlocks * kCandidateBlockSize) {
                const int n_blks = (c_len_max + kCandidateBlockSize - 1) / kCandidateBlockSize;
                dim3 bg((n_blks + 255) / 256, b, 1);
                k_block_max_8<<<bg, 256, 0, s>>>(aws.d_idx_scores, aws.d_blk_scores, b, start_pos + off, c_len_max, n_blks);
                k_radix_topk_select<<<b, 256, 0, s>>>(
                    aws.d_blk_scores, aws.d_cand_blocks + static_cast<size_t>(off) * kCandidateTopKBlocks,
                    nullptr, b, n_blks, n_blks, kCandidateTopKBlocks,
                    (start_pos + off) / kCandidateBlockSize + 1, 1, /*map_from_cand=*/false);
                // Record candidate block counts safely on GPU (zero dangling host stack buffer!)
                const int32_t cnt_v = std::min(n_blks, kCandidateTopKBlocks);
                k_fill_i32<<<1, 32, 0, s>>>(aws.d_cand_count + off, b, cnt_v);
            }
            k_radix_topk_select<<<b, 256, 0, s>>>(
                aws.d_idx_scores, topk_b, nullptr,
                b, c_len_max, c_len_max, kIndexTopK, start_pos + off, ratio, /*map_from_cand=*/false);
        }
    }
}

void csa2_sparse_flash_attn(
    KvPool& pool, const AttnWorkspace& aws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_win_cur,
    const float* attn_sink,
    __nv_bfloat16* attn_out,
    int start_pos, int M, int heads_local,
    cudaStream_t s
) {
    const dim3 grid(M, (heads_local + 15) / 16, 1);
    const int32_t* pt = (ratio > 0 && kv_src_idx >= 0)
        ? (pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src())
        : nullptr;
    k_csa2_sparse_flash_attn<<<grid, 128, 0, s>>>(
        q, pool.d_win_ring(), kv_win_cur, pt, pool.d_comp_kv(),
        (ratio > 0) ? aws.d_topk_comp : nullptr,
        attn_sink, attn_out, slot, layer_id, start_pos, M, heads_local, ratio);
}

} // namespace attn
} // namespace ds41j
