// ============================================================================
// ling33_core_ops.cu — Core Blackwell sm_121a Ops for Ling-3.3-flash + DSpark
//   - Token Embedding lookup
//   - RMSNorm & Fused Residual-Add + RMSNorm
//   - Exact BailingMoeV3MLP Clamped SwiGLU (min(silu(g), lim) * clamp(u, -lim, lim))
//   - Exact FP32 BailingMoeV3Gate Group-Limited Top-K Router (512E 8G/4G top-8 & DSpark 128E top-4)
//   - Argmax over sharded vocab logits
//   - DSpark Target Tap Fusion (concat [h55, h63, h71] -> target_proj -> target_norm),
//     VanillaMarkov residual add, & DSparkConfidenceHead
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ling33::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

// Exact BailingMoeV3MLP Clamped SwiGLU:
//   g = silu(gate) FIRST, THEN min(g, limit) * clamp(up, -limit, limit) when limit > 0!
__device__ __forceinline__ float bailing_swiglu_f32(float gate, float up, float limit) {
    float s = gate / (1.0f + expf(-gate));
    if (limit > 0.0f) {
        if (s > limit) s = limit;
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
    }
    return s * up;
}

__global__ __launch_bounds__(256)
void k_embed_lookup(
    const uint16_t* __restrict__ embed,
    const int32_t*  __restrict__ tok_ids,
    __nv_bfloat16*  __restrict__ out,
    int M, int hidden)
{
    const int row = blockIdx.y;
    if (row >= M) return;
    int32_t tid = tok_ids[row];
    if (tid < 0 || tid >= kVocab) tid = 0;
    const int d8 = hidden >> 3;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < d8) {
        const uint4* src = reinterpret_cast<const uint4*>(embed) + static_cast<size_t>(tid) * d8;
        uint4*       dst = reinterpret_cast<uint4*>(out) + static_cast<size_t>(row) * d8;
        dst[idx] = src[idx];
    }
}

__global__ __launch_bounds__(256, 3)
void k_rmsnorm(
    const __nv_bfloat16* __restrict__ in,
    const uint16_t*      __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* x = in + static_cast<size_t>(row) * D;
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* y = out + static_cast<size_t>(row) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = __bfloat162float(x[d]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) {
        y[d] = __float2bfloat16_rn(__bfloat162float(x[d]) * inv * __bfloat162float(wp[d]));
    }
}

__global__ __launch_bounds__(256, 3)
void k_residual_add_rmsnorm(
    __nv_bfloat16*       __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ extra,
    const uint16_t*      __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const size_t base = static_cast<size_t>(row) * D;
    __nv_bfloat16* r = residual + base;
    const __nv_bfloat16* dl = delta + base;
    const __nv_bfloat16* ex = extra ? (extra + base) : nullptr;
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* y = out ? (out + base) : nullptr;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float v = __bfloat162float(r[d]) + __bfloat162float(dl[d]);
        if (ex) v += __bfloat162float(ex[d]);
        __nv_bfloat16 rb = __float2bfloat16_rn(v);
        r[d] = rb;
        if (y) {
            float rf = __bfloat162float(rb);
            sq = fmaf(rf, rf, sq);
        }
    }
    if (!y) return;
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) {
        y[d] = __float2bfloat16_rn(__bfloat162float(r[d]) * inv * __bfloat162float(wp[d]));
    }
}

__global__ __launch_bounds__(256)
void k_clamped_swiglu_split(
    const __nv_bfloat16* __restrict__ gu,  // [M, 2 * inter] non-interleaved [gate | up]
    __nv_bfloat16*       __restrict__ mid, // [M, inter]
    int M, int inter, float limit)
{
    const int row = blockIdx.y;
    const int j   = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || j >= inter) return;
    const size_t src = static_cast<size_t>(row) * (2 * inter);
    const float g = __bfloat162float(gu[src + j]);
    const float u = __bfloat162float(gu[src + inter + j]);
    mid[static_cast<size_t>(row) * inter + j] = __float2bfloat16_rn(bailing_swiglu_f32(g, u, limit));
}

__global__ __launch_bounds__(256)
void k_add_inplace(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

// ============================================================================
// Exact FP32 BailingMoeV3Gate Router:
//   Step 1a (M <= 16): Multi-CTA GEMV (64 CTAs on 48 SMs, 8 experts/CTA, __ldg!)
//   Step 1b (M > 16):  cuBLAS BF16 Tensor Core GEMM (CUBLAS_COMPUTE_32F -> FP32!)
//   Step 2: Exact FP32 sigmoid + bias + 8G/4G/top-8 (or 128E/1G/top-4) selection!
// ============================================================================
__device__ __forceinline__ uint4 ld_cs_u4_core(const uint4* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
#endif
    return v;
}

// Ultra-Bandwidth Multi-CTA Router Logits (M <= 16):
//   - 64 threads (2 warps x 2 experts/warp = 4 experts/CTA -> 128 CTAs on E=512, 0 tail stall!)
//   - Weight-reusing across M <= 16 tokens in registers (2x..6x less router DRAM on DSpark verify!)
//   - ld.global.cs streaming weight loads + EXACT same K-order as M == 1 -> 0-ULP parity!
template <int MT>
__global__ __launch_bounds__(64, 12)
void k_moe_router_logits_mcta(
    const __nv_bfloat16* __restrict__ x_in,
    const uint16_t*      __restrict__ w_in,
    float*               __restrict__ logits_out,
    int M, int E)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e0   = blockIdx.x * 4 + warp * 2;
    const int m0   = blockIdx.y * MT;
    if (e0 >= E || m0 >= M) return;
    const bool has_e1 = (e0 + 1 < E);

    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(w_in);
    const uint4* wr0 = reinterpret_cast<const uint4*>(w_bf + static_cast<size_t>(e0) * kHidden);
    const uint4* wr1 = has_e1 ? (wr0 + (kHidden >> 3)) : wr0;
    const uint4* xr  = reinterpret_cast<const uint4*>(x_in);

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    constexpr int kU4 = kHidden >> 3; // 512
    for (int i = lane; i < kU4; i += 32) {
        const uint4 wv0 = ld_cs_u4_core(&wr0[i]);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.w));
        uint4 wv1 = has_e1 ? ld_cs_u4_core(&wr1[i]) : make_uint4(0u, 0u, 0u, 0u);
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.w));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const uint4 xv = __ldg(&xr[static_cast<size_t>(m0 + m) * kU4 + i]);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc0[m] = fmaf(a0.x, x0.x, acc0[m]); acc0[m] = fmaf(a0.y, x0.y, acc0[m]);
                acc0[m] = fmaf(a1.x, x1.x, acc0[m]); acc0[m] = fmaf(a1.y, x1.y, acc0[m]);
                acc0[m] = fmaf(a2.x, x2.x, acc0[m]); acc0[m] = fmaf(a2.y, x2.y, acc0[m]);
                acc0[m] = fmaf(a3.x, x3.x, acc0[m]); acc0[m] = fmaf(a3.y, x3.y, acc0[m]);
                if (has_e1) {
                    acc1[m] = fmaf(b0.x, x0.x, acc1[m]); acc1[m] = fmaf(b0.y, x0.y, acc1[m]);
                    acc1[m] = fmaf(b1.x, x1.x, acc1[m]); acc1[m] = fmaf(b1.y, x1.y, acc1[m]);
                    acc1[m] = fmaf(b2.x, x2.x, acc1[m]); acc1[m] = fmaf(b2.y, x2.y, acc1[m]);
                    acc1[m] = fmaf(b3.x, x3.x, acc1[m]); acc1[m] = fmaf(b3.y, x3.y, acc1[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
            const float s0 = warp_sum(acc0[m]);
            const float s1 = has_e1 ? warp_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                logits_out[static_cast<size_t>(m0 + m) * E + e0] = s0;
                if (has_e1) logits_out[static_cast<size_t>(m0 + m) * E + e0 + 1] = s1;
            }
        }
    }
}

// Zero-SMEM Register-Resident 8-Group Top-K Router (n_groups == 8, E in {128, 512})
// Warp g owns group g's per_g <= 64 experts in 2 scalar regs/lane -> 0 s_scores/s_sel SMEM,
// 1 group barrier + top_k single-barrier rounds (eliminates 10 barriers & all serial tid==0 scans!)
__global__ __launch_bounds__(256, 6)
void k_moe_router_topk_8g(
    const float* __restrict__ logits_in,
    const float* __restrict__ bias,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_w,
    int M, int E, int top_k, int topk_groups, float routed_scale)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;  // 0..7 == group index!
    const int lane  = tid & 31;
    const int per_g = E >> 3;    // 64 for 512E, 16 for 128E
    const int base  = warp * per_g;
    const float* row = logits_in + static_cast<size_t>(m) * E;

    const int e0 = base + lane;
    const int e1 = base + lane + 32;
    float sc0 = 0.0f, sel0 = -1e30f;
    float sc1 = 0.0f, sel1 = -1e30f;
    if (lane < per_g) {
        sc0  = 1.0f / (1.0f + __expf(-__ldg(&row[e0])));
        sel0 = sc0 + (bias ? __ldg(&bias[e0]) : 0.0f);
    }
    if (lane + 32 < per_g) {
        sc1  = 1.0f / (1.0f + __expf(-__ldg(&row[e1])));
        sel1 = sc1 + (bias ? __ldg(&bias[e1]) : 0.0f);
    }

    // Group score = sum of top-2 selection scores in this warp's group (0 CTA barriers!)
    float m1 = sel0, m2 = -1e30f;
    int   i1 = lane;
    if (sel1 > m1) { m2 = m1; m1 = sel1; i1 = lane + 32; }
    else if (sel1 > m2) { m2 = sel1; }

    float wm1 = m1; int wi1 = i1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, wm1, off);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi1, off);
        if (ov > wm1 || (ov == wm1 && oi < wi1)) { wm1 = ov; wi1 = oi; }
    }
    float cand2 = (i1 == wi1) ? m2 : m1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cand2 = fmaxf(cand2, __shfl_xor_sync(0xFFFFFFFFu, cand2, off));
    }

    __shared__ float   s_g_score[8];
    __shared__ float   s_wv[2][8];
    __shared__ int32_t s_wi[2][8];
    __shared__ float   s_wsc[2][8];
    __shared__ int32_t s_chosen[16];
    __shared__ float   s_chosen_sc[16];

    if (lane == 0) s_g_score[warp] = wm1 + cand2;
    __syncthreads();

    // Every warp independently computes winning group mask in registers (zero 2nd barrier!)
    uint32_t gm = 0u;
    for (int t = 0; t < topk_groups; ++t) {
        int best_g = -1; float best_v = -1e30f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            if ((gm & (1u << g)) == 0u && s_g_score[g] > best_v) {
                best_v = s_g_score[g]; best_g = g;
            }
        }
        if (best_g >= 0) gm |= (1u << best_g);
    }
    if ((gm & (1u << warp)) == 0u) {
        sel0 = -1e30f;
        sel1 = -1e30f;
    }

    // Double-buffered 1-barrier-per-k parallel top-k across all 8 warps!
    for (int k = 0; k < top_k; ++k) {
        const int buf = k & 1;
        float   bv  = sel0;
        int32_t bi  = e0;
        float   bsc = sc0;
        if (sel1 > bv || (sel1 == bv && e1 < bi)) { bv = sel1; bi = e1; bsc = sc1; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov  = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi  = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const float   osc = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bsc = osc; }
        }
        if (lane == 0) {
            s_wv[buf][warp]  = bv;
            s_wi[buf][warp]  = bi;
            s_wsc[buf][warp] = bsc;
        }
        __syncthreads();

        float   gb  = s_wv[buf][0];
        int32_t gi  = s_wi[buf][0];
        float   gsc = s_wsc[buf][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   wv  = s_wv[buf][w];
            const int32_t wi  = s_wi[buf][w];
            const float   wsc = s_wsc[buf][w];
            if (wv > gb || (wv == gb && wi < gi)) { gb = wv; gi = wi; gsc = wsc; }
        }
        if (e0 == gi) sel0 = -1e30f;
        if (e1 == gi) sel1 = -1e30f;
        if (tid == 0) {
            s_chosen[k]    = gi;
            s_chosen_sc[k] = gsc;
        }
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) denom += s_chosen_sc[k];
        const float inv_d = routed_scale / (denom + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_ids[m * top_k + k] = s_chosen[k];
            out_w  [m * top_k + k] = s_chosen_sc[k] * inv_d;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_router_topk_only(
    const float* __restrict__ logits_in,
    const float* __restrict__ bias,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_w,
    int M, int E, int top_k, int n_groups, int topk_groups, float routed_scale)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float   s_scores[kNumRoutedExperts];
    __shared__ float   s_sel[kNumRoutedExperts];
    __shared__ float   s_g_score[16];
    __shared__ int32_t s_chosen[16];
    __shared__ float   s_chosen_sc[16];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ uint32_t s_grp_mask;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits_in + static_cast<size_t>(m) * E;
    for (int e = tid; e < E; e += 256) {
        const float sc = 1.0f / (1.0f + __expf(-row[e]));
        s_scores[e] = sc;
        s_sel[e]    = sc + (bias ? __ldg(&bias[e]) : 0.0f);
    }
    __syncthreads();

    // Parallel group scoring: 1 warp per group (for n_groups <= 8)!
    if (n_groups > 1) {
        const int per_g = E / n_groups;
        if (warp < n_groups) {
            const int base = warp * per_g;
            float m1 = -1e30f, m2 = -1e30f;
            int   i1 = -1;
            for (int i = lane; i < per_g; i += 32) {
                const float v = s_sel[base + i];
                if (v > m1) { m2 = m1; m1 = v; i1 = i; }
                else if (v > m2) { m2 = v; }
            }
            // Warp max1 + idx1
            float wm1 = m1; int wi1 = i1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wm1, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi1, off);
                if (ov > wm1 || (ov == wm1 && oi < wi1)) { wm1 = ov; wi1 = oi; }
            }
            // Exclude global max1 element and find max2 across warp
            float cand2 = (i1 == wi1) ? m2 : m1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                cand2 = fmaxf(cand2, __shfl_xor_sync(0xFFFFFFFFu, cand2, off));
            }
            if (lane == 0) s_g_score[warp] = wm1 + cand2;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gm = 0u;
            for (int t = 0; t < topk_groups; ++t) {
                int best_g = -1; float best_v = -1e30f;
                for (int g = 0; g < n_groups; ++g) {
                    if ((gm & (1u << g)) == 0u && s_g_score[g] > best_v) {
                        best_v = s_g_score[g]; best_g = g;
                    }
                }
                if (best_g >= 0) gm |= (1u << best_g);
            }
            s_grp_mask = gm;
        }
        __syncthreads();
    } else if (tid == 0) {
        s_grp_mask = 0xFFFFFFFFu;
    }
    __syncthreads();

    const uint32_t grp_mask = s_grp_mask;
    const int per_g = (n_groups > 1) ? (E / n_groups) : E;
    // Mask out losing groups in parallel
    if (n_groups > 1) {
        for (int e = tid; e < E; e += 256) {
            if ((grp_mask & (1u << (e / per_g))) == 0u) s_sel[e] = -1e30f;
        }
        __syncthreads();
    }

    // Parallel top-k across 256 threads (each step: 2 loads/thread + warp reduce + 8-way reduce!)
    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f; int bi = 0;
        for (int e = tid; e < E; e += 256) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gb = s_wv[0]; int gi = s_wi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gb || (s_wv[w] == gb && s_wi[w] < gi)) { gb = s_wv[w]; gi = s_wi[w]; }
            }
            s_sel[gi]      = -1e30f;
            s_chosen[k]    = gi;
            s_chosen_sc[k] = s_scores[gi];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) denom += s_chosen_sc[k];
        const float inv_d = routed_scale / (denom + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_ids[m * top_k + k] = s_chosen[k];
            out_w  [m * top_k + k] = s_chosen_sc[k] * inv_d;
        }
    }
}

__global__ __launch_bounds__(256)
void k_argmax_f32_local(
    const float* __restrict__ logits,
    float*       __restrict__ out_val,
    int32_t*     __restrict__ out_id,
    int M, int vocab_loc, int vocab_start)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * vocab_loc;
    float best_v = -CUDART_INF_F;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_loc; i += 256) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        best_i = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_val[m] = best_v;
            out_id[m]  = best_i + vocab_start;
        }
    }
}

__global__ __launch_bounds__(256)
void k_concat3_hidden(
    const __nv_bfloat16* __restrict__ h0,
    const __nv_bfloat16* __restrict__ h1,
    const __nv_bfloat16* __restrict__ h2,
    __nv_bfloat16*       __restrict__ out,
    int M)
{
    const int m = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int d8 = kHidden >> 3;
    if (m >= M || i >= d8) return;
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<size_t>(m) * (3 * d8);
    dst[i]          = reinterpret_cast<const uint4*>(h0)[static_cast<size_t>(m) * d8 + i];
    dst[d8 + i]     = reinterpret_cast<const uint4*>(h1)[static_cast<size_t>(m) * d8 + i];
    dst[2 * d8 + i] = reinterpret_cast<const uint4*>(h2)[static_cast<size_t>(m) * d8 + i];
}

__global__ __launch_bounds__(256, 4)
void k_dspark_markov_add(
    float*          __restrict__ logits,
    const int32_t*  __restrict__ prev_toks,
    const uint16_t* __restrict__ w1, // [157184, 256] BF16
    const uint16_t* __restrict__ w2, // [vocab_loc, 256] BF16
    int M, int vocab_loc)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    __shared__ float s_emb[kDsparkMarkovRank];
    int32_t pt = prev_toks[m];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* w1_row = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;
    if (threadIdx.x < kDsparkMarkovRank) s_emb[threadIdx.x] = __bfloat162float(w1_row[threadIdx.x]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 8 + warp;
    if (v >= vocab_loc) return;

    const __nv_bfloat16* w2_row = reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(v) * kDsparkMarkovRank;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + k * 32;
        acc = fmaf(s_emb[idx], __bfloat162float(w2_row[idx]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[static_cast<size_t>(m) * vocab_loc + v] += acc;
}

__global__ __launch_bounds__(256)
void k_dspark_confidence(
    const __nv_bfloat16* __restrict__ pre_norm_h, // [M, 4096]
    const int32_t*       __restrict__ prev_toks,  // [M]
    const uint16_t*      __restrict__ w1,         // [157184, 256]
    const uint16_t*      __restrict__ conf_proj,  // [4352]
    float conf_bias,
    float* __restrict__ out_conf,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* h  = pre_norm_h + static_cast<size_t>(m) * kHidden;
    const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(conf_proj);
    int32_t pt = prev_toks[m];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* me = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += 256) {
        acc = fmaf(__bfloat162float(h[i]), __bfloat162float(cp[i]), acc);
    }
    if (threadIdx.x < kDsparkMarkovRank) {
        acc = fmaf(__bfloat162float(me[threadIdx.x]), __bfloat162float(cp[kHidden + threadIdx.x]), acc);
    }
    const float tot = block_sum_256(acc) + conf_bias;
    if (threadIdx.x == 0) out_conf[m] = 1.0f / (1.0f + expf(-tot));
}

// Fused VanillaMarkov + Argmax (192 CTAs x 256 thr -> 4 CTAs/SM, 128-bit uint4 w2 loads, 0 D2D copy!)
__global__ __launch_bounds__(256, 4)
void k_dspark_markov_argmax_part(
    const float*    __restrict__ base_logits,
    const int32_t*  __restrict__ prev_tok,
    const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_id,
    int vocab_loc, int vocab_start)
{
    __shared__ alignas(16) float s_emb[kDsparkMarkovRank]; // 1 KiB
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t pt = prev_tok[0];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* w1_row = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;
    s_emb[tid] = __bfloat162float(__ldg(&w1_row[tid]));
    __syncthreads();

    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;

    // Each warp owns 1 vocab row per stride (8 rows/CTA x 192 CTAs = 1536 rows/wave!)
    const int v_stride = gridDim.x * 8;
    for (int v = blockIdx.x * 8 + warp; v < vocab_loc; v += v_stride) {
        const uint4* w2_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(v) * kDsparkMarkovRank);
        // 256 BF16 = 32 uint4 -> EXACTLY 1 uint4 per lane!
        const uint4 wv = __ldg(&w2_u4[lane]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float4 e0 = *reinterpret_cast<const float4*>(s_emb + (lane << 3));
        const float4 e1 = *reinterpret_cast<const float4*>(s_emb + (lane << 3) + 4);
        float acc = fmaf(f0.x, e0.x, 0.0f);
        acc = fmaf(f0.y, e0.y, acc); acc = fmaf(f1.x, e0.z, acc); acc = fmaf(f1.y, e0.w, acc);
        acc = fmaf(f2.x, e1.x, acc); acc = fmaf(f2.y, e1.y, acc); acc = fmaf(f3.x, e1.z, acc); acc = fmaf(f3.y, e1.w, acc);
        acc = warp_sum(acc);
        if (lane == 0) {
            const float tot = __ldg(&base_logits[v]) + acc;
            if (tot > best_v || (tot == best_v && v < best_i)) {
                best_v = tot;
                best_i = v;
            }
        }
    }
    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float   bv = (lane < 8) ? s_wv[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8) ? s_wi[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_id [blockIdx.x] = bi + vocab_start;
        }
    }
}

// Exact Cauchy-Schwarz Pruned VanillaMarkov + Argmax (100% bitwise identical to full BF16 Markov,
// cuts 5-slot markov_w2 DRAM reads 67x from 402 MB -> 6 MB via warp __ballot_sync pruning!)
__global__ __launch_bounds__(256, 1)
void k_dspark_markov_seed(
    const float*    __restrict__ base_logits,
    const int32_t*  __restrict__ prev_tok,
    const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2,
    float*          __restrict__ part_val, // [192] = lb, [193] = emb_l2
    int vocab_loc)
{
    __shared__ alignas(16) float s_emb[kDsparkMarkovRank];
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t pt = prev_tok[0];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* w1_row = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;
    const float ev = __bfloat162float(__ldg(&w1_row[tid]));
    s_emb[tid] = ev;

    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;
    const int n4 = vocab_loc >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(base_logits);
    for (int i = tid; i < n4; i += 256) {
        const float4 f = __ldg(row4 + i);
        const int32_t base = i << 2;
        if (f.x > best_v || (f.x == best_v && base + 0 < best_i)) { best_v = f.x; best_i = base + 0; }
        if (f.y > best_v || (f.y == best_v && base + 1 < best_i)) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v || (f.z == best_v && base + 2 < best_i)) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v || (f.w == best_v && base + 3 < best_i)) { best_v = f.w; best_i = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < vocab_loc; i += 256) {
        const float v = __ldg(base_logits + i);
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }

    const float emb_sq = block_sum_256(ev * ev);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
        float   bv = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int32_t v_seed = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const uint4* w2_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(v_seed) * kDsparkMarkovRank);
        const uint4 wv = __ldg(&w2_u4[lane]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float4 e0 = *reinterpret_cast<const float4*>(s_emb + (lane << 3));
        const float4 e1 = *reinterpret_cast<const float4*>(s_emb + (lane << 3) + 4);
        float acc = fmaf(f0.x, e0.x, 0.0f);
        acc = fmaf(f0.y, e0.y, acc); acc = fmaf(f1.x, e0.z, acc); acc = fmaf(f1.y, e0.w, acc);
        acc = fmaf(f2.x, e1.x, acc); acc = fmaf(f2.y, e1.y, acc); acc = fmaf(f3.x, e1.z, acc); acc = fmaf(f3.y, e1.w, acc);
        acc = warp_sum(acc);
        if (lane == 0) {
            part_val[192] = __ldg(&base_logits[v_seed]) + acc - 1e-4f;
            part_val[193] = sqrtf(fmaxf(emb_sq, 0.0f)) * 1.0005f;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_dspark_markov_argmax_pruned(
    const float*    __restrict__ base_logits,
    const int32_t*  __restrict__ prev_tok,
    const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2,
    const float*    __restrict__ w2_l2,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_id,
    int vocab_loc, int vocab_start)
{
    __shared__ alignas(16) float s_emb[kDsparkMarkovRank];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t pt = prev_tok[0];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* w1_row = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;
    s_emb[tid] = __bfloat162float(__ldg(&w1_row[tid]));
    __syncthreads();

    const float lb     = part_val[192];
    const float emb_l2 = part_val[193];
    const float4 e0 = *reinterpret_cast<const float4*>(s_emb + (lane << 3));
    const float4 e1 = *reinterpret_cast<const float4*>(s_emb + (lane << 3) + 4);

    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;

    // Each warp scans 32 vocab entries at once; __ballot_sync skips 99.9%+ of markov_w2 DRAM reads!
    const int v_stride = gridDim.x * 256;
    for (int v_base = blockIdx.x * 256 + warp * 32; v_base < vocab_loc; v_base += v_stride) {
        const int v = v_base + lane;
        const bool pass = (v < vocab_loc) &&
                          (__ldg(&base_logits[v]) + emb_l2 * __ldg(&w2_l2[v]) >= lb);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int vh = v_base + bit;
            const uint4* w2_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(vh) * kDsparkMarkovRank);
            const uint4 wv = __ldg(&w2_u4[lane]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            float acc = fmaf(f0.x, e0.x, 0.0f);
            acc = fmaf(f0.y, e0.y, acc); acc = fmaf(f1.x, e0.z, acc); acc = fmaf(f1.y, e0.w, acc);
            acc = fmaf(f2.x, e1.x, acc); acc = fmaf(f2.y, e1.y, acc); acc = fmaf(f3.x, e1.z, acc); acc = fmaf(f3.y, e1.w, acc);
            acc = warp_sum(acc);
            if (lane == 0) {
                const float tot = __ldg(&base_logits[vh]) + acc;
                if (tot > best_v || (tot == best_v && vh < best_i)) {
                    best_v = tot;
                    best_i = vh;
                }
            }
        }
    }
    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float   bv = (lane < 8) ? s_wv[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8) ? s_wi[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_id [blockIdx.x] = bi + vocab_start;
        }
    }
}

__global__ __launch_bounds__(256)
void k_dspark_markov_argmax_reduce(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    int32_t*       __restrict__ out_tok,
    void*          __restrict__ out_pair,
    int n_parts)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float   bv = (tid < n_parts) ? part_val[tid] : -CUDART_INF_F;
    int32_t bi = (tid < n_parts) ? part_id [tid] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        bi = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            if (out_pair) {
                struct alignas(8) Pair { float v; int32_t i; };
                *reinterpret_cast<Pair*>(out_pair) = Pair{bv, bi};
            } else {
                out_tok[0] = bi;
            }
        }
    }
}

} // namespace

void launch_embed_lookup(
    const uint16_t* d_embed, const int32_t* d_tok_ids,
    __nv_bfloat16* d_out, int M, int hidden, cudaStream_t stream)
{
    const int d8 = hidden >> 3;
    k_embed_lookup<<<dim3((d8 + 255) / 256, M), 256, 0, stream>>>(d_embed, d_tok_ids, d_out, M, hidden);
}

void launch_rmsnorm(
    const __nv_bfloat16* d_in, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream)
{
    k_rmsnorm<<<M, 256, 0, stream>>>(d_in, d_w, d_out, M, D, eps);
}

void launch_residual_add_rmsnorm(
    __nv_bfloat16* d_residual, const __nv_bfloat16* d_delta,
    const __nv_bfloat16* d_extra, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream)
{
    k_residual_add_rmsnorm<<<M, 256, 0, stream>>>(d_residual, d_delta, d_extra, d_w, d_out, M, D, eps);
}

void launch_clamped_swiglu_split(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_mid,
    int M, int inter, float limit, cudaStream_t stream)
{
    k_clamped_swiglu_split<<<dim3((inter + 255) / 256, M), 256, 0, stream>>>(d_gu, d_mid, M, inter, limit);
}

void launch_add_inplace(
    __nv_bfloat16* d_dst, const __nv_bfloat16* d_src,
    size_t n, cudaStream_t stream)
{
    k_add_inplace<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(d_dst, d_src, n);
}

void launch_moe_router(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_x, const uint16_t* d_w, const float* d_bias,
    float* d_router_logits,
    int32_t* d_route_ids, float* d_route_w,
    int M, int E, int top_k, int n_groups, int topk_groups,
    float routed_scale, cudaStream_t stream,
    const int8_t* d_w_i8, const float* d_s_i8)
{
    if (M <= 16 && d_w_i8 != nullptr && d_s_i8 != nullptr) {
        launch_moe_router_logits_i8(d_x, d_w_i8, d_s_i8, d_router_logits, M, E, stream);
    } else if (M <= 16 || cublas == nullptr) {
        const int gx = (E + 3) / 4;
        if (M == 1)      k_moe_router_logits_mcta<1><<<dim3(gx, 1), 64, 0, stream>>>(d_x, d_w, d_router_logits, M, E);
        else if (M == 5) k_moe_router_logits_mcta<5><<<dim3(gx, 1), 64, 0, stream>>>(d_x, d_w, d_router_logits, M, E);
        else if (M == 6) k_moe_router_logits_mcta<6><<<dim3(gx, 1), 64, 0, stream>>>(d_x, d_w, d_router_logits, M, E);
        else if (M <= 4) k_moe_router_logits_mcta<4><<<dim3(gx, 1), 64, 0, stream>>>(d_x, d_w, d_router_logits, M, E);
        else             k_moe_router_logits_mcta<8><<<dim3(gx, (M + 7) / 8), 64, 0, stream>>>(d_x, d_w, d_router_logits, M, E);
    } else {
        cublasSetStream(cublas, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            E, M, kHidden, &alpha,
            d_w, CUDA_R_16BF, kHidden,
            d_x, CUDA_R_16BF, kHidden,
            &beta,
            d_router_logits, CUDA_R_32F, E,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (n_groups == 8 && (E == 512 || E == 128) && top_k <= 16) {
        k_moe_router_topk_8g<<<M, 256, 0, stream>>>(
            d_router_logits, d_bias, d_route_ids, d_route_w,
            M, E, top_k, topk_groups, routed_scale);
    } else {
        k_moe_router_topk_only<<<M, 256, 0, stream>>>(
            d_router_logits, d_bias, d_route_ids, d_route_w,
            M, E, top_k, n_groups, topk_groups, routed_scale);
    }
}

void launch_argmax_f32_local(
    const float* d_logits, float* d_max_val, int32_t* d_max_id,
    int M, int vocab_loc, int vocab_start, cudaStream_t stream)
{
    k_argmax_f32_local<<<M, 256, 0, stream>>>(d_logits, d_max_val, d_max_id, M, vocab_loc, vocab_start);
}

void launch_dspark_target_fuse_norm(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_h55, const __nv_bfloat16* d_h63, const __nv_bfloat16* d_h71,
    const Mxfp8Linear& w_target_proj, const uint16_t* d_target_proj_bf16,
    const uint16_t* d_target_norm,
    __nv_bfloat16* d_concat_tmp, __nv_bfloat16* d_out, int M, cudaStream_t stream)
{
    const int d8 = kHidden >> 3;
    k_concat3_hidden<<<dim3((d8 + 255) / 256, M), 256, 0, stream>>>(d_h55, d_h63, d_h71, d_concat_tmp, M);
    launch_mxfp8_linear(ws, d_concat_tmp, w_target_proj, d_target_proj_bf16, d_out, M, stream);
    launch_rmsnorm(d_out, d_target_norm, d_out, M, kHidden, kRmsNormEps, stream);
}

void launch_dspark_markov_add(
    float* d_logits, const int32_t* d_prev_toks,
    const uint16_t* d_markov_w1, const uint16_t* d_markov_w2,
    int M, int vocab_loc, cudaStream_t stream)
{
    k_dspark_markov_add<<<dim3((vocab_loc + 7) / 8, M), 256, 0, stream>>>(
        d_logits, d_prev_toks, d_markov_w1, d_markov_w2, M, vocab_loc);
}

void launch_dspark_markov_argmax_fused(
    const float* d_base_logits, const int32_t* d_prev_tok,
    const uint16_t* d_markov_w1, const uint16_t* d_markov_w2,
    float* d_part_val, int32_t* d_part_id, int32_t* d_next_tok,
    int vocab_loc, int vocab_start, cudaStream_t stream,
    void* d_out_pair, const float* d_markov_w2_l2)
{
    constexpr int kParts = 192;
    if (d_markov_w2_l2 != nullptr) {
        k_dspark_markov_seed<<<1, 256, 0, stream>>>(
            d_base_logits, d_prev_tok, d_markov_w1, d_markov_w2, d_part_val, vocab_loc);
        k_dspark_markov_argmax_pruned<<<kParts, 256, 0, stream>>>(
            d_base_logits, d_prev_tok, d_markov_w1, d_markov_w2, d_markov_w2_l2,
            d_part_val, d_part_id, vocab_loc, vocab_start);
    } else {
        k_dspark_markov_argmax_part<<<kParts, 256, 0, stream>>>(
            d_base_logits, d_prev_tok, d_markov_w1, d_markov_w2,
            d_part_val, d_part_id, vocab_loc, vocab_start);
    }
    k_dspark_markov_argmax_reduce<<<1, 256, 0, stream>>>(
        d_part_val, d_part_id, d_next_tok, d_out_pair, kParts);
}

void launch_dspark_confidence(
    const __nv_bfloat16* d_pre_norm_h, const int32_t* d_prev_toks,
    const uint16_t* d_markov_w1, const uint16_t* d_conf_proj,
    float conf_bias, float* d_conf_out, int M, cudaStream_t stream)
{
    k_dspark_confidence<<<M, 256, 0, stream>>>(
        d_pre_norm_h, d_prev_toks, d_markov_w1, d_conf_proj, conf_bias, d_conf_out, M);
}

} // namespace ling33::kernels
