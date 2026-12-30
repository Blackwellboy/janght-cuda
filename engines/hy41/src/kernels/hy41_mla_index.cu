// ============================================================================
// hy41_mla_index.cu — Compressed Indexer (4:1 FP32 Gated IndexPool, ReLU-MQA
//                     Scoring, Top-511 Selection, Expand to 2048 Token IDs)
//                     + Absorbed FlashMLA with Learnable Sinks (DSA + SWA)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace hy41::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(f0), "f"(f1));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(f2), "f"(f3));
    return lo | (hi << 16);
#else
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0, -448.0f), 448.0f), fminf(fmaxf(f1, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f2, -448.0f), 448.0f), fminf(fmaxf(f3, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

__device__ __forceinline__ int swz_kv(int row, int c16) {
    return (c16 < 32) ? (c16 ^ (row & 7)) : (32 + ((c16 - 32) ^ (row & 3)));
}
__device__ __forceinline__ int swz_vt32(int d, int c16) {
    return c16 ^ ((d >> 2) & 1);
}

__device__ __forceinline__ uint32_t pack2_bf16(const __nv_bfloat16 a, const __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// ============================================================================
// 1. FP32 4-Token Gated IndexPool + RMSNorm + Trailing Interleaved RoPE
//    4 groups (16 tokens) per CTA, 256 threads, coalesced [128, 33] SMEM tiles!
// ============================================================================

__global__ __launch_bounds__(256)
void k_index_pool_r4(
    const __nv_bfloat16* __restrict__ tokens, // [groups * 4, 128]
    const float* __restrict__ val_w,          // [128, 128]
    const float* __restrict__ gate_w,         // [128, 128]
    const float* __restrict__ ape,            // [4, 128]
    const float* __restrict__ norm_w,         // [128]
    const float* __restrict__ inv_freq,       // [32]
    __nv_bfloat16* __restrict__ out,          // [groups, 128]
    int groups, int base_pos, float eps,
    const GraphStepMeta* __restrict__ d_meta,
    int M_step,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int mrope_stride = 0)
{
    if (d_meta) {
        const int prev_tl = d_meta->dsa_tl;
        const int tot = prev_tl + M_step;
        groups = tot / kIdxCompressRatio;
        base_pos = ((prev_tl > 0) ? d_meta->dsa_tbase : d_meta->prev_len) + d_meta->rope_delta;
        out = out + static_cast<size_t>(d_meta->dsa_gc) * kIdxHeadDim;
    }
    const int g0 = blockIdx.x * 4;
    if (g0 >= groups) return;
    const int ng = min(4, groups - g0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half_id = tid >> 7; // 0 or 1
    const int d = tid & 127;

    __shared__ float tok_sh[4][4][128];
    __shared__ float vw_sh[128][33];
    __shared__ float gw_sh[128][33];
    __shared__ float pooled_sh[4][128];
    __shared__ float sg_sq[4][4];
    __shared__ float inv_rms_sh[4];

    for (int e = tid; e < 16 * 128; e += 256) {
        int t = e >> 7;
        int col = e & 127;
        int gl = t >> 2;
        int j = t & 3;
        tok_sh[gl][j][col] = (gl < ng)
            ? __bfloat162float(tokens[(static_cast<size_t>(g0 + gl) * 4 + j) * 128 + col])
            : 0.0f;
    }
    __syncthreads();

    const int gA = half_id;
    const int gB = half_id + 2;
    float vA0 = 0, vA1 = 0, vA2 = 0, vA3 = 0;
    float gA0 = __ldg(&ape[0 * 128 + d]), gA1 = __ldg(&ape[1 * 128 + d]);
    float gA2 = __ldg(&ape[2 * 128 + d]), gA3 = __ldg(&ape[3 * 128 + d]);
    float vB0 = 0, vB1 = 0, vB2 = 0, vB3 = 0;
    float gB0 = gA0, gB1 = gA1, gB2 = gA2, gB3 = gA3;

    for (int k0 = 0; k0 < 128; k0 += 32) {
        int c = tid & 31;
        int r0 = tid >> 5;
        #pragma unroll
        for (int rs = 0; rs < 128; rs += 8) {
            int r = rs + r0;
            vw_sh[r][c] = __ldg(&val_w[r * 128 + k0 + c]);
            gw_sh[r][c] = __ldg(&gate_w[r * 128 + k0 + c]);
        }
        __syncthreads();
        for (int kk = 0; kk < 32; ++kk) {
            float wv = vw_sh[d][kk];
            float wg = gw_sh[d][kk];
            int k = k0 + kk;
            if (gA < ng) {
                float t0 = tok_sh[gA][0][k], t1 = tok_sh[gA][1][k], t2 = tok_sh[gA][2][k], t3 = tok_sh[gA][3][k];
                vA0 = fmaf(t0, wv, vA0); gA0 = fmaf(t0, wg, gA0);
                vA1 = fmaf(t1, wv, vA1); gA1 = fmaf(t1, wg, gA1);
                vA2 = fmaf(t2, wv, vA2); gA2 = fmaf(t2, wg, gA2);
                vA3 = fmaf(t3, wv, vA3); gA3 = fmaf(t3, wg, gA3);
            }
            if (gB < ng) {
                float t0 = tok_sh[gB][0][k], t1 = tok_sh[gB][1][k], t2 = tok_sh[gB][2][k], t3 = tok_sh[gB][3][k];
                vB0 = fmaf(t0, wv, vB0); gB0 = fmaf(t0, wg, gB0);
                vB1 = fmaf(t1, wv, vB1); gB1 = fmaf(t1, wg, gB1);
                vB2 = fmaf(t2, wv, vB2); gB2 = fmaf(t2, wg, gB2);
                vB3 = fmaf(t3, wv, vB3); gB3 = fmaf(t3, wg, gB3);
            }
        }
        __syncthreads();
    }

    float accA = 0.0f, accB = 0.0f;
    if (gA < ng) {
        float mx = fmaxf(fmaxf(gA0, gA1), fmaxf(gA2, gA3));
        float e0 = expf(gA0 - mx), e1 = expf(gA1 - mx), e2 = expf(gA2 - mx), e3 = expf(gA3 - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        accA = (e0 * vA0 + e1 * vA1 + e2 * vA2 + e3 * vA3) * inv;
        pooled_sh[gA][d] = accA;
    }
    if (gB < ng) {
        float mx = fmaxf(fmaxf(gB0, gB1), fmaxf(gB2, gB3));
        float e0 = expf(gB0 - mx), e1 = expf(gB1 - mx), e2 = expf(gB2 - mx), e3 = expf(gB3 - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        accB = (e0 * vB0 + e1 * vB1 + e2 * vB2 + e3 * vB3) * inv;
        pooled_sh[gB][d] = accB;
    }

    float sqA = warp_sum((gA < ng) ? accA * accA : 0.0f);
    float sqB = warp_sum((gB < ng) ? accB * accB : 0.0f);
    if (lane == 0) {
        sg_sq[gA][warp & 3] = sqA;
        sg_sq[gB][warp & 3] = sqB;
    }
    __syncthreads();
    if (tid < ng) {
        float tot = sg_sq[tid][0] + sg_sq[tid][1] + sg_sq[tid][2] + sg_sq[tid][3];
        inv_rms_sh[tid] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    float nw = __ldg(&norm_w[d]);
    if (gA < ng) pooled_sh[gA][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gA][d] * inv_rms_sh[gA] * nw));
    if (gB < ng) pooled_sh[gB][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gB][d] * inv_rms_sh[gB] * nw));
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int gl = (pass == 0) ? gA : gB;
        if (gl < ng) {
            int grp = g0 + gl;
            size_t obase = static_cast<size_t>(grp) * 128;
            if (d < 64) {
                out[obase + d] = __float2bfloat16_rn(pooled_sh[gl][d]);
            } else {
                int rd = d - 64;
                int pair = rd >> 1;
                int grp_pos = base_pos + grp * 4;
                if (d_mrope_pos && grp_pos < mrope_stride) {
                    const int axis = (pair < 30) ? (pair % 3) : 0;
                    grp_pos = d_mrope_pos[static_cast<size_t>(axis) * mrope_stride + grp_pos];
                }
                const double theta = static_cast<double>(grp_pos) * static_cast<double>(__ldg(&inv_freq[pair]));
                // Zero-stack Cody-Waite FP64 range reduction + degree-11/10 minimax (<0.5 ULP vs sincosf, 0 STL/LDL)
                constexpr double kInvHalfPi = 0.636619772367581343075535053490057448;
                constexpr double kHalfPiHi  = 1.570796326734125614166259765625;
                constexpr double kHalfPiLo  = 6.077100506506192249321226681078772e-11;
                const double qd = rint(theta * kInvHalfPi);
                const int q = static_cast<int>(static_cast<long long>(qd)) & 3;
                const double r = fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, theta));
                const double r2 = r * r;
                const double s0 = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.5052108385441719e-8,
                                      2.7557319223985891e-6), -1.9841269841269841e-4), 8.3333333333333332e-3),
                                      -1.6666666666666666e-1), 1.0);
                const double c0 = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.7557319223985891e-7,
                                      2.4801587301587302e-5), -1.3888888888888889e-3), 4.1666666666666664e-2),
                                      -0.5), 1.0);
                const float s = static_cast<float>((q == 0) ? s0 : (q == 1) ? c0 : (q == 2) ? -s0 : -c0);
                const float c = static_cast<float>((q == 0) ? c0 : (q == 1) ? -s0 : (q == 2) ? -c0 : s0);
                float xe = pooled_sh[gl][64 + (pair << 1)];
                float xo = pooled_sh[gl][64 + (pair << 1) + 1];
                float y = ((rd & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s);
                out[obase + d] = __float2bfloat16_rn(y);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_indexer_q_rope(
    __nv_bfloat16* __restrict__ q,
    const float* __restrict__ inv_freq,
    int M, int pos_offset,
    const int32_t* __restrict__ d_pos_ptr,
    bool per_row_pos,
    const int32_t* __restrict__ d_mrope_pos,
    int mrope_stride)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * kIdxNumHeads * 32;
    if (idx >= total) return;
    const int pair = idx & 31;
    const int h = (idx >> 5) & 15;
    const int m = idx >> 9;
    int eff_pos;
    if (d_mrope_pos) {
        const int axis = (pair < 30) ? (pair % 3) : 0;
        eff_pos = d_mrope_pos[static_cast<size_t>(axis) * mrope_stride + m];
    } else {
        eff_pos = d_pos_ptr ? (per_row_pos ? d_pos_ptr[m] : (d_pos_ptr[0] + m)) : (pos_offset + m);
    }
    float pos = static_cast<float>(eff_pos);
    float s, c;
    sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
    size_t base = (static_cast<size_t>(m) * kIdxNumHeads + h) * 128 + 64 + pair * 2;
    float xe = __bfloat162float(q[base]);
    float xo = __bfloat162float(q[base + 1]);
    q[base]     = __float2bfloat16_rn(xe * c - xo * s);
    q[base + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// ============================================================================
// 2. Compressed Indexer ReLU-MQA Scoring + Fast Bitonic/Bucket Top-511 + Expand
// ============================================================================

// Compute scores[M, g_total]: each CTA handles 1 query x 64 groups (4 warps x 16 groups or 8 warps x 8 groups)
// Q [16, 128] is loaded ONCE into SMEM (4 KB!) and reused across 64 groups!
__global__ __launch_bounds__(256)
void k_indexer_scores(
    const __nv_bfloat16* __restrict__ ix_q,     // [M, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,     // [M, 16]
    const __nv_bfloat16* __restrict__ grp_keys, // [g_total, 128]
    float* __restrict__ scores,                 // [M, g_total]
    int M, int prev_len, int g_total)
{
    const int m = blockIdx.y;
    const int g0 = blockIdx.x * 8;
    if (m >= M || g0 >= g_total) return;

    const int valid_end = min((prev_len + m) / kIdxCompressRatio, g_total);
    if (g0 >= valid_end) {
        int tid = threadIdx.x;
        if (tid < 8 && g0 + tid < g_total) scores[static_cast<size_t>(m) * g_total + g0 + tid] = -INFINITY;
        return;
    }

    __shared__ __nv_bfloat16 q_sh[16][128];
    __shared__ float w_sh[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..7 -> group g0 + warp
    const int lane = tid & 31;

    // Load Q[m, 16, 128] (256 uint4s -> 1 uint4 per thread!)
    {
        const uint4* qp = reinterpret_cast<const uint4*>(ix_q + static_cast<size_t>(m) * 16 * 128);
        reinterpret_cast<uint4*>(&q_sh[0][0])[tid] = qp[tid];
    }
    if (tid < 16) {
        constexpr float kScale = 0.0220970869f; // 1 / sqrt(16 * 128)
        w_sh[tid] = __bfloat162float(ix_w[m * 16 + tid]) * kScale;
    }
    __syncthreads();

    const int g = g0 + warp;
    if (g >= g_total) return;
    if (g >= valid_end) {
        if (lane == 0) scores[static_cast<size_t>(m) * g_total + g] = -INFINITY;
        return;
    }

    // Load group key K[g, 128] (128 BF16 -> 4 elements per lane!)
    const uint2 k2 = reinterpret_cast<const uint2*>(grp_keys + static_cast<size_t>(g) * 128)[lane];
    float k0 = __uint_as_float((k2.x & 0xFFFFu) << 16);
    float k1 = __uint_as_float(k2.x & 0xFFFF0000u);
    float k2f = __uint_as_float((k2.y & 0xFFFFu) << 16);
    float k3 = __uint_as_float(k2.y & 0xFFFF0000u);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        uint2 q2 = reinterpret_cast<const uint2*>(&q_sh[h][0])[lane];
        float dot = fmaf(__uint_as_float((q2.x & 0xFFFFu) << 16), k0,
                    fmaf(__uint_as_float(q2.x & 0xFFFF0000u), k1,
                    fmaf(__uint_as_float((q2.y & 0xFFFFu) << 16), k2f,
                         __uint_as_float(q2.y & 0xFFFF0000u) * k3)));
        dot = warp_sum(dot);
        if (dot > 0.0f) total = fmaf(dot, w_sh[h], total);
    }
    if (lane == 0) {
        scores[static_cast<size_t>(m) * g_total + g] = total;
    }
}

// Persistent grid-stride Indexer Scoring for Long-Context (>2048) CUDA Graphs!
// Loads Q[m, 16, 128] ONCE per CTA and strides across all g_total groups (works from 2K to 1M ctx!).
__global__ __launch_bounds__(256)
void k_indexer_scores_meta(
    const __nv_bfloat16* __restrict__ ix_q,     // [M, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,     // [M, 16]
    const __nv_bfloat16* __restrict__ grp_keys, // [max_groups, 128]
    float* __restrict__ scores,                 // [M, g_total]
    const GraphStepMeta* __restrict__ d_meta,
    int M)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int prev_len = d_meta->prev_len;
    const int g_total  = d_meta->dsa_gc + ((d_meta->dsa_tl + M) / kIdxCompressRatio);
    const int valid_end = min((prev_len + m) / kIdxCompressRatio, g_total);

    __shared__ __nv_bfloat16 q_sh[16][128];
    __shared__ float w_sh[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    {
        const uint4* qp = reinterpret_cast<const uint4*>(ix_q + static_cast<size_t>(m) * 16 * 128);
        reinterpret_cast<uint4*>(&q_sh[0][0])[tid] = qp[tid];
    }
    if (tid < 16) {
        constexpr float kScale = 0.0220970869f;
        w_sh[tid] = __bfloat162float(ix_w[m * 16 + tid]) * kScale;
    }
    __syncthreads();

    const int g_step = gridDim.x * 8;
    for (int g0 = blockIdx.x * 8; g0 < g_total; g0 += g_step) {
        const int g = g0 + warp;
        if (g >= g_total) continue;
        if (g >= valid_end) {
            if (lane == 0) scores[static_cast<size_t>(m) * g_total + g] = -INFINITY;
            continue;
        }
        const uint2 k2 = reinterpret_cast<const uint2*>(grp_keys + static_cast<size_t>(g) * 128)[lane];
        float k0  = __uint_as_float((k2.x & 0xFFFFu) << 16);
        float k1  = __uint_as_float(k2.x & 0xFFFF0000u);
        float k2f = __uint_as_float((k2.y & 0xFFFFu) << 16);
        float k3  = __uint_as_float(k2.y & 0xFFFF0000u);

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            uint2 q2 = reinterpret_cast<const uint2*>(&q_sh[h][0])[lane];
            float dot = fmaf(__uint_as_float((q2.x & 0xFFFFu) << 16), k0,
                        fmaf(__uint_as_float(q2.x & 0xFFFF0000u), k1,
                        fmaf(__uint_as_float((q2.y & 0xFFFFu) << 16), k2f,
                             __uint_as_float(q2.y & 0xFFFF0000u) * k3)));
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(dot, w_sh[h], total);
        }
        if (lane == 0) {
            scores[static_cast<size_t>(m) * g_total + g] = total;
        }
    }
}

// Wave H4: Batched multi-slot persistent Indexer Scoring (100% CUDA-Graph safe, early-exits dense slots!)
__global__ __launch_bounds__(256)
void k_indexer_scores_batched(
    const __nv_bfloat16* __restrict__ ix_q,          // [B, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,          // [B, 16]
    const __nv_bfloat16* __restrict__ grp_keys_pool, // [max_slots * grp_stride, 128]
    float*               __restrict__ scores,        // [B, grp_stride]
    const BatchStepMeta* __restrict__ d_bmeta,
    int B, int grp_stride)
{
    const int m = blockIdx.y;
    if (m >= B || d_bmeta->slot_topk[m] <= 0) return;
    const int slot      = d_bmeta->slot_ids[m];
    const int q_pos     = d_bmeta->slot_pos[m];
    const int g_total   = d_bmeta->slot_dsa_gc[m] + ((d_bmeta->slot_dsa_tl[m] + 1) / kIdxCompressRatio);
    const int valid_end = min(q_pos / kIdxCompressRatio, g_total);

    __shared__ __nv_bfloat16 q_sh[16][128];
    __shared__ float w_sh[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    {
        const uint4* qp = reinterpret_cast<const uint4*>(ix_q + static_cast<size_t>(m) * 16 * 128);
        reinterpret_cast<uint4*>(&q_sh[0][0])[tid] = qp[tid];
    }
    if (tid < 16) {
        constexpr float kScale = 0.0220970869f;
        w_sh[tid] = __bfloat162float(ix_w[m * 16 + tid]) * kScale;
    }
    __syncthreads();

    const __nv_bfloat16* grp_keys = grp_keys_pool + static_cast<size_t>(slot) * grp_stride * 128;
    float* score_row = scores + static_cast<size_t>(m) * grp_stride;
    const int g_step = gridDim.x * 8;
    for (int g0 = blockIdx.x * 8; g0 < valid_end; g0 += g_step) {
        const int g = g0 + warp;
        if (g >= valid_end) continue;
        const uint2 k2 = reinterpret_cast<const uint2*>(grp_keys + static_cast<size_t>(g) * 128)[lane];
        const float k0  = __uint_as_float((k2.x & 0xFFFFu) << 16);
        const float k1  = __uint_as_float(k2.x & 0xFFFF0000u);
        const float k2f = __uint_as_float((k2.y & 0xFFFFu) << 16);
        const float k3  = __uint_as_float(k2.y & 0xFFFF0000u);

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const uint2 q2 = reinterpret_cast<const uint2*>(&q_sh[h][0])[lane];
            float dot = fmaf(__uint_as_float((q2.x & 0xFFFFu) << 16), k0,
                        fmaf(__uint_as_float(q2.x & 0xFFFF0000u), k1,
                        fmaf(__uint_as_float((q2.y & 0xFFFFu) << 16), k2f,
                             __uint_as_float(q2.y & 0xFFFF0000u) * k3)));
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(dot, w_sh[h], total);
        }
        if (lane == 0) score_row[g] = total;
    }
}

// Blackwell BF16 Tensor Core Compressed Indexer Scoring (M > 16, N_TILE=128 groups/CTA!):
// Bank-free +8 padded sm_k[128][136] / sm_q[16][136] (39.25 KiB -> 2 CTAs/SM) + early-exit when max_valid <= hist_k!
__global__ __launch_bounds__(128, 2)
void k_indexer_scores_tc(
    const __nv_bfloat16* __restrict__ ix_q,     // [M, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,     // [M, 16]
    const __nv_bfloat16* __restrict__ grp_keys, // [g_total, 128]
    float* __restrict__ scores,                 // [M, g_total]
    int M, int prev_len, int g_total, int hist_k)
{
    const int g0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    if (g0 >= g_total || m0 >= M) return;

    const int max_valid = min((prev_len + min(M - 1, m0 + 15)) / kIdxCompressRatio, g_total);
    // When every query in this 16-row tile has valid_end <= hist_k, k_indexer_topk_expand takes ALL
    // historical groups without ever reading scores -> skip 100% of wasted score matmuls!
    if (max_valid <= hist_k) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 -> 32 groups [g0 + wid*32 .. +31]
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    if (g0 >= max_valid) {
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            int rm = m0 + (idx >> 7);
            int cg = g0 + (idx & 127);
            if (rm < M && cg < g_total) scores[static_cast<size_t>(rm) * g_total + cg] = -INFINITY;
        }
        return;
    }

    __shared__ __nv_bfloat16 sm_k[128][136]; // 34 KiB (bank-free!)
    __shared__ __nv_bfloat16 sm_q[16][136];  // 4.25 KiB (bank-free!)
    __shared__ float         sm_w[16][16];   // 1 KiB -> 39.25 KiB (2 CTAs/SM!)

    // Load K[g0..g0+127, 128] (2048 uint4s = 16 uint4s/thread!)
    for (int i = tid; i < 128 * 16; i += 128) {
        int r = i >> 4;
        int c8 = i & 15;
        int gg = g0 + r;
        reinterpret_cast<uint4*>(&sm_k[r][0])[c8] = (gg < g_total)
            ? reinterpret_cast<const uint4*>(grp_keys + static_cast<size_t>(gg) * 128)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    {
        constexpr float kScale = 0.0220970869f;
        for (int i = tid; i < 256; i += 128) {
            int r = i >> 4;
            int h = i & 15;
            int rm = m0 + r;
            sm_w[r][h] = (rm < M) ? (__bfloat162float(ix_w[static_cast<size_t>(rm) * 16 + h]) * kScale) : 0.0f;
        }
    }
    __syncthreads();

    float acc0[4] = {0}, acc1[4] = {0}, acc2[4] = {0}, acc3[4] = {0};

    for (int h = 0; h < 16; ++h) {
        for (int i = tid; i < 16 * 16; i += 128) {
            int r = i >> 4;
            int c8 = i & 15;
            int rm = m0 + r;
            reinterpret_cast<uint4*>(&sm_q[r][0])[c8] = (rm < M)
                ? reinterpret_cast<const uint4*>(ix_q + (static_cast<size_t>(rm) * 16 + h) * 128)[c8]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_q[g][0]);
        const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_q[g + 8][0]);
        const float w_r0 = sm_w[g][h];
        const float w_r8 = sm_w[g + 8][h];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_k[wid * 32 + nt * 8 + g][0]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(d0, d1, d2, d3,
                                  qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                  kb[ko + t], kb[ko + 4 + t]);
            }
            if (d0 > 0.0f) acc0[nt] = fmaf(d0, w_r0, acc0[nt]);
            if (d1 > 0.0f) acc1[nt] = fmaf(d1, w_r0, acc1[nt]);
            if (d2 > 0.0f) acc2[nt] = fmaf(d2, w_r8, acc2[nt]);
            if (d3 > 0.0f) acc3[nt] = fmaf(d3, w_r8, acc3[nt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        auto store_sc = [&](int r_off, int c_off, float val) {
            int rm = m0 + r_off;
            int cg = g0 + wid * 32 + nt * 8 + c_off;
            if (rm < M && cg < g_total) {
                int vend = min((prev_len + rm) / kIdxCompressRatio, g_total);
                scores[static_cast<size_t>(rm) * g_total + cg] = (cg < vend) ? val : -INFINITY;
            }
        };
        store_sc(g,     t * 2,     acc0[nt]);
        store_sc(g,     t * 2 + 1, acc1[nt]);
        store_sc(g + 8, t * 2,     acc2[nt]);
        store_sc(g + 8, t * 2 + 1, acc3[nt]);
    }
}

__device__ __forceinline__ uint32_t f2ord(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Fast exact Top-K (`hist_k <= 511`) group selection via 3-pass radix histogram threshold
// + SMEM score-key cache (1.0x DRAM instead of 4.0x up to 32K ctx!) + parallel 256-thread histogram scan!
// 42.5 KiB SMEM -> 2 CTAs/SM, handles up to 256K groups (1M tokens)!
__global__ __launch_bounds__(256, 2)
void k_indexer_topk_expand(
    const float* __restrict__ scores,   // [M, score_stride]
    int32_t*     __restrict__ tok_ids,  // [M, out_stride]
    int M, int prev_len, int g_total, int hist_k,
    const GraphStepMeta* __restrict__ d_meta = nullptr,
    const BatchStepMeta* __restrict__ d_bmeta = nullptr,
    int score_stride = 0)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    int q_slot = prev_len + m;
    int s_stride = g_total;
    int out_stride = (hist_k + 1) * kIdxCompressRatio;
    if (d_bmeta) {
        if (d_bmeta->slot_topk[m] <= 0) return;
        q_slot     = d_bmeta->slot_pos[m];
        g_total    = d_bmeta->slot_dsa_gc[m] + ((d_bmeta->slot_dsa_tl[m] + 1) / kIdxCompressRatio);
        hist_k     = min(kIdxHistTopK, g_total);
        s_stride   = score_stride;
        out_stride = kIdxCandidateTopK;
    } else if (d_meta) {
        prev_len = d_meta->prev_len;
        g_total  = d_meta->dsa_gc + ((d_meta->dsa_tl + M) / kIdxCompressRatio);
        q_slot   = prev_len + m;
        s_stride = g_total;
    }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int valid_end = min(q_slot / kIdxCompressRatio, g_total);
    const int out_k = (hist_k + 1) * kIdxCompressRatio;
    const float* sr = scores + static_cast<size_t>(m) * s_stride;
    int32_t* dst = tok_ids + static_cast<size_t>(m) * out_stride;

    constexpr int kSmemOrdCap = 8192; // 32 KiB -> 1.0x DRAM up to 32K context!
    __shared__ uint32_t s_ord[kSmemOrdCap];
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t thresh_key;
    __shared__ uint32_t eq_limit;
    __shared__ uint32_t warp_cnt[8];
    __shared__ int32_t  sel_grp[512];
    __shared__ uint32_t b_idx_sh;
    __shared__ uint32_t rem_k_sh;

    if (valid_end <= hist_k) {
        for (int g = tid; g < hist_k; g += 256) {
            sel_grp[g] = (g < valid_end) ? g : -1;
        }
        __syncthreads();
    } else {
        const bool use_smem = (valid_end <= kSmemOrdCap);

        // Parallel 256-thread descending prefix scan over hist[0..B-1] (256x faster than serial thread-0!)
        auto find_bucket_desc = [&](int B, uint32_t target) {
            const int chunk = B >> 8; // 8 for B=2048, 4 for B=1024
            const int top_idx = (B - 1) - tid * chunk;
            uint32_t my_sum = 0u;
            #pragma unroll
            for (int j = 0; j < chunk; ++j) my_sum += hist[top_idx - j];
            uint32_t wp = my_sum;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t u = __shfl_up_sync(0xFFFFFFFFu, wp, off);
                if (lane >= off) wp += u;
            }
            if (lane == 31) warp_cnt[wid] = wp;
            __syncthreads();
            uint32_t w_before = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < wid) w_before += warp_cnt[w];
            }
            const uint32_t before = w_before + (wp - my_sum);
            if (before < target && before + my_sum >= target) {
                uint32_t acc = before;
                for (int j = 0; j < chunk; ++j) {
                    const int idx = top_idx - j;
                    const uint32_t c = hist[idx];
                    if (acc + c >= target) {
                        b_idx_sh = static_cast<uint32_t>(idx);
                        rem_k_sh = target - acc;
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();
        };

        // Pass 1: Coarse 11-bit top histogram (bits 31..21) + cache ord in SMEM!
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        __syncthreads();
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            if (use_smem) s_ord[g] = ord;
            atomicAdd(&hist[ord >> 21], 1u);
        }
        __syncthreads();
        find_bucket_desc(2048, static_cast<uint32_t>(hist_k));
        const uint32_t b1     = b_idx_sh;
        const uint32_t rem_k1 = rem_k_sh;

        // Pass 2: Medium 11-bit histogram (bits 20..10) within bucket b1
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        __syncthreads();
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = use_smem ? s_ord[g] : f2ord(sr[g]);
            if ((ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
        __syncthreads();
        find_bucket_desc(2048, rem_k1);
        const uint32_t b2     = b_idx_sh;
        const uint32_t rem_k2 = rem_k_sh;

        // Pass 3: Low 10-bit exact histogram (bits 9..0) within (b1, b2)
        for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b1 << 11) | b2;
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = use_smem ? s_ord[g] : f2ord(sr[g]);
            if ((ord >> 10) == prefix22) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();
        find_bucket_desc(1024, rem_k2);
        if (tid == 0) {
            thresh_key = (prefix22 << 10) | b_idx_sh;
            eq_limit   = rem_k_sh;
        }
        __syncthreads();

        // Collect all strictly-greater groups + the oldest eq_limit equal-threshold groups, in ascending group order
        const uint32_t tk = thresh_key;
        for (int i = tid; i < 512; i += 256) sel_grp[i] = -1;
        auto rank_in_chunk = [&](bool v, uint32_t& total) {
            const uint32_t b = __ballot_sync(0xFFFFFFFFu, v);
            if (lane == 0) warp_cnt[wid] = __popc(b);
            __syncthreads();
            uint32_t before = __popc(b & ((1u << lane) - 1u));
            total = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = warp_cnt[w];
                if (w < wid) before += c;
                total += c;
            }
            __syncthreads();
            return before;
        };
        uint32_t ties_left = eq_limit, base_out = 0u;
        for (int base = 0; base < valid_end; base += 256) {
            const int g = base + tid;
            const uint32_t ord = (g < valid_end) ? (use_smem ? s_ord[g] : f2ord(sr[g])) : 0u;
            const bool is_eq = (g < valid_end) && (ord == tk);
            uint32_t n_eq, n_take;
            const uint32_t eq_rank = rank_in_chunk(is_eq, n_eq);
            const bool take = ((g < valid_end) && (ord > tk)) || (is_eq && eq_rank < ties_left);
            const uint32_t pos = base_out + rank_in_chunk(take, n_take);
            if (take && pos < static_cast<uint32_t>(hist_k)) sel_grp[pos] = g;
            ties_left -= min(ties_left, n_eq);
            base_out += n_take;
        }
        __syncthreads();
    }

    // Expand selected historical groups + query's own group -> 2048 token IDs!
    const int own_grp = q_slot / kIdxCompressRatio;
    for (int col = tid; col < out_k; col += 256) {
        int gi = col >> 2;
        int r  = col & 3;
        int grp = (gi < hist_k) ? sel_grp[gi] : own_grp;
        int tok = -1;
        if (grp >= 0) {
            int cand = grp * 4 + r;
            if (cand <= q_slot) tok = cand;
        }
        dst[col] = tok;
    }
    for (int col = out_k + tid; col < out_stride; col += 256) {
        dst[col] = -1;
    }
}

// Wave H4: Batched multi-slot DSA tail append + conditional 1-group FP32 IndexPool (0-ULP bit-exact with k_index_pool_r4!)
__global__ __launch_bounds__(256)
void k_dsa_tail_and_pool_batched(
    const __nv_bfloat16* __restrict__ ix_ktok,        // [B, 128]
    __nv_bfloat16*       __restrict__ tail_keys_pool, // [max_slots * 4, 128]
    const float*         __restrict__ val_w,          // [128, 128]
    const float*         __restrict__ gate_w,         // [128, 128]
    const float*         __restrict__ ape,            // [4, 128]
    const float*         __restrict__ norm_w,         // [128]
    const float*         __restrict__ inv_freq,       // [32]
    __nv_bfloat16*       __restrict__ grp_keys_pool,  // [max_slots * grp_stride, 128]
    const BatchStepMeta* __restrict__ d_bmeta,
    int B, int grp_stride, float eps)
{
    const int m = blockIdx.x;
    if (m >= B) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int slot = d_bmeta->slot_ids[m];
    const int tl   = d_bmeta->slot_dsa_tl[m];
    __nv_bfloat16* slot_tail = tail_keys_pool + static_cast<size_t>(slot) * 4 * 128;

    if (tl < 3) {
        // Only appending to tail (no completed 4-token group yet)
        if (tid < 16) {
            reinterpret_cast<uint4*>(slot_tail + static_cast<size_t>(tl) * 128)[tid] =
                reinterpret_cast<const uint4*>(ix_ktok + static_cast<size_t>(m) * 128)[tid];
        }
        return;
    }

    // tl == 3 -> 4 tokens complete! Run exact 1-group FP32 Gated IndexPool + RMSNorm + Cody-Waite FP64 RoPE!
    __shared__ float tok_sh[4][128];
    __shared__ float vw_sh[128][33];
    __shared__ float gw_sh[128][33];
    __shared__ float pooled_sh[128];
    __shared__ float sg_sq[4];
    __shared__ float inv_rms_sh;

    for (int e = tid; e < 4 * 128; e += 256) {
        const int j   = e >> 7;
        const int col = e & 127;
        const __nv_bfloat16 v = (j < 3)
            ? slot_tail[static_cast<size_t>(j) * 128 + col]
            : ix_ktok[static_cast<size_t>(m) * 128 + col];
        tok_sh[j][col] = __bfloat162float(v);
    }
    __syncthreads();

    const int d = tid & 127;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = (tid < 128) ? __ldg(&ape[0 * 128 + d]) : 0.0f;
    float g1 = (tid < 128) ? __ldg(&ape[1 * 128 + d]) : 0.0f;
    float g2 = (tid < 128) ? __ldg(&ape[2 * 128 + d]) : 0.0f;
    float g3 = (tid < 128) ? __ldg(&ape[3 * 128 + d]) : 0.0f;

    for (int k0 = 0; k0 < 128; k0 += 32) {
        const int c  = tid & 31;
        const int r0 = tid >> 5;
        #pragma unroll
        for (int rs = 0; rs < 128; rs += 8) {
            const int r = rs + r0;
            vw_sh[r][c] = __ldg(&val_w[r * 128 + k0 + c]);
            gw_sh[r][c] = __ldg(&gate_w[r * 128 + k0 + c]);
        }
        __syncthreads();
        if (tid < 128) {
            for (int kk = 0; kk < 32; ++kk) {
                const float wv = vw_sh[d][kk];
                const float wg = gw_sh[d][kk];
                const int k = k0 + kk;
                const float t0 = tok_sh[0][k], t1 = tok_sh[1][k], t2 = tok_sh[2][k], t3 = tok_sh[3][k];
                v0 = fmaf(t0, wv, v0); g0 = fmaf(t0, wg, g0);
                v1 = fmaf(t1, wv, v1); g1 = fmaf(t1, wg, g1);
                v2 = fmaf(t2, wv, v2); g2 = fmaf(t2, wg, g2);
                v3 = fmaf(t3, wv, v3); g3 = fmaf(t3, wg, g3);
            }
        }
        __syncthreads();
    }

    float acc = 0.0f;
    if (tid < 128) {
        const float mx  = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
        const float e0  = expf(g0 - mx), e1 = expf(g1 - mx), e2 = expf(g2 - mx), e3 = expf(g3 - mx);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        acc = (e0 * v0 + e1 * v1 + e2 * v2 + e3 * v3) * inv;
        pooled_sh[d] = acc;
        const float sq = warp_sum(acc * acc);
        if (lane == 0) sg_sq[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        inv_rms_sh = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    if (tid < 128) {
        const float nw = __ldg(&norm_w[d]);
        pooled_sh[d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[d] * inv_rms_sh * nw));
    }
    __syncthreads();

    if (tid < 128) {
        const int gc       = d_bmeta->slot_dsa_gc[m];
        const int base_pos = d_bmeta->slot_dsa_tbase[m];
        __nv_bfloat16* dst = grp_keys_pool + (static_cast<size_t>(slot) * grp_stride + gc) * 128;
        if (d < 64) {
            dst[d] = __float2bfloat16_rn(pooled_sh[d]);
        } else {
            const int rd   = d - 64;
            const int pair = rd >> 1;
            const double theta = static_cast<double>(base_pos) * static_cast<double>(__ldg(&inv_freq[pair]));
            constexpr double kInvHalfPi = 0.636619772367581343075535053490057448;
            constexpr double kHalfPiHi  = 1.570796326734125614166259765625;
            constexpr double kHalfPiLo  = 6.077100506506192249321226681078772e-11;
            const double qd = rint(theta * kInvHalfPi);
            const int q = static_cast<int>(static_cast<long long>(qd)) & 3;
            const double r = fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, theta));
            const double r2 = r * r;
            const double s0 = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.5052108385441719e-8,
                                  2.7557319223985891e-6), -1.9841269841269841e-4), 8.3333333333333332e-3),
                                  -1.6666666666666666e-1), 1.0);
            const double c0 = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.7557319223985891e-7,
                                  2.4801587301587302e-5), -1.3888888888888889e-3), 4.1666666666666664e-2),
                                  -0.5), 1.0);
            const float s = static_cast<float>((q == 0) ? s0 : (q == 1) ? c0 : (q == 2) ? -s0 : -c0);
            const float c = static_cast<float>((q == 0) ? c0 : (q == 1) ? -s0 : (q == 2) ? -c0 : s0);
            const float xe = pooled_sh[64 + (pair << 1)];
            const float xo = pooled_sh[64 + (pair << 1) + 1];
            dst[d] = __float2bfloat16_rn(((rd & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s));
        }
    }
}

// ============================================================================
// 3. KV Cache Append (Linear DSA or Circular Ring SWA)
// ============================================================================

// 100% GPU-side DSA tail concat + optional rollback copy + remainder save (CUDA-Graph safe!)
__global__ __launch_bounds__(256)
void k_dsa_tail_prep_meta(
    const __nv_bfloat16* __restrict__ ix_ktok,        // [M, 128]
    __nv_bfloat16*       __restrict__ tail_keys,      // [4, 128] (in/out)
    __nv_bfloat16*       __restrict__ ix_kfull,       // [M + 4, 128]
    __nv_bfloat16*       __restrict__ saved_tok_keys, // [16, 128] nullable
    const GraphStepMeta* __restrict__ d_meta,
    int M)
{
    const int tid = threadIdx.x;
    const int prev_tl = d_meta->dsa_tl;
    const int tot = prev_tl + M;
    const int usable = (tot / kIdxCompressRatio) * kIdxCompressRatio;
    const int rem = tot - usable;

    // 128 BF16 = 16 uint4s per row
    const uint4* tail_u4 = reinterpret_cast<const uint4*>(tail_keys);
    const uint4* ktok_u4 = reinterpret_cast<const uint4*>(ix_ktok);
    uint4* full_u4 = reinterpret_cast<uint4*>(ix_kfull);

    for (int i = tid; i < tot * 16; i += 256) {
        const int r = i >> 4;
        const int c = i & 15;
        uint4 v = (r < prev_tl)
            ? tail_u4[r * 16 + c]
            : ktok_u4[(r - prev_tl) * 16 + c];
        full_u4[i] = v;
        if (saved_tok_keys) {
            reinterpret_cast<uint4*>(saved_tok_keys)[i] = v;
        }
    }
    __syncthreads();
    if (rem > 0) {
        uint4* tail_out = reinterpret_cast<uint4*>(tail_keys);
        for (int i = tid; i < rem * 16; i += 256) {
            tail_out[i] = full_u4[usable * 16 + i];
        }
    }
}

__global__ __launch_bounds__(256)
void k_kv_append(
    const __nv_bfloat16* __restrict__ c_kv_cur,
    const __nv_bfloat16* __restrict__ k_pe_cur,
    __nv_bfloat16* __restrict__ c_kv_cache,
    __nv_bfloat16* __restrict__ k_pe_cache,
    int M, int prev_len, int ring_cap,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int kv_slot_stride)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    const int pos = d_slot_ids ? d_pos_ptr[m] : ((d_pos_ptr ? d_pos_ptr[0] : prev_len) + m);
    const size_t base = d_slot_ids ? (static_cast<size_t>(d_slot_ids[m]) * kv_slot_stride) : 0ULL;
    const size_t slot = base + static_cast<size_t>((ring_cap > 0) ? (pos % ring_cap) : pos);
    if (tid < 64) { // 512 BF16 = 64 uint4
        reinterpret_cast<uint4*>(c_kv_cache)[slot * 64 + tid] =
            reinterpret_cast<const uint4*>(c_kv_cur)[static_cast<size_t>(m) * 64 + tid];
    }
    if (tid < 8) { // 64 BF16 = 8 uint4
        reinterpret_cast<uint4*>(k_pe_cache)[slot * 8 + tid] =
            reinterpret_cast<const uint4*>(k_pe_cur)[static_cast<size_t>(m) * 8 + tid];
    }
}

// ============================================================================
// 4. Absorbed FlashMLA with Learnable Sinks
//
// Part A: Split-K Online-Softmax FlashMLA for Decode/Verify (M <= 16)
//   - Saturates all 48 GB10 SMs even for M=1, H_loc=8 (DSA TP=4)!
//   - Each CTA processes 1 (m, h, split) slice over KV keys using 256 threads
//     (8 warps cooperatively holding the 512-dim accumulator: 2 dims/thread!).
//   - Exact learnable sink included in Split-K merge pass (`m = sink[h], l = 1.0f`)!
// ============================================================================

__global__ __launch_bounds__(256)
void k_mla_splitk_pass1(
    const __nv_bfloat16* __restrict__ q_abs,     // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [M, H, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const int32_t*       __restrict__ sparse_ids,// [M, topk] or nullptr
    float*               __restrict__ split_acc, // [M, H, num_splits, 514] (512 acc + m + l)
    int M, int H, int prev_len, int topk, int window, int ring_cap,
    int num_splits, float scale,
    const int32_t*       __restrict__ d_pos_ptr,
    const int32_t*       __restrict__ d_topk_ptr,
    const int32_t*       __restrict__ d_slot_ids,
    int kv_slot_stride)
{
    const int split = blockIdx.x;
    const int h     = blockIdx.y;
    const int m     = blockIdx.z;
    if (split >= num_splits || h >= H || m >= M) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm_red[2][8];

    const size_t kv_base = d_slot_ids ? (static_cast<size_t>(d_slot_ids[m]) * kv_slot_stride) : 0ULL;
    const int q_pos    = d_slot_ids ? d_pos_ptr[m] : ((d_pos_ptr ? d_pos_ptr[0] : prev_len) + m);
    const int eff_topk = d_topk_ptr ? (d_slot_ids ? d_topk_ptr[m] : d_topk_ptr[0]) : topk;
    const bool use_sp  = (sparse_ids != nullptr) && (eff_topk > 0);
    const int sp_stride = d_slot_ids ? kIdxCandidateTopK : eff_topk;
    int k_start = 0, k_end = 0;
    if (use_sp) {
        k_start = 0;
        k_end   = eff_topk;
    } else {
        k_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
        k_end   = q_pos + 1;
    }
    const int total_k = k_end - k_start;
    // Fixed-stride split boundaries (independent of M!) so M=1 AR, DFly2.1 verify, and B=2..8 batch are 0-ULP bit-exact!
    const int chunk = (total_k <= 512) ? 32 : ((total_k <= 2048) ? 128 : ((total_k + num_splits - 1) / num_splits));
    const int s0 = k_start + split * chunk;
    const int s1 = min(k_end, s0 + chunk);
    float* out_s = split_acc + ((static_cast<size_t>(m) * H + h) * num_splits + split) * 514;
    if (s0 >= s1) {
        if (tid == 0) {
            out_s[512] = -INFINITY;
            out_s[513] = 0.0f;
        }
        return;
    }

    // Load Q_abs[m, h, 512] (1 BF16x2 per thread!) and Q_pe[m, h, 64]
    const __nv_bfloat162* qa2 = reinterpret_cast<const __nv_bfloat162*>(q_abs + (static_cast<size_t>(m) * H + h) * 512);
    const __nv_bfloat16*  qp_ptr = q_pe + (static_cast<size_t>(m) * H + h) * 64;
    const float2 qf = __bfloat1622float2(qa2[tid]);
    const float q0 = qf.x, q1 = qf.y;
    float qp_val = (tid < 64) ? __bfloat162float(qp_ptr[tid]) : 0.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int ping = 0;
    for (int ki = s0; ki < s1; ++ki) {
        int slot;
        if (use_sp) {
            int32_t raw = sparse_ids[static_cast<size_t>(m) * sp_stride + ki];
            if (raw < 0) continue;
            slot = raw;
        } else {
            slot = (ring_cap > 0) ? (ki % ring_cap) : ki;
        }

        const size_t kv_row = kv_base + static_cast<size_t>(slot);
        const __nv_bfloat162* kv2 = reinterpret_cast<const __nv_bfloat162*>(c_kv_cache + kv_row * 512);
        const float2 kf = __bfloat1622float2(kv2[tid]);
        const float k0 = kf.x, k1 = kf.y;
        float dot = fmaf(q0, k0, q1 * k1);
        if (tid < 64) {
            float kp = __bfloat162float(k_pe_cache[kv_row * 64 + tid]);
            dot = fmaf(qp_val, kp, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) sm_red[ping][warp] = dot;
        __syncthreads();
        const float score = (sm_red[ping][0] + sm_red[ping][1] + sm_red[ping][2] + sm_red[ping][3] +
                             sm_red[ping][4] + sm_red[ping][5] + sm_red[ping][6] + sm_red[ping][7]) * scale;
        ping ^= 1;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        acc0 = fmaf(acc0, alpha, p * k0);
        acc1 = fmaf(acc1, alpha, p * k1);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    }

    out_s[tid * 2]     = acc0;
    out_s[tid * 2 + 1] = acc1;
    if (tid == 0) {
        out_s[512] = m_max;
        out_s[513] = l_sum;
    }
}

__global__ __launch_bounds__(256)
void k_mla_splitk_merge(
    const float*         __restrict__ split_acc, // [M, H, num_splits, 514]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    __nv_bfloat16*       __restrict__ out_lat,   // [M, H, 512]
    int M, int H, int num_splits)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= H || m >= M) return;

    const float* base = split_acc + (static_cast<size_t>(m) * H + h) * num_splits * 514;

    // Include learnable sink directly as virtual key with logit = sink[h], weight = 1, value = 0!
    float m_max = __bfloat162float(sinks[h]);
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, base[s * 514 + 512]);
    }

    float l_tot = expf(__bfloat162float(sinks[h]) - m_max);
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = base[s * 514 + 512];
        float ls = base[s * 514 + 513];
        if (ls > 0.0f) {
            float w = expf(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            a0 = fmaf(base[s * 514 + tid * 2],     w, a0);
            a1 = fmaf(base[s * 514 + tid * 2 + 1], w, a1);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __nv_bfloat16* dst = out_lat + (static_cast<size_t>(m) * H + h) * 512;
    dst[tid * 2]     = __float2bfloat16_rn(a0 * inv_l);
    dst[tid * 2 + 1] = __float2bfloat16_rn(a1 * inv_l);
}

// ============================================================================
// Part B: Blackwell BF16 Tensor Core Absorbed FlashMLA Prefill (M > 16)
//   - Dense/SWA: Head-swizzled (blockIdx.x=h, blockIdx.y=m0) for 100% L2 KV sharing!
//                BQ=32 (2x less KV reads!), BK=16, cp.async.cg.16 double-buffered (84 KiB SMEM)!
//   - Sparse DSA: 16 heads in M-dim, BK=16, cp.async.cg.16 double-buffered (65 KiB SMEM)!
// ============================================================================

inline constexpr size_t kDenseMlaSmemBytes  = 85504ULL;

__global__ __launch_bounds__(256, 1)
void k_mla_prefill_dense_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int prev_len, int window, int ring_cap, float scale)
{
    const int h    = blockIdx.x;
    const int m0   = blockIdx.y * 32;
    if (h >= H || m0 >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7 -> dims [wid*64 .. wid*64+63]
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int q_pos_min = prev_len + m0;
    const int q_pos_max = prev_len + min(M - 1, m0 + 31);
    const int k_begin   = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int k_end     = q_pos_max + 1;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16 (*sm_qa)[520]    = reinterpret_cast<__nv_bfloat16 (*)[520]>(smem_raw);          // [32][520] = 33280B
    __nv_bfloat16 (*sm_qp)[72]     = reinterpret_cast<__nv_bfloat16 (*)[72]>(smem_raw + 33280);   // [32][72]  = 4608B
    __nv_bfloat16 (*sm_kv)[16][520]= reinterpret_cast<__nv_bfloat16 (*)[16][520]>(smem_raw + 37888); // [2][16][520] = 33280B
    __nv_bfloat16 (*sm_kp)[16][72] = reinterpret_cast<__nv_bfloat16 (*)[16][72]>(smem_raw + 71168);  // [2][16][72]  = 4608B
    float         (*sm_s)[16][17]  = reinterpret_cast<float (*)[16][17]>(smem_raw + 75776);       // [8][16][17] = 8704B
    __nv_bfloat16 (*sm_p)[16][16]  = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(smem_raw + 84480);  // [2][16][16] = 1024B

    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_alpha[32];

    // 1. Load Q_abs[h, m0..m0+31, 512] & Q_pe[h, m0..m0+31, 64] ONCE into SMEM!
    for (int i = tid; i < 32 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        int rm = m0 + r;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (rm < M)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(h) * M + rm) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < 32 * 8; i += 256) {
        int r  = i >> 3;
        int c8 = i & 7;
        int rm = m0 + r;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (rm < M)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(h) * M + rm) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
        sm_m[tid] = __bfloat162float(sinks[h]);
        sm_l[tid] = 1.0f;
    }

    auto issue_kv = [&](int kt, int st) {
        const int kn = min(16, k_end - kt);
        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            bool v = (j < kn);
            int pos  = kt + j;
            int slot = v ? ((ring_cap > 0) ? (pos % ring_cap) : pos) : 0;
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_kv[st][j][0])[c8],
                           &reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(slot) * 64 + c8], v);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            bool v = (j < kn);
            int pos  = kt + j;
            int slot = v ? ((ring_cap > 0) ? (pos % ring_cap) : pos) : 0;
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_kp[st][j][0])[c8],
                           &reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(slot) * 8 + c8], v);
        }
        cp_async_commit();
    };

    const int n_tiles = (k_end - k_begin + 15) / 16;
    if (n_tiles > 0) {
        issue_kv(k_begin, 0);
        cp_async_wait<0>();
    }
    __syncthreads();

    // Per-warp O[2][16, 64] accumulators (64 floats -> 0 spills under launch_bounds(256, 1)!)
    float o0[2][8] = {{0}}, o1[2][8] = {{0}}, o2[2][8] = {{0}}, o3[2][8] = {{0}};
    const int d_base = wid * 64;
    const bool has_q1 = (m0 + 16 < M);
    const int n_qgrp = has_q1 ? 2 : 1;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kt  = k_begin + tile * 16;
        const int kn  = min(16, k_end - kt);
        const int cur = tile & 1;
        if (tile + 1 < n_tiles) {
            issue_kv(kt + 16, cur ^ 1);
        }

        // Process q0 (rows 0..15) and q1 (rows 16..31) reusing the SAME sm_kv[cur] & sm_kp[cur]!
        #pragma unroll
        for (int qg = 0; qg < 2; ++qg) {
            if (qg >= n_qgrp) break;
            const int qoff = qg * 16;

            // Stage 1: Q_slice[16, 64] @ K_slice[16, 64]^T on BF16 Tensor Cores
            float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
            const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_qa[qoff + g][d_base]);
            const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_qa[qoff + g + 8][d_base]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_kv[cur][nt * 8 + g][d_base]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 8;
                    mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                      qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                      kb[ko + t], kb[ko + 4 + t]);
                }
            }
            if (wid == 0) {
                const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sm_qp[qoff + g][0]);
                const uint32_t* qp8 = reinterpret_cast<const uint32_t*>(&sm_qp[qoff + g + 8][0]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kp[cur][nt * 8 + g][0]);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int ko = ks * 8;
                        mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                          qp0[ko + t], qp8[ko + t], qp0[ko + 4 + t], qp8[ko + 4 + t],
                                          kp[ko + t], kp[ko + 4 + t]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sm_s[wid][g][nt * 8 + t * 2]         = s0[nt];
                sm_s[wid][g][nt * 8 + t * 2 + 1]     = s1[nt];
                sm_s[wid][g + 8][nt * 8 + t * 2]     = s2[nt];
                sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
            }
            __syncthreads();

            // Stage 2: Parallel 16x16 Online Softmax
            {
                const int r = tid >> 4;
                const int c = tid & 15;
                const int rm = m0 + qoff + r;
                const int q_pos = prev_len + rm;
                const int my_k_min = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
                const int k_pos = kt + c;
                float val = -INFINITY;
                if (rm < M && c < kn && k_pos >= my_k_min && k_pos <= q_pos) {
                    float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                                sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                    val = sum * scale;
                }
                float rmax = val;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

                float m_old = sm_m[qoff + r];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
                float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
                float psum = p;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

                sm_p[qg][r][c] = __float2bfloat16_rn(p);
                if (c == 0) {
                    sm_m[qoff + r] = m_new;
                    sm_l[qoff + r] = fmaf(sm_l[qoff + r], alpha, psum);
                    sm_alpha[qoff + r] = alpha;
                }
            }
            __syncthreads();

            // Stage 3: O = alpha * O + P[16, 16] @ V_slice[16, 64]
            const float a_r0 = sm_alpha[qoff + g];
            const float a_r8 = sm_alpha[qoff + g + 8];
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_p[qg][g][0]);
            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&sm_p[qg][g + 8][0]);
            const uint32_t pa0 = p0[t], pa1 = p8[t], pa2 = p0[4 + t], pa3 = p8[4 + t];
            const int k0 = t * 2;
            const int k8 = 8 + t * 2;

            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                o0[qg][dn] *= a_r0; o1[qg][dn] *= a_r0;
                o2[qg][dn] *= a_r8; o3[qg][dn] *= a_r8;
                const int col = d_base + dn * 8 + g;
                const uint32_t vb0 = pack2_bf16(sm_kv[cur][k0][col], sm_kv[cur][k0 + 1][col]);
                const uint32_t vb1 = pack2_bf16(sm_kv[cur][k8][col], sm_kv[cur][k8 + 1][col]);
                mma_bf16_m16n8k16(o0[qg][dn], o1[qg][dn], o2[qg][dn], o3[qg][dn], pa0, pa1, pa2, pa3, vb0, vb1);
            }
            if (qg == 0 && n_qgrp == 2) __syncthreads();
        }

        if (tile + 1 < n_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: normalize by l[r] and store BF16 directly to native [H, M, 512]!
    #pragma unroll
    for (int qg = 0; qg < 2; ++qg) {
        if (qg >= n_qgrp) break;
        const int qoff = qg * 16;
        const float inv0 = 1.0f / sm_l[qoff + g];
        const float inv8 = 1.0f / sm_l[qoff + g + 8];
        const int rm0 = m0 + qoff + g;
        const int rm8 = m0 + qoff + g + 8;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const int col0 = d_base + dn * 8 + t * 2;
            if (rm0 < M) {
                __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(h) * M + rm0) * 512 + col0;
                dst0[0] = __float2bfloat16_rn(o0[qg][dn] * inv0);
                dst0[1] = __float2bfloat16_rn(o1[qg][dn] * inv0);
            }
            if (rm8 < M) {
                __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(h) * M + rm8) * 512 + col0;
                dst8[0] = __float2bfloat16_rn(o2[qg][dn] * inv8);
                dst8[1] = __float2bfloat16_rn(o3[qg][dn] * inv8);
            }
        }
    }
}

// Blackwell BF16 TC Sparse DSA Prefill FlashMLA specialized for H <= 8 (TP=4 DSA!):
// Transposed K[16,64]@Q[8,64]^T & V^T[64,16]@P[8,16]^T -> 100% full m16n8k16 TC utilization (2x fewer MMAs!),
// 32.8 KiB static SMEM (3 CTAs/SM = 3x gather latency hiding!), instant skip of -1 tiles, 0 spills!
__global__ __launch_bounds__(256, 2)
void k_mla_prefill_sparse_h8_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int topk, float scale)
{
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sm_qa[8][520];   // 8.32 KiB
    __shared__ __nv_bfloat16 sm_qp[8][72];    // 1.15 KiB
    __shared__ __nv_bfloat16 sm_kv[16][520];  // 16.64 KiB
    __shared__ __nv_bfloat16 sm_kp[16][72];   // 2.30 KiB
    __shared__ float         sm_s[8][8][17];  // 4.35 KiB
    __shared__ __nv_bfloat16 sm_p[8][16];
    __shared__ float         sm_m[8];
    __shared__ float         sm_l[8];
    __shared__ float         sm_alpha[8];
    __shared__ int32_t       sm_slot[16];

    for (int i = tid; i < 8 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (r < H)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(r) * M + m) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64) {
        int r  = tid >> 3;
        int c8 = tid & 7;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (r < H)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(r) * M + m) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 8) {
        sm_m[tid] = (tid < H) ? __bfloat162float(sinks[tid]) : 0.0f;
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o0[4] = {0}, o1[4] = {0}, o2[4] = {0}, o3[4] = {0};
    const int d_base = wid * 64;
    const int32_t* srow = sparse_ids + static_cast<size_t>(m) * topk;

    for (int kt = 0; kt < topk; kt += 16) {
        const int kn = min(16, topk - kt);
        if (tid < 16) sm_slot[tid] = (tid < kn) ? __ldg(&srow[kt + tid]) : -1;
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (sm_slot[j] >= 0) any_valid = true;
        if (!any_valid) { __syncthreads(); continue; } // the next tile overwrites sm_slot: wait until every thread has read it

        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(sl) * 64 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(sl) * 8 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Stage 1: K[16, 64] @ Q[8, 64]^T -> 100% dense m16n8k16 (4 MMAs total, ZERO wasted rows!)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const uint32_t* kv0 = reinterpret_cast<const uint32_t*>(&sm_kv[g][d_base]);
        const uint32_t* kv8 = reinterpret_cast<const uint32_t*>(&sm_kv[g + 8][d_base]);
        const uint32_t* qb  = reinterpret_cast<const uint32_t*>(&sm_qa[g][d_base]);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 8;
            mma_bf16_m16n8k16(s0, s1, s2, s3,
                              kv0[ko + t], kv8[ko + t], kv0[ko + 4 + t], kv8[ko + 4 + t],
                              qb[ko + t], qb[ko + 4 + t]);
        }
        if (wid == 0) {
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&sm_kp[g][0]);
            const uint32_t* kp8 = reinterpret_cast<const uint32_t*>(&sm_kp[g + 8][0]);
            const uint32_t* qpb = reinterpret_cast<const uint32_t*>(&sm_qp[g][0]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(s0, s1, s2, s3,
                                  kp0[ko + t], kp8[ko + t], kp0[ko + 4 + t], kp8[ko + 4 + t],
                                  qpb[ko + t], qpb[ko + 4 + t]);
            }
        }
        sm_s[wid][t * 2][g]         = s0;
        sm_s[wid][t * 2 + 1][g]     = s1;
        sm_s[wid][t * 2][g + 8]     = s2;
        sm_s[wid][t * 2 + 1][g + 8] = s3;
        __syncthreads();

        // Stage 2: Parallel 8 x 16 Online Softmax (threads 0..127)
        if (tid < 128) {
            const int r = tid >> 4; // 0..7 (head)
            const int c = tid & 15; // 0..15 (key)
            float val = -INFINITY;
            if (r < H && sm_slot[c] >= 0) {
                float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                            sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                val = sum * scale;
            }
            float rmax = val;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

            float m_old = sm_m[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
            float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
            float psum = p;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

            sm_p[r][c] = __float2bfloat16_rn(p);
            if (c == 0) {
                sm_m[r] = m_new;
                sm_l[r] = fmaf(sm_l[r], alpha, psum);
                sm_alpha[r] = alpha;
            }
        }
        __syncthreads();

        // Stage 3: V^T[64 dims, 16 keys] @ P[8 heads, 16 keys]^T -> 4 dense m16n8k16 MMAs!
        const float a_even = sm_alpha[t * 2];
        const float a_odd  = sm_alpha[t * 2 + 1];
        const uint32_t* p_row = reinterpret_cast<const uint32_t*>(&sm_p[g][0]);
        const uint32_t pb0 = p_row[t];
        const uint32_t pb1 = p_row[4 + t];
        const int k0 = t * 2;
        const int k8 = 8 + t * 2;

        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            o0[dn] *= a_even; o1[dn] *= a_odd;
            o2[dn] *= a_even; o3[dn] *= a_odd;
            const int d0_col = d_base + dn * 16 + g;
            const int d8_col = d0_col + 8;
            const uint32_t va0 = pack2_bf16(sm_kv[k0][d0_col], sm_kv[k0 + 1][d0_col]);
            const uint32_t va1 = pack2_bf16(sm_kv[k0][d8_col], sm_kv[k0 + 1][d8_col]);
            const uint32_t va2 = pack2_bf16(sm_kv[k8][d0_col], sm_kv[k8 + 1][d0_col]);
            const uint32_t va3 = pack2_bf16(sm_kv[k8][d8_col], sm_kv[k8 + 1][d8_col]);
            mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    const int h_even = t * 2;
    const int h_odd  = t * 2 + 1;
    const float inv_e = (h_even < H) ? (1.0f / sm_l[h_even]) : 0.0f;
    const float inv_o = (h_odd  < H) ? (1.0f / sm_l[h_odd])  : 0.0f;
    #pragma unroll
    for (int dn = 0; dn < 4; ++dn) {
        const int d0_col = d_base + dn * 16 + g;
        const int d8_col = d0_col + 8;
        if (h_even < H) {
            __nv_bfloat16* dst = out_lat + (static_cast<size_t>(h_even) * M + m) * 512;
            dst[d0_col] = __float2bfloat16_rn(o0[dn] * inv_e);
            dst[d8_col] = __float2bfloat16_rn(o2[dn] * inv_e);
        }
        if (h_odd < H) {
            __nv_bfloat16* dst = out_lat + (static_cast<size_t>(h_odd) * M + m) * 512;
            dst[d0_col] = __float2bfloat16_rn(o1[dn] * inv_o);
            dst[d8_col] = __float2bfloat16_rn(o3[dn] * inv_o);
        }
    }
}

// Blackwell BF16 TC Sparse DSA Prefill FlashMLA for H > 8 (TP=2 H=16, TP=1 H=32):
// 45 KiB static SMEM (2 CTAs/SM = 2x gather latency hiding!) + instant skip of -1 tiles!
__global__ __launch_bounds__(256, 2)
void k_mla_prefill_sparse_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int topk, float scale)
{
    const int m    = blockIdx.x;
    const int h0   = blockIdx.y * 16;
    if (m >= M || h0 >= H) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sm_qa[16][520];
    __shared__ __nv_bfloat16 sm_qp[16][72];
    __shared__ __nv_bfloat16 sm_kv[16][520];
    __shared__ __nv_bfloat16 sm_kp[16][72];
    __shared__ float         sm_s[8][16][17];
    __shared__ __nv_bfloat16 sm_p[16][16];
    __shared__ float         sm_m[16];
    __shared__ float         sm_l[16];
    __shared__ float         sm_alpha[16];
    __shared__ int32_t       sm_slot[16];

    for (int i = tid; i < 16 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        int hh = h0 + r;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (hh < H)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(hh) * M + m) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 128) {
        int r  = tid >> 3;
        int c8 = tid & 7;
        int hh = h0 + r;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (hh < H)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(hh) * M + m) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        int hh = h0 + tid;
        sm_m[tid] = (hh < H) ? __bfloat162float(sinks[hh]) : 0.0f;
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int d_base = wid * 64;
    const int32_t* srow = sparse_ids + static_cast<size_t>(m) * topk;

    for (int kt = 0; kt < topk; kt += 16) {
        const int kn = min(16, topk - kt);
        if (tid < 16) sm_slot[tid] = (tid < kn) ? __ldg(&srow[kt + tid]) : -1;
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (sm_slot[j] >= 0) any_valid = true;
        if (!any_valid) { __syncthreads(); continue; } // the next tile overwrites sm_slot: wait until every thread has read it

        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(sl) * 64 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(sl) * 8 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_qa[g][d_base]);
        const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_qa[g + 8][d_base]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_kv[nt * 8 + g][d_base]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                  qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                  kb[ko + t], kb[ko + 4 + t]);
            }
        }
        if (wid == 0) {
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sm_qp[g][0]);
            const uint32_t* qp8 = reinterpret_cast<const uint32_t*>(&sm_qp[g + 8][0]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kp[nt * 8 + g][0]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 8;
                    mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                      qp0[ko + t], qp8[ko + t], qp0[ko + 4 + t], qp8[ko + 4 + t],
                                      kp[ko + t], kp[ko + 4 + t]);
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sm_s[wid][g][nt * 8 + t * 2]         = s0[nt];
            sm_s[wid][g][nt * 8 + t * 2 + 1]     = s1[nt];
            sm_s[wid][g + 8][nt * 8 + t * 2]     = s2[nt];
            sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
        }
        __syncthreads();

        {
            const int r = tid >> 4;
            const int c = tid & 15;
            const int hh = h0 + r;
            float val = -INFINITY;
            if (hh < H && sm_slot[c] >= 0) {
                float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                            sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                val = sum * scale;
            }
            float rmax = val;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

            float m_old = sm_m[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
            float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
            float psum = p;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

            sm_p[r][c] = __float2bfloat16_rn(p);
            if (c == 0) {
                sm_m[r] = m_new;
                sm_l[r] = fmaf(sm_l[r], alpha, psum);
                sm_alpha[r] = alpha;
            }
        }
        __syncthreads();

        const float a_r0 = sm_alpha[g];
        const float a_r8 = sm_alpha[g + 8];
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_p[g][0]);
        const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&sm_p[g + 8][0]);
        const uint32_t pa0 = p0[t], pa1 = p8[t], pa2 = p0[4 + t], pa3 = p8[4 + t];
        const int k0 = t * 2;
        const int k8 = 8 + t * 2;

        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
            const int col = d_base + dn * 8 + g;
            const uint32_t vb0 = pack2_bf16(sm_kv[k0][col], sm_kv[k0 + 1][col]);
            const uint32_t vb1 = pack2_bf16(sm_kv[k8][col], sm_kv[k8 + 1][col]);
            mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / sm_l[g];
    const float inv8 = 1.0f / sm_l[g + 8];
    const int hh0 = h0 + g;
    const int hh8 = h0 + g + 8;
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int col0 = d_base + dn * 8 + t * 2;
        if (hh0 < H) {
            __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(hh0) * M + m) * 512 + col0;
            dst0[0] = __float2bfloat16_rn(o0[dn] * inv0);
            dst0[1] = __float2bfloat16_rn(o1[dn] * inv0);
        }
        if (hh8 < H) {
            __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(hh8) * M + m) * 512 + col0;
            dst8[0] = __float2bfloat16_rn(o2[dn] * inv8);
            dst8[1] = __float2bfloat16_rn(o3[dn] * inv8);
        }
    }
}

// ============================================================================
// Part C: Wave 6C Blackwell FP8 E4M3 m16n8k32 Absorbed FlashMLA Prefill (2.5x Faster!)
//   - Dual-scale E4M3 KV (isolates k_pe outliers from c_kv/V -> lossless NLL!)
//   - Dense/SWA: BM=32, BN=32, head-swizzled, exact learnable sinks[h]
//   - Sparse DSA: 16H/CTA, BN=32, 2-stage cp.async.cg.16 double-buffered, exact sinks[h]
// ============================================================================

__global__ __launch_bounds__(256, 4)
void k_quant_kv_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ c_kv_cache,
    const __nv_bfloat16* __restrict__ k_pe_cache,
    uint8_t*             __restrict__ kv_f8,
    float2*              __restrict__ kv_sc,
    int n_rows, int start_pos, int ring_cap)
{
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const int pos  = start_pos + row;
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;

    const uint4* kv4 = reinterpret_cast<const uint4*>(c_kv_cache + static_cast<size_t>(slot) * 512);
    const uint4 v0 = __ldg(kv4 + lane);
    const uint4 v1 = __ldg(kv4 + 32 + lane);
    auto u4_max = [](uint4 v) -> float {
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float m = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        return m;
    };
    const float nmx  = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
    const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f);
    const float ninv = 1.0f / nsc;

    uint32_t* dst32 = reinterpret_cast<uint32_t*>(kv_f8 + static_cast<size_t>(row) * 576);
    auto q8 = [&](uint4 v, int c8) {
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        dst32[c8 * 2 + 0] = pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv);
        dst32[c8 * 2 + 1] = pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv);
    };
    q8(v0, lane);
    q8(v1, 32 + lane);

    const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(k_pe_cache + static_cast<size_t>(slot) * 64) + lane));
    const float rmx  = warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
    const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f);
    const float rinv = 1.0f / rsc;
    uint32_t rp = pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
    reinterpret_cast<uint16_t*>(kv_f8 + static_cast<size_t>(row) * 576 + 512)[lane] = static_cast<uint16_t>(rp & 0xFFFFu);
    if (lane == 0) kv_sc[row] = make_float2(nsc, rsc);
}

__global__ __launch_bounds__(256, 4)
void k_quant_packed_kv_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ packed_kv, // [n_rows, 576]
    uint8_t*             __restrict__ kv_f8,
    float2*              __restrict__ kv_sc,
    int n_rows)
{
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const __nv_bfloat16* src = packed_kv + static_cast<size_t>(row) * 576;
    const uint4* kv4 = reinterpret_cast<const uint4*>(src);
    const uint4 v0 = __ldg(kv4 + lane);
    const uint4 v1 = __ldg(kv4 + 32 + lane);
    auto u4_max = [](uint4 v) -> float {
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float m = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        return m;
    };
    const float nmx  = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
    const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f);
    const float ninv = 1.0f / nsc;

    uint32_t* dst32 = reinterpret_cast<uint32_t*>(kv_f8 + static_cast<size_t>(row) * 576);
    auto q8 = [&](uint4 v, int c8) {
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        dst32[c8 * 2 + 0] = pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv);
        dst32[c8 * 2 + 1] = pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv);
    };
    q8(v0, lane);
    q8(v1, 32 + lane);

    const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src + 512) + lane));
    const float rmx  = warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
    const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f);
    const float rinv = 1.0f / rsc;
    uint32_t rp = pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
    reinterpret_cast<uint16_t*>(kv_f8 + static_cast<size_t>(row) * 576 + 512)[lane] = static_cast<uint16_t>(rp & 0xFFFFu);
    if (lane == 0) kv_sc[row] = make_float2(nsc, rsc);
}

inline constexpr size_t kDenseFp8MlaSmemBytes     = 62464ULL;
inline constexpr size_t kSparseFp8MlaSmemBytes    = 68224ULL;
inline constexpr size_t kSparseFp8H32MlaSmemBytes = 47232ULL;

// Dense/SWA Blackwell FP8 m16n8k32 FlashMLA (BM=32, BN=32, head-swizzled, exact sinks[h], 0 spills!)
__global__ __launch_bounds__(256, 1)
void k_mla_prefill_dense_fp8_tc(
    const __nv_bfloat16* __restrict__ q_abs,   // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,    // [H, M, 64]
    const uint8_t*       __restrict__ kv_f8,   // [kv_rows, 576] E4M3
    const float2*        __restrict__ kv_sc,   // [kv_rows]
    const __nv_bfloat16* __restrict__ sinks,   // [H]
    __nv_bfloat16*       __restrict__ out_lat, // [H, M, 512]
    int M, int H, int prev_len, int kv_rows, int window, float scale)
{
    const int h  = blockIdx.x;
    const int m0 = blockIdx.y * 32;
    if (h >= H || m0 >= M) return;
    const int bm_cur = min(32, M - m0);

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int m_wid = wid >> 2;   // 0..1 (16 queries/half)
    const int v_wid = wid & 3;    // 0..3 (8 KV cols / 128 V-dims)
    const int lane  = tid & 31;
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    constexpr int kFp8Stride = 576;
    constexpr int kVtStride  = 36;
    extern __shared__ uint8_t smem_raw[];
    uint8_t*  s_q      = smem_raw;                                      // [32][576] = 18,432 B
    uint8_t*  s_kv     = s_q + 32 * kFp8Stride;                         // [32][576] = 18,432 B
    uint8_t*  s_vt     = s_kv + 32 * kFp8Stride;                        // [512][36] = 18,432 B
    float*    s_scores = reinterpret_cast<float*>(s_vt + 512 * kVtStride); // [32][32] = 4,096 B
    uint8_t*  s_p_fp8  = reinterpret_cast<uint8_t*>(s_scores + 32 * 32);   // [32][32] = 1,024 B
    float*    s_q_sc_n = reinterpret_cast<float*>(s_p_fp8 + 32 * 32);      // [32]
    float*    s_q_sc_r = s_q_sc_n + 32;                                    // [32]
    float*    s_k_sc_n = s_q_sc_r + 32;                                    // [32]
    float*    s_k_sc_r = s_k_sc_n + 32;                                    // [32]
    float*    s_p_sc   = s_k_sc_r + 32;                                    // [32]
    float*    s_alpha  = s_p_sc + 32;                                      // [32]
    float*    s_mmax   = s_alpha + 32;                                     // [32]
    float*    s_lsum   = s_mmax + 32;                                      // [32]

    constexpr float kLog2E = 1.44269504088896340736f;
    if (tid < 32) {
        s_mmax[tid] = __bfloat162float(sinks[h]) * kLog2E;
        s_lsum[tid] = 1.0f;
    }

    // 1. Load & dual-scale quantize Q[h, m0..m0+31, 576] -> s_q[32][576] E4M3
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int qr = wid * 4 + rr;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_q + qr * kFp8Stride);
        if (qr < bm_cur) {
            const size_t hm = static_cast<size_t>(h) * M + (m0 + qr);
            const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + hm * 512);
            const uint4* qp4 = reinterpret_cast<const uint4*>(q_pe  + hm * 64);
            const uint4 v0 = __ldg(qa4 + lane);
            const uint4 v1 = __ldg(qa4 + lane + 32);
            const uint4 v2 = (lane < 8) ? __ldg(qp4 + lane) : make_uint4(0u, 0u, 0u, 0u);
            auto u4_max = [](uint4 v) -> float {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float m = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                return m;
            };
            const float amax_n = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
            const float amax_r = warp_max((lane < 8) ? u4_max(v2) : 0.0f);
            const float sc_n   = fmaxf(amax_n, 1e-6f) * (1.0f / 448.0f);
            const float sc_r   = fmaxf(amax_r, 1e-6f) * (1.0f / 448.0f);
            const float inv_n  = 1.0f / sc_n;
            const float inv_r  = 1.0f / sc_r;
            if (lane == 0) { s_q_sc_n[qr] = sc_n * scale * kLog2E; s_q_sc_r[qr] = sc_r * scale * kLog2E; }
            auto q8 = [&](uint4 v, int c8, float inv_s) {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                dst32[c8 * 2 + 0] = pack_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
                dst32[c8 * 2 + 1] = pack_e4m3x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
            };
            q8(v0, lane, inv_n);
            q8(v1, lane + 32, inv_n);
            if (lane < 8) q8(v2, 64 + lane, inv_r);
        } else {
            if (lane == 0) { s_q_sc_n[qr] = 0.0f; s_q_sc_r[qr] = 0.0f; }
            dst32[lane * 2 + 0] = 0u; dst32[lane * 2 + 1] = 0u;
            dst32[(lane + 32) * 2 + 0] = 0u; dst32[(lane + 32) * 2 + 1] = 0u;
            if (lane < 8) { dst32[(64 + lane) * 2 + 0] = 0u; dst32[(64 + lane) * 2 + 1] = 0u; }
        }
    }
    __syncthreads();

    const int q_pos_min = prev_len + m0;
    const int q_pos_max = prev_len + m0 + bm_cur - 1;
    const int k_begin   = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int k_end     = min(kv_rows, q_pos_max + 1);

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    const int q_base = m_wid * 16;
    const int v_base = v_wid * 128;

    for (int kb = k_begin; kb < k_end; kb += 32) {
        const int bn_cur = min(32, k_end - kb);
        // Load pre-quantized E4M3 KV[32, 576] (32 * 36 = 1152 uint4 -> coalesced!) + scales
        for (int i = tid; i < 32 * 36; i += 256) {
            const int r   = i / 36;
            const int c16 = i - r * 36;
            reinterpret_cast<uint4*>(s_kv + r * kFp8Stride)[c16] = (r < bn_cur)
                ? __ldg(reinterpret_cast<const uint4*>(kv_f8 + static_cast<size_t>(kb + r) * kFp8Stride) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            float2 sc = (tid < bn_cur) ? __ldg(&kv_sc[kb + tid]) : make_float2(0.0f, 0.0f);
            s_k_sc_n[tid] = sc.x;
            s_k_sc_r[tid] = sc.y;
        }
        __syncthreads();

        // Fast 4x4-byte SMEM transpose s_kv[32, 512] -> s_vt[512, 36]
        {
            const int d4_idx = tid & 127;
            const int r_base = (tid >> 7) * 16;
            const int d0     = d4_idx * 4;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const int r0 = r_base + rg * 4;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 0) * kFp8Stride + d0);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 1) * kFp8Stride + d0);
                const uint32_t w2 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 2) * kFp8Stride + d0);
                const uint32_t w3 = *reinterpret_cast<const uint32_t*>(s_kv + (r0 + 3) * kFp8Stride + d0);
                const uint32_t t01_lo = __byte_perm(w0, w1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(w2, w3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(w0, w1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(w2, w3, 0x7362u);
                *reinterpret_cast<uint32_t*>(s_vt + (d0 + 0) * kVtStride + r0) = __byte_perm(t01_lo, t23_lo, 0x5410u);
                *reinterpret_cast<uint32_t*>(s_vt + (d0 + 1) * kVtStride + r0) = __byte_perm(t01_lo, t23_lo, 0x7632u);
                *reinterpret_cast<uint32_t*>(s_vt + (d0 + 2) * kVtStride + r0) = __byte_perm(t01_hi, t23_hi, 0x5410u);
                *reinterpret_cast<uint32_t*>(s_vt + (d0 + 3) * kVtStride + r0) = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }

        // Phase A: S[32, 32] = Q @ K^T via 18 FP8 m16n8k32 MMAs!
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const uint8_t* q_r0  = s_q  + (q_base + g) * kFp8Stride;
        const uint8_t* q_r8  = s_q  + (q_base + g + 8) * kFp8Stride;
        const uint8_t* k_row = s_kv + (v_wid * 8 + g) * kFp8Stride;
        #pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
            const int ko = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0  + ko +      t * 4);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8  + ko +      t * 4);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0  + ko + 16 + t * 4);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8  + ko + 16 + t * 4);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko +      t * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 16 + t * 4);
            mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (int ks = 16; ks < 18; ++ks) {
            const int ko = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0  + ko +      t * 4);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8  + ko +      t * 4);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0  + ko + 16 + t * 4);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8  + ko + 16 + t * 4);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko +      t * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 16 + t * 4);
            mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
        }
#endif
        const int col0 = v_wid * 8 + t * 2;
        const int col1 = col0 + 1;
        const int kpos0 = kb + col0;
        const int kpos1 = kb + col1;
        const int qr0 = q_base + g;
        const int qr8 = q_base + g + 8;
        const int qp0 = (qr0 < bm_cur) ? (prev_len + m0 + qr0) : -1;
        const int qp8 = (qr8 < bm_cur) ? (prev_len + m0 + qr8) : -1;
        const float qsn0 = s_q_sc_n[qr0], qsr0 = s_q_sc_r[qr0];
        const float qsn8 = s_q_sc_n[qr8], qsr8 = s_q_sc_r[qr8];
        const float ksn0 = s_k_sc_n[col0], ksr0 = s_k_sc_r[col0];
        const float ksn1 = s_k_sc_n[col1], ksr1 = s_k_sc_r[col1];
        auto valid_qk = [&](int qp, int kp, int col) {
            if (qp < 0 || col >= bn_cur || kp > qp) return false;
            if (window > 0 && kp < qp - (window - 1)) return false;
            return true;
        };
        s_scores[qr0 * 32 + col0] = valid_qk(qp0, kpos0, col0) ? fmaf(sd0, qsn0 * ksn0, rd0 * qsr0 * ksr0) : -1e38f;
        s_scores[qr0 * 32 + col1] = valid_qk(qp0, kpos1, col1) ? fmaf(sd1, qsn0 * ksn1, rd1 * qsr0 * ksr1) : -1e38f;
        s_scores[qr8 * 32 + col0] = valid_qk(qp8, kpos0, col0) ? fmaf(sd2, qsn8 * ksn0, rd2 * qsr8 * ksr0) : -1e38f;
        s_scores[qr8 * 32 + col1] = valid_qk(qp8, kpos1, col1) ? fmaf(sd3, qsn8 * ksn1, rd3 * qsr8 * ksr1) : -1e38f;
        __syncthreads();

        // Phase B: Exact FP32 Online Softmax + P_scaled -> E4M3
        #pragma unroll
        for (int rq = 0; rq < 4; ++rq) {
            const int qr = wid * 4 + rq;
            const float sc = s_scores[qr * 32 + lane];
            const float tmax = warp_max(sc);
            const float old_m = s_mmax[qr];
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = exp2f(old_m - new_m);
            const float p = (sc > -1e37f) ? exp2f(sc - new_m) : 0.0f;
            const float tsum = warp_sum(p);
            const float pk = p * s_k_sc_n[lane];
            const float pk_max = fmaxf(warp_max(pk), 1e-12f);
            const float inv_p = __fdividef(448.0f, pk_max);
            s_p_fp8[qr * 32 + lane] = static_cast<uint8_t>(pack_e4m3x4(pk * inv_p, 0.0f, 0.0f, 0.0f) & 0xFFu);
            if (lane == 0) {
                s_alpha[qr] = alpha;
                s_mmax[qr]  = new_m;
                s_lsum[qr]  = s_lsum[qr] * alpha + tsum;
                s_p_sc[qr]  = pk_max * (1.0f / 448.0f);
            }
        }
        __syncthreads();

        // Phase C: O[32, 512] = alpha * O + p_sc * (P_fp8 @ V_fp8) via 16 FP8 m16n8k32 MMAs!
        const float al0 = s_alpha[q_base + g];
        const float al8 = s_alpha[q_base + g + 8];
        const float ps0 = s_p_sc[q_base + g];
        const float ps8 = s_p_sc[q_base + g + 8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g)     * 32 +      t * 4);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g + 8) * 32 +      t * 4);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g)     * 32 + 16 + t * 4);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(s_p_fp8 + (q_base + g + 8) * 32 + 16 + t * 4);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int vd = v_base + nt * 8 + g;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(s_vt + vd * kVtStride +      t * 4);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(s_vt + vd * kVtStride + 16 + t * 4);
            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
            mma_fp8_m16n8k32(pv0, pv1, pv2, pv3, pa0, pa1, pa2, pa3, vb0, vb1);
            o0[nt] = fmaf(pv0, ps0, o0[nt] * al0);
            o1[nt] = fmaf(pv1, ps0, o1[nt] * al0);
            o2[nt] = fmaf(pv2, ps8, o2[nt] * al8);
            o3[nt] = fmaf(pv3, ps8, o3[nt] * al8);
        }
#endif
        __syncthreads();
    }

    const int qr0 = q_base + g;
    const int qr8 = qr0 + 8;
    if (qr0 < bm_cur) {
        const float inv0 = (s_lsum[qr0] > 0.0f) ? (1.0f / s_lsum[qr0]) : 0.0f;
        __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(h) * M + (m0 + qr0)) * 512 + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + t * 2) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
    }
    if (qr8 < bm_cur) {
        const float inv8 = (s_lsum[qr8] > 0.0f) ? (1.0f / s_lsum[qr8]) : 0.0f;
        __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(h) * M + (m0 + qr8)) * 512 + v_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst8 + nt * 8 + t * 2) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
}

// Sparse DSA Blackwell FP8 m16n8k32 FlashMLA (16H/CTA, BN=32, 2-stage cp.async double-buffered, exact sinks[h], 0 spills!)
__global__ __launch_bounds__(256, 1)
void k_mla_prefill_sparse_fp8_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const uint8_t*       __restrict__ kv_f8,     // [kv_rows, 576] E4M3
    const float2*        __restrict__ kv_sc,     // [kv_rows]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int kv_rows, int topk, float scale)
{
    const int m  = blockIdx.x;
    const int h0 = blockIdx.y * 16;
    if (m >= M || h0 >= H) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_tiles = (topk + 31) >> 5;
    if (n_tiles <= 0) return;

    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                       // [16][576]   =  9,216 B
    constexpr size_t kOffKv0  = 16 * 576;                // [32][576]   = 18,432 B
    constexpr size_t kOffKv1  = kOffKv0 + 32 * 576;      // [32][576]   = 18,432 B
    constexpr size_t kOffVt   = kOffKv1 + 32 * 576;      // [512][32]   = 16,384 B
    constexpr size_t kOffSc   = kOffVt  + 512 * 32;      // [2][16][32] =  4,096 B
    constexpr size_t kOffP    = kOffSc  + 2 * 16 * 32 * 4; // [16][32]  =    512 B
    constexpr size_t kOffMeta = kOffP   + 16 * 32;       // 224 f32 (896B) + 64 i32 (256B) = 1,152 B -> 68,224 B!
    #define HSP_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define HSP_V(st)  (reinterpret_cast<int32_t*>(sm + kOffMeta + 896) + (st) * 32)

    if (tid < 16) {
        const int hh = h0 + tid;
        HSP_F(32)[tid] = (hh < H) ? __bfloat162float(sinks[hh]) : 0.0f;
        HSP_F(48)[tid] = 1.0f;
    }

    // Load & dual-scale quantize Q[h0..h0+15, m, 576] -> XOR-swizzled s_q[16][576] E4M3
    #pragma unroll 1
    for (int rr = 0; rr < 2; ++rr) {
        const int hh = wid * 2 + rr;
        const int h  = h0 + hh;
        if (h < H) {
            const size_t hm = static_cast<size_t>(h) * M + m;
            const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + hm * 512);
            const uint4 v0 = __ldg(qa4 + lane);
            const uint4 v1 = __ldg(qa4 + 32 + lane);
            auto u4_max = [](uint4 v) -> float {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float mx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p[j]);
                    mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                return mx;
            };
            const float nmx  = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
            const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
            auto store_q8 = [&](uint4 v, int col8) {
                const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                uint2 pk = make_uint2(pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                                      pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
                *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, col8 >> 1) * 16 + (col8 & 1) * 8) = pk;
            };
            store_q8(v0, lane);
            store_q8(v1, 32 + lane);

            const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_pe + hm * 64) + lane));
            const float rmx  = warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
            const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
            uint32_t rp = pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
            *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
            if (lane == 0) {
                HSP_F(0)[hh]  = nsc * scale;
                HSP_F(16)[hh] = rsc * scale;
            }
        } else {
            *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, lane >> 1) * 16 + (lane & 1) * 8) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, (32 + lane) >> 1) * 16 + ((32 + lane) & 1) * 8) = make_uint2(0u, 0u);
            *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = 0u;
            if (lane == 0) { HSP_F(0)[hh] = 0.0f; HSP_F(16)[hh] = 0.0f; }
        }
    }
    __syncthreads();

    float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
    const int32_t* tk_row = sparse_ids + static_cast<size_t>(m) * topk;
    const int qk_col = wid & 3;
    const int qk_ks  = wid >> 2;
    const int v_base = wid * 64;

    // Deterministic active-tile compaction -> instant skip of all-(-1) padded tiles!
    __shared__ uint32_t s_tile_mask[4];
    __shared__ int32_t  s_active_tiles[128];
    __shared__ int32_t  s_num_active;
    if (tid < 4) s_tile_mask[tid] = 0u;
    __syncthreads();
    for (int ti = wid; ti < n_tiles; ti += 8) {
        const int idx = ti * 32 + lane;
        const int cand = (idx < topk) ? __ldg(tk_row + idx) : -1;
        if (__any_sync(0xFFFFFFFFu, cand >= 0 && cand < kv_rows)) {
            if (lane == 0 && ti < 128) atomicOr(&s_tile_mask[ti >> 5], 1u << (ti & 31));
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cnt = 0;
        for (int w = 0; w < 4; ++w) {
            uint32_t msk = s_tile_mask[w];
            while (msk) {
                int bit = __ffs(static_cast<int>(msk)) - 1;
                s_active_tiles[cnt++] = (w << 5) + bit;
                msk &= (msk - 1u);
            }
        }
        s_num_active = cnt;
    }
    __syncthreads();
    const int n_act = s_num_active;

    auto issue_tile = [&](int tile_idx, int st) {
        const int ib     = tile_idx * 32;
        const int bn_cur = min(32, topk - ib);
        const size_t kv_off = (st == 0) ? kOffKv0 : kOffKv1;
        int32_t* sv  = HSP_V(st);
        float*   ksn = HSP_F(96  + st * 32);
        float*   ksr = HSP_F(160 + st * 32);
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            int sl = -1;
            if (r < bn_cur) {
                int cand = __ldg(tk_row + ib + r);
                if (cand >= 0 && cand < kv_rows) sl = cand;
            }
            if (lane == 0) {
                sv[r] = (sl >= 0) ? 1 : 0;
                float2 sc = (sl >= 0) ? __ldg(&kv_sc[sl]) : make_float2(0.0f, 0.0f);
                ksn[r] = sc.x;
                ksr[r] = sc.y;
            }
            const bool valid_r = (sl >= 0);
            const uint8_t* src_row = valid_r ? (kv_f8 + static_cast<size_t>(sl) * 576) : kv_f8;
            cp_async_cg_16(sm + kv_off + r * 576 + swz_kv(r, lane) * 16, src_row + lane * 16, valid_r);
            if (lane < 4) {
                cp_async_cg_16(sm + kv_off + r * 576 + swz_kv(r, 32 + lane) * 16, src_row + (32 + lane) * 16, valid_r);
            }
        }
        cp_async_commit();
    };

    if (n_act > 0) {
        issue_tile(s_active_tiles[0], 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    #pragma unroll 1
    for (int ai = 0; ai < n_act; ++ai) {
        const int cur = ai & 1;
        if (ai + 1 < n_act) issue_tile(s_active_tiles[ai + 1], cur ^ 1);
        const size_t kv_off = (cur == 0) ? kOffKv0 : kOffKv1;

        // Phase A: Q[16, 576] @ K[32, 576]^T via FP8 m16n8k32
        {
            const int ld_q_row = lane & 15, ld_q_h = lane >> 4;
            const int kr       = qk_col * 8 + (lane & 7), ld_k_h = (lane >> 3) & 1;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float rd0 = 0.0f, rd1 = 0.0f, rd2 = 0.0f, rd3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const int ks_beg = qk_ks * 8;
            const int ks_end = ks_beg + 8;
            #pragma unroll 2
            for (int ks = ks_beg; ks < ks_end; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                mma_fp8_m16n8k32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (qk_ks == 1) {
                #pragma unroll
                for (int ks = 16; ks < 18; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ  + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    ldmatrix_x2(b0, b1,         sm + kv_off + kr * 576       + swz_kv(kr,       ks * 2 + ld_k_h) * 16);
                    mma_fp8_m16n8k32(rd0, rd1, rd2, rd3, a0, a1, a2, a3, b0, b1);
                }
            }
#endif
            const int col0 = qk_col * 8 + t * 2;
            const int col1 = col0 + 1;
            const float ksn0 = HSP_F(96  + cur * 32)[col0], ksn1 = HSP_F(96  + cur * 32)[col1];
            const float qsn0 = HSP_F(0)[g],                 qsn8 = HSP_F(0)[g + 8];
            float* sp = reinterpret_cast<float*>(sm + kOffSc) + qk_ks * 512;
            if (qk_ks == 0) {
                sp[g * 32 + col0]       = sd0 * (qsn0 * ksn0);
                sp[g * 32 + col1]       = sd1 * (qsn0 * ksn1);
                sp[(g + 8) * 32 + col0] = sd2 * (qsn8 * ksn0);
                sp[(g + 8) * 32 + col1] = sd3 * (qsn8 * ksn1);
            } else {
                const float ksr0 = HSP_F(160 + cur * 32)[col0], ksr1 = HSP_F(160 + cur * 32)[col1];
                const float qsr0 = HSP_F(16)[g],                qsr8 = HSP_F(16)[g + 8];
                sp[g * 32 + col0]       = fmaf(sd0, qsn0 * ksn0, rd0 * (qsr0 * ksr0));
                sp[g * 32 + col1]       = fmaf(sd1, qsn0 * ksn1, rd1 * (qsr0 * ksr1));
                sp[(g + 8) * 32 + col0] = fmaf(sd2, qsn8 * ksn0, rd2 * (qsr8 * ksr0));
                sp[(g + 8) * 32 + col1] = fmaf(sd3, qsn8 * ksn1, rd3 * (qsr8 * ksr1));
            }
        }

        // Phase B1: 4x4-byte SMEM transpose s_kv[cur][32][512] -> s_vt[512][32]
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int tile = tid + rep * 256;
            const int d0   = (tile >> 3) << 2;
            const int r0   = (tile & 7)  << 2;
            const int c16  = d0 >> 4;
            const int c_in = d0 & 15;
            const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 0) * 576 + swz_kv(r0 + 0, c16) * 16 + c_in);
            const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 1) * 576 + swz_kv(r0 + 1, c16) * 16 + c_in);
            const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 2) * 576 + swz_kv(r0 + 2, c16) * 16 + c_in);
            const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kv_off + (r0 + 3) * 576 + swz_kv(r0 + 3, c16) * 16 + c_in);
            const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
            const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
            const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
            const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
            const int vc16 = r0 >> 4;
            const int vcin = r0 & 15;
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 0) * 32 + swz_vt32(d0 + 0, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 1) * 32 + swz_vt32(d0 + 1, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 2) * 32 + swz_vt32(d0 + 2, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
            *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 3) * 32 + swz_vt32(d0 + 3, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
        }
        __syncthreads();

        // Phase B2: Exact FP32 Online Softmax + P_scaled -> E4M3
        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffSc);
            const float* sp1 = sp0 + 512;
            const bool k_ok  = (HSP_V(cur)[lane] != 0);
            const float ksn  = HSP_F(96 + cur * 32)[lane];
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int hh = wid * 2 + rr;
                const float sc = (k_ok && (h0 + hh < H)) ? (sp0[hh * 32 + lane] + sp1[hh * 32 + lane]) : -1e38f;
                const float tmax  = warp_max(sc);
                const float old_m = HSP_F(32)[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float al    = expf(old_m - new_m);
                float p = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                const float tsum = warp_sum(p);
                if (lane == 0) {
                    HSP_F(64)[hh] = al;
                    HSP_F(32)[hh] = new_m;
                    HSP_F(48)[hh] = HSP_F(48)[hh] * al + tsum;
                }
                p *= ksn;
                const float psc = fmaxf(warp_max(p), 1e-12f) * (1.0f / 448.0f);
                sm[kOffP + hh * 32 + lane] = static_cast<uint8_t>(pack_e4m3x4(p * (1.0f / psc), 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0) HSP_F(80)[hh] = psc;
            }
        }
        __syncthreads();

        // Phase C: O[16, 512] = alpha * O + psc * (P_fp8 @ VT_fp8^T)
        {
            const float al0 = HSP_F(64)[g], al8 = HSP_F(64)[g + 8];
            const float ps0 = HSP_F(80)[g], ps8 = HSP_F(80)[g + 8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (lane & 15) * 32 + (lane >> 4) * 16);
            const int lkh = (lane >> 3) & 1;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_row = v_base + nt * 8 + (lane & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, sm + kOffVt + d_row * 32 + swz_vt32(d_row, lkh) * 16);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[nt] = fmaf(t0, ps0, o0[nt] * al0);
                o1[nt] = fmaf(t1, ps0, o1[nt] * al0);
                o2[nt] = fmaf(t2, ps8, o2[nt] * al8);
                o3[nt] = fmaf(t3, ps8, o3[nt] * al8);
            }
#endif
        }
        if (ai + 1 < n_act) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int hh0 = h0 + g;
    const int hh8 = h0 + g + 8;
    const float inv0 = (hh0 < H && HSP_F(48)[g]     > 0.0f) ? (1.0f / HSP_F(48)[g])     : 0.0f;
    const float inv8 = (hh8 < H && HSP_F(48)[g + 8] > 0.0f) ? (1.0f / HSP_F(48)[g + 8]) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col0 = v_base + nt * 8 + t * 2;
        if (hh0 < H) {
            __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(hh0) * M + m) * 512 + col0;
            *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
        if (hh8 < H) {
            __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(hh8) * M + m) * 512 + col0;
            *reinterpret_cast<__nv_bfloat162*>(dst8) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
    #undef HSP_F
    #undef HSP_V
}

// Wave H3.4: 512-Thread BN=64 Single-CTA 32-Head Sparse DSA Blackwell FP8 FlashMLA (73.5 KiB dyn SMEM, 16 warps/SM!)
//   - 2x fewer tiles & barriers, 4x less softmax loop overhead (2 heads/warp x 64 KV/tile),
//     HALF the accumulators (32 regs vs 64 -> full unrolling, 0 spills!), 100% cp.async overlap!
constexpr size_t kSparseFp8H32Bn64MlaSmemBytes = 75264;

__global__ __launch_bounds__(512, 1)
void k_mla_prefill_sparse_fp8_h32_bn64(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const uint8_t*       __restrict__ kv_f8,     // [kv_rows, 576] E4M3
    const float2*        __restrict__ kv_sc,     // [kv_rows]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int kv_rows, int topk, float scale)
{
    if (static_cast<int>(blockIdx.x) >= M || static_cast<int>(blockIdx.y) * 32 >= H) return;
    const int n_tiles = (topk + 63) >> 6;
    if (n_tiles <= 0) return;

    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                       // [32][576]  = 18,432 B
    constexpr size_t kOffKv   = 18432;                   // [64][576]  = 36,864 B
    constexpr size_t kOffVt   = 55296;                   // [512][32]  = 16,384 B (also holds kOffSc [32][64] f32 = 8,192 B!)
    constexpr size_t kOffP    = 71680;                   // [32][64]   =  2,048 B
    constexpr size_t kOffMeta = 73728;                   // 320 f32 (1280B) + 64 i32 (256B) = 1,536 B -> 75,264 B!
    #define B64_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define B64_V      (reinterpret_cast<int32_t*>(sm + kOffMeta + 1280))

    __shared__ uint32_t s_tile_mask[2];
    __shared__ int32_t  s_active_tiles[64];
    __shared__ int32_t  s_num_active;

    {
        const int m    = blockIdx.x;
        const int h0   = blockIdx.y * 32;
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;   // 0..15
        const int lane = tid & 31;
        constexpr float kLog2E = 1.44269504088896340736f;
        if (tid < 32) {
            const int hh = h0 + tid;
            B64_F(64)[tid] = (hh < H) ? (__bfloat162float(sinks[hh]) * kLog2E) : 0.0f;
            B64_F(96)[tid] = 1.0f;
        }

        // Load & dual-scale quantize Q[h0..h0+31, m, 576] -> 16 warps x 2 heads/warp!
        #pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
            const int hh = wid * 2 + rr;
            const int h  = h0 + hh;
            if (h < H) {
                const size_t hm = static_cast<size_t>(h) * M + m;
                const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + hm * 512);
                const uint4 v0 = __ldg(qa4 + lane);
                const uint4 v1 = __ldg(qa4 + 32 + lane);
                auto u4_max = [](uint4 v) -> float {
                    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float mx = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p[j]);
                        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    return mx;
                };
                const float nmx  = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
                const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
                auto store_q8 = [&](uint4 v, int col8) {
                    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                    float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                    uint2 pk = make_uint2(pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                                          pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
                    *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, col8 >> 1) * 16 + (col8 & 1) * 8) = pk;
                };
                store_q8(v0, lane);
                store_q8(v1, 32 + lane);

                const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_pe + hm * 64) + lane));
                const float rmx  = warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
                const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
                uint32_t rp = pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
                *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
                if (lane == 0) {
                    B64_F(0)[hh]  = nsc * scale * kLog2E;
                    B64_F(32)[hh] = rsc * scale * kLog2E;
                }
            } else {
                *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, lane >> 1) * 16 + (lane & 1) * 8) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, (32 + lane) >> 1) * 16 + ((32 + lane) & 1) * 8) = make_uint2(0u, 0u);
                *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = 0u;
                if (lane == 0) { B64_F(0)[hh] = 0.0f; B64_F(32)[hh] = 0.0f; }
            }
        }

        // Deterministic active-tile compaction (BN=64, up to 64 tiles = 4096 topk!)
        if (tid < 2) s_tile_mask[tid] = 0u;
        __syncthreads();
        for (int ti = wid; ti < n_tiles; ti += 16) {
            const int idx0 = ti * 64 + lane;
            const int idx1 = idx0 + 32;
            const int c0 = (idx0 < topk) ? __ldg(sparse_ids + static_cast<size_t>(m) * topk + idx0) : -1;
            const int c1 = (idx1 < topk) ? __ldg(sparse_ids + static_cast<size_t>(m) * topk + idx1) : -1;
            if (__any_sync(0xFFFFFFFFu, (c0 >= 0 && c0 < kv_rows) || (c1 >= 0 && c1 < kv_rows))) {
                if (lane == 0 && ti < 64) atomicOr(&s_tile_mask[ti >> 5], 1u << (ti & 31));
            }
        }
        __syncthreads();
        if (tid == 0) {
            int cnt = 0;
            for (int w = 0; w < 2; ++w) {
                uint32_t msk = s_tile_mask[w];
                while (msk) {
                    int bit = __ffs(static_cast<int>(msk)) - 1;
                    s_active_tiles[cnt++] = (w << 5) + bit;
                    msk &= (msk - 1u);
                }
            }
            s_num_active = cnt;
        }
    }
    __syncthreads();
    const int n_act = s_num_active;

    // Only 32 accumulators/thread (16 warps = 2 head-groups x 8 D-warps -> ALL 512 dims in one pass!)
    float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};

    auto issue_bn64_tile = [&](int tile_idx) {
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;   // 0..15
        const int lane = tid & 31;
        const int ib     = tile_idx * 64;
        const int bn_cur = min(64, topk - ib);
        const int32_t* tk_row = sparse_ids + static_cast<size_t>(blockIdx.x) * topk;
        int32_t* sv  = B64_V;
        float*   ksn = B64_F(192);
        float*   ksr = B64_F(256);
        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            int sl = -1;
            if (r < bn_cur) {
                int cand = __ldg(tk_row + ib + r);
                if (cand >= 0 && cand < kv_rows) sl = cand;
            }
            if (lane == 0) {
                sv[r] = (sl >= 0) ? 1 : 0;
                float2 sc = (sl >= 0) ? __ldg(&kv_sc[sl]) : make_float2(0.0f, 0.0f);
                ksn[r] = sc.x;
                ksr[r] = sc.y;
            }
            const bool valid_r = (sl >= 0);
            const uint8_t* src_row = valid_r ? (kv_f8 + static_cast<size_t>(sl) * 576) : kv_f8;
            cp_async_cg_16(sm + kOffKv + r * 576 + swz_kv(r, lane) * 16, src_row + lane * 16, valid_r);
            if (lane < 4) {
                cp_async_cg_16(sm + kOffKv + r * 576 + swz_kv(r, 32 + lane) * 16, src_row + (32 + lane) * 16, valid_r);
            }
        }
        cp_async_commit();
    };

    if (n_act > 0) {
        issue_bn64_tile(s_active_tiles[0]);
    }

    #pragma unroll 1
    for (int ai = 0; ai < n_act; ++ai) {
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;   // 0..15
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int h0   = blockIdx.y * 32;
        cp_async_wait<0>();
        __syncthreads();

        // Phase A: Q[32, 576] @ K[64, 576]^T across 16 warps (2 head-groups x 8 N-tiles = 64 cols!)
        {
            const int qk_col   = wid & 7;
            const int qk_hg    = wid >> 3;
            const int ld_q_row = qk_hg * 16 + (lane & 15);
            const int ld_q_h   = lane >> 4;
            const int kr       = qk_col * 8 + (lane & 7);
            const int ld_k_h   = (lane >> 3) & 1;
            const int col0     = qk_col * 8 + t * 2;
            const int col1     = col0 + 1;
            const int r0       = qk_hg * 16 + g;
            const int r8       = r0 + 8;
            float* sp          = reinterpret_cast<float*>(sm + kOffVt);
            {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                #pragma unroll 4
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t b0, b1, a0, a1, a2, a3;
                    ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576 + swz_kv(kr, ks * 2 + ld_k_h) * 16);
                    ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    mma_fp8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                }
#endif
                const float ksn0 = B64_F(192)[col0], ksn1 = B64_F(192)[col1];
                const float qsn0 = B64_F(0)[r0],     qsn8 = B64_F(0)[r8];
                sp[r0 * 64 + col0] = s0 * (qsn0 * ksn0);
                sp[r0 * 64 + col1] = s1 * (qsn0 * ksn1);
                sp[r8 * 64 + col0] = s2 * (qsn8 * ksn0);
                sp[r8 * 64 + col1] = s3 * (qsn8 * ksn1);
            }
            {
                float r0a = 0.0f, r1a = 0.0f, r2a = 0.0f, r3a = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                #pragma unroll
                for (int ks = 16; ks < 18; ++ks) {
                    uint32_t b0, b1, a0, a1, a2, a3;
                    ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576 + swz_kv(kr, ks * 2 + ld_k_h) * 16);
                    ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    mma_fp8_m16n8k32(r0a, r1a, r2a, r3a, a0, a1, a2, a3, b0, b1);
                }
#endif
                const float ksr0 = B64_F(256)[col0], ksr1 = B64_F(256)[col1];
                const float qsr0 = B64_F(32)[r0],    qsr8 = B64_F(32)[r8];
                sp[r0 * 64 + col0] = fmaf(r0a, qsr0 * ksr0, sp[r0 * 64 + col0]);
                sp[r0 * 64 + col1] = fmaf(r1a, qsr0 * ksr1, sp[r0 * 64 + col1]);
                sp[r8 * 64 + col0] = fmaf(r2a, qsr8 * ksr0, sp[r8 * 64 + col0]);
                sp[r8 * 64 + col1] = fmaf(r3a, qsr8 * ksr1, sp[r8 * 64 + col1]);
            }
        }
        __syncthreads();

        // Phase B1: Exact FP32 Online Softmax + E4M3 P (16 warps x 2 heads/warp, 2 KV cols/lane = 4x less overhead!)
        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffVt);
            const bool k_ok0 = (B64_V[lane] != 0);
            const bool k_ok1 = (B64_V[32 + lane] != 0);
            const float ksn0 = B64_F(192)[lane];
            const float ksn1 = B64_F(192)[32 + lane];
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int hh = wid * 2 + rr;
                const bool h_ok = (h0 + hh < H);
                const float sc0 = (k_ok0 && h_ok) ? sp0[hh * 64 + lane]      : -1e38f;
                const float sc1 = (k_ok1 && h_ok) ? sp0[hh * 64 + 32 + lane] : -1e38f;
                const float tmax  = warp_max(fmaxf(sc0, sc1));
                const float old_m = B64_F(64)[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float al    = exp2f(old_m - new_m);
                float p0 = (sc0 > -1e37f) ? exp2f(sc0 - new_m) : 0.0f;
                float p1 = (sc1 > -1e37f) ? exp2f(sc1 - new_m) : 0.0f;
                const float tsum = warp_sum(p0 + p1);
                __syncwarp();
                if (lane == 0) {
                    B64_F(128)[hh] = al;
                    B64_F(64)[hh]  = new_m;
                    B64_F(96)[hh]  = B64_F(96)[hh] * al + tsum;
                }
                p0 *= ksn0;
                p1 *= ksn1;
                const float psc = fmaxf(warp_max(fmaxf(p0, p1)), 1e-12f) * (1.0f / 448.0f);
                const float pinv = 1.0f / psc;
                const uint32_t pk = pack_e4m3x4(p0 * pinv, p1 * pinv, 0.0f, 0.0f);
                sm[kOffP + hh * 64 + lane]      = static_cast<uint8_t>(pk & 0xFFu);
                sm[kOffP + hh * 64 + 32 + lane] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
                if (lane == 0) B64_F(160)[hh] = psc;
            }
        }
        __syncthreads();

        // Phase B2 + C: ALL 512 dims in one warp layout (2 head-groups x 8 D-warps!), 2x k32 halves!
        {
            auto transpose_k32 = [&](int r_base) {
                // 512 dims / 4 = 128, 32 rows / 4 = 8 -> 1024 4x4 tiles across 512 threads = 2 reps/thread!
                #pragma unroll
                for (int rep = 0; rep < 2; ++rep) {
                    const int tile = tid + rep * 512;
                    const int d0   = (tile >> 3) << 2;
                    const int rl   = (tile & 7)  << 2;
                    const int r0   = r_base + rl;
                    const int c16  = d0 >> 4;
                    const int c_in = d0 & 15;
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 0) * 576 + swz_kv(r0 + 0, c16) * 16 + c_in);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 1) * 576 + swz_kv(r0 + 1, c16) * 16 + c_in);
                    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 2) * 576 + swz_kv(r0 + 2, c16) * 16 + c_in);
                    const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 3) * 576 + swz_kv(r0 + 3, c16) * 16 + c_in);
                    const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
                    const int vc16 = rl >> 4;
                    const int vcin = rl & 15;
                    *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 0) * 32 + swz_vt32(d0 + 0, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 1) * 32 + swz_vt32(d0 + 1, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 2) * 32 + swz_vt32(d0 + 2, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffVt + (d0 + 3) * 32 + swz_vt32(d0 + 3, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
            };
            const int p_hg       = wid >> 3;
            const int d_loc_base = (wid & 7) * 64;
            const int lkh        = (lane >> 3) & 1;
            const float al0      = B64_F(128)[p_hg * 16 + g];
            const float al8      = B64_F(128)[p_hg * 16 + g + 8];
            const float ps0      = B64_F(160)[p_hg * 16 + g];
            const float ps8      = B64_F(160)[p_hg * 16 + g + 8];

            // K-half 0 (KV rows 0..31)
            transpose_k32(0);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16 + (lane & 15)) * 64 + (lane >> 4) * 16);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_row = d_loc_base + nt * 8 + (lane & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sm + kOffVt + d_row * 32 + swz_vt32(d_row, lkh) * 16);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[nt] = fmaf(t0, ps0, o0[nt] * al0);
                    o1[nt] = fmaf(t1, ps0, o1[nt] * al0);
                    o2[nt] = fmaf(t2, ps8, o2[nt] * al8);
                    o3[nt] = fmaf(t3, ps8, o3[nt] * al8);
                }
            }
#endif
            // K-half 1 (KV rows 32..63) + 100% cp.async overlap of tile ai+1!
            __syncthreads();
            transpose_k32(32);
            __syncthreads();
            if (ai + 1 < n_act) {
                issue_bn64_tile(s_active_tiles[ai + 1]);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16 + (lane & 15)) * 64 + 32 + (lane >> 4) * 16);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_row = d_loc_base + nt * 8 + (lane & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sm + kOffVt + d_row * 32 + swz_vt32(d_row, lkh) * 16);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[nt] = fmaf(t0, ps0, o0[nt]);
                    o1[nt] = fmaf(t1, ps0, o1[nt]);
                    o2[nt] = fmaf(t2, ps8, o2[nt]);
                    o3[nt] = fmaf(t3, ps8, o3[nt]);
                }
            }
#endif
        }
    }

    const int m      = blockIdx.x;
    const int h0     = blockIdx.y * 32;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int p_hg   = wid >> 3;
    const int d_base = (wid & 7) * 64;
    const int r0     = p_hg * 16 + g;
    const int r8     = r0 + 8;
    const int hh0    = h0 + r0;
    const int hh8    = h0 + r8;
    const float inv0 = (hh0 < H && B64_F(96)[r0] > 0.0f) ? (1.0f / B64_F(96)[r0]) : 0.0f;
    const float inv8 = (hh8 < H && B64_F(96)[r8] > 0.0f) ? (1.0f / B64_F(96)[r8]) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col0 = d_base + nt * 8 + t * 2;
        if (hh0 < H) {
            __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(hh0) * M + m) * 512 + col0;
            *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(o0[nt] * inv0, o1[nt] * inv0);
        }
        if (hh8 < H) {
            __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(hh8) * M + m) * 512 + col0;
            *reinterpret_cast<__nv_bfloat162*>(dst8) = __floats2bfloat162_rn(o2[nt] * inv8, o3[nt] * inv8);
        }
    }
    #undef B64_F
    #undef B64_V
}

// Single-CTA 32-Head Sparse DSA Blackwell FP8 m16n8k32 FlashMLA (2 CTAs/SM via in-place s_vt over s_kv = 47.2 KiB!)
__global__ __launch_bounds__(256, 2)
void k_mla_prefill_sparse_fp8_h32_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const uint8_t*       __restrict__ kv_f8,     // [kv_rows, 576] E4M3
    const float2*        __restrict__ kv_sc,     // [kv_rows]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int kv_rows, int topk, float scale)
{
    if (static_cast<int>(blockIdx.x) >= M || static_cast<int>(blockIdx.y) * 32 >= H) return;
    const int n_tiles = (topk + 31) >> 5;
    if (n_tiles <= 0) return;

    extern __shared__ uint8_t sm[];
    constexpr size_t kOffQ    = 0;                         // [32][576]   = 18,432 B
    constexpr size_t kOffKv   = 32 * 576;                  // [32][576]   = 18,432 B (reused in-place as s_vt[512][32]!)
    constexpr size_t kOffSc   = kOffKv + 32 * 576;         // [2][32][32] =  8,192 B
    constexpr size_t kOffP    = kOffSc + 2 * 32 * 32 * 4;  // [32][32]    =  1,024 B
    constexpr size_t kOffMeta = kOffP  + 32 * 32;          // 256 f32 (1024B) + 32 i32 (128B) = 1,152 B -> 47,232 B!
    #define H32_F(off) (reinterpret_cast<float*>(sm + kOffMeta) + (off))
    #define H32_V      (reinterpret_cast<int32_t*>(sm + kOffMeta + 1024))

    __shared__ uint32_t s_tile_mask[4];
    __shared__ int32_t  s_active_tiles[128];
    __shared__ int32_t  s_num_active;

    {
        const int m    = blockIdx.x;
        const int h0   = blockIdx.y * 32;
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        constexpr float kLog2E = 1.44269504088896340736f;
        if (tid < 32) {
            const int hh = h0 + tid;
            H32_F(64)[tid] = (hh < H) ? (__bfloat162float(sinks[hh]) * kLog2E) : 0.0f;
            H32_F(96)[tid] = 1.0f;
        }

        // Load & dual-scale quantize Q[h0..h0+31, m, 576] -> XOR-swizzled s_q[32][576] E4M3
        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int hh = wid * 4 + rr;
            const int h  = h0 + hh;
            if (h < H) {
                const size_t hm = static_cast<size_t>(h) * M + m;
                const uint4* qa4 = reinterpret_cast<const uint4*>(q_abs + hm * 512);
                const uint4 v0 = __ldg(qa4 + lane);
                const uint4 v1 = __ldg(qa4 + 32 + lane);
                auto u4_max = [](uint4 v) -> float {
                    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float mx = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p[j]);
                        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    return mx;
                };
                const float nmx  = warp_max(fmaxf(u4_max(v0), u4_max(v1)));
                const float nsc  = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
                auto store_q8 = [&](uint4 v, int col8) {
                    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                    float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                    uint2 pk = make_uint2(pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                                          pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
                    *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, col8 >> 1) * 16 + (col8 & 1) * 8) = pk;
                };
                store_q8(v0, lane);
                store_q8(v1, 32 + lane);

                const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_pe + hm * 64) + lane));
                const float rmx  = warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
                const float rsc  = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
                uint32_t rp = pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
                *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
                if (lane == 0) {
                    H32_F(0)[hh]  = nsc * scale * kLog2E;
                    H32_F(32)[hh] = rsc * scale * kLog2E;
                }
            } else {
                *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, lane >> 1) * 16 + (lane & 1) * 8) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(sm + kOffQ + hh * 576 + swz_kv(hh, (32 + lane) >> 1) * 16 + ((32 + lane) & 1) * 8) = make_uint2(0u, 0u);
                *reinterpret_cast<uint16_t*>(sm + kOffQ + hh * 576 + (32 + ((lane >> 3) ^ (hh & 3))) * 16 + (lane & 7) * 2) = 0u;
                if (lane == 0) { H32_F(0)[hh] = 0.0f; H32_F(32)[hh] = 0.0f; }
            }
        }

        // Deterministic active-tile compaction -> instant skip of all-(-1) padded tiles!
        if (tid < 4) s_tile_mask[tid] = 0u;
        __syncthreads();
        for (int ti = wid; ti < n_tiles; ti += 8) {
            const int idx = ti * 32 + lane;
            const int cand = (idx < topk) ? __ldg(sparse_ids + static_cast<size_t>(m) * topk + idx) : -1;
            if (__any_sync(0xFFFFFFFFu, cand >= 0 && cand < kv_rows)) {
                if (lane == 0 && ti < 128) atomicOr(&s_tile_mask[ti >> 5], 1u << (ti & 31));
            }
        }
        __syncthreads();
        if (tid == 0) {
            int cnt = 0;
            for (int w = 0; w < 4; ++w) {
                uint32_t msk = s_tile_mask[w];
                while (msk) {
                    int bit = __ffs(static_cast<int>(msk)) - 1;
                    s_active_tiles[cnt++] = (w << 5) + bit;
                    msk &= (msk - 1u);
                }
            }
            s_num_active = cnt;
        }
    }
    __syncthreads();
    const int n_act = s_num_active;

    float o0[2][8] = {{}}, o1[2][8] = {{}}, o2[2][8] = {{}}, o3[2][8] = {{}};

    auto issue_h32_tile = [&](int tile_idx) {
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        const int ib     = tile_idx * 32;
        const int bn_cur = min(32, topk - ib);
        const int32_t* tk_row = sparse_ids + static_cast<size_t>(blockIdx.x) * topk;
        int32_t* sv  = H32_V;
        float*   ksn = H32_F(192);
        float*   ksr = H32_F(224);
        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            int sl = -1;
            if (r < bn_cur) {
                int cand = __ldg(tk_row + ib + r);
                if (cand >= 0 && cand < kv_rows) sl = cand;
            }
            if (lane == 0) {
                sv[r] = (sl >= 0) ? 1 : 0;
                float2 sc = (sl >= 0) ? __ldg(&kv_sc[sl]) : make_float2(0.0f, 0.0f);
                ksn[r] = sc.x;
                ksr[r] = sc.y;
            }
            const bool valid_r = (sl >= 0);
            const uint8_t* src_row = valid_r ? (kv_f8 + static_cast<size_t>(sl) * 576) : kv_f8;
            cp_async_cg_16(sm + kOffKv + r * 576 + swz_kv(r, lane) * 16, src_row + lane * 16, valid_r);
            if (lane < 4) {
                cp_async_cg_16(sm + kOffKv + r * 576 + swz_kv(r, 32 + lane) * 16, src_row + (32 + lane) * 16, valid_r);
            }
        }
        cp_async_commit();
    };

    if (n_act > 0) {
        issue_h32_tile(s_active_tiles[0]);
    }

    #pragma unroll 1
    for (int ai = 0; ai < n_act; ++ai) {
        const int tid  = threadIdx.x;
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int h0   = blockIdx.y * 32;
        cp_async_wait<0>();
        __syncthreads();

        // Phase A: Q[32, 576] @ K[32, 576]^T partitioned by head-group (wid>>2: warps 0..3 -> H[0..15], warps 4..7 -> H[16..31])!
        // Single 4 KiB s_sc write (no sp0+sp1 reduction!), only 4 live MMA accumulators -> 0 spills at 2 CTAs/SM!
        {
            const int qk_col   = wid & 3;
            const int qk_hg    = wid >> 2;
            const int ld_q_row = qk_hg * 16 + (lane & 15);
            const int ld_q_h   = lane >> 4;
            const int kr       = qk_col * 8 + (lane & 7);
            const int ld_k_h   = (lane >> 3) & 1;
            const int col0     = qk_col * 8 + t * 2;
            const int col1     = col0 + 1;
            const int r0       = qk_hg * 16 + g;
            const int r8       = r0 + 8;
            float* sp          = reinterpret_cast<float*>(sm + kOffSc);
            {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                #pragma unroll 1
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t b0, b1, a0, a1, a2, a3;
                    ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576 + swz_kv(kr, ks * 2 + ld_k_h) * 16);
                    ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    mma_fp8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                }
#endif
                const float ksn0 = H32_F(192)[col0], ksn1 = H32_F(192)[col1];
                const float qsn0 = H32_F(0)[r0],     qsn8 = H32_F(0)[r8];
                sp[r0 * 32 + col0] = s0 * (qsn0 * ksn0);
                sp[r0 * 32 + col1] = s1 * (qsn0 * ksn1);
                sp[r8 * 32 + col0] = s2 * (qsn8 * ksn0);
                sp[r8 * 32 + col1] = s3 * (qsn8 * ksn1);
            }
            {
                float r0a = 0.0f, r1a = 0.0f, r2a = 0.0f, r3a = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                #pragma unroll 1
                for (int ks = 16; ks < 18; ++ks) {
                    uint32_t b0, b1, a0, a1, a2, a3;
                    ldmatrix_x2(b0, b1, sm + kOffKv + kr * 576 + swz_kv(kr, ks * 2 + ld_k_h) * 16);
                    ldmatrix_x4(a0, a1, a2, a3, sm + kOffQ + ld_q_row * 576 + swz_kv(ld_q_row, ks * 2 + ld_q_h) * 16);
                    mma_fp8_m16n8k32(r0a, r1a, r2a, r3a, a0, a1, a2, a3, b0, b1);
                }
#endif
                const float ksr0 = H32_F(224)[col0], ksr1 = H32_F(224)[col1];
                const float qsr0 = H32_F(32)[r0],    qsr8 = H32_F(32)[r8];
                sp[r0 * 32 + col0] = fmaf(r0a, qsr0 * ksr0, sp[r0 * 32 + col0]);
                sp[r0 * 32 + col1] = fmaf(r1a, qsr0 * ksr1, sp[r0 * 32 + col1]);
                sp[r8 * 32 + col0] = fmaf(r2a, qsr8 * ksr0, sp[r8 * 32 + col0]);
                sp[r8 * 32 + col1] = fmaf(r3a, qsr8 * ksr1, sp[r8 * 32 + col1]);
            }
        }

        __syncthreads();

        // Phase B1: Exact FP32 Online Softmax + P_scaled -> E4M3 (frees kOffSc [8,192 B] for zero-spill VT!)
        {
            const float* sp0 = reinterpret_cast<const float*>(sm + kOffSc);
            const bool k_ok  = (H32_V[lane] != 0);
            const float ksn  = H32_F(192)[lane];
            #pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                const int hh = wid * 4 + rr;
                const float sc = (k_ok && (h0 + hh < H)) ? sp0[hh * 32 + lane] : -1e38f;
                const float tmax  = warp_max(sc);
                const float old_m = H32_F(64)[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float al    = exp2f(old_m - new_m);
                float p = (sc > -1e37f) ? exp2f(sc - new_m) : 0.0f;
                const float tsum = warp_sum(p);
                if (lane == 0) {
                    H32_F(128)[hh] = al;
                    H32_F(64)[hh]  = new_m;
                    H32_F(96)[hh]  = H32_F(96)[hh] * al + tsum;
                }
                p *= ksn;
                const float psc = fmaxf(warp_max(p), 1e-12f) * (1.0f / 448.0f);
                sm[kOffP + hh * 32 + lane] = static_cast<uint8_t>(pack_e4m3x4(p * (1.0f / psc), 0.0f, 0.0f, 0.0f) & 0xFFu);
                if (lane == 0) H32_F(160)[hh] = psc;
            }
        }
        __syncthreads();

        // Phase B2 + C (2-half zero-spill pipeline using kOffSc [8,192 B] as VT buffer -> 0 tr regs, 0 spills!):
        //   Half 0: transpose d=[0..255] -> kOffSc, then warps 0..3 (H[0..15]) & 4..7 (H[16..31]) run MMA into o[0][0..7]
        //   Half 1: transpose d=[256..511] -> kOffSc, then warps 0..3 (H[0..15]) & 4..7 (H[16..31]) run MMA into o[1][0..7]
        {
            auto transpose_half = [&](int rep_base, int d_sub) {
                #pragma unroll 1
                for (int rep = 0; rep < 2; ++rep) {
                    const int tile = tid + (rep_base + rep) * 256;
                    const int d0   = (tile >> 3) << 2;
                    const int r0   = (tile & 7)  << 2;
                    const int c16  = d0 >> 4;
                    const int c_in = d0 & 15;
                    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 0) * 576 + swz_kv(r0 + 0, c16) * 16 + c_in);
                    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 1) * 576 + swz_kv(r0 + 1, c16) * 16 + c_in);
                    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 2) * 576 + swz_kv(r0 + 2, c16) * 16 + c_in);
                    const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sm + kOffKv + (r0 + 3) * 576 + swz_kv(r0 + 3, c16) * 16 + c_in);
                    const uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
                    const int dl   = d0 - d_sub;
                    const int vc16 = r0 >> 4;
                    const int vcin = r0 & 15;
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 0) * 32 + swz_vt32(dl + 0, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 1) * 32 + swz_vt32(dl + 1, vc16) * 16 + vcin) = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 2) * 32 + swz_vt32(dl + 2, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    *reinterpret_cast<uint32_t*>(sm + kOffSc + (dl + 3) * 32 + swz_vt32(dl + 3, vc16) * 16 + vcin) = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
            };
            const int p_hg       = wid >> 2;
            const int d_loc_base = (wid & 3) * 64;
            const int lkh        = (lane >> 3) & 1;
            const float al0      = H32_F(128)[p_hg * 16 + g];
            const float al8      = H32_F(128)[p_hg * 16 + g + 8];
            const float ps0      = H32_F(160)[p_hg * 16 + g];
            const float ps8      = H32_F(160)[p_hg * 16 + g + 8];

            transpose_half(0, 0);
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16 + (lane & 15)) * 32 + (lane >> 4) * 16);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_row = d_loc_base + nt * 8 + (lane & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32 + swz_vt32(d_row, lkh) * 16);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[0][nt] = fmaf(t0, ps0, o0[0][nt] * al0);
                    o1[0][nt] = fmaf(t1, ps0, o1[0][nt] * al0);
                    o2[0][nt] = fmaf(t2, ps8, o2[0][nt] * al8);
                    o3[0][nt] = fmaf(t3, ps8, o3[0][nt] * al8);
                }
            }
#endif
            __syncthreads();
            transpose_half(2, 256);
            __syncthreads();
            // Zero-extra-SMEM cp.async overlap: kOffKv is now 100% dead -> prefetch tile ai+1 during P@V half 1!
            if (ai + 1 < n_act) {
                issue_h32_tile(s_active_tiles[ai + 1]);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, sm + kOffP + (p_hg * 16 + (lane & 15)) * 32 + (lane >> 4) * 16);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_row = d_loc_base + nt * 8 + (lane & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sm + kOffSc + d_row * 32 + swz_vt32(d_row, lkh) * 16);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[1][nt] = fmaf(t0, ps0, o0[1][nt] * al0);
                    o1[1][nt] = fmaf(t1, ps0, o1[1][nt] * al0);
                    o2[1][nt] = fmaf(t2, ps8, o2[1][nt] * al8);
                    o3[1][nt] = fmaf(t3, ps8, o3[1][nt] * al8);
                }
            }
#endif
        }
    }

    const int m      = blockIdx.x;
    const int h0     = blockIdx.y * 32;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int p_hg   = wid >> 2;
    const int d_base = (wid & 3) * 64;
    const int r0     = p_hg * 16 + g;
    const int r8     = r0 + 8;
    const int hh0    = h0 + r0;
    const int hh8    = h0 + r8;
    const float inv0 = (hh0 < H && H32_F(96)[r0] > 0.0f) ? (1.0f / H32_F(96)[r0]) : 0.0f;
    const float inv8 = (hh8 < H && H32_F(96)[r8] > 0.0f) ? (1.0f / H32_F(96)[r8]) : 0.0f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = half * 256 + d_base + nt * 8 + t * 2;
            if (hh0 < H) {
                __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(hh0) * M + m) * 512 + col0;
                *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(o0[half][nt] * inv0, o1[half][nt] * inv0);
            }
            if (hh8 < H) {
                __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(hh8) * M + m) * 512 + col0;
                *reinterpret_cast<__nv_bfloat162*>(dst8) = __floats2bfloat162_rn(o2[half][nt] * inv8, o3[half][nt] * inv8);
            }
        }
    }
    #undef H32_F
    #undef H32_V
}

// ============================================================================
// Part C2: Wave H3.3 Head-Tiled L2-Resident Unabsorbed BF16 TC SWA FlashAttention
//   - Primary (BM=32, BN=32, D=256): Q pinned in 16 regs (0 SMEM Q loads!),
//     XOR-swizzled bank-free sm_k[32][256] & sm_v[32][256], 2x fewer tiles/barriers,
//     4-lane warp-register online softmax, 46.25 KiB SMEM -> GUARANTEED 2 CTAs/SM, 0 spills!
//   - Fallback (BM=32, BN=16): HY41_SWA_BN32=0 for instant A/B verification.
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_swa_unabsorbed_fa_bf16_tc_bn32(
    const __nv_bfloat16* __restrict__ d_q,        // [M, H_q_total, 256]
    const __nv_bfloat16* __restrict__ d_k_nope,   // [kv_rows, H_sub, 192]
    const __nv_bfloat16* __restrict__ d_k_pe,     // [kv_rows, 64]
    const __nv_bfloat16* __restrict__ d_v,        // [kv_rows, H_sub, 256]
    const __nv_bfloat16* __restrict__ d_sinks,    // [H_q_total]
    const __nv_bfloat16* __restrict__ d_gate,     // [M, gate_stride]
    __nv_bfloat16*       __restrict__ d_attn_out, // [M, H_q_total, 256]
    int M, int H_sub, int h_offset, int H_q_total,
    int q_start_in_kv, int kv_rows, int window, float scale, int gate_stride)
{
    const int m0 = blockIdx.x * 32;
    const int h  = blockIdx.y; // local head in [0 .. H_sub)
    if (h >= H_sub || m0 >= M) return;
    const int h_glob = h_offset + h;
    const int bm_cur = min(32, M - m0);

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int q_wid = wid >> 2;   // 0..1 -> 16 queries each
    const int d_wid = wid & 3;    // 0..3 -> 64 dims each (= 256 dims)
    const int lane  = tid & 31;
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    __shared__ __nv_bfloat16 sm_k[32][256];      // 16,384 B (XOR-swizzled; stages Q at init!)
    __shared__ __nv_bfloat16 sm_v[32][256];      // 16,384 B (XOR-swizzled!)
    __shared__ float         sm_s[2][3][16][32]; // 12,288 B (d_wid=1..3 partials -> d_wid=0 adds in regs!)
    __shared__ __nv_bfloat16 sm_p[2][16][32];    //  2,048 B
    __shared__ float         sm_alpha[32];       //    128 B
    __shared__ float         sm_l[32];           //    128 B -> 47,360 B (46.25 KiB -> 2 CTAs/SM!)

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_l2 = scale * kLog2E;

    // 1. Load Q[m0..m0+31, h_glob, 256] into sm_k (XOR-swizzled) -> pin into 16 warp registers rq[4][4]!
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int idx = tid + pass * 256; // 0..1023 = 32 rows x 32 uint4
        const int r   = idx >> 5;
        const int c8  = idx & 31;
        const int rm  = m0 + r;
        const int swz = (c8 ^ (r & 7)) * 8;
        *reinterpret_cast<uint4*>(&sm_k[r][swz]) = (rm < M)
            ? __ldg(reinterpret_cast<const uint4*>(d_q + (static_cast<size_t>(rm) * H_q_total + h_glob) * 256) + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int qoff = q_wid * 16;
    uint32_t rq[4][4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    {
        const int lq_r = qoff + (lane & 15);
        const int lq_h = lane >> 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c8 = d_wid * 8 + ks * 2 + lq_h;
            ldmatrix_x4(rq[ks][0], rq[ks][1], rq[ks][2], rq[ks][3], &sm_k[lq_r][(c8 ^ (lq_r & 7)) * 8]);
        }
    }
#endif
    __syncthreads();

    const int q_pos_min = q_start_in_kv + m0;
    const int q_pos_max = q_start_in_kv + m0 + bm_cur - 1;
    const int k_begin   = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int k_end     = min(kv_rows, q_pos_max + 1);
    const int n_tiles   = (k_end > k_begin) ? ((k_end - k_begin + 31) >> 5) : 0;

    auto issue_k = [&](int kt) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = tid + pass * 256;
            const int j   = idx >> 5;
            const int c8  = idx & 31;
            const bool v  = (kt + j < k_end);
            const int pos = v ? (kt + j) : 0;
            const uint4* src = (c8 < 24)
                ? (reinterpret_cast<const uint4*>(d_k_nope + (static_cast<size_t>(pos) * H_sub + h) * 192) + c8)
                : (reinterpret_cast<const uint4*>(d_k_pe   + static_cast<size_t>(pos) * 64) + (c8 - 24));
            cp_async_cg_16(&sm_k[j][(c8 ^ (j & 7)) * 8], src, v);
        }
        cp_async_commit();
    };

    auto issue_v = [&](int kt) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = tid + pass * 256;
            const int j   = idx >> 5;
            const int c8  = idx & 31;
            const bool v  = (kt + j < k_end);
            const int pos = v ? (kt + j) : 0;
            const uint4* src = reinterpret_cast<const uint4*>(d_v + (static_cast<size_t>(pos) * H_sub + h) * 256) + c8;
            cp_async_cg_16(&sm_v[j][(c8 ^ (j & 7)) * 8], src, v);
        }
        cp_async_commit();
    };

    if (n_tiles > 0) {
        issue_k(k_begin);
        cp_async_wait<0>();
        __syncthreads();
    }

    const float sink_l2 = __bfloat162float(d_sinks[h_glob]) * kLog2E;
    float m_reg0 = sink_l2, l_reg0 = 1.0f;
    float m_reg8 = sink_l2, l_reg8 = 1.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    const int lk_r = lane & 7;
    const int lk_h = (lane >> 3) & 1;
    const int rm_r0 = m0 + qoff + g;
    const int rm_r8 = rm_r0 + 8;
    const int qp_r0 = q_start_in_kv + rm_r0;
    const int qp_r8 = q_start_in_kv + rm_r8;
    const int kmin0 = (window > 0 && qp_r0 + 1 > window) ? (qp_r0 + 1 - window) : 0;
    const int kmin8 = (window > 0 && qp_r8 + 1 > window) ? (qp_r8 + 1 - window) : 0;

    #pragma unroll 1
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kt = k_begin + tile * 32;
        const int kn = min(32, k_end - kt);

        issue_v(kt);

        float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c8 = d_wid * 8 + ks * 2 + lk_h;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = nt * 8 + lk_r;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sm_k[kr][(c8 ^ (kr & 7)) * 8]);
                mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                  rq[ks][0], rq[ks][1], rq[ks][2], rq[ks][3], b0, b1);
            }
        }
#endif
        if (d_wid > 0) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + t * 2;
                sm_s[q_wid][d_wid - 1][g][c0]         = s0[nt];
                sm_s[q_wid][d_wid - 1][g][c0 + 1]     = s1[nt];
                sm_s[q_wid][d_wid - 1][g + 8][c0]     = s2[nt];
                sm_s[q_wid][d_wid - 1][g + 8][c0 + 1] = s3[nt];
            }
        }
        __syncthreads();

        // 4-lane warp-register online softmax in d_wid == 0 (0 SMEM reads/writes for m/l!)
        if (d_wid == 0) {
            float rmax0 = -1e38f, rmax8 = -1e38f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + t * 2;
                const int c1 = c0 + 1;
                const int kp0 = kt + c0, kp1 = kt + c1;
                const float v0a = s0[nt] + sm_s[q_wid][0][g][c0] + sm_s[q_wid][1][g][c0] + sm_s[q_wid][2][g][c0];
                const float v1a = s1[nt] + sm_s[q_wid][0][g][c1] + sm_s[q_wid][1][g][c1] + sm_s[q_wid][2][g][c1];
                const float v0b = s2[nt] + sm_s[q_wid][0][g + 8][c0] + sm_s[q_wid][1][g + 8][c0] + sm_s[q_wid][2][g + 8][c0];
                const float v1b = s3[nt] + sm_s[q_wid][0][g + 8][c1] + sm_s[q_wid][1][g + 8][c1] + sm_s[q_wid][2][g + 8][c1];
                s0[nt] = (rm_r0 < M && c0 < kn && kp0 >= kmin0 && kp0 <= qp_r0) ? (v0a * scale_l2) : -1e38f;
                s1[nt] = (rm_r0 < M && c1 < kn && kp1 >= kmin0 && kp1 <= qp_r0) ? (v1a * scale_l2) : -1e38f;
                s2[nt] = (rm_r8 < M && c0 < kn && kp0 >= kmin8 && kp0 <= qp_r8) ? (v0b * scale_l2) : -1e38f;
                s3[nt] = (rm_r8 < M && c1 < kn && kp1 >= kmin8 && kp1 <= qp_r8) ? (v1b * scale_l2) : -1e38f;
                rmax0 = fmaxf(rmax0, fmaxf(s0[nt], s1[nt]));
                rmax8 = fmaxf(rmax8, fmaxf(s2[nt], s3[nt]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax8 = fmaxf(rmax8, __shfl_xor_sync(0xFFFFFFFFu, rmax8, 1));
            rmax8 = fmaxf(rmax8, __shfl_xor_sync(0xFFFFFFFFu, rmax8, 2));

            const float m_new0 = fmaxf(m_reg0, rmax0);
            const float m_new8 = fmaxf(m_reg8, rmax8);
            const float al0    = exp2f(m_reg0 - m_new0);
            const float al8    = exp2f(m_reg8 - m_new8);

            float psum0 = 0.0f, psum8 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + t * 2;
                const float p0a = (s0[nt] > -1e37f) ? exp2f(s0[nt] - m_new0) : 0.0f;
                const float p1a = (s1[nt] > -1e37f) ? exp2f(s1[nt] - m_new0) : 0.0f;
                const float p0b = (s2[nt] > -1e37f) ? exp2f(s2[nt] - m_new8) : 0.0f;
                const float p1b = (s3[nt] > -1e37f) ? exp2f(s3[nt] - m_new8) : 0.0f;
                psum0 += (p0a + p1a);
                psum8 += (p0b + p1b);
                *reinterpret_cast<__nv_bfloat162*>(&sm_p[q_wid][g][c0])     = __floats2bfloat162_rn(p0a, p1a);
                *reinterpret_cast<__nv_bfloat162*>(&sm_p[q_wid][g + 8][c0]) = __floats2bfloat162_rn(p0b, p1b);
            }
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
            psum8 += __shfl_xor_sync(0xFFFFFFFFu, psum8, 1);
            psum8 += __shfl_xor_sync(0xFFFFFFFFu, psum8, 2);
            m_reg0 = m_new0;
            m_reg8 = m_new8;
            l_reg0 = fmaf(l_reg0, al0, psum0);
            l_reg8 = fmaf(l_reg8, al8, psum8);
            if (t == 0) {
                sm_alpha[qoff + g]     = al0;
                sm_alpha[qoff + g + 8] = al8;
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        if (tile + 1 < n_tiles) {
            issue_k(kt + 32);
        }

        const float a_r0 = sm_alpha[qoff + g];
        const float a_r8 = sm_alpha[qoff + g + 8];
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int lp_r = lane & 15;
        const int lp_h = (lane >> 4) * 8;
        #pragma unroll
        for (int ks_p = 0; ks_p < 2; ++ks_p) {
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &sm_p[q_wid][lp_r][ks_p * 16 + lp_h]);
            const int vr = ks_p * 16 + lp_r;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &sm_v[vr][((d_wid * 8 + dn) ^ (vr & 7)) * 8]);
                mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
#endif
        if (tile + 1 < n_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (d_wid == 0 && t == 0) {
        sm_l[qoff + g]     = l_reg0;
        sm_l[qoff + g + 8] = l_reg8;
    }
    __syncthreads();

    const int d_base = d_wid * 64;
    const float inv0 = (rm_r0 < M && sm_l[qoff + g]     > 0.0f) ? (1.0f / sm_l[qoff + g])     : 0.0f;
    const float inv8 = (rm_r8 < M && sm_l[qoff + g + 8] > 0.0f) ? (1.0f / sm_l[qoff + g + 8]) : 0.0f;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int col0 = d_base + dn * 8 + t * 2;
        if (rm_r0 < M) {
            const size_t idx0  = (static_cast<size_t>(rm_r0) * H_q_total + h_glob) * 256 + col0;
            const size_t gidx0 = static_cast<size_t>(rm_r0) * gate_stride + static_cast<size_t>(h_glob) * 256 + col0;
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d_gate + gidx0));
            *reinterpret_cast<__nv_bfloat162*>(d_attn_out + idx0) =
                __floats2bfloat162_rn((o0[dn] * inv0) * sig(gf.x), (o1[dn] * inv0) * sig(gf.y));
        }
        if (rm_r8 < M) {
            const size_t idx8  = (static_cast<size_t>(rm_r8) * H_q_total + h_glob) * 256 + col0;
            const size_t gidx8 = static_cast<size_t>(rm_r8) * gate_stride + static_cast<size_t>(h_glob) * 256 + col0;
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d_gate + gidx8));
            *reinterpret_cast<__nv_bfloat162*>(d_attn_out + idx8) =
                __floats2bfloat162_rn((o2[dn] * inv8) * sig(gf.x), (o3[dn] * inv8) * sig(gf.y));
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_swa_unabsorbed_fa_bf16_tc(
    const __nv_bfloat16* __restrict__ d_q,        // [M, H_q_total, 256]
    const __nv_bfloat16* __restrict__ d_k_nope,   // [kv_rows, H, 192]
    const __nv_bfloat16* __restrict__ d_k_pe,     // [kv_rows, 64]
    const __nv_bfloat16* __restrict__ d_v,        // [kv_rows, H, 256]
    const __nv_bfloat16* __restrict__ d_sinks,    // [H_q_total]
    const __nv_bfloat16* __restrict__ d_gate,     // [M, gate_stride]
    __nv_bfloat16*       __restrict__ d_attn_out, // [M, H_q_total, 256]
    int M, int H, int h_offset, int H_q_total, int q_start_in_kv, int kv_rows, int window, float scale, int gate_stride)
{
    const int m0 = blockIdx.x * 32;
    const int h  = blockIdx.y;
    if (h >= H || m0 >= M) return;
    const int h_glob = h_offset + h;
    const int bm_cur = min(32, M - m0);

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int q_wid = wid >> 2;   // 0..1 -> 16 queries each
    const int d_wid = wid & 3;    // 0..3 -> 64 dims each (= 256 dims)
    const int lane  = tid & 31;
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    __shared__ __nv_bfloat16 sm_q[32][264];    // 16,896 B
    __shared__ __nv_bfloat16 sm_k[16][264];    //  8,448 B
    __shared__ __nv_bfloat16 sm_v[16][264];    //  8,448 B
    __shared__ float         sm_s[2][4][16][16]; // 8,192 B
    __shared__ __nv_bfloat16 sm_p[2][16][16];  //  1,024 B
    __shared__ float         sm_m[32];
    __shared__ float         sm_l[32];
    __shared__ float         sm_alpha[32];

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_l2 = scale * kLog2E;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int idx = tid + pass * 256;
        const int r   = idx >> 5;
        const int c8  = idx & 31;
        const int rm  = m0 + r;
        reinterpret_cast<uint4*>(&sm_q[r][0])[c8] = (rm < M)
            ? __ldg(reinterpret_cast<const uint4*>(d_q + (static_cast<size_t>(rm) * H_q_total + h_glob) * 256) + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
        sm_m[tid] = __bfloat162float(d_sinks[h_glob]) * kLog2E;
        sm_l[tid] = 1.0f;
    }

    const int q_pos_min = q_start_in_kv + m0;
    const int q_pos_max = q_start_in_kv + m0 + bm_cur - 1;
    const int k_begin   = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int k_end     = min(kv_rows, q_pos_max + 1);
    const int n_tiles   = (k_end > k_begin) ? ((k_end - k_begin + 15) >> 4) : 0;

    auto issue_k = [&](int kt) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int j   = idx >> 5;
            const int c8  = idx & 31;
            const bool v  = (kt + j < k_end);
            const int pos = v ? (kt + j) : 0;
            const uint4* src = (c8 < 24)
                ? (reinterpret_cast<const uint4*>(d_k_nope + (static_cast<size_t>(pos) * H + h) * 192) + c8)
                : (reinterpret_cast<const uint4*>(d_k_pe   + static_cast<size_t>(pos) * 64) + (c8 - 24));
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_k[j][0])[c8], src, v);
        }
        cp_async_commit();
    };

    auto issue_v = [&](int kt) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int j   = idx >> 5;
            const int c8  = idx & 31;
            const bool v  = (kt + j < k_end);
            const int pos = v ? (kt + j) : 0;
            const uint4* src = reinterpret_cast<const uint4*>(d_v + (static_cast<size_t>(pos) * H + h) * 256) + c8;
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_v[j][0])[c8], src, v);
        }
        cp_async_commit();
    };

    if (n_tiles > 0) {
        issue_k(k_begin);
        cp_async_wait<0>();
    }
    __syncthreads();

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int qoff   = q_wid * 16;
    const int d_base = d_wid * 64;
    const int lq_r   = qoff + (lane & 15);
    const int lq_c   = (lane >> 4) * 8;
    const int lk_r   = lane & 7;
    const int lk_c   = ((lane >> 3) & 1) * 8;

    #pragma unroll 1
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kt = k_begin + tile * 16;
        const int kn = min(16, k_end - kt);

        issue_v(kt);

        float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kcol = d_base + ks * 16;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sm_q[lq_r][kcol + lq_c]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sm_k[nt * 8 + lk_r][kcol + lk_c]);
                mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sm_s[q_wid][d_wid][g][nt * 8 + t * 2]         = s0[nt];
            sm_s[q_wid][d_wid][g][nt * 8 + t * 2 + 1]     = s1[nt];
            sm_s[q_wid][d_wid][g + 8][nt * 8 + t * 2]     = s2[nt];
            sm_s[q_wid][d_wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
        }
        __syncthreads();

        {
            const int r = tid >> 4;
            const int c = tid & 15;
            const int k_pos = kt + c;
            #pragma unroll
            for (int qg = 0; qg < 2; ++qg) {
                const int qr = qg * 16 + r;
                const int rm = m0 + qr;
                const int q_pos = q_start_in_kv + rm;
                const int my_k_min = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
                float val = -1e38f;
                if (rm < M && c < kn && k_pos >= my_k_min && k_pos <= q_pos) {
                    float sum = sm_s[qg][0][r][c] + sm_s[qg][1][r][c] + sm_s[qg][2][r][c] + sm_s[qg][3][r][c];
                    val = sum * scale_l2;
                }
                float rmax = val;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

                const float m_old = sm_m[qr];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = exp2f(m_old - m_new);
                const float p     = (val > -1e37f) ? exp2f(val - m_new) : 0.0f;
                float psum = p;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

                sm_p[qg][r][c] = __float2bfloat16_rn(p);
                if (c == 0) {
                    sm_m[qr]     = m_new;
                    sm_l[qr]     = fmaf(sm_l[qr], alpha, psum);
                    sm_alpha[qr] = alpha;
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        if (tile + 1 < n_tiles) {
            issue_k(kt + 16);
        }

        const float a_r0 = sm_alpha[qoff + g];
        const float a_r8 = sm_alpha[qoff + g + 8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &sm_p[q_wid][lane & 15][lq_c]);
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, &sm_v[lane & 15][d_base + dn * 8]);
            mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
        }
#endif
        if (tile + 1 < n_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int rm0 = m0 + qoff + g;
    const int rm8 = rm0 + 8;
    const float inv0 = (rm0 < M && sm_l[qoff + g]     > 0.0f) ? (1.0f / sm_l[qoff + g])     : 0.0f;
    const float inv8 = (rm8 < M && sm_l[qoff + g + 8] > 0.0f) ? (1.0f / sm_l[qoff + g + 8]) : 0.0f;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int col0 = d_base + dn * 8 + t * 2;
        if (rm0 < M) {
            const size_t idx0 = (static_cast<size_t>(rm0) * H_q_total + h_glob) * 256 + col0;
            const size_t gidx0 = static_cast<size_t>(rm0) * gate_stride + static_cast<size_t>(h_glob) * 256 + col0;
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d_gate + gidx0));
            *reinterpret_cast<__nv_bfloat162*>(d_attn_out + idx0) =
                __floats2bfloat162_rn((o0[dn] * inv0) * sig(gf.x), (o1[dn] * inv0) * sig(gf.y));
        }
        if (rm8 < M) {
            const size_t idx8 = (static_cast<size_t>(rm8) * H_q_total + h_glob) * 256 + col0;
            const size_t gidx8 = static_cast<size_t>(rm8) * gate_stride + static_cast<size_t>(h_glob) * 256 + col0;
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d_gate + gidx8));
            *reinterpret_cast<__nv_bfloat162*>(d_attn_out + idx8) =
                __floats2bfloat162_rn((o2[dn] * inv8) * sig(gf.x), (o3[dn] * inv8) * sig(gf.y));
        }
    }
}

__global__ __launch_bounds__(256)
void k_unpack_swa_kv_split(
    const __nv_bfloat16* __restrict__ packed, // [kv_rows, 576]
    __nv_bfloat16* __restrict__ c_kv_out,     // [kv_rows, 512]
    __nv_bfloat16* __restrict__ k_pe_out,     // [kv_rows, 64]
    int kv_rows)
{
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= kv_rows) return;
    const uint4* src = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(r) * 576);
    if (tid < 64) reinterpret_cast<uint4*>(c_kv_out + static_cast<size_t>(r) * 512)[tid] = src[tid];
    if (tid < 8)  reinterpret_cast<uint4*>(k_pe_out + static_cast<size_t>(r) * 64)[tid]  = src[64 + tid];
}

__global__ __launch_bounds__(128)
void k_rope_qb_inplace(
    __nv_bfloat16* __restrict__ q_b,      // [M, H, 256]
    const float*   __restrict__ inv_freq, // [32]
    int M, int H, int pos_offset,
    const int32_t* __restrict__ d_mrope_pos,
    int mrope_stride)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return;
    __nv_bfloat16* rp = q_b + (static_cast<size_t>(m) * H + h) * kQkHeadDim + kQkNopeDim;
    int eff_pos = pos_offset + m;
    if (d_mrope_pos) {
        const int axis = (lane < 30) ? (lane % 3) : 0;
        eff_pos = d_mrope_pos[static_cast<size_t>(axis) * mrope_stride + m];
    }
    const float pos = static_cast<float>(eff_pos);
    float s, c;
    sincosf(pos * __ldg(&inv_freq[lane]), &s, &c);
    const float xe = __bfloat162float(rp[lane * 2]);
    const float xo = __bfloat162float(rp[lane * 2 + 1]);
    rp[lane * 2]     = __float2bfloat16_rn(xe * c - xo * s);
    rp[lane * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// ============================================================================
// Part D: Wave 6C DP-Prefill SWA & DSA KV Pack/Unpack Helpers
// ============================================================================

__global__ __launch_bounds__(256)
void k_pack_swa_kv(
    const __nv_bfloat16* __restrict__ c_kv, const __nv_bfloat16* __restrict__ k_pe,
    __nv_bfloat16* __restrict__ packed, int M)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    uint4* dst = reinterpret_cast<uint4*>(packed + static_cast<size_t>(m) * 576);
    if (tid < 64) dst[tid]      = reinterpret_cast<const uint4*>(c_kv + static_cast<size_t>(m) * 512)[tid];
    if (tid < 8)  dst[64 + tid] = reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(m) * 64)[tid];
}

__global__ __launch_bounds__(256)
void k_gather_swa_ring_to_packed(
    const __nv_bfloat16* __restrict__ c_kv_ring, const __nv_bfloat16* __restrict__ k_pe_ring,
    __nv_bfloat16* __restrict__ packed, int start_pos, int count, int ring_cap)
{
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= count) return;
    const int slot = (start_pos + r) % ring_cap;
    uint4* dst = reinterpret_cast<uint4*>(packed + static_cast<size_t>(r) * 576);
    if (tid < 64) dst[tid]      = reinterpret_cast<const uint4*>(c_kv_ring + static_cast<size_t>(slot) * 512)[tid];
    if (tid < 8)  dst[64 + tid] = reinterpret_cast<const uint4*>(k_pe_ring + static_cast<size_t>(slot) * 64)[tid];
}

__global__ __launch_bounds__(256)
void k_scatter_packed_to_swa_ring(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ c_kv_ring, __nv_bfloat16* __restrict__ k_pe_ring,
    int start_pos, int count, int ring_cap)
{
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= count) return;
    const int slot = (start_pos + r) % ring_cap;
    const uint4* src = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(r) * 576);
    if (tid < 64) reinterpret_cast<uint4*>(c_kv_ring + static_cast<size_t>(slot) * 512)[tid] = src[tid];
    if (tid < 8)  reinterpret_cast<uint4*>(k_pe_ring + static_cast<size_t>(slot) * 64)[tid]  = src[64 + tid];
}

__global__ __launch_bounds__(256)
void k_pack_dsa_kv_ktok(
    const __nv_bfloat16* __restrict__ c_kv, const __nv_bfloat16* __restrict__ k_pe,
    const __nv_bfloat16* __restrict__ ix_ktok, __nv_bfloat16* __restrict__ packed, int M)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    uint4* dst = reinterpret_cast<uint4*>(packed + static_cast<size_t>(m) * 704);
    if (tid < 64) dst[tid]      = reinterpret_cast<const uint4*>(c_kv    + static_cast<size_t>(m) * 512)[tid];
    if (tid < 8)  dst[64 + tid] = reinterpret_cast<const uint4*>(k_pe    + static_cast<size_t>(m) * 64)[tid];
    if (tid < 16) dst[72 + tid] = reinterpret_cast<const uint4*>(ix_ktok + static_cast<size_t>(m) * 128)[tid];
}

__global__ __launch_bounds__(256)
void k_unpack_dsa_kv_ktok(
    const __nv_bfloat16* __restrict__ packed,
    __nv_bfloat16* __restrict__ c_kv_cache, __nv_bfloat16* __restrict__ k_pe_cache,
    __nv_bfloat16* __restrict__ ix_ktok_all, int M_valid, int prev_len)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M_valid) return;
    const int pos = prev_len + m;
    const uint4* src = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(m) * 704);
    if (tid < 64) reinterpret_cast<uint4*>(c_kv_cache  + static_cast<size_t>(pos) * 512)[tid] = src[tid];
    if (tid < 8)  reinterpret_cast<uint4*>(k_pe_cache  + static_cast<size_t>(pos) * 64)[tid]  = src[64 + tid];
    if (tid < 16) reinterpret_cast<uint4*>(ix_ktok_all + static_cast<size_t>(m)   * 128)[tid] = src[72 + tid];
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_index_pool_r4(
    const __nv_bfloat16* d_tok_keys, const float* d_val_w, const float* d_gate_w,
    const float* d_ape, const float* d_key_norm_w, const float* d_inv_freq,
    __nv_bfloat16* d_grp_out, int groups, int base_pos, float eps, cudaStream_t stream,
    const int32_t* d_mrope_pos, int mrope_stride)
{
    if (groups <= 0) return;
    k_index_pool_r4<<<(groups + 3) / 4, 256, 0, stream>>>(
        d_tok_keys, d_val_w, d_gate_w, d_ape, d_key_norm_w, d_inv_freq, d_grp_out,
        groups, base_pos, eps, nullptr, 0, d_mrope_pos, mrope_stride);
}

void launch_dsa_tail_and_pool_meta(
    const __nv_bfloat16* d_ix_ktok, __nv_bfloat16* d_tail_keys, __nv_bfloat16* d_ix_kfull,
    __nv_bfloat16* d_saved_tok_keys,
    const float* d_val_w, const float* d_gate_w, const float* d_ape,
    const float* d_key_norm_w, const float* d_inv_freq, __nv_bfloat16* d_grp_keys,
    const GraphStepMeta* d_meta, int M, float eps, cudaStream_t stream)
{
    k_dsa_tail_prep_meta<<<1, 256, 0, stream>>>(
        d_ix_ktok, d_tail_keys, d_ix_kfull, d_saved_tok_keys, d_meta, M);
    int max_grps = (3 + M) / kIdxCompressRatio;
    if (max_grps > 0) {
        k_index_pool_r4<<<(max_grps + 3) / 4, 256, 0, stream>>>(
            d_ix_kfull, d_val_w, d_gate_w, d_ape, d_key_norm_w, d_inv_freq, d_grp_keys,
            0, 0, eps, d_meta, M);
    }
}

void launch_dsa_tail_and_pool_batched(
    const __nv_bfloat16* d_ix_ktok, __nv_bfloat16* d_tail_keys_pool,
    const float* d_val_w, const float* d_gate_w, const float* d_ape,
    const float* d_key_norm_w, const float* d_inv_freq, __nv_bfloat16* d_grp_keys_pool,
    const BatchStepMeta* d_bmeta, int B, int grp_stride, float eps, cudaStream_t stream)
{
    if (B <= 0) return;
    k_dsa_tail_and_pool_batched<<<B, 256, 0, stream>>>(
        d_ix_ktok, d_tail_keys_pool, d_val_w, d_gate_w, d_ape, d_key_norm_w, d_inv_freq,
        d_grp_keys_pool, d_bmeta, B, grp_stride, eps);
}

void launch_indexer_q_rope(
    __nv_bfloat16* d_q, const float* d_inv_freq, int M, int pos_offset, cudaStream_t stream,
    const int32_t* d_pos_ptr, bool per_row_pos,
    const int32_t* d_mrope_pos, int mrope_stride)
{
    int total = M * kIdxNumHeads * 32;
    k_indexer_q_rope<<<(total + 255) / 256, 256, 0, stream>>>(d_q, d_inv_freq, M, pos_offset, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
}

void launch_indexer_score_topk_expand(
    const __nv_bfloat16* d_ix_q, const __nv_bfloat16* d_ix_w, const __nv_bfloat16* d_grp_keys,
    float* d_scores, int32_t* d_tok_ids, int M, int prev_len, int g_total, int hist_k, cudaStream_t stream)
{
    if (M > 16) {
        k_indexer_scores_tc<<<dim3((g_total + 127) / 128, (M + 15) / 16), 128, 0, stream>>>(
            d_ix_q, d_ix_w, d_grp_keys, d_scores, M, prev_len, g_total, hist_k);
    } else {
        k_indexer_scores<<<dim3((g_total + 7) / 8, M), 256, 0, stream>>>(
            d_ix_q, d_ix_w, d_grp_keys, d_scores, M, prev_len, g_total);
    }
    k_indexer_topk_expand<<<M, 256, 0, stream>>>(
        d_scores, d_tok_ids, M, prev_len, g_total, hist_k, nullptr, nullptr, 0);
}

void launch_indexer_score_topk_expand_meta(
    const __nv_bfloat16* d_ix_q, const __nv_bfloat16* d_ix_w, const __nv_bfloat16* d_grp_keys,
    float* d_scores, int32_t* d_tok_ids, const GraphStepMeta* d_meta, int M, int hist_k, cudaStream_t stream)
{
    k_indexer_scores_meta<<<dim3(96, M), 256, 0, stream>>>(
        d_ix_q, d_ix_w, d_grp_keys, d_scores, d_meta, M);
    k_indexer_topk_expand<<<M, 256, 0, stream>>>(
        d_scores, d_tok_ids, M, 0, 0, hist_k, d_meta, nullptr, 0);
}

void launch_indexer_score_topk_batched(
    const __nv_bfloat16* d_ix_q, const __nv_bfloat16* d_ix_w, const __nv_bfloat16* d_grp_keys_pool,
    float* d_scores, int32_t* d_tok_ids, const BatchStepMeta* d_bmeta, int B, int grp_stride, cudaStream_t stream)
{
    if (B <= 0) return;
    k_indexer_scores_batched<<<dim3(96, B), 256, 0, stream>>>(
        d_ix_q, d_ix_w, d_grp_keys_pool, d_scores, d_bmeta, B, grp_stride);
    k_indexer_topk_expand<<<B, 256, 0, stream>>>(
        d_scores, d_tok_ids, B, 0, 0, kIdxHistTopK, nullptr, d_bmeta, grp_stride);
}

void launch_kv_append(
    const __nv_bfloat16* d_c_kv_cur, const __nv_bfloat16* d_k_pe_cur,
    __nv_bfloat16* d_c_kv_cache, __nv_bfloat16* d_k_pe_cache,
    int M, int prev_len, int ring_cap, cudaStream_t stream,
    const int32_t* d_pos_ptr, const int32_t* d_slot_ids, int kv_slot_stride)
{
    k_kv_append<<<M, 256, 0, stream>>>(
        d_c_kv_cur, d_k_pe_cur, d_c_kv_cache, d_k_pe_cache, M, prev_len, ring_cap, d_pos_ptr, d_slot_ids, kv_slot_stride);
}

void launch_absorbed_flash_mla(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe,
    const __nv_bfloat16* d_c_kv_cache, const __nv_bfloat16* d_k_pe_cache,
    const __nv_bfloat16* d_sinks, const int32_t* d_sparse_ids,
    __nv_bfloat16* d_out_lat, float* d_split_scratch,
    int M, int H, int prev_len, int topk, int window, int ring_cap,
    float scale, cudaStream_t stream,
    const int32_t* d_pos_ptr,
    const int32_t* d_topk_ptr,
    const int32_t* d_slot_ids,
    int kv_slot_stride)
{
    if (M <= 16) {
        // Fixed 32-token split stride for <=512 KV, 128 for <=2048 (100% independent of M -> 0-ULP + CUDA-Graph safe!)
        int num_splits = 16;
        if (!d_pos_ptr && !d_topk_ptr && !d_slot_ids) {
            int max_k = d_sparse_ids ? topk : ((window > 0) ? min(prev_len + M, window) : (prev_len + M));
            // Rows of one step pick their stride alone: a first row still at <=512 KV (stride 32) needs all 16 splits when the last row is past 512
            int min_k = d_sparse_ids ? topk : ((window > 0) ? min(prev_len + 1, window) : (prev_len + 1));
            num_splits = (max_k <= 512)
                ? std::max(1, std::min(16, (max_k + 31) / 32))
                : ((min_k > 512 && max_k <= 2048) ? std::max(1, std::min(16, (max_k + 127) / 128)) : 16);
        }
        k_mla_splitk_pass1<<<dim3(num_splits, H, M), 256, 0, stream>>>(
            d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sparse_ids, d_split_scratch,
            M, H, prev_len, topk, window, ring_cap, num_splits, scale, d_pos_ptr, d_topk_ptr,
            d_slot_ids, kv_slot_stride);
        k_mla_splitk_merge<<<dim3(H, M), 256, 0, stream>>>(
            d_split_scratch, d_sinks, d_out_lat, M, H, num_splits);
    } else if (d_sparse_ids) {
        if (H <= 8) {
            k_mla_prefill_sparse_h8_tc<<<M, 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks, d_sparse_ids,
                d_out_lat, M, H, topk, scale);
        } else {
            k_mla_prefill_sparse_tc<<<dim3(M, (H + 15) / 16), 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks, d_sparse_ids,
                d_out_lat, M, H, topk, scale);
        }
    } else {
        static bool dense_smem_set = false;
        if (!dense_smem_set) {
            cudaFuncSetAttribute(k_mla_prefill_dense_tc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDenseMlaSmemBytes));
            dense_smem_set = true;
        }
        // Head-swizzled grid (blockIdx.x=h, blockIdx.y=m0/32) -> all H heads share KV in L2!
        k_mla_prefill_dense_tc<<<dim3(H, (M + 31) / 32), 256, kDenseMlaSmemBytes, stream>>>(
            d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks,
            d_out_lat, M, H, prev_len, window, ring_cap, scale);
    }
}

void launch_quant_kv_bf16_to_fp8(
    const __nv_bfloat16* d_c_kv_cache, const __nv_bfloat16* d_k_pe_cache,
    uint8_t* d_kv_f8, float2* d_kv_sc,
    int n_rows, int start_pos, int ring_cap, cudaStream_t stream)
{
    if (n_rows <= 0) return;
    k_quant_kv_bf16_to_fp8<<<(n_rows + 7) / 8, 256, 0, stream>>>(
        d_c_kv_cache, d_k_pe_cache, d_kv_f8, d_kv_sc, n_rows, start_pos, ring_cap);
}

void launch_quant_packed_kv_bf16_to_fp8(
    const __nv_bfloat16* d_packed_kv, uint8_t* d_kv_f8, float2* d_kv_sc,
    int n_rows, cudaStream_t stream)
{
    if (n_rows <= 0) return;
    k_quant_packed_kv_bf16_to_fp8<<<(n_rows + 7) / 8, 256, 0, stream>>>(
        d_packed_kv, d_kv_f8, d_kv_sc, n_rows);
}

void launch_absorbed_flash_mla_fp8(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe,
    const uint8_t* d_kv_f8, const float2* d_kv_sc,
    const __nv_bfloat16* d_sinks, const int32_t* d_sparse_ids,
    __nv_bfloat16* d_out_lat,
    int M, int H, int prev_len, int kv_rows, int topk, int window,
    float scale, cudaStream_t stream)
{
    if (d_sparse_ids) {
        if (H > 16) {
            static const bool use_bn64 = []() {
                const char* s = std::getenv("HY41_MLA_BN64");
                return (s == nullptr) || (s[0] != '0');
            }();
            if (use_bn64 && topk <= 4096) {
                static bool sp64_smem_set = false;
                if (!sp64_smem_set) {
                    cudaFuncSetAttribute(k_mla_prefill_sparse_fp8_h32_bn64, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kSparseFp8H32Bn64MlaSmemBytes));
                    sp64_smem_set = true;
                }
                k_mla_prefill_sparse_fp8_h32_bn64<<<dim3(M, (H + 31) / 32), 512, kSparseFp8H32Bn64MlaSmemBytes, stream>>>(
                    d_q_abs, d_q_pe, d_kv_f8, d_kv_sc, d_sinks, d_sparse_ids,
                    d_out_lat, M, H, kv_rows, topk, scale);
            } else {
                static bool sp32_smem_set = false;
                if (!sp32_smem_set) {
                    cudaFuncSetAttribute(k_mla_prefill_sparse_fp8_h32_tc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kSparseFp8H32MlaSmemBytes));
                    sp32_smem_set = true;
                }
                k_mla_prefill_sparse_fp8_h32_tc<<<dim3(M, (H + 31) / 32), 256, kSparseFp8H32MlaSmemBytes, stream>>>(
                    d_q_abs, d_q_pe, d_kv_f8, d_kv_sc, d_sinks, d_sparse_ids,
                    d_out_lat, M, H, kv_rows, topk, scale);
            }
        } else {
            static bool sp_smem_set = false;
            if (!sp_smem_set) {
                cudaFuncSetAttribute(k_mla_prefill_sparse_fp8_tc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kSparseFp8MlaSmemBytes));
                sp_smem_set = true;
            }
            k_mla_prefill_sparse_fp8_tc<<<dim3(M, (H + 15) / 16), 256, kSparseFp8MlaSmemBytes, stream>>>(
                d_q_abs, d_q_pe, d_kv_f8, d_kv_sc, d_sinks, d_sparse_ids,
                d_out_lat, M, H, kv_rows, topk, scale);
        }
    } else {
        static bool dn_smem_set = false;
        if (!dn_smem_set) {
            cudaFuncSetAttribute(k_mla_prefill_dense_fp8_tc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDenseFp8MlaSmemBytes));
            dn_smem_set = true;
        }
        k_mla_prefill_dense_fp8_tc<<<dim3(H, (M + 31) / 32), 256, kDenseFp8MlaSmemBytes, stream>>>(
            d_q_abs, d_q_pe, d_kv_f8, d_kv_sc, d_sinks,
            d_out_lat, M, H, prev_len, kv_rows, window, scale);
    }
}

void launch_unpack_swa_kv_split(
    const __nv_bfloat16* d_packed_576,
    __nv_bfloat16* d_c_kv_out, __nv_bfloat16* d_k_pe_out,
    int kv_rows, cudaStream_t stream)
{
    if (kv_rows <= 0) return;
    k_unpack_swa_kv_split<<<kv_rows, 256, 0, stream>>>(d_packed_576, d_c_kv_out, d_k_pe_out, kv_rows);
}

void launch_rope_qb_inplace(
    __nv_bfloat16* d_q_b, const float* d_inv_freq,
    int M, int H, int pos_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos, int mrope_stride)
{
    if (M <= 0 || H <= 0) return;
    k_rope_qb_inplace<<<dim3((H + 3) / 4, M), 128, 0, stream>>>(d_q_b, d_inv_freq, M, H, pos_offset, d_mrope_pos, mrope_stride);
}

void launch_swa_unabsorbed_fa_bf16(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k_nope,
    const __nv_bfloat16* d_k_pe, const __nv_bfloat16* d_v,
    const __nv_bfloat16* d_sinks, const __nv_bfloat16* d_gate,
    __nv_bfloat16* d_attn_out,
    int M, int H, int q_start_in_kv, int kv_rows, int window,
    float scale, cudaStream_t stream,
    int gate_stride,
    int h_offset,
    int H_q_total)
{
    if (M <= 0 || H <= 0) return;
    const int hq = (H_q_total > 0) ? H_q_total : H;
    const int gs = (gate_stride > 0) ? gate_stride : (hq * 256);
    static const bool use_bn32 = []() {
        const char* s = std::getenv("HY41_SWA_BN32");
        return (s == nullptr) || (s[0] != '0');
    }();
    if (use_bn32) {
        k_swa_unabsorbed_fa_bf16_tc_bn32<<<dim3((M + 31) / 32, H), 256, 0, stream>>>(
            d_q, d_k_nope, d_k_pe, d_v, d_sinks, d_gate, d_attn_out,
            M, H, h_offset, hq, q_start_in_kv, kv_rows, window, scale, gs);
    } else {
        k_swa_unabsorbed_fa_bf16_tc<<<dim3((M + 31) / 32, H), 256, 0, stream>>>(
            d_q, d_k_nope, d_k_pe, d_v, d_sinks, d_gate, d_attn_out,
            M, H, h_offset, hq, q_start_in_kv, kv_rows, window, scale, gs);
    }
}

void launch_pack_swa_kv(
    const __nv_bfloat16* d_c_kv, const __nv_bfloat16* d_k_pe,
    __nv_bfloat16* d_packed_576, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    k_pack_swa_kv<<<M, 256, 0, stream>>>(d_c_kv, d_k_pe, d_packed_576, M);
}

void launch_gather_swa_ring_to_packed(
    const __nv_bfloat16* d_c_kv_ring, const __nv_bfloat16* d_k_pe_ring,
    __nv_bfloat16* d_packed_576, int start_pos, int count, int ring_cap, cudaStream_t stream)
{
    if (count <= 0) return;
    k_gather_swa_ring_to_packed<<<count, 256, 0, stream>>>(
        d_c_kv_ring, d_k_pe_ring, d_packed_576, start_pos, count, ring_cap);
}

void launch_scatter_packed_to_swa_ring(
    const __nv_bfloat16* d_packed_576,
    __nv_bfloat16* d_c_kv_ring, __nv_bfloat16* d_k_pe_ring,
    int start_pos, int count, int ring_cap, cudaStream_t stream)
{
    if (count <= 0) return;
    k_scatter_packed_to_swa_ring<<<count, 256, 0, stream>>>(
        d_packed_576, d_c_kv_ring, d_k_pe_ring, start_pos, count, ring_cap);
}

void launch_pack_dsa_kv_ktok(
    const __nv_bfloat16* d_c_kv, const __nv_bfloat16* d_k_pe, const __nv_bfloat16* d_ix_ktok,
    __nv_bfloat16* d_packed_704, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    k_pack_dsa_kv_ktok<<<M, 256, 0, stream>>>(d_c_kv, d_k_pe, d_ix_ktok, d_packed_704, M);
}

void launch_unpack_dsa_kv_ktok(
    const __nv_bfloat16* d_packed_704,
    __nv_bfloat16* d_c_kv_cache, __nv_bfloat16* d_k_pe_cache, __nv_bfloat16* d_ix_ktok_all,
    int M_valid, int prev_len, cudaStream_t stream)
{
    if (M_valid <= 0) return;
    k_unpack_dsa_kv_ktok<<<M_valid, 256, 0, stream>>>(
        d_packed_704, d_c_kv_cache, d_k_pe_cache, d_ix_ktok_all, M_valid, prev_len);
}

// 12-CTA Batched DSA Indexer Rollback + d_last_post_norm_ copy in ONE launch (0 host syncs!)
__global__ __launch_bounds__(256)
void k_rollback_dsa_batched(
    const RollbackDsaLayerDesc* __restrict__ descs,
    const float*                __restrict__ inv_freq,
    const __nv_bfloat16*        __restrict__ hidden_src,
    __nv_bfloat16*              __restrict__ last_post_norm,
    float eps)
{
    const int li  = blockIdx.x;
    const int tid = threadIdx.x;

    // CTA 0 copies d_last_post_norm_ [3072 BF16 = 384 uint4] concurrently!
    if (li == 0 && hidden_src && last_post_norm) {
        const uint4* hs = reinterpret_cast<const uint4*>(hidden_src);
        uint4*       hd = reinterpret_cast<uint4*>(last_post_norm);
        for (int i = tid; i < (kHidden >> 3); i += 256) hd[i] = hs[i];
    }

    const RollbackDsaLayerDesc D = descs[li];
    // 1. Copy tail_keys [rem, 128] BF16 -> rem * 16 uint4
    if (D.rem > 0) {
        const int n_u4 = D.rem * (kIdxHeadDim >> 3);
        const uint4* src = reinterpret_cast<const uint4*>(D.saved_tok_keys + static_cast<size_t>(D.usable) * kIdxHeadDim);
        uint4*       dst = reinterpret_cast<uint4*>(D.tail_keys_dst);
        for (int i = tid; i < n_u4; i += 256) dst[i] = src[i];
    }
    // 2. Copy last_topk_row [topk_copy_len] int32
    if (D.topk_copy_len > 0 && D.topk_src && D.topk_dst) {
        for (int i = tid; i < D.topk_copy_len; i += 256) D.topk_dst[i] = D.topk_src[i];
    }
    // 3. Re-pool n_new <= 4 groups via bit-exact k_index_pool_r4 math!
    const int ng = D.n_new;
    if (ng <= 0) return;

    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int half_id = tid >> 7;
    const int d       = tid & 127;

    __shared__ float tok_sh[4][4][128];
    __shared__ float vw_sh[128][33];
    __shared__ float gw_sh[128][33];
    __shared__ float pooled_sh[4][128];
    __shared__ float sg_sq[4][4];
    __shared__ float inv_rms_sh[4];

    for (int e = tid; e < 16 * 128; e += 256) {
        int t = e >> 7;
        int col = e & 127;
        int gl = t >> 2;
        int j = t & 3;
        tok_sh[gl][j][col] = (gl < ng)
            ? __bfloat162float(D.saved_tok_keys[(static_cast<size_t>(gl) * 4 + j) * 128 + col])
            : 0.0f;
    }
    __syncthreads();

    const int gA = half_id;
    const int gB = half_id + 2;
    float vA0 = 0, vA1 = 0, vA2 = 0, vA3 = 0;
    float gA0 = __ldg(&D.intra_ape[0 * 128 + d]), gA1 = __ldg(&D.intra_ape[1 * 128 + d]);
    float gA2 = __ldg(&D.intra_ape[2 * 128 + d]), gA3 = __ldg(&D.intra_ape[3 * 128 + d]);
    float vB0 = 0, vB1 = 0, vB2 = 0, vB3 = 0;
    float gB0 = gA0, gB1 = gA1, gB2 = gA2, gB3 = gA3;

    for (int k0 = 0; k0 < 128; k0 += 32) {
        int c  = tid & 31;
        int r0 = tid >> 5;
        #pragma unroll
        for (int rs = 0; rs < 128; rs += 8) {
            int r = rs + r0;
            vw_sh[r][c] = __ldg(&D.key_val_w[r * 128 + k0 + c]);
            gw_sh[r][c] = __ldg(&D.key_gate_w[r * 128 + k0 + c]);
        }
        __syncthreads();
        for (int kk = 0; kk < 32; ++kk) {
            float wv = vw_sh[d][kk];
            float wg = gw_sh[d][kk];
            int k = k0 + kk;
            if (gA < ng) {
                float t0 = tok_sh[gA][0][k], t1 = tok_sh[gA][1][k], t2 = tok_sh[gA][2][k], t3 = tok_sh[gA][3][k];
                vA0 = fmaf(t0, wv, vA0); gA0 = fmaf(t0, wg, gA0);
                vA1 = fmaf(t1, wv, vA1); gA1 = fmaf(t1, wg, gA1);
                vA2 = fmaf(t2, wv, vA2); gA2 = fmaf(t2, wg, gA2);
                vA3 = fmaf(t3, wv, vA3); gA3 = fmaf(t3, wg, gA3);
            }
            if (gB < ng) {
                float t0 = tok_sh[gB][0][k], t1 = tok_sh[gB][1][k], t2 = tok_sh[gB][2][k], t3 = tok_sh[gB][3][k];
                vB0 = fmaf(t0, wv, vB0); gB0 = fmaf(t0, wg, gB0);
                vB1 = fmaf(t1, wv, vB1); gB1 = fmaf(t1, wg, gB1);
                vB2 = fmaf(t2, wv, vB2); gB2 = fmaf(t2, wg, gB2);
                vB3 = fmaf(t3, wv, vB3); gB3 = fmaf(t3, wg, gB3);
            }
        }
        __syncthreads();
    }

    float accA = 0.0f, accB = 0.0f;
    if (gA < ng) {
        float mx = fmaxf(fmaxf(gA0, gA1), fmaxf(gA2, gA3));
        float e0 = expf(gA0 - mx), e1 = expf(gA1 - mx), e2 = expf(gA2 - mx), e3 = expf(gA3 - mx);
        accA = (e0 * vA0 + e1 * vA1 + e2 * vA2 + e3 * vA3) / (e0 + e1 + e2 + e3);
        pooled_sh[gA][d] = accA;
    }
    if (gB < ng) {
        float mx = fmaxf(fmaxf(gB0, gB1), fmaxf(gB2, gB3));
        float e0 = expf(gB0 - mx), e1 = expf(gB1 - mx), e2 = expf(gB2 - mx), e3 = expf(gB3 - mx);
        accB = (e0 * vB0 + e1 * vB1 + e2 * vB2 + e3 * vB3) / (e0 + e1 + e2 + e3);
        pooled_sh[gB][d] = accB;
    }

    float sqA = warp_sum((gA < ng) ? accA * accA : 0.0f);
    float sqB = warp_sum((gB < ng) ? accB * accB : 0.0f);
    if (lane == 0) {
        sg_sq[gA][warp & 3] = sqA;
        sg_sq[gB][warp & 3] = sqB;
    }
    __syncthreads();
    if (tid < ng) {
        float tot = sg_sq[tid][0] + sg_sq[tid][1] + sg_sq[tid][2] + sg_sq[tid][3];
        inv_rms_sh[tid] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    float nw = __ldg(&D.key_norm_w[d]);
    if (gA < ng) pooled_sh[gA][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gA][d] * inv_rms_sh[gA] * nw));
    if (gB < ng) pooled_sh[gB][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gB][d] * inv_rms_sh[gB] * nw));
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int gl = (pass == 0) ? gA : gB;
        if (gl < ng) {
            size_t obase = static_cast<size_t>(gl) * 128;
            if (d < 64) {
                D.grp_keys_dst[obase + d] = __float2bfloat16_rn(pooled_sh[gl][d]);
            } else {
                int rd = d - 64;
                int pair = rd >> 1;
                const double theta = static_cast<double>(D.base_pos + gl * 4) * static_cast<double>(__ldg(&inv_freq[pair]));
                constexpr double kInvHalfPi = 0.636619772367581343075535053490057448;
                constexpr double kHalfPiHi  = 1.570796326734125614166259765625;
                constexpr double kHalfPiLo  = 6.077100506506192249321226681078772e-11;
                const double qd = rint(theta * kInvHalfPi);
                const int q = static_cast<int>(static_cast<long long>(qd)) & 3;
                const double r = fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, theta));
                const double r2 = r * r;
                const double s0 = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.5052108385441719e-8,
                                      2.7557319223985891e-6), -1.9841269841269841e-4), 8.3333333333333332e-3),
                                      -1.6666666666666666e-1), 1.0);
                const double c0 = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.7557319223985891e-7,
                                      2.4801587301587302e-5), -1.3888888888888889e-3), 4.1666666666666664e-2),
                                      -0.5), 1.0);
                const float s = static_cast<float>((q == 0) ? s0 : (q == 1) ? c0 : (q == 2) ? -s0 : -c0);
                const float c = static_cast<float>((q == 0) ? c0 : (q == 1) ? -s0 : (q == 2) ? -c0 : s0);
                float xe = pooled_sh[gl][64 + (pair << 1)];
                float xo = pooled_sh[gl][64 + (pair << 1) + 1];
                D.grp_keys_dst[obase + d] = __float2bfloat16_rn(((rd & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s));
            }
        }
    }
}

void launch_rollback_dsa_batched(
    const RollbackDsaLayerDesc* d_descs,
    int                         num_dsa_layers,
    const float*                d_inv_freq,
    const __nv_bfloat16*        d_hidden_src,
    __nv_bfloat16*              d_last_post_norm,
    float                       eps,
    cudaStream_t                stream)
{
    if (num_dsa_layers <= 0) return;
    k_rollback_dsa_batched<<<num_dsa_layers, 256, 0, stream>>>(
        d_descs, d_inv_freq, d_hidden_src, d_last_post_norm, eps);
}

__global__ __launch_bounds__(256)
void k_scatter_slot_hidden(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16*       __restrict__ dst_pool,
    const int32_t*       __restrict__ slot_ids,
    int B, int hidden)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int slot = slot_ids[b];
    const int vecs = hidden >> 3; // 8 BF16 per uint4
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(b) * hidden);
    uint4*       d4 = reinterpret_cast<uint4*>(dst_pool + static_cast<size_t>(slot) * hidden);
    for (int i = threadIdx.x; i < vecs; i += 256) {
        d4[i] = s4[i];
    }
}

void launch_scatter_slot_hidden(
    const __nv_bfloat16* d_src,
    __nv_bfloat16*       d_dst_pool,
    const int32_t*       d_slot_ids,
    int B, int hidden, cudaStream_t stream)
{
    if (B <= 0 || hidden <= 0) return;
    k_scatter_slot_hidden<<<B, 256, 0, stream>>>(d_src, d_dst_pool, d_slot_ids, B, hidden);
}

} // namespace hy41::kernels
