// ============================================================================
// hy41_core_ops.cu — Native Blackwell CUDA Core Ops for Hy4.1-flash
//
// Zero warnings, zero register spills across sm_120a / sm_121a:
//  - Embed + 4-stream broadcast
//  - Vectorized uint4 RMSNorm & Add+RMSNorm
//  - 4-stream FP32 iHC (Pre+Norm, Post, Fused Super-iHC Post+Pre+Norm)
//  - Engram Per-Head RMSNorm + 4-stream Signed-Sqrt Gated Residual Add
//  - Unclamped & Clamped (10.0) SwiGLU, Sigmoid Gate Mul
//  - Exact FP32 Sigmoid Top-16 Router with pre-bias L1 renorm * 3.998
//  - Vocab-sharded Local Argmax
//  - DFly2.1 MTP fuse012, Cat-Norms, KV/Index Gather+Append, Confidence Head
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace hy41::kernels {
namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
}

__device__ __forceinline__ void unpack8_bf16(uint4 v, float (&o)[8]) {
    o[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    o[1] = __uint_as_float(v.x & 0xFFFF0000u);
    o[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    o[3] = __uint_as_float(v.y & 0xFFFF0000u);
    o[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    o[5] = __uint_as_float(v.z & 0xFFFF0000u);
    o[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    o[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack8_bf16(const float (&o)[8]) {
    uint4 r;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0], o[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2], o[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(o[4], o[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(o[6], o[7]);
    r.x = *reinterpret_cast<const uint32_t*>(&p0);
    r.y = *reinterpret_cast<const uint32_t*>(&p1);
    r.z = *reinterpret_cast<const uint32_t*>(&p2);
    r.w = *reinterpret_cast<const uint32_t*>(&p3);
    return r;
}

__device__ __forceinline__ float bf16_round_f32(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// ============================================================================
// 1. Embeddings + 4-Stream iHC Broadcast
// ============================================================================

__global__ __launch_bounds__(256)
void k_embed_broadcast_hc(
    const int32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ hc_out,
    int M, int hidden)
{
    const int row = blockIdx.y;
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = hidden >> 3;
    if (row >= M || d8 >= dim8) return;
    int32_t tok = ids[row];
    if (tok < 0 || tok >= kVocab) tok = 0;
    const uint4 v = reinterpret_cast<const uint4*>(embed)[static_cast<size_t>(tok) * dim8 + d8];
    uint4* dst = reinterpret_cast<uint4*>(hc_out) + static_cast<size_t>(row) * 4 * dim8;
    dst[0 * dim8 + d8] = v;
    dst[1 * dim8 + d8] = v;
    dst[2 * dim8 + d8] = v;
    dst[3 * dim8 + d8] = v;
}

__global__ __launch_bounds__(256)
void k_embed_broadcast_hc_vl(
    const int32_t*       __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t*       __restrict__ vis_idx,
    __nv_bfloat16*       __restrict__ hc_out,
    int M, int hidden)
{
    const int row  = blockIdx.y;
    const int d8   = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = hidden >> 3;
    if (row >= M || d8 >= dim8) return;
    const int32_t vi = vis_idx ? vis_idx[row] : -1;
    uint4 v;
    if (vi >= 0 && vis_embeds) {
        v = reinterpret_cast<const uint4*>(vis_embeds)[static_cast<size_t>(vi) * dim8 + d8];
    } else {
        int32_t tok = ids[row];
        if (tok < 0 || tok >= kVocab) tok = 0;
        v = reinterpret_cast<const uint4*>(embed)[static_cast<size_t>(tok) * dim8 + d8];
    }
    uint4* dst = reinterpret_cast<uint4*>(hc_out) + static_cast<size_t>(row) * 4 * dim8;
    dst[0 * dim8 + d8] = v;
    dst[1 * dim8 + d8] = v;
    dst[2 * dim8 + d8] = v;
    dst[3 * dim8 + d8] = v;
}

__global__ __launch_bounds__(256)
void k_embed_rows(
    const int32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out,
    int M, int hidden)
{
    const int row = blockIdx.y;
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = hidden >> 3;
    if (row >= M || d8 >= dim8) return;
    int32_t tok = ids[row];
    if (tok < 0 || tok >= kVocab) tok = 0;
    reinterpret_cast<uint4*>(out)[static_cast<size_t>(row) * dim8 + d8] =
        reinterpret_cast<const uint4*>(embed)[static_cast<size_t>(tok) * dim8 + d8];
}

// ============================================================================
// 2. Vectorized RMSNorm & Add+RMSNorm & Add
// ============================================================================

__global__ __launch_bounds__(256)
void k_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int dim, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];

    const int dim8 = dim >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(in) + static_cast<size_t>(row) * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(w);
    uint4* op = reinterpret_cast<uint4*>(out) + static_cast<size_t>(row) * dim8;

    float sq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float xv[8];
        unpack8_bf16(xp[i], xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int i = tid; i < dim8; i += 256) {
        float xv[8], wv[8], ov[8];
        unpack8_bf16(xp[i], xv);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(xv[k] * inv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
}

__global__ __launch_bounds__(256)
void k_add_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int dim, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];

    const int dim8 = dim >> 3;
    const uint4* ap = reinterpret_cast<const uint4*>(a) + static_cast<size_t>(row) * dim8;
    const uint4* bp = reinterpret_cast<const uint4*>(b) + static_cast<size_t>(row) * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(w);
    uint4* op = reinterpret_cast<uint4*>(out) + static_cast<size_t>(row) * dim8;

    float sq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float av[8], bv[8];
        unpack8_bf16(ap[i], av);
        unpack8_bf16(bp[i], bv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = bf16_round_f32(av[k] + bv[k]);
            sq = fmaf(s, s, sq);
        }
    }
    sq = warp_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int i = tid; i < dim8; i += 256) {
        float av[8], bv[8], wv[8], ov[8];
        unpack8_bf16(ap[i], av);
        unpack8_bf16(bp[i], bv);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = bf16_round_f32(av[k] + bv[k]);
            ov[k] = bf16_round_f32(s * inv) * wv[k];
        }
        op[i] = pack8_bf16(ov);
    }
}

__global__ __launch_bounds__(256)
void k_add_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    size_t n8)
{
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n8) return;
    float av[8], bv[8], ov[8];
    unpack8_bf16(reinterpret_cast<const uint4*>(a)[i], av);
    unpack8_bf16(reinterpret_cast<const uint4*>(b)[i], bv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = av[k] + bv[k];
    reinterpret_cast<uint4*>(out)[i] = pack8_bf16(ov);
}

// ============================================================================
// 3. 4-Stream FP32 iHC (Split-K for M<=16 saturating all 48 SMs, 1-CTA/row for M>16)
// ============================================================================

__global__ __launch_bounds__(256)
void k_ihc_post_2d(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ post_gates,
    __nv_bfloat16* __restrict__ hc_out,
    int M, int dim)
{
    const int row = blockIdx.y;
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = dim >> 3;
    if (row >= M || d8 >= dim8) return;
    const float4 pg = reinterpret_cast<const float4*>(post_gates)[row];
    const float g[4] = {pg.x, pg.y, pg.z, pg.w};
    float bv[8];
    unpack8_bf16(reinterpret_cast<const uint4*>(branch)[static_cast<size_t>(row) * dim8 + d8], bv);
    const uint4* xp = reinterpret_cast<const uint4*>(hc_in) + static_cast<size_t>(row) * 4 * dim8;
    uint4* op = reinterpret_cast<uint4*>(hc_out) + static_cast<size_t>(row) * 4 * dim8;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float xv[8], ov[8];
        unpack8_bf16(xp[c * dim8 + d8], xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = xv[k] + g[c] * bv[k];
        op[c * dim8 + d8] = pack8_bf16(ov);
    }
}

// Vectorized Split-K Pass 1 for small M (1..16): uint2 (4 BF16) + float4 (4 F32) -> 48 blocks x 64 threads!
// Saturates 100% of GB10's 48 SMs on M=1 with coalesced 128-bit float4 loads of fn[8, 12288]!
template <bool DO_POST>
__global__ __launch_bounds__(64, 8)
void k_ihc_splitk_proj(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ old_post,
    const float* __restrict__ fn,
    __nv_bfloat16* __restrict__ hc_out,
    float* __restrict__ partial, // [M, 9, proj_blocks]
    int M, int dim, int gates, int proj_blocks)
{
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (blk >= proj_blocks || row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int width4 = dim; // (4 * dim) / 4 = dim!
    const int k4 = blk * 64 + tid;
    const bool in = (k4 < width4);

    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (in) {
        const size_t xidx4 = static_cast<size_t>(row) * width4 + k4;
        uint2 u = reinterpret_cast<const uint2*>(hc_in)[xidx4];
        xv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
        xv[1] = __uint_as_float(u.x & 0xFFFF0000u);
        xv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
        xv[3] = __uint_as_float(u.y & 0xFFFF0000u);
        if constexpr (DO_POST) {
            const int dim4 = dim >> 2;
            const int c = k4 / dim4;
            const int d4 = k4 - c * dim4;
            const float pg = old_post[row * 4 + c];
            uint2 bu = reinterpret_cast<const uint2*>(branch)[static_cast<size_t>(row) * dim4 + d4];
            float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
            float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
            float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
            float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(xv[0] + pg * bv0, xv[1] + pg * bv1);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(xv[2] + pg * bv2, xv[3] + pg * bv3);
            uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                  *reinterpret_cast<const uint32_t*>(&p1));
            reinterpret_cast<uint2*>(hc_out)[xidx4] = yo;
            xv[0] = __uint_as_float((yo.x & 0xFFFFu) << 16);
            xv[1] = __uint_as_float(yo.x & 0xFFFF0000u);
            xv[2] = __uint_as_float((yo.y & 0xFFFFu) << 16);
            xv[3] = __uint_as_float(yo.y & 0xFFFF0000u);
        }
    }

    __shared__ float sh[9][2];
    float sq = warp_sum(fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3]))));
    if (lane == 0) sh[8][warp] = sq;
    const float4* fp = reinterpret_cast<const float4*>(fn);
    for (int g = 0; g < gates; ++g) {
        float dp = 0.0f;
        if (in) {
            float4 f = __ldg(&fp[static_cast<size_t>(g) * width4 + k4]);
            dp = fmaf(xv[0], f.x, fmaf(xv[1], f.y, fmaf(xv[2], f.z, xv[3] * f.w)));
        }
        dp = warp_sum(dp);
        if (lane == 0) sh[g][warp] = dp;
    }
    __syncthreads();
    if (warp == 0 && lane < 9) {
        float tot = (lane == 8 || lane < gates) ? (sh[lane][0] + sh[lane][1]) : 0.0f;
        partial[(static_cast<size_t>(row) * 9 + lane) * proj_blocks + blk] = tot;
    }
}

// Split-K Pass 2: finalize gates + collapse 4 streams + RMSNorm -> normed_out
__global__ __launch_bounds__(256)
void k_ihc_splitk_finish_norm(
    const __nv_bfloat16* __restrict__ hc,
    const float* __restrict__ partial,
    const float* __restrict__ base,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ normed_out,
    float* __restrict__ post_out,
    int M, int dim, int gates, int proj_blocks,
    float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int width = 4 * dim;
    __shared__ float g_sh[8];
    __shared__ float sq_sh[8];

    if (warp == 0) {
        float sq = 0.0f;
        const size_t pb = static_cast<size_t>(row) * 9;
        for (int b = lane; b < proj_blocks; b += 32) sq += partial[(pb + 8) * proj_blocks + b];
        sq = warp_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(width) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float dot = 0.0f;
            for (int b = lane; b < proj_blocks; b += 32) dot += partial[(pb + g) * proj_blocks + b];
            dot = warp_sum(dot);
            if (lane == 0) {
                float v = sigmoid_f32((dot * inv) * scale[g >> 2] + base[g]);
                float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[row * 4 + (g - 4)] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    const int dim8 = dim >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(hc) + static_cast<size_t>(row) * 4 * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
    uint4* op = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(row) * dim8;

    // dim=3072 -> dim8=384 -> at most 2 iterations per thread (256 threads); keep in registers (0 local-mem ops)
    uint4 c0{}, c1{};
    float usq = 0.0f;
    if (tid < dim8) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack8_bf16(xp[0 * dim8 + tid], x0);
        unpack8_bf16(xp[1 * dim8 + tid], x1);
        unpack8_bf16(xp[2 * dim8 + tid], x2);
        unpack8_bf16(xp[3 * dim8 + tid], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        c0 = pack8_bf16(u);
        unpack8_bf16(c0, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    }
    if (tid + 256 < dim8) {
        const int i = tid + 256;
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack8_bf16(xp[0 * dim8 + i], x0);
        unpack8_bf16(xp[1 * dim8 + i], x1);
        unpack8_bf16(xp[2 * dim8 + i], x2);
        unpack8_bf16(xp[3 * dim8 + i], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        c1 = pack8_bf16(u);
        unpack8_bf16(c1, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    }
    for (int i = tid + 512; i < dim8; i += 256) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack8_bf16(xp[0 * dim8 + i], x0);
        unpack8_bf16(xp[1 * dim8 + i], x1);
        unpack8_bf16(xp[2 * dim8 + i], x2);
        unpack8_bf16(xp[3 * dim8 + i], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        uint4 uv = pack8_bf16(u);
        unpack8_bf16(uv, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    }
    usq = warp_sum(usq);
    if (lane == 0) sq_sh[warp] = usq;
    __syncthreads();
    if (tid == 0) {
        float tot = sq_sh[0] + sq_sh[1] + sq_sh[2] + sq_sh[3] + sq_sh[4] + sq_sh[5] + sq_sh[6] + sq_sh[7];
        sq_sh[0] = rsqrtf(tot / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float ninv = sq_sh[0];

    if (tid < dim8) {
        float uf[8], wv[8], ov[8];
        unpack8_bf16(c0, uf);
        unpack8_bf16(__ldg(&wp[tid]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(uf[k] * ninv) * wv[k];
        op[tid] = pack8_bf16(ov);
    }
    if (tid + 256 < dim8) {
        const int i = tid + 256;
        float uf[8], wv[8], ov[8];
        unpack8_bf16(c1, uf);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(uf[k] * ninv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
    for (int i = tid + 512; i < dim8; i += 256) {
        float x0[8], x1[8], x2[8], x3[8], u[8], wv[8], ov[8];
        unpack8_bf16(xp[0 * dim8 + i], x0);
        unpack8_bf16(xp[1 * dim8 + i], x1);
        unpack8_bf16(xp[2 * dim8 + i], x2);
        unpack8_bf16(xp[3 * dim8 + i], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        unpack8_bf16(pack8_bf16(u), u);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(u[k] * ninv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
}

// Vectorized 16-row-tiled Prefill Super-iHC projection (M > 16): uint2 (4 BF16) + float4 (4 F32)!
// Reads fn[8, 12288] ONCE per 16 rows with 128-bit float4 loads -> 10x faster prefill iHC!
template <bool DO_POST>
__global__ __launch_bounds__(256)
void k_ihc_prefill_proj_m16(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ old_post,
    const float* __restrict__ fn,
    __nv_bfloat16* __restrict__ hc_out,
    float* __restrict__ partial, // [M, 9, proj_blocks]
    int M, int dim, int gates, int proj_blocks)
{
    const int blk = blockIdx.x;
    const int m0  = blockIdx.y * 16;
    if (blk >= proj_blocks || m0 >= M) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int width4 = dim; // (4 * dim) / 4
    const int k4 = blk * 256 + tid;
    const bool in = (k4 < width4);
    const int dim4 = dim >> 2;
    const int c = k4 / dim4;
    const int d4 = k4 - c * dim4;

    // Load fn[0..gates-1, k4] (4 floats each) ONCE into registers and reuse across 16 rows!
    const float4* fp = reinterpret_cast<const float4*>(fn);
    float4 fv[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        fv[g] = (in && g < gates) ? __ldg(&fp[static_cast<size_t>(g) * width4 + k4]) : make_float4(0, 0, 0, 0);
    }

    __shared__ float sm[9][8];
    const int mn = min(16, M - m0);
    for (int mr = 0; mr < mn; ++mr) {
        const int row = m0 + mr;
        float xv[4] = {0, 0, 0, 0};
        if (in) {
            const size_t xidx4 = static_cast<size_t>(row) * width4 + k4;
            uint2 u = reinterpret_cast<const uint2*>(hc_in)[xidx4];
            xv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
            xv[1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
            xv[3] = __uint_as_float(u.y & 0xFFFF0000u);
            if constexpr (DO_POST) {
                const float pg = old_post[row * 4 + c];
                uint2 bu = reinterpret_cast<const uint2*>(branch)[static_cast<size_t>(row) * dim4 + d4];
                float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
                float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
                float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
                float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
                __nv_bfloat162 p0 = __floats2bfloat162_rn(xv[0] + pg * bv0, xv[1] + pg * bv1);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(xv[2] + pg * bv2, xv[3] + pg * bv3);
                uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                      *reinterpret_cast<const uint32_t*>(&p1));
                reinterpret_cast<uint2*>(hc_out)[xidx4] = yo;
                xv[0] = __uint_as_float((yo.x & 0xFFFFu) << 16);
                xv[1] = __uint_as_float(yo.x & 0xFFFF0000u);
                xv[2] = __uint_as_float((yo.y & 0xFFFFu) << 16);
                xv[3] = __uint_as_float(yo.y & 0xFFFF0000u);
            }
        }
        float sq = warp_sum(fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3]))));
        if (lane == 0) sm[8][warp] = sq;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < gates) {
                float dg = warp_sum(fmaf(xv[0], fv[g].x, fmaf(xv[1], fv[g].y, fmaf(xv[2], fv[g].z, xv[3] * fv[g].w))));
                if (lane == 0) sm[g][warp] = dg;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < 9) {
            float tot = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3] +
                        sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
            if (lane == 8 || lane < gates) {
                partial[(static_cast<size_t>(row) * 9 + lane) * proj_blocks + blk] = tot;
            }
        }
        __syncthreads();
    }
}

// Single-kernel 100% fused BF16 Super-iHC for M == 1 (24 CTAs x 128t = 96 warps, ZERO 2nd launch!)
// Last block to finish atomically resets done_cnt[0]=0, computes gates & collapses 4 streams + RMSNorm!
// Matches k_ihc_proj_small_m_bf16 + k_ihc_splitk_finish_norm_128 (pb=24) BIT-FOR-BIT (0-ULP M-invariant!)
template <bool DO_POST>
__global__ __launch_bounds__(128, 6)
void k_ihc_fused_m1_bf16(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ old_post,
    const __nv_bfloat16* __restrict__ fn_bf16,
    const float*         __restrict__ base,
    const float*         __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ hc_out,
    __nv_bfloat16*       __restrict__ normed_out,
    float*               __restrict__ post_out,
    float*               __restrict__ partial,   // [9, proj_blocks]
    int32_t*             __restrict__ done_cnt,  // [1] zero-initialized, auto-reset!
    int dim, int gates, int proj_blocks,
    float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    const int blk = blockIdx.x;
    if (blk >= proj_blocks) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..3
    const int width4 = dim;    // (4 * dim) / 4 = dim!
    const int k4 = blk * 128 + tid;
    const bool in = (k4 < width4);

    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (in) {
        uint2 u = reinterpret_cast<const uint2*>(hc_in)[k4];
        xv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
        xv[1] = __uint_as_float(u.x & 0xFFFF0000u);
        xv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
        xv[3] = __uint_as_float(u.y & 0xFFFF0000u);
        if constexpr (DO_POST) {
            const int dim4 = dim >> 2;
            const int c = k4 / dim4;
            const int d4 = k4 - c * dim4;
            const float pg = old_post[c];
            uint2 bu = reinterpret_cast<const uint2*>(branch)[d4];
            float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
            float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
            float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
            float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(xv[0] + pg * bv0, xv[1] + pg * bv1);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(xv[2] + pg * bv2, xv[3] + pg * bv3);
            uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                  *reinterpret_cast<const uint32_t*>(&p1));
            reinterpret_cast<uint2*>(hc_out)[k4] = yo;
            xv[0] = __uint_as_float((yo.x & 0xFFFFu) << 16);
            xv[1] = __uint_as_float(yo.x & 0xFFFF0000u);
            xv[2] = __uint_as_float((yo.y & 0xFFFFu) << 16);
            xv[3] = __uint_as_float(yo.y & 0xFFFF0000u);
        }
    }

    __shared__ float sh[9][4];
    float sq = warp_sum(fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3]))));
    if (lane == 0) sh[8][warp] = sq;
    const uint2* fp = reinterpret_cast<const uint2*>(fn_bf16);
    for (int g = 0; g < gates; ++g) {
        float dp = 0.0f;
        if (in) {
            uint2 fu;
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(fu.x), "=r"(fu.y) : "l"(&fp[static_cast<size_t>(g) * width4 + k4]));
            float f0 = __uint_as_float((fu.x & 0xFFFFu) << 16);
            float f1 = __uint_as_float(fu.x & 0xFFFF0000u);
            float f2 = __uint_as_float((fu.y & 0xFFFFu) << 16);
            float f3 = __uint_as_float(fu.y & 0xFFFF0000u);
            dp = fmaf(xv[0], f0, fmaf(xv[1], f1, fmaf(xv[2], f2, xv[3] * f3)));
        }
        dp = warp_sum(dp);
        if (lane == 0) sh[g][warp] = dp;
    }
    __syncthreads();
    if (warp == 0 && lane < 9) {
        float tot = (lane == 8 || lane < gates) ? (sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3]) : 0.0f;
        partial[static_cast<size_t>(lane) * proj_blocks + blk] = tot;
    }

    __syncthreads();
    __threadfence();
    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicAdd(&done_cnt[0], 1) == proj_blocks - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    if (tid == 0) done_cnt[0] = 0;

    auto ld_cg_f32 = [](const float* p) -> float {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
        return v;
    };
    auto ld_cg_u4 = [](const uint4* p) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    };

    __shared__ float g_sh[8];
    __shared__ float sq_sh[4];
    if (warp == 0) {
        float s_tot = 0.0f;
        for (int b = lane; b < proj_blocks; b += 32) s_tot += ld_cg_f32(&partial[8 * proj_blocks + b]);
        s_tot = warp_sum(s_tot);
        const float inv = rsqrtf(s_tot / static_cast<float>(4 * dim) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float dot = 0.0f;
            for (int b = lane; b < proj_blocks; b += 32) dot += ld_cg_f32(&partial[g * proj_blocks + b]);
            dot = warp_sum(dot);
            if (lane == 0) {
                float v = sigmoid_f32((dot * inv) * scale[g >> 2] + base[g]);
                float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[g - 4] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    const int dim8 = dim >> 3;
    const __nv_bfloat16* hc_src = DO_POST ? hc_out : hc_in;
    const uint4* xp = reinterpret_cast<const uint4*>(hc_src);
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
    uint4* op = reinterpret_cast<uint4*>(normed_out);

    float usq = 0.0f;
    for (int i = tid; i < dim8; i += 128) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack8_bf16(ld_cg_u4(&xp[0 * dim8 + i]), x0);
        unpack8_bf16(ld_cg_u4(&xp[1 * dim8 + i]), x1);
        unpack8_bf16(ld_cg_u4(&xp[2 * dim8 + i]), x2);
        unpack8_bf16(ld_cg_u4(&xp[3 * dim8 + i]), x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        uint4 uv = pack8_bf16(u);
        op[i] = uv;
        unpack8_bf16(uv, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    }
    usq = warp_sum(usq);
    if (lane == 0) sq_sh[warp] = usq;
    __syncthreads();
    const float ninv = rsqrtf((sq_sh[0] + sq_sh[1] + sq_sh[2] + sq_sh[3]) / static_cast<float>(dim) + norm_eps);

    for (int i = tid; i < dim8; i += 128) {
        float uf[8], wv[8], ov[8];
        unpack8_bf16(op[i], uf);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(uf[k] * ninv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
}

// M-Tiled BF16 Super-iHC projection for M = 2..16 (24 CTAs x 128 threads = 96 warps!)
// Reads fn_bf16[8, 12288] ONCE into registers and reuses across ALL M rows (saves 114-244 MB DRAM on M=8..16!)
// Produces bit-identical partial[m, 9, 24] to k_ihc_fused_m1_bf16 -> 100% 0-ULP M-invariant!
template <bool DO_POST>
__global__ __launch_bounds__(128, 6)
void k_ihc_proj_small_m_bf16(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ old_post,
    const __nv_bfloat16* __restrict__ fn_bf16,
    __nv_bfloat16*       __restrict__ hc_out,
    float*               __restrict__ partial, // [M, 9, proj_blocks]
    int M, int dim, int gates, int proj_blocks)
{
    const int blk = blockIdx.x;
    if (blk >= proj_blocks) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int width4 = dim;
    const int k4 = blk * 128 + tid;
    const bool in = (k4 < width4);
    const int dim4 = dim >> 2;
    const int c = k4 / dim4;
    const int d4 = k4 - c * dim4;

    const uint2* fp = reinterpret_cast<const uint2*>(fn_bf16);
    float4 fv[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (in && g < gates) {
            uint2 fu;
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(fu.x), "=r"(fu.y) : "l"(&fp[static_cast<size_t>(g) * width4 + k4]));
            fv[g] = make_float4(__uint_as_float((fu.x & 0xFFFFu) << 16),
                                __uint_as_float(fu.x & 0xFFFF0000u),
                                __uint_as_float((fu.y & 0xFFFFu) << 16),
                                __uint_as_float(fu.y & 0xFFFF0000u));
        } else {
            fv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float sh[9][4];
    for (int row = 0; row < M; ++row) {
        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (in) {
            const size_t xidx4 = static_cast<size_t>(row) * width4 + k4;
            uint2 u = reinterpret_cast<const uint2*>(hc_in)[xidx4];
            xv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
            xv[1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
            xv[3] = __uint_as_float(u.y & 0xFFFF0000u);
            if constexpr (DO_POST) {
                const float pg = old_post[row * 4 + c];
                uint2 bu = reinterpret_cast<const uint2*>(branch)[static_cast<size_t>(row) * dim4 + d4];
                float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
                float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
                float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
                float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
                __nv_bfloat162 p0 = __floats2bfloat162_rn(xv[0] + pg * bv0, xv[1] + pg * bv1);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(xv[2] + pg * bv2, xv[3] + pg * bv3);
                uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                      *reinterpret_cast<const uint32_t*>(&p1));
                reinterpret_cast<uint2*>(hc_out)[xidx4] = yo;
                xv[0] = __uint_as_float((yo.x & 0xFFFFu) << 16);
                xv[1] = __uint_as_float(yo.x & 0xFFFF0000u);
                xv[2] = __uint_as_float((yo.y & 0xFFFFu) << 16);
                xv[3] = __uint_as_float(yo.y & 0xFFFF0000u);
            }
        }
        float sq = warp_sum(fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3]))));
        if (lane == 0) sh[8][warp] = sq;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < gates) {
                float dp = warp_sum(fmaf(xv[0], fv[g].x, fmaf(xv[1], fv[g].y, fmaf(xv[2], fv[g].z, xv[3] * fv[g].w))));
                if (lane == 0) sh[g][warp] = dp;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < 9) {
            float tot = (lane == 8 || lane < gates) ? (sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3]) : 0.0f;
            partial[(static_cast<size_t>(row) * 9 + lane) * proj_blocks + blk] = tot;
        }
        __syncthreads();
    }
}

// 128-thread (4-warp) Finish+RMSNorm matching k_ihc_fused_m1_bf16 BIT-FOR-BIT (0-ULP M-invariant!)
__global__ __launch_bounds__(128, 6)
void k_ihc_splitk_finish_norm_128(
    const __nv_bfloat16* __restrict__ hc,
    const float*         __restrict__ partial,
    const float*         __restrict__ base,
    const float*         __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ normed_out,
    float*               __restrict__ post_out,
    int M, int dim, int gates, int proj_blocks,
    float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float g_sh[8];
    __shared__ float sq_sh[4];

    if (warp == 0) {
        const size_t pb = static_cast<size_t>(row) * 9;
        float s_tot = 0.0f;
        for (int b = lane; b < proj_blocks; b += 32) s_tot += partial[(pb + 8) * proj_blocks + b];
        s_tot = warp_sum(s_tot);
        const float inv = rsqrtf(s_tot / static_cast<float>(4 * dim) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float dot = 0.0f;
            for (int b = lane; b < proj_blocks; b += 32) dot += partial[(pb + g) * proj_blocks + b];
            dot = warp_sum(dot);
            if (lane == 0) {
                float v = sigmoid_f32((dot * inv) * scale[g >> 2] + base[g]);
                float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[row * 4 + (g - 4)] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    const int dim8 = dim >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(hc) + static_cast<size_t>(row) * 4 * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
    uint4* op = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(row) * dim8;

    float usq = 0.0f;
    for (int i = tid; i < dim8; i += 128) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack8_bf16(xp[0 * dim8 + i], x0);
        unpack8_bf16(xp[1 * dim8 + i], x1);
        unpack8_bf16(xp[2 * dim8 + i], x2);
        unpack8_bf16(xp[3 * dim8 + i], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
        uint4 uv = pack8_bf16(u);
        op[i] = uv;
        unpack8_bf16(uv, u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    }
    usq = warp_sum(usq);
    if (lane == 0) sq_sh[warp] = usq;
    __syncthreads();
    const float ninv = rsqrtf((sq_sh[0] + sq_sh[1] + sq_sh[2] + sq_sh[3]) / static_cast<float>(dim) + norm_eps);

    for (int i = tid; i < dim8; i += 128) {
        float uf[8], wv[8], ov[8];
        unpack8_bf16(op[i], uf);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(uf[k] * ninv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
}

// BF16 Prefill 16-row-tiled Super-iHC projection (2x less DRAM than FP32 fn!)
template <bool DO_POST>
__global__ __launch_bounds__(256)
void k_ihc_prefill_proj_m16_bf16(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ old_post,
    const __nv_bfloat16* __restrict__ fn_bf16,
    __nv_bfloat16*       __restrict__ hc_out,
    float*               __restrict__ partial,
    int M, int dim, int gates, int proj_blocks)
{
    const int blk = blockIdx.x;
    const int m0  = blockIdx.y * 16;
    if (blk >= proj_blocks || m0 >= M) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int width4 = dim;
    const int k4 = blk * 256 + tid;
    const bool in = (k4 < width4);
    const int dim4 = dim >> 2;
    const int c = k4 / dim4;
    const int d4 = k4 - c * dim4;

    const uint2* fp = reinterpret_cast<const uint2*>(fn_bf16);
    float4 fv[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (in && g < gates) {
            uint2 fu = __ldg(&fp[static_cast<size_t>(g) * width4 + k4]);
            fv[g] = make_float4(__uint_as_float((fu.x & 0xFFFFu) << 16),
                                __uint_as_float(fu.x & 0xFFFF0000u),
                                __uint_as_float((fu.y & 0xFFFFu) << 16),
                                __uint_as_float(fu.y & 0xFFFF0000u));
        } else {
            fv[g] = make_float4(0, 0, 0, 0);
        }
    }

    __shared__ float sm[9][8];
    const int mn = min(16, M - m0);
    for (int mr = 0; mr < mn; ++mr) {
        const int row = m0 + mr;
        float xv[4] = {0, 0, 0, 0};
        if (in) {
            const size_t xidx4 = static_cast<size_t>(row) * width4 + k4;
            uint2 u = reinterpret_cast<const uint2*>(hc_in)[xidx4];
            xv[0] = __uint_as_float((u.x & 0xFFFFu) << 16);
            xv[1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[2] = __uint_as_float((u.y & 0xFFFFu) << 16);
            xv[3] = __uint_as_float(u.y & 0xFFFF0000u);
            if constexpr (DO_POST) {
                const float pg = old_post[row * 4 + c];
                uint2 bu = reinterpret_cast<const uint2*>(branch)[static_cast<size_t>(row) * dim4 + d4];
                float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
                float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
                float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
                float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
                __nv_bfloat162 p0 = __floats2bfloat162_rn(xv[0] + pg * bv0, xv[1] + pg * bv1);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(xv[2] + pg * bv2, xv[3] + pg * bv3);
                uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                      *reinterpret_cast<const uint32_t*>(&p1));
                reinterpret_cast<uint2*>(hc_out)[xidx4] = yo;
                xv[0] = __uint_as_float((yo.x & 0xFFFFu) << 16);
                xv[1] = __uint_as_float(yo.x & 0xFFFF0000u);
                xv[2] = __uint_as_float((yo.y & 0xFFFFu) << 16);
                xv[3] = __uint_as_float(yo.y & 0xFFFF0000u);
            }
        }
        float sq = warp_sum(fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], xv[3] * xv[3]))));
        if (lane == 0) sm[8][warp] = sq;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < gates) {
                float dg = warp_sum(fmaf(xv[0], fv[g].x, fmaf(xv[1], fv[g].y, fmaf(xv[2], fv[g].z, xv[3] * fv[g].w))));
                if (lane == 0) sm[g][warp] = dg;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < 9) {
            float tot = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3] +
                        sm[lane][4] + sm[lane][5] + sm[lane][6] + sm[lane][7];
            if (lane == 8 || lane < gates) {
                partial[(static_cast<size_t>(row) * 9 + lane) * proj_blocks + blk] = tot;
            }
        }
        __syncthreads();
    }
}

// Single-kernel 1-CTA/token 384-thread Prefill Super-iHC (M >= 64, dim == 3072):
// Keeps updated 4-stream hc_out in registers -> ELIMINATES 4.23 GB/8K hc_out DRAM re-read + 0 spills!
template <bool DO_POST>
__global__ __launch_bounds__(384, 2)
void k_ihc_prefill_fused_1cta_bf16(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ old_post,
    const __nv_bfloat16* __restrict__ fn_bf16,
    const float*         __restrict__ base,
    const float*         __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ hc_out,
    __nv_bfloat16*       __restrict__ normed_out,
    float*               __restrict__ post_out,
    int M, int gates,
    float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x; // 0..383 (384 x 8 = 3072 exact!)
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..11
    constexpr int dim    = 3072;
    constexpr int dim8   = 384;
    constexpr int width8 = 4 * dim8;

    const uint4* hp_in  = reinterpret_cast<const uint4*>(hc_in) + static_cast<size_t>(row) * width8;
    uint4*       hp_out = DO_POST ? (reinterpret_cast<uint4*>(hc_out) + static_cast<size_t>(row) * width8) : nullptr;
    const uint4* bp_in  = DO_POST ? (reinterpret_cast<const uint4*>(branch) + static_cast<size_t>(row) * dim8) : nullptr;
    const uint4* fp     = reinterpret_cast<const uint4*>(fn_bf16);

    __shared__ uint4 sm_hc[4][384]; // 24 KiB -> keeps 2 CTAs/SM at ~52 regs (0 spills on CUDA 13.0 & 13.5!)
    uint4 bu = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (DO_POST) bu = __ldg(&bp_in[tid]);
    float sq = 0.0f;
    float dp[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        uint4 xu = hp_in[c * dim8 + tid];
        float xf[8];
        unpack8_bf16(xu, xf);
        if constexpr (DO_POST) {
            const float pg = __ldg(&old_post[row * 4 + c]);
            xf[0] = fmaf(pg, __uint_as_float((bu.x & 0xFFFFu) << 16), xf[0]);
            xf[1] = fmaf(pg, __uint_as_float(bu.x & 0xFFFF0000u),      xf[1]);
            xf[2] = fmaf(pg, __uint_as_float((bu.y & 0xFFFFu) << 16), xf[2]);
            xf[3] = fmaf(pg, __uint_as_float(bu.y & 0xFFFF0000u),      xf[3]);
            xf[4] = fmaf(pg, __uint_as_float((bu.z & 0xFFFFu) << 16), xf[4]);
            xf[5] = fmaf(pg, __uint_as_float(bu.z & 0xFFFF0000u),      xf[5]);
            xf[6] = fmaf(pg, __uint_as_float((bu.w & 0xFFFFu) << 16), xf[6]);
            xf[7] = fmaf(pg, __uint_as_float(bu.w & 0xFFFF0000u),      xf[7]);
            xu = pack8_bf16(xf);
            hp_out[c * dim8 + tid] = xu;
            unpack8_bf16(xu, xf);
        }
        sm_hc[c][tid] = xu;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(xf[k], xf[k], sq);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < gates) {
                uint4 fu = __ldg(&fp[(static_cast<size_t>(g) * 4 + c) * dim8 + tid]);
                float s = dp[g];
                s = fmaf(xf[0], __uint_as_float((fu.x & 0xFFFFu) << 16), s);
                s = fmaf(xf[1], __uint_as_float(fu.x & 0xFFFF0000u),      s);
                s = fmaf(xf[2], __uint_as_float((fu.y & 0xFFFFu) << 16), s);
                s = fmaf(xf[3], __uint_as_float(fu.y & 0xFFFF0000u),      s);
                s = fmaf(xf[4], __uint_as_float((fu.z & 0xFFFFu) << 16), s);
                s = fmaf(xf[5], __uint_as_float(fu.z & 0xFFFF0000u),      s);
                s = fmaf(xf[6], __uint_as_float((fu.w & 0xFFFFu) << 16), s);
                s = fmaf(xf[7], __uint_as_float(fu.w & 0xFFFF0000u),      s);
                dp[g] = s;
            }
        }
    }

    __shared__ float sm_red[9][12];
    __shared__ float g_sh[8];
    __shared__ float sm_usq[12];

    sq = warp_sum(sq);
    if (lane == 0) sm_red[8][warp] = sq;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < gates) {
            float dg = warp_sum(dp[g]);
            if (lane == 0) sm_red[g][warp] = dg;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float s_tot = (lane < 12) ? sm_red[8][lane] : 0.0f;
        s_tot = warp_sum(s_tot);
        const float inv = rsqrtf(s_tot / static_cast<float>(4 * dim) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float d_tot = (lane < 12) ? sm_red[g][lane] : 0.0f;
            d_tot = warp_sum(d_tot);
            if (lane == 0) {
                float v  = sigmoid_f32((d_tot * inv) * scale[g >> 2] + base[g]);
                float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[row * 4 + (g - 4)] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto add_s = [&](int c, float gs) {
        float xs[8];
        unpack8_bf16(sm_hc[c][tid], xs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = fmaf(gs, xs[k], u[k]);
    };
    add_s(0, g0);
    add_s(1, g1);
    add_s(2, g2);
    add_s(3, g3);
    uint4 uv = pack8_bf16(u);
    unpack8_bf16(uv, u);
    float usq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) usq = fmaf(u[k], u[k], usq);
    usq = warp_sum(usq);
    if (lane == 0) sm_usq[warp] = usq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 12) ? sm_usq[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sm_usq[0] = rsqrtf(tot / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();

    const float ninv = sm_usq[0];
    float wv[8], ov[8];
    unpack8_bf16(__ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]), wv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(u[k] * ninv) * wv[k];
    reinterpret_cast<uint4*>(normed_out)[static_cast<size_t>(row) * dim8 + tid] = pack8_bf16(ov);
}

__global__ __launch_bounds__(256)
void k_engram_vk_bias_split(
    const __nv_bfloat16* __restrict__ vk,
    const __nv_bfloat16* __restrict__ val_b,
    const __nv_bfloat16* __restrict__ key_b,
    __nv_bfloat16*       __restrict__ val_out,
    __nv_bfloat16*       __restrict__ keys_out,
    int M, int dim)
{
    const int row = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot5 = 5 * dim;
    if (row >= M || idx >= tot5) return;
    float v = __bfloat162float(vk[static_cast<size_t>(row) * tot5 + idx]);
    if (idx < dim) {
        val_out[static_cast<size_t>(row) * dim + idx] = __float2bfloat16_rn(v + __bfloat162float(val_b[idx]));
    } else {
        int ki = idx - dim;
        keys_out[static_cast<size_t>(row) * (4 * dim) + ki] = __float2bfloat16_rn(v + __bfloat162float(key_b[ki]));
    }
}

// ============================================================================
// 4. Engram Per-Head RMSNorm & 4-Stream Signed-Sqrt Gated Residual Add
// ============================================================================

__global__ __launch_bounds__(128)
void k_engram_head_norm(
    const __nv_bfloat16* __restrict__ raw,
    const __nv_bfloat16* __restrict__ head_w,
    __nv_bfloat16* __restrict__ out,
    int M)
{
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    if (head >= kEngramHeads || row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sq_sh[4];

    const size_t base = (static_cast<size_t>(row) * kEngramHeads + head) * kEngramHeadDim;
    const size_t wbase = static_cast<size_t>(head) * kEngramHeadDim;
    float v = (tid < kEngramHeadDim) ? __bfloat162float(raw[base + tid]) : 0.0f;
    float s = warp_sum(v * v);
    if (lane == 0) sq_sh[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = sq_sh[0] + sq_sh[1] + sq_sh[2] + sq_sh[3];
        sq_sh[0] = rsqrtf(tot / static_cast<float>(kEngramHeadDim) + FLT_EPSILON);
    }
    __syncthreads();
    if (tid < kEngramHeadDim) {
        float n = bf16_round_f32(v * sq_sh[0]);
        out[base + tid] = __float2bfloat16_rn(n * __bfloat162float(head_w[wbase + tid]));
    }
}

__global__ __launch_bounds__(256)
void k_engram_gate_add(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ val,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ pre_gamma,
    const __nv_bfloat16* __restrict__ norm_key_w,
    const __nv_bfloat16* __restrict__ norm_query_w,
    const __nv_bfloat16* __restrict__ per_hc_scales,
    const uint8_t* __restrict__ valid_mask,
    __nv_bfloat16* __restrict__ hc_out,
    int M, int dim)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int dim8 = dim >> 3;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(dim));

    __shared__ float sg[2][8];
    __shared__ float val_inv;
    __shared__ float k_inv[4];
    __shared__ float q_inv[4];
    __shared__ float gate[4];

    const uint4* vp = reinterpret_cast<const uint4*>(val) + static_cast<size_t>(row) * dim8;
    const uint4* hp = reinterpret_cast<const uint4*>(hc_in) + static_cast<size_t>(row) * 4 * dim8;
    const uint4* kp = reinterpret_cast<const uint4*>(keys) + static_cast<size_t>(row) * 4 * dim8;
    uint4* op = reinterpret_cast<uint4*>(hc_out) + static_cast<size_t>(row) * 4 * dim8;

    // 1. RMS of shared value
    float vsq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float vf[8]; unpack8_bf16(vp[i], vf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) vsq = fmaf(vf[k], vf[k], vsq);
    }
    vsq = warp_sum(vsq);
    if (lane == 0) sg[0][warp] = vsq;
    __syncthreads();
    if (tid == 0) {
        float tot = sg[0][0] + sg[0][1] + sg[0][2] + sg[0][3] + sg[0][4] + sg[0][5] + sg[0][6] + sg[0][7];
        val_inv = rsqrtf(tot / static_cast<float>(dim) + FLT_EPSILON);
    }
    __syncthreads();

    // 2. Per-stream key/query RMS + normalized dot -> signed-sqrt sigmoid gate
    for (int c = 0; c < 4; ++c) {
        float ksq = 0.0f, qsq = 0.0f;
        for (int i = tid; i < dim8; i += 256) {
            float kf[8], qf[8];
            unpack8_bf16(kp[c * dim8 + i], kf);
            unpack8_bf16(hp[c * dim8 + i], qf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ksq = fmaf(kf[k], kf[k], ksq);
                qsq = fmaf(qf[k], qf[k], qsq);
            }
        }
        ksq = warp_sum(ksq); qsq = warp_sum(qsq);
        if (lane == 0) { sg[0][warp] = ksq; sg[1][warp] = qsq; }
        __syncthreads();
        if (tid < 2) {
            float tot = sg[tid][0] + sg[tid][1] + sg[tid][2] + sg[tid][3] +
                        sg[tid][4] + sg[tid][5] + sg[tid][6] + sg[tid][7];
            float inv = rsqrtf(tot / static_cast<float>(dim) + FLT_EPSILON);
            if (tid == 0) k_inv[c] = inv; else q_inv[c] = inv;
        }
        __syncthreads();

        const uint4* nkw = reinterpret_cast<const uint4*>(norm_key_w) + static_cast<size_t>(c) * dim8;
        const uint4* nqw = reinterpret_cast<const uint4*>(norm_query_w) + static_cast<size_t>(c) * dim8;
        const float ki = k_inv[c], qi = q_inv[c];
        float dot = 0.0f;
        for (int i = tid; i < dim8; i += 256) {
            float kf[8], qf[8], kw[8], qw[8];
            unpack8_bf16(kp[c * dim8 + i], kf);
            unpack8_bf16(hp[c * dim8 + i], qf);
            unpack8_bf16(__ldg(&nkw[i]), kw);
            unpack8_bf16(__ldg(&nqw[i]), qw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float kc = bf16_round_f32(kf[k] * ki * kw[k]);
                float qc = bf16_round_f32(qf[k] * qi * qw[k]);
                dot = fmaf(kc, qc, dot);
            }
        }
        dot = warp_sum(dot);
        if (lane == 0) sg[0][warp] = dot;
        __syncthreads();
        if (tid == 0) {
            float tot = (sg[0][0] + sg[0][1] + sg[0][2] + sg[0][3] +
                         sg[0][4] + sg[0][5] + sg[0][6] + sg[0][7]) * inv_sqrt_d;
            float sgn = (tot > 0.0f) ? 1.0f : ((tot < 0.0f) ? -1.0f : 0.0f);
            float ss = sgn * sqrtf(fmaxf(fabsf(tot), 1e-6f));
            gate[c] = bf16_round_f32(sigmoid_f32(ss));
        }
        __syncthreads();
    }

    // 3. Apply masked residual across all 4 streams
    const float mask = (valid_mask && valid_mask[row] == 0u) ? 0.0f : 1.0f;
    const float vi = val_inv;
    const uint4* pgp = reinterpret_cast<const uint4*>(pre_gamma);
    const uint4* sp = reinterpret_cast<const uint4*>(per_hc_scales);
    for (int i = tid; i < dim8; i += 256) {
        float vf[8], gf[8], mv[8];
        unpack8_bf16(vp[i], vf);
        unpack8_bf16(__ldg(&pgp[i]), gf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) mv[k] = bf16_round_f32(bf16_round_f32(vf[k] * vi) * gf[k]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float hf[8], sf[8], ov[8];
            unpack8_bf16(hp[c * dim8 + i], hf);
            unpack8_bf16(__ldg(&sp[c * dim8 + i]), sf);
            const float gc = gate[c];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float delta = bf16_round_f32(gc + sf[k]) * mv[k] * mask;
                ov[k] = hf[k] + delta;
            }
            op[c * dim8 + i] = pack8_bf16(ov);
        }
    }
}

// ============================================================================
// 5. SwiGLU (Unclamped & Clamped) + Sigmoid Mul
// ============================================================================

template <bool CLAMPED>
__global__ __launch_bounds__(256)
void k_swiglu_2d(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int M, int inter, float limit)
{
    const int row = blockIdx.y;
    const int i8 = blockIdx.x * 256 + threadIdx.x;
    const int inter8 = inter >> 3;
    if (row >= M || i8 >= inter8) return;
    const uint4* gp = reinterpret_cast<const uint4*>(gu) + static_cast<size_t>(row) * 2 * inter8;
    const uint4* up = gp + inter8;
    uint4* op = reinterpret_cast<uint4*>(out) + static_cast<size_t>(row) * inter8;
    float gv[8], uv[8], ov[8];
    unpack8_bf16(gp[i8], gv);
    unpack8_bf16(up[i8], uv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float g = gv[k], u = uv[k];
        if constexpr (CLAMPED) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        ov[k] = (g * sigmoid_f32(g)) * u;
    }
    op[i8] = pack8_bf16(ov);
}

__global__ __launch_bounds__(256)
void k_sigmoid_mul_inplace(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate, size_t n8) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n8) return;
    float xv[8], gv[8], ov[8];
    unpack8_bf16(reinterpret_cast<const uint4*>(x)[i], xv);
    unpack8_bf16(reinterpret_cast<const uint4*>(gate)[i], gv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov[k] = xv[k] * sigmoid_f32(gv[k]);
    reinterpret_cast<uint4*>(x)[i] = pack8_bf16(ov);
}

// ============================================================================
// 6. Exact FP32 Sigmoid Top-16 Router (E=512, K=3072)
// ============================================================================

// For M <= 16: fused router GEMV directly into F32 logits [M, 512]
__global__ __launch_bounds__(256)
void k_router_gemv_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits,
    int M)
{
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5); // 8 warps = 8 experts per CTA
    const int row = blockIdx.y;
    if (e >= kNumRoutedExperts || row >= M) return;
    const int lane = threadIdx.x & 31;
    const int dim8 = kHidden >> 3; // 384
    const uint4* xp = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(row) * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(e) * dim8;
    float acc = 0.0f;
    for (int i = lane; i < dim8; i += 32) {
        float xv[8], wv[8];
        unpack8_bf16(xp[i], xv);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(xv[k], wv[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[row * kNumRoutedExperts + e] = acc;
}

__global__ __launch_bounds__(256)
void k_router_topk16_e512(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int M, float scale_factor)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * 512;

    const float r0 = sigmoid_f32(lr[tid]);
    const float r1 = sigmoid_f32(lr[tid + 256]);
    float v0 = r0 + __ldg(&bias[tid]);
    float v1 = r1 + __ldg(&bias[tid + 256]);

    __shared__ float sg_v[8];
    __shared__ int32_t sg_i[8];
    __shared__ int32_t win_i;
    __shared__ float picked_r[16];
    __shared__ int32_t picked_i[16];

    for (int k = 0; k < 16; ++k) {
        float bv = (v0 >= v1) ? v0 : v1;
        int32_t bi = (v0 >= v1) ? tid : (tid + 256);
        warp_argmax(bv, bi);
        if (lane == 0) { sg_v[warp] = bv; sg_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sg_v[0]; int32_t gi = sg_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sg_v[w] > gv || (sg_v[w] == gv && sg_i[w] < gi)) { gv = sg_v[w]; gi = sg_i[w]; }
            }
            win_i = gi;
            picked_i[k] = gi;
        }
        __syncthreads();
        int32_t w = win_i;
        if (tid == w) { picked_r[k] = r0; v0 = -INFINITY; }
        else if (tid + 256 == w) { picked_r[k] = r1; v1 = -INFINITY; }
    }
    __syncthreads();
    if (warp == 0) {
        float r = (lane < 16) ? picked_r[lane] : 0.0f;
        float denom = warp_sum(r) + 1e-20f;
        if (lane < 16) {
            out_ids[row * 16 + lane] = picked_i[lane];
            out_w[row * 16 + lane] = (r / denom) * scale_factor;
        }
    }
}

// ============================================================================
// 7. Vocab-Sharded Local Argmax (FP32)
// ============================================================================

__global__ __launch_bounds__(256)
void k_local_argmax_f32(
    const float* __restrict__ logits,
    ArgmaxPair* __restrict__ out,
    int M, int vocab_loc, int vocab_off)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab_loc;
    float best_v = -INFINITY;
    int32_t best_i = vocab_off;
    for (int i = tid; i < vocab_loc; i += 256) {
        float v = lr[i];
        int32_t gi = vocab_off + i;
        if (v > best_v || (v == best_v && gi < best_i)) { best_v = v; best_i = gi; }
    }
    warp_argmax(best_v, best_i);
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int32_t gi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        }
        out[row] = ArgmaxPair{gv, gi, 0, 0};
    }
}

// ============================================================================
// 8. DFly2.1 Helpers
// ============================================================================

__global__ __launch_bounds__(256)
void k_dfly_mtp_fuse(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ eh_out,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int W, int hidden, bool fuse012)
{
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = hidden >> 3;
    if (d8 >= dim8) return;
    auto apply_slot = [&](int slot, const __nv_bfloat16* gptr) {
        if (slot >= W || !gptr) return;
        float hv[8], ev[8], gv[8], ov[8];
        unpack8_bf16(reinterpret_cast<const uint4*>(h)[slot * dim8 + d8], hv);
        unpack8_bf16(reinterpret_cast<const uint4*>(eh_out)[slot * dim8 + d8], ev);
        unpack8_bf16(reinterpret_cast<const uint4*>(gptr)[d8], gv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = hv[k] + gv[k] * ev[k];
        reinterpret_cast<uint4*>(h)[slot * dim8 + d8] = pack8_bf16(ov);
    };
    apply_slot(0, gate);
    if (fuse012) {
        apply_slot(1, gate1);
        apply_slot(2, gate2);
    }
}

__global__ __launch_bounds__(256)
void k_dfly_cat_norms(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ b, const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ cat_out,
    int rows, int hidden, float eps)
{
    const int row = blockIdx.x;
    const int half = blockIdx.y; // 0 -> a, 1 -> b
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];
    const int dim8 = hidden >> 3;
    // Note: if half==1 and b only has 1 row (anchor hidden shared across fuse012 slots), caller handles via row=0 or replicated
    const uint4* xp = reinterpret_cast<const uint4*>(half == 0 ? a : b) + static_cast<size_t>(row) * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(half == 0 ? wa : wb);
    uint4* op = reinterpret_cast<uint4*>(cat_out) + (static_cast<size_t>(row) * 2 + half) * dim8;
    float sq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float xv[8]; unpack8_bf16(xp[i], xv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sm[0] = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < dim8; i += 256) {
        float xv[8], wv[8], ov[8];
        unpack8_bf16(xp[i], xv);
        unpack8_bf16(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = bf16_round_f32(xv[k] * inv) * wv[k];
        op[i] = pack8_bf16(ov);
    }
}

__global__ __launch_bounds__(256)
void k_dfly_gather_kv_and_ids(
    const __nv_bfloat16* __restrict__ src_kv, const __nv_bfloat16* __restrict__ src_pe,
    const int32_t* __restrict__ ctx_ids,
    const __nv_bfloat16* __restrict__ blk_kv, const __nv_bfloat16* __restrict__ blk_pe,
    __nv_bfloat16* __restrict__ dst_kv, __nv_bfloat16* __restrict__ dst_pe,
    int32_t* __restrict__ out_ids,
    int ctx_len, int ctx_k, int W, bool sparse)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = ctx_k + W;
    if (row >= total) return;
    const int rank8 = kKvLoraRank >> 3; // 64
    const int rot8  = kQkRopeDim >> 3;  // 8
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    if (row < ctx_k) {
        const int32_t raw = sparse ? ctx_ids[row] : row;
        const bool valid = (raw >= 0 && raw < ctx_len);
        if (tid < rank8) {
            reinterpret_cast<uint4*>(dst_kv)[static_cast<size_t>(row) * rank8 + tid] =
                valid ? reinterpret_cast<const uint4*>(src_kv)[static_cast<size_t>(raw) * rank8 + tid] : zero4;
        }
        if (tid < rot8) {
            reinterpret_cast<uint4*>(dst_pe)[static_cast<size_t>(row) * rot8 + tid] =
                valid ? reinterpret_cast<const uint4*>(src_pe)[static_cast<size_t>(raw) * rot8 + tid] : zero4;
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = valid ? row : -1;
        }
    } else {
        const int blk = row - ctx_k;
        if (tid < rank8) {
            reinterpret_cast<uint4*>(dst_kv)[static_cast<size_t>(row) * rank8 + tid] =
                reinterpret_cast<const uint4*>(blk_kv)[static_cast<size_t>(blk) * rank8 + tid];
        }
        if (tid < rot8) {
            reinterpret_cast<uint4*>(dst_pe)[static_cast<size_t>(row) * rot8 + tid] =
                reinterpret_cast<const uint4*>(blk_pe)[static_cast<size_t>(blk) * rot8 + tid];
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = (blk <= tid) ? row : -1;
        }
    }
}

__global__ __launch_bounds__(256)
void k_dfly_gather_kv_and_ids_meta(
    const __nv_bfloat16* __restrict__ src_kv,
    const __nv_bfloat16* __restrict__ src_pe,
    const int32_t*       __restrict__ ctx_ids,
    const __nv_bfloat16* __restrict__ blk_kv,
    const __nv_bfloat16* __restrict__ blk_pe,
    __nv_bfloat16*       __restrict__ dst_kv,
    __nv_bfloat16*       __restrict__ dst_pe,
    int32_t*             __restrict__ out_ids,
    const DflyGraphMeta* __restrict__ d_meta,
    int W)
{
    const int ctx_len = d_meta->ctx_len;
    const int ctx_k   = d_meta->ctx_k;
    const bool sparse = (d_meta->use_sparse != 0);
    const int total   = ctx_k + W;
    const int row     = blockIdx.x;
    if (row >= total) return;

    const int tid = threadIdx.x;
    const int rank8 = kKvLoraRank >> 3;
    const int rot8  = kQkRopeDim >> 3;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    if (row < ctx_k) {
        const int32_t raw = sparse ? ctx_ids[row] : row;
        const bool valid = (raw >= 0 && raw < ctx_len);
        if (tid < rank8) {
            reinterpret_cast<uint4*>(dst_kv)[static_cast<size_t>(row) * rank8 + tid] =
                valid ? reinterpret_cast<const uint4*>(src_kv)[static_cast<size_t>(raw) * rank8 + tid] : zero4;
        }
        if (tid < rot8) {
            reinterpret_cast<uint4*>(dst_pe)[static_cast<size_t>(row) * rot8 + tid] =
                valid ? reinterpret_cast<const uint4*>(src_pe)[static_cast<size_t>(raw) * rot8 + tid] : zero4;
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = valid ? row : -1;
        }
    } else {
        const int blk = row - ctx_k;
        if (tid < rank8) {
            reinterpret_cast<uint4*>(dst_kv)[static_cast<size_t>(row) * rank8 + tid] =
                reinterpret_cast<const uint4*>(blk_kv)[static_cast<size_t>(blk) * rank8 + tid];
        }
        if (tid < rot8) {
            reinterpret_cast<uint4*>(dst_pe)[static_cast<size_t>(row) * rot8 + tid] =
                reinterpret_cast<const uint4*>(blk_pe)[static_cast<size_t>(blk) * rot8 + tid];
        }
        if (tid < W) {
            out_ids[static_cast<size_t>(tid) * total + row] = (blk <= tid) ? row : -1;
        }
    }
}

__global__ __launch_bounds__(256)
void k_dfly_confidence_scalar(
    const __nv_bfloat16* __restrict__ h_slot,
    const __nv_bfloat16* __restrict__ lc_feat,
    const __nv_bfloat16* __restrict__ conf_w,
    const __nv_bfloat16* __restrict__ conf_b,
    float* __restrict__ out_prob)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];
    float acc = 0.0f;
    for (int i = tid; i < kHidden; i += 256) {
        acc = fmaf(__bfloat162float(h_slot[i]), __bfloat162float(conf_w[i]), acc);
    }
    if (tid < kDflyLcRank) {
        acc = fmaf(__bfloat162float(lc_feat[tid]), __bfloat162float(conf_w[kHidden + tid]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7] + __bfloat162float(conf_b[0]);
        out_prob[0] = sigmoid_f32(tot);
    }
}

__global__ __launch_bounds__(32)
void k_dfly_argmax_to_tok(
    const ArgmaxPair* __restrict__ pairs, int world_size,
    int32_t* __restrict__ d_prev_tok, int32_t* __restrict__ d_draft_out_slot)
{
    if (threadIdx.x != 0) return;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int rk = 0; rk < world_size; ++rk) {
        ArgmaxPair p = pairs[rk];
        if (p.val > bv || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
    }
    d_prev_tok[0] = bi;
    d_draft_out_slot[0] = bi;
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_embed_broadcast_hc(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    __nv_bfloat16* d_hc_out, int M, int hidden, cudaStream_t stream)
{
    dim3 grid(((hidden >> 3) + 255) / 256, M);
    k_embed_broadcast_hc<<<grid, 256, 0, stream>>>(d_ids, d_embed, d_hc_out, M, hidden);
}

void launch_embed_broadcast_hc_vl(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_vis_embeds, const int32_t* d_vis_idx,
    __nv_bfloat16* d_hc_out, int M, int hidden, cudaStream_t stream)
{
    dim3 grid(((hidden >> 3) + 255) / 256, M);
    k_embed_broadcast_hc_vl<<<grid, 256, 0, stream>>>(d_ids, d_embed, d_vis_embeds, d_vis_idx, d_hc_out, M, hidden);
}

void launch_embed_rows(
    const int32_t* d_ids, const __nv_bfloat16* d_embed,
    __nv_bfloat16* d_out, int M, int hidden, cudaStream_t stream)
{
    dim3 grid(((hidden >> 3) + 255) / 256, M);
    k_embed_rows<<<grid, 256, 0, stream>>>(d_ids, d_embed, d_out, M, hidden);
}

void launch_rms_norm(
    const __nv_bfloat16* d_in, const __nv_bfloat16* d_w,
    __nv_bfloat16* d_out, int M, int dim, float eps, cudaStream_t stream)
{
    k_rms_norm_bf16<<<M, 256, 0, stream>>>(d_in, d_w, d_out, M, dim, eps);
}

void launch_add_rms_norm(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
    const __nv_bfloat16* d_w, __nv_bfloat16* d_out,
    int M, int dim, float eps, cudaStream_t stream)
{
    k_add_rms_norm_bf16<<<M, 256, 0, stream>>>(d_a, d_b, d_w, d_out, M, dim, eps);
}

void launch_add_bf16(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
    __nv_bfloat16* d_out, size_t n, cudaStream_t stream)
{
    size_t n8 = n >> 3;
    k_add_bf16<<<(n8 + 255) / 256, 256, 0, stream>>>(d_a, d_b, d_out, n8);
}

void launch_ihc_post(
    const __nv_bfloat16* d_hc_in, const __nv_bfloat16* d_branch,
    const float* d_post_gates, __nv_bfloat16* d_hc_out,
    int M, int dim, cudaStream_t stream)
{
    dim3 grid(((dim >> 3) + 255) / 256, M);
    k_ihc_post_2d<<<grid, 256, 0, stream>>>(d_hc_in, d_branch, d_post_gates, d_hc_out, M, dim);
}

void launch_ihc_pre_norm(
    const __nv_bfloat16* d_hc_in,
    const float* d_fn, const float* d_base, const float* d_scale,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_normed_out,
    float* d_post_gates, float* d_scratch,
    int M, int dim, int gates,
    float rms_eps, float gate_eps, float magnitude, float norm_eps,
    cudaStream_t stream,
    const __nv_bfloat16* d_fn_bf16,
    int32_t* d_done_cnt)
{
    if (M == 1 && d_fn_bf16 && d_done_cnt) {
        int pb = (dim + 127) / 128; // 24 blocks x 128 threads = 96 warps in 1 fused kernel!
        k_ihc_fused_m1_bf16<false><<<pb, 128, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn_bf16, d_base, d_scale, d_norm_w,
            nullptr, d_normed_out, d_post_gates, d_scratch, d_done_cnt,
            dim, gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    if (M <= 16 && d_fn_bf16) {
        int pb = (dim + 127) / 128; // 24 blocks x 128t: reads fn_bf16 1.0x for all M rows (0-ULP == M=1!)
        k_ihc_proj_small_m_bf16<false><<<pb, 128, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn_bf16, nullptr, d_scratch, M, dim, gates, pb);
        k_ihc_splitk_finish_norm_128<<<M, 128, 0, stream>>>(
            d_hc_in, d_scratch, d_base, d_scale, d_norm_w, d_normed_out, d_post_gates,
            M, dim, gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    if (M >= 64 && dim == 3072 && d_fn_bf16) {
        k_ihc_prefill_fused_1cta_bf16<false><<<M, 384, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn_bf16, d_base, d_scale, d_norm_w,
            nullptr, d_normed_out, d_post_gates, M, gates, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    int pb;
    if (M <= 16) {
        pb = (dim + 63) / 64; // 48 blocks x 64 threads x 4 elems = 12288 -> 100% of GB10's 48 SMs!
        k_ihc_splitk_proj<false><<<dim3(pb, M), 64, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn, nullptr, d_scratch, M, dim, gates, pb);
    } else if (d_fn_bf16) {
        pb = (dim + 255) / 256;
        k_ihc_prefill_proj_m16_bf16<false><<<dim3(pb, (M + 15) / 16), 256, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn_bf16, nullptr, d_scratch, M, dim, gates, pb);
    } else {
        pb = (dim + 255) / 256; // 12 blocks x 256 threads x 4 elems x 16 rows!
        k_ihc_prefill_proj_m16<false><<<dim3(pb, (M + 15) / 16), 256, 0, stream>>>(
            d_hc_in, nullptr, nullptr, d_fn, nullptr, d_scratch, M, dim, gates, pb);
    }
    k_ihc_splitk_finish_norm<<<M, 256, 0, stream>>>(
        d_hc_in, d_scratch, d_base, d_scale, d_norm_w, d_normed_out, d_post_gates,
        M, dim, gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
}

void launch_super_ihc_post_pre_norm(
    const __nv_bfloat16* d_hc_in, const __nv_bfloat16* d_branch,
    const float* d_old_post,
    const float* d_next_fn, const float* d_next_base, const float* d_next_scale,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_hc_out, __nv_bfloat16* d_normed_out,
    float* d_new_post, float* d_scratch,
    int M, int dim, int next_gates,
    float rms_eps, float gate_eps, float magnitude, float norm_eps,
    cudaStream_t stream,
    const __nv_bfloat16* d_next_fn_bf16,
    int32_t* d_done_cnt)
{
    if (M == 1 && d_next_fn_bf16 && d_done_cnt) {
        int pb = (dim + 127) / 128; // 24 blocks x 128 threads = 96 warps in 1 fused kernel!
        k_ihc_fused_m1_bf16<true><<<pb, 128, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn_bf16, d_next_base, d_next_scale, d_next_norm_w,
            d_hc_out, d_normed_out, d_new_post, d_scratch, d_done_cnt,
            dim, next_gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    if (M <= 16 && d_next_fn_bf16) {
        int pb = (dim + 127) / 128; // 24 blocks x 128t: reads fn_bf16 1.0x for all M rows (0-ULP == M=1!)
        k_ihc_proj_small_m_bf16<true><<<pb, 128, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn_bf16, d_hc_out, d_scratch, M, dim, next_gates, pb);
        k_ihc_splitk_finish_norm_128<<<M, 128, 0, stream>>>(
            d_hc_out, d_scratch, d_next_base, d_next_scale, d_next_norm_w, d_normed_out, d_new_post,
            M, dim, next_gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    if (M >= 64 && dim == 3072 && d_next_fn_bf16) {
        k_ihc_prefill_fused_1cta_bf16<true><<<M, 384, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn_bf16, d_next_base, d_next_scale, d_next_norm_w,
            d_hc_out, d_normed_out, d_new_post, M, next_gates, rms_eps, gate_eps, magnitude, norm_eps);
        return;
    }
    int pb;
    if (M <= 16) {
        pb = (dim + 63) / 64;
        k_ihc_splitk_proj<true><<<dim3(pb, M), 64, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn, d_hc_out, d_scratch, M, dim, next_gates, pb);
    } else if (d_next_fn_bf16) {
        pb = (dim + 255) / 256;
        k_ihc_prefill_proj_m16_bf16<true><<<dim3(pb, (M + 15) / 16), 256, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn_bf16, d_hc_out, d_scratch, M, dim, next_gates, pb);
    } else {
        pb = (dim + 255) / 256;
        k_ihc_prefill_proj_m16<true><<<dim3(pb, (M + 15) / 16), 256, 0, stream>>>(
            d_hc_in, d_branch, d_old_post, d_next_fn, d_hc_out, d_scratch, M, dim, next_gates, pb);
    }
    k_ihc_splitk_finish_norm<<<M, 256, 0, stream>>>(
        d_hc_out, d_scratch, d_next_base, d_next_scale, d_next_norm_w, d_normed_out, d_new_post,
        M, dim, next_gates, pb, rms_eps, gate_eps, magnitude, norm_eps);
}

void launch_engram_vk_bias_split(
    const __nv_bfloat16* d_vk, const __nv_bfloat16* d_val_b, const __nv_bfloat16* d_key_b,
    __nv_bfloat16* d_val_out, __nv_bfloat16* d_keys_out,
    int M, int dim, cudaStream_t stream)
{
    dim3 grid(((5 * dim) + 255) / 256, M);
    k_engram_vk_bias_split<<<grid, 256, 0, stream>>>(d_vk, d_val_b, d_key_b, d_val_out, d_keys_out, M, dim);
}

void launch_engram_head_norm(
    const __nv_bfloat16* d_raw, const __nv_bfloat16* d_head_w,
    __nv_bfloat16* d_out, int M, cudaStream_t stream)
{
    k_engram_head_norm<<<dim3(kEngramHeads, M), 128, 0, stream>>>(d_raw, d_head_w, d_out, M);
}

void launch_engram_gate_add(
    const __nv_bfloat16* d_hc_in, const __nv_bfloat16* d_val, const __nv_bfloat16* d_keys,
    const __nv_bfloat16* d_pre_gamma, const __nv_bfloat16* d_norm_key_w,
    const __nv_bfloat16* d_norm_query_w, const __nv_bfloat16* d_per_hc_scales,
    const uint8_t* d_valid_mask, __nv_bfloat16* d_hc_out,
    int M, int dim, cudaStream_t stream)
{
    k_engram_gate_add<<<M, 256, 0, stream>>>(
        d_hc_in, d_val, d_keys, d_pre_gamma, d_norm_key_w, d_norm_query_w,
        d_per_hc_scales, d_valid_mask, d_hc_out, M, dim);
}

void launch_swiglu_fused(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_out,
    int M, int inter, cudaStream_t stream)
{
    dim3 grid(((inter >> 3) + 255) / 256, M);
    k_swiglu_2d<false><<<grid, 256, 0, stream>>>(d_gu, d_out, M, inter, 0.0f);
}

void launch_clamped_swiglu(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_out,
    int M, int inter, float limit, cudaStream_t stream)
{
    dim3 grid(((inter >> 3) + 255) / 256, M);
    k_swiglu_2d<true><<<grid, 256, 0, stream>>>(d_gu, d_out, M, inter, limit);
}

void launch_sigmoid_mul_inplace(
    __nv_bfloat16* d_x, const __nv_bfloat16* d_gate, size_t n, cudaStream_t stream)
{
    size_t n8 = n >> 3;
    k_sigmoid_mul_inplace<<<(n8 + 255) / 256, 256, 0, stream>>>(d_x, d_gate, n8);
}

void launch_moe_router_topk16(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_router_w, const float* d_bias,
    int32_t* d_ids, float* d_weights, int M, float scale_factor,
    cublasHandle_t cublas, float* d_logits_scratch, cudaStream_t stream)
{
    if (M <= 16) {
        k_router_gemv_f32<<<dim3(kNumRoutedExperts / 8, M), 256, 0, stream>>>(d_x, d_router_w, d_logits_scratch, M);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     kNumRoutedExperts, M, kHidden,
                     &alpha,
                     d_router_w, CUDA_R_16BF, kHidden,
                     d_x, CUDA_R_16BF, kHidden,
                     &beta,
                     d_logits_scratch, CUDA_R_32F, kNumRoutedExperts,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    k_router_topk16_e512<<<M, 256, 0, stream>>>(d_logits_scratch, d_bias, d_ids, d_weights, M, scale_factor);
}

void launch_moe_router_topk16_from_logits(
    const float* d_logits, const float* d_bias,
    int32_t* d_ids, float* d_weights,
    int M, float scale_factor, cudaStream_t stream)
{
    k_router_topk16_e512<<<M, 256, 0, stream>>>(d_logits, d_bias, d_ids, d_weights, M, scale_factor);
}

void launch_local_argmax_f32(
    const float* d_logits, ArgmaxPair* d_out,
    int M, int vocab_loc, int vocab_off, cudaStream_t stream)
{
    k_local_argmax_f32<<<M, 256, 0, stream>>>(d_logits, d_out, M, vocab_loc, vocab_off);
}

void launch_dfly_mtp_fuse(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_eh_out,
    const __nv_bfloat16* d_gate, const __nv_bfloat16* d_gate1, const __nv_bfloat16* d_gate2,
    int W, int hidden, bool fuse012, cudaStream_t stream)
{
    k_dfly_mtp_fuse<<<((hidden >> 3) + 255) / 256, 256, 0, stream>>>(
        d_h, d_eh_out, d_gate, d_gate1, d_gate2, W, hidden, fuse012);
}

void launch_dfly_cat_norms(
    const __nv_bfloat16* d_a, const __nv_bfloat16* d_wa,
    const __nv_bfloat16* d_b, const __nv_bfloat16* d_wb,
    __nv_bfloat16* d_cat_out, int rows, int hidden, float eps, cudaStream_t stream)
{
    k_dfly_cat_norms<<<dim3(rows, 2), 256, 0, stream>>>(d_a, d_wa, d_b, d_wb, d_cat_out, rows, hidden, eps);
}

void launch_dfly_gather_kv_and_ids(
    const __nv_bfloat16* d_src_kv, const __nv_bfloat16* d_src_pe, const int32_t* d_ctx_ids,
    const __nv_bfloat16* d_blk_kv, const __nv_bfloat16* d_blk_pe,
    __nv_bfloat16* d_dst_kv, __nv_bfloat16* d_dst_pe, int32_t* d_out_ids,
    int ctx_len, int ctx_k, int W, bool sparse, cudaStream_t stream)
{
    k_dfly_gather_kv_and_ids<<<ctx_k + W, 256, 0, stream>>>(
        d_src_kv, d_src_pe, d_ctx_ids, d_blk_kv, d_blk_pe, d_dst_kv, d_dst_pe, d_out_ids,
        ctx_len, ctx_k, W, sparse);
}

void launch_dfly_gather_kv_and_ids_meta(
    const __nv_bfloat16* d_src_kv, const __nv_bfloat16* d_src_pe, const int32_t* d_ctx_ids,
    const __nv_bfloat16* d_blk_kv, const __nv_bfloat16* d_blk_pe,
    __nv_bfloat16* d_dst_kv, __nv_bfloat16* d_dst_pe, int32_t* d_out_ids,
    const DflyGraphMeta* d_meta, int W, cudaStream_t stream)
{
    k_dfly_gather_kv_and_ids_meta<<<kIdxCandidateTopK + W, 256, 0, stream>>>(
        d_src_kv, d_src_pe, d_ctx_ids, d_blk_kv, d_blk_pe, d_dst_kv, d_dst_pe, d_out_ids, d_meta, W);
}

void launch_dfly_confidence_scalar(
    const __nv_bfloat16* d_h_slot, const __nv_bfloat16* d_lc_feat,
    const __nv_bfloat16* d_conf_w, const __nv_bfloat16* d_conf_b,
    float* d_out_prob, cudaStream_t stream)
{
    k_dfly_confidence_scalar<<<1, 256, 0, stream>>>(d_h_slot, d_lc_feat, d_conf_w, d_conf_b, d_out_prob);
}

__global__ __launch_bounds__(256)
void k_deinterleave_logits(
    const float* __restrict__ src_all, // [world, rows, vocab_loc]
    float*       __restrict__ dst_all, // [rows, world * vocab_loc]
    int world, int rows, int vocab_loc)
{
    const size_t total = static_cast<size_t>(rows) * world * vocab_loc;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const size_t full_v = static_cast<size_t>(world) * vocab_loc;
    const int r = static_cast<int>(idx / full_v);
    const int col = static_cast<int>(idx - static_cast<size_t>(r) * full_v);
    const int rk = col / vocab_loc;
    const int vl = col - rk * vocab_loc;
    dst_all[idx] = src_all[(static_cast<size_t>(rk) * rows + r) * vocab_loc + vl];
}

void launch_deinterleave_logits(
    const float* d_src_all, float* d_dst_all,
    int world, int rows, int vocab_loc, cudaStream_t stream)
{
    const size_t total = static_cast<size_t>(rows) * world * vocab_loc;
    if (total == 0) return;
    k_deinterleave_logits<<<static_cast<int>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_src_all, d_dst_all, world, rows, vocab_loc);
}

void launch_dfly_argmax_to_tok(
    const ArgmaxPair* d_pairs, int world_size,
    int32_t* d_prev_tok, int32_t* d_draft_out_slot,
    cudaStream_t stream)
{
    k_dfly_argmax_to_tok<<<1, 32, 0, stream>>>(d_pairs, world_size, d_prev_tok, d_draft_out_slot);
}

} // namespace hy41::kernels
