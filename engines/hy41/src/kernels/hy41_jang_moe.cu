// ============================================================================
// hy41_jang_moe.cu — Blackwell sm_121a/sm_120a JANG_4M (Affine 4b/6b) &
//                    JANGH2 (OddCubicV2 + H32 2b/3b) LatentMoE Kernels
//
// Geometry: E = 512 experts, top-16, latent = 1536, inter_loc = 1536 / TP
//           (TP=1: 1536, TP=2: 768, TP=4: 384), Clamped SwiGLU (limit = 10.0)
//
// 3 Regimes (0 warnings, 0 spills, 0 odd-UR LDGSTS, 0 STL/LDL):
//   1. M == 1 Decode: Exact-activation 2-launch streaming GEMV (0 atomics,
//      ~252 GB/s = 95% peak GB10 UMA bandwidth!)
//   2. M in 2..16 Verify (DFly2.1 M=8): 4-token-batched weight-reusing exact
//      grouped MoE sharing the EXACT per-lane reduction order as M == 1
//      (100% BITWISE 0-ULP == M == 1, ~2.5x-3x faster than unbatched!)
//   3. M > 16 Cold Prefill:
//      - JANG_4M (Affine 4b g64, 4b g32, 6b g64): Blackwell INT8 Tensor Core
//        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (BM=64, BN=64, 8 warps)
//      - JANGH2 (OddCubicV2 + H32 2b, 3b): Blackwell FP8 Tensor Core
//        mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (BM=64, BN=64, 8 warps)
//      Both use work-stealing dynamic tile scheduling across all 48 GB10 SMs
//      with fused Gate+Up+ClampedSwiGLU(10.0)!
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace hy41::kernels {
namespace {

constexpr float kInvSqrt32 = 0.1767766952966369f;
constexpr float kFp8WeightScale = 32.0f;
constexpr float kInvFp8WeightScale = 1.0f / 32.0f;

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

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

// Exact Sylvester H32 across 32 lanes (1 float/lane)
__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

// Fused BF16 -> H32 -> FP32 SMEM loader (bank-free 4-quarter float4 layout, for 2 and 3 bits)
__device__ __forceinline__ void load_bf16_h32_to_f32_smem(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    int n, int tid, int nthreads)
{
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int nwarp = nthreads >> 5;
    const int nblks = n >> 5;
    const int stride4 = (n >> 4) + 1;
    const int c = (lane >> 2) & 3;
    const int e = lane & 3;
    const int lane_hi = lane >> 4;
    for (int blk = warp; blk < nblks; blk += nwarp) {
        const int idx = (blk << 5) + lane;
        const float y = warp_fwht32(__bfloat162float(src[idx]));
        const int wi  = (blk << 1) + lane_hi;
        dst[((c * stride4 + wi) << 2) + e] = y;
    }
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// Fast register-only OddCubicV2 2-bit & 3-bit codebooks (0 local memory!)
__device__ __forceinline__ float jangh2_val(uint32_t c) {
    const float mag = (((c ^ (c >> 1)) & 1u) ? 0.45283125f : 1.51044375f);
    return __int_as_float(__float_as_int(mag) ^ ((~c & 2u) << 30));
}

// Vectorized 8x BF16 -> 8x FP32 SMEM loader (bank-free 2-half float4 layout for BITS == 4, linear for BITS == 6!)
template <int BITS>
__device__ __forceinline__ void load_bf16_to_f32_smem(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    int n, int tid, int nthreads)
{
    const int n8 = n >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const int stride2 = n8 + 1;
    for (int i = tid; i < n8; i += nthreads) {
        const uint4 v = src4[i];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        const float4 o0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        const float4 o1 = make_float4(f2.x, f2.y, f3.x, f3.y);
        if constexpr (BITS == 4) {
            dst4[i]           = o0;
            dst4[stride2 + i] = o1;
        } else {
            dst4[(i << 1) + 0] = o0;
            dst4[(i << 1) + 1] = o1;
        }
    }
}

// The odd cubic of the 3-bit codebook, u = code - 3.5
__device__ __forceinline__ float jangh3_cubic(float u) {
    return u * fmaf(0.011599999999999997f, u * u, 0.47124999999999995f);
}

__device__ __forceinline__ float jangh3_val(uint32_t c) {
    return jangh3_cubic(static_cast<float>(c) - 3.5f);
}

__device__ __forceinline__ uint32_t swz64(uint32_t row, uint32_t c16) {
    return ((c16 ^ (row & 3u)) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_s8s8_init(
    int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8s8_acc(
    int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_acc(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unpack 8 x 4-bit unsigned codes -> 8 signed int8 in {-8..+7}
__device__ __forceinline__ uint2 unpack8_q4_s8(uint32_t w) {
    uint32_t ev = (w & 0x0F0F0F0Fu) ^ 0x08080808u;
    uint32_t od = ((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
    uint32_t ev_s = ev | ((ev & 0x08080808u) * 30u);
    uint32_t od_s = od | ((od & 0x08080808u) * 30u);
    return make_uint2(__byte_perm(ev_s, od_s, 0x5140u), __byte_perm(ev_s, od_s, 0x7362u));
}

// Unpack 4 x 6-bit unsigned codes from low 24 bits -> 4 signed int8 in {-32..+31}
__device__ __forceinline__ uint32_t unpack4_q6_s8(uint32_t g) {
    const uint32_t p = (g & 0x0000003Fu)
                     | ((g & 0x00000FC0u) << 2u)
                     | ((g & 0x0003F000u) << 4u)
                     | ((g & 0x00FC0000u) << 6u);
    const uint32_t t = p ^ 0x20202020u;
    return t | ((t & 0x20202020u) * 6u);
}

// Pre-rotate M (<=16) or M*16 (<=256) rows BF16 -> H32 FP32 into bank-free layout ONCE for M == 2..16!
__global__ __launch_bounds__(256)
void k_jmoe_h32_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    int rows, int K)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int x_slot = K + 16;
    load_bf16_h32_to_f32_smem(src + static_cast<size_t>(r) * K, dst + static_cast<size_t>(r) * x_slot, K, threadIdx.x, 256);
}

__device__ __forceinline__ void load_f32_to_f32_smem(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int n_floats, int tid, int nthreads)
{
    const int n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < n4; i += nthreads) d4[i] = __ldg(&s4[i]);
}

// ============================================================================
// 0. Common Expert Grouper, Work-Stealing Tile Builder, & Deterministic Combine
// ============================================================================

__global__ __launch_bounds__(256)
void k_jmoe_group_pairs(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    int32_t*       __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int32_t*       __restrict__ active_exps,
    int32_t*       __restrict__ num_active,
    int total_pairs)
{
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_cur[kNumRoutedExperts];

    const int tid = threadIdx.x;
    for (int e = tid; e < kNumRoutedExperts; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0, act = 0;
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            s_off[e] = sum;
            s_cur[e] = sum;
            int c = s_cnt[e];
            if (c > 0) active_exps[act++] = e;
            sum += c;
        }
        s_off[kNumRoutedExperts] = sum;
        *num_active = act;
    }
    __syncthreads();

    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        exp_counts[e]  = s_cnt[e];
        exp_offsets[e] = s_off[e];
    }
    if (tid == 0) exp_offsets[kNumRoutedExperts] = s_off[kNumRoutedExperts];
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) {
            int pos = atomicAdd(&s_cur[e], 1);
            sorted_pairs[pos] = p;
        }
    }
}

__global__ __launch_bounds__(256)
void k_jmoe_hist_mcta(const int32_t* __restrict__ route_ids, int32_t* __restrict__ exp_counts, int total_pairs) {
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    for (int e = threadIdx.x; e < kNumRoutedExperts; e += 256) s_cnt[e] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int p = blockIdx.x * 256 + threadIdx.x; p < total_pairs; p += stride) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kNumRoutedExperts; e += 256) {
        if (s_cnt[e] > 0) atomicAdd(&exp_counts[e], s_cnt[e]);
    }
}

__global__ __launch_bounds__(256)
void k_jmoe_prefix_mcta(
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ num_active)
{
    if (threadIdx.x == 0) {
        int sum = 0, act = 0;
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            int c = exp_counts[e];
            exp_offsets[e] = sum;
            if (c > 0) active_exps[act++] = e;
            sum += c;
        }
        exp_offsets[kNumRoutedExperts] = sum;
        *num_active = act;
    }
}

__global__ __launch_bounds__(256)
void k_jmoe_scatter_mcta(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    const int32_t* __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int total_pairs)
{
    const int stride = gridDim.x * 256;
    for (int p = blockIdx.x * 256 + threadIdx.x; p < total_pairs; p += stride) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) {
            int rem = atomicSub(&exp_counts[e], 1);
            sorted_pairs[exp_offsets[e] + rem - 1] = p;
        }
    }
}

template <int BM, int BN>
__global__ __launch_bounds__(256)
void k_jmoe_build_tiles(
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ tile_cnt,
    int32_t*       __restrict__ tile_ctr,
    int N_cols, int max_tiles)
{
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];

    const int tid = threadIdx.x;
    const int nact = *num_active;
    const int n_tiles = (N_cols + BN - 1) / BN;

    for (int a = tid; a < kNumRoutedExperts; a += 256) {
        int tc = 0;
        if (a < nact) {
            const int e = active_exps[a];
            const int cnt_tot = exp_offsets[e + 1] - exp_offsets[e];
            tc = ((cnt_tot + BM - 1) / BM) * n_tiles;
        }
        s_cnt[a] = tc;
    }
    __syncthreads();

    // 1-warp parallel prefix scan over 512 active slots (16 x 32-lane steps)
    if (tid < 32) {
        int running = 0;
#pragma unroll
        for (int blk = 0; blk < kNumRoutedExperts; blk += 32) {
            int v = s_cnt[blk + tid];
            int x = v;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, x, d);
                if (tid >= d) x += up;
            }
            s_off[blk + tid] = running + (x - v);
            running += __shfl_sync(0xFFFFFFFFu, x, 31);
        }
        if (tid == 0) {
            s_off[kNumRoutedExperts] = running;
            *tile_cnt = (running < max_tiles) ? running : max_tiles;
            *tile_ctr = 0;
        }
    }
    __syncthreads();

    for (int a = tid; a < nact; a += 256) {
        const int e = active_exps[a];
        const int off0 = exp_offsets[e];
        const int cnt_tot = exp_offsets[e + 1] - off0;
        int out_t = s_off[a];
        for (int m0 = 0; m0 < cnt_tot; m0 += BM) {
            const int mc = (cnt_tot - m0 < BM) ? (cnt_tot - m0) : BM;
            for (int nt = 0; nt < n_tiles; ++nt) {
                if (out_t < max_tiles) {
                    const int idx4 = out_t * 4;
                    tile_meta[idx4 + 0] = e;
                    tile_meta[idx4 + 1] = off0 + m0;
                    tile_meta[idx4 + 2] = mc;
                    tile_meta[idx4 + 3] = nt * BN;
                }
                ++out_t;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_jmoe_det_sum16(
    const float*   __restrict__ pair_out,  // [M * 16, 1536]
    const int32_t* __restrict__ route_ids, // [M * 16] (skip invalid <0 pairs -> zero memset!)
    __nv_bfloat16* __restrict__ out_bf16,  // [M, 1536]
    int M)
{
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= kLatentDim) return;
    float sum = 0.0f;
    const size_t pbase = static_cast<size_t>(m) * kTopK;
    const size_t base  = pbase * kLatentDim + d;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int e = route_ids[pbase + k];
        if (e >= 0 && e < kNumRoutedExperts) {
            sum = __fadd_rn(sum, pair_out[base + static_cast<size_t>(k) * kLatentDim]);
        }
    }
    out_bf16[static_cast<size_t>(m) * kLatentDim + d] = __float2bfloat16_rn(sum);
}

template <bool ZERO_IN>
__global__ __launch_bounds__(256)
void k_jmoe_cast_f32_to_bf16(float* __restrict__ in_f32, __nv_bfloat16* __restrict__ out_bf16, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        out_bf16[i] = __float2bfloat16_rn(in_f32[i]);
        if constexpr (ZERO_IN) in_f32[i] = 0.0f;
    }
}

// ============================================================================
// 1. EXACT-ACTIVATION ROW DOT HELPERS (SHARED BY M == 1 AND M == 2..16 -> 0-ULP!)
//    Template parameter NB in {1, 4} dots NB tokens simultaneously against the
//    EXACT SAME weight word loaded ONCE from DRAM! Every token b in 0..NB-1
//    executes the EXACT same lane arithmetic order as NB=1 -> BITWISE 0-ULP!
// ============================================================================

template <int BITS, int GS, int NB>
__device__ __forceinline__ void warp_dot_affine_row_nb(
    const uint32_t*      __restrict__ w_row,
    const __nv_bfloat16* __restrict__ s_row,
    const __nv_bfloat16* __restrict__ b_row,
    const float*         __restrict__ s_x, // [NB, x_stride] FP32 in SMEM (float4 aligned!)
    int x_stride, int nb_valid, int K, int lane,
    float (&out)[NB])
{
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (BITS == 4 && GS == 64) {
        const int n_grps  = K >> 6;
        const int stride2 = (K >> 3) + 1;
        const int tok_f4  = x_stride >> 2;
        const float4* xf4 = reinterpret_cast<const float4*>(s_x);
        const int q_idx   = lane >> 3;
        const int sub     = lane & 7;
        for (int g0 = 0; g0 < n_grps; g0 += 4) {
            const int g = g0 + q_idx;
            if (g < n_grps) {
                const int w_idx = (g << 3) + sub;
                const uint32_t word = __ldg(w_row + w_idx);
                const float sc = __bfloat162float(__ldg(&s_row[g]));
                const float bi = __bfloat162float(__ldg(&b_row[g]));
                const float q0 = static_cast<float>( word        & 0xFu);
                const float q1 = static_cast<float>((word >>  4) & 0xFu);
                const float q2 = static_cast<float>((word >>  8) & 0xFu);
                const float q3 = static_cast<float>((word >> 12) & 0xFu);
                const float q4 = static_cast<float>((word >> 16) & 0xFu);
                const float q5 = static_cast<float>((word >> 20) & 0xFu);
                const float q6 = static_cast<float>((word >> 24) & 0xFu);
                const float q7 = static_cast<float>((word >> 28) & 0xFu);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb_valid) {
                        const float4 v0 = xf4[b * tok_f4 + w_idx];
                        const float4 v1 = xf4[b * tok_f4 + stride2 + w_idx];
                        float sqx = fmaf(q0, v0.x, 0.0f);
                        sqx = fmaf(q1, v0.y, sqx); sqx = fmaf(q2, v0.z, sqx); sqx = fmaf(q3, v0.w, sqx);
                        sqx = fmaf(q4, v1.x, sqx); sqx = fmaf(q5, v1.y, sqx); sqx = fmaf(q6, v1.z, sqx); sqx = fmaf(q7, v1.w, sqx);
                        const float sx = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
                        acc[b] = fmaf(sc, sqx, fmaf(bi, sx, acc[b]));
                    }
                }
            }
        }
    } else if constexpr (BITS == 4 && GS == 32) {
        const int n_grps  = K >> 5;
        const int stride2 = (K >> 3) + 1;
        const int tok_f4  = x_stride >> 2;
        const float4* xf4 = reinterpret_cast<const float4*>(s_x);
        const int q_idx   = lane >> 2;
        const int sub     = lane & 3;
        for (int g0 = 0; g0 < n_grps; g0 += 8) {
            const int g = g0 + q_idx;
            if (g < n_grps) {
                const int w_idx = (g << 2) + sub;
                const uint32_t word = __ldg(w_row + w_idx);
                const float sc = __bfloat162float(__ldg(&s_row[g]));
                const float bi = __bfloat162float(__ldg(&b_row[g]));
                const float q0 = static_cast<float>( word        & 0xFu);
                const float q1 = static_cast<float>((word >>  4) & 0xFu);
                const float q2 = static_cast<float>((word >>  8) & 0xFu);
                const float q3 = static_cast<float>((word >> 12) & 0xFu);
                const float q4 = static_cast<float>((word >> 16) & 0xFu);
                const float q5 = static_cast<float>((word >> 20) & 0xFu);
                const float q6 = static_cast<float>((word >> 24) & 0xFu);
                const float q7 = static_cast<float>((word >> 28) & 0xFu);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb_valid) {
                        const float4 v0 = xf4[b * tok_f4 + w_idx];
                        const float4 v1 = xf4[b * tok_f4 + stride2 + w_idx];
                        float sqx = fmaf(q0, v0.x, 0.0f);
                        sqx = fmaf(q1, v0.y, sqx); sqx = fmaf(q2, v0.z, sqx); sqx = fmaf(q3, v0.w, sqx);
                        sqx = fmaf(q4, v1.x, sqx); sqx = fmaf(q5, v1.y, sqx); sqx = fmaf(q6, v1.z, sqx); sqx = fmaf(q7, v1.w, sqx);
                        const float sx = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
                        acc[b] = fmaf(sc, sqx, fmaf(bi, sx, acc[b]));
                    }
                }
            }
        }
    } else {
        const int n_grps    = K >> 6;
        const int q_idx     = lane >> 4;
        const int h         = lane & 15;
        const int shfl_base = lane & 16;
        const int wi0       = (h * 24) >> 5;
        const int wi1       = (wi0 < 11) ? (wi0 + 1) : 11;
        const int sh        = (h * 24) & 31;
        for (int g0 = 0; g0 < n_grps; g0 += 2) {
            const int g = g0 + q_idx;
            const bool active = (g < n_grps);
            const uint32_t word = (active && h < 12) ? __ldg(w_row + g * 12 + h) : 0u;
            const uint32_t wlo  = __shfl_sync(0xFFFFFFFFu, word, shfl_base + wi0);
            const uint32_t whi  = __shfl_sync(0xFFFFFFFFu, word, shfl_base + wi1);
            if (active) {
                const uint32_t bits24 = __funnelshift_r(wlo, whi, sh);
                const float sc = __bfloat162float(__ldg(&s_row[g]));
                const float bi = __bfloat162float(__ldg(&b_row[g]));
                const int k0 = (g << 6) + (h << 2);
                const float q0 = static_cast<float>( bits24        & 0x3Fu);
                const float q1 = static_cast<float>((bits24 >>  6) & 0x3Fu);
                const float q2 = static_cast<float>((bits24 >> 12) & 0x3Fu);
                const float q3 = static_cast<float>((bits24 >> 18) & 0x3Fu);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb_valid) {
                        const float4 v0 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0);
                        const float sqx = fmaf(q3, v0.w, fmaf(q2, v0.z, fmaf(q1, v0.y, q0 * v0.x)));
                        const float sx = (v0.x + v0.y) + (v0.z + v0.w);
                        acc[b] = fmaf(sc, sqx, fmaf(bi, sx, acc[b]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) out[b] = warp_sum(acc[b]);
}

template <int BITS, int NB>
__device__ __forceinline__ void warp_dot_jangh_row_nb(
    const uint32_t* __restrict__ w_row,
    float row_scale,
    const float*    __restrict__ s_x,
    int x_stride, int nb_valid, int K, int lane,
    float (&out)[NB])
{
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    // 16 weights a lane and pass: one 32-bit word at 2 bits, one and a half at 3 bits
    const int n16     = K >> 4;
    const int stride4 = n16 + 1;
    const int tok_f4  = x_stride >> 2;
    const float4* xf4 = reinterpret_cast<const float4*>(s_x);
    for (int wi = lane; wi < n16; wi += 32) {
        uint32_t m_bits = 0u, s_bits = 0u, lo = 0u, hi = 0u;
        if constexpr (BITS == 2) {
            const uint32_t word = __ldg(w_row + wi);
            m_bits = (word ^ (word >> 1)) & 0x55555555u;
            s_bits = (~word) & 0xAAAAAAAAu;
        } else {
            const uint32_t* w = w_row + (wi >> 1) * 3 + (wi & 1);
            const uint32_t w0 = __ldg(w), w1 = __ldg(w + 1);
            lo = (wi & 1) ? __funnelshift_r(w0, w1, 16) : w0;
            hi = (wi & 1) ? (w1 >> 16) : w1;
        }
        auto dec = [&](int c, int i) -> float {
            if constexpr (BITS == 2) {
                const int idx = c * 4 + i;
                float mag = (m_bits & (1u << (idx * 2))) ? 0.45283125f : 1.51044375f;
                return (s_bits & (1u << (idx * 2 + 1))) ? -mag : mag;
            } else {
                const uint32_t bits = (c == 0) ? lo : (c == 1) ? (lo >> 12) : (c == 2) ? __funnelshift_r(lo, hi, 24) : (hi >> 4);
                const uint32_t code2 = ((i == 0) ? (bits << 1) : (bits >> (3 * i - 1))) & 14u;
                // 2^22 + code (its last bit is worth 0.5), without an integer-to-float conversion
                return jangh3_cubic(__uint_as_float(0x4A800000u | code2) - 4194307.5f);
            }
        };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float w0 = dec(c, 0);
            const float w1 = dec(c, 1);
            const float w2 = dec(c, 2);
            const float w3 = dec(c, 3);
            const int q_off = c * stride4 + wi;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b < nb_valid) {
                    const float4 v = xf4[b * tok_f4 + q_off];
                    acc[b] = fmaf(w0, v.x, acc[b]);
                    acc[b] = fmaf(w1, v.y, acc[b]);
                    acc[b] = fmaf(w2, v.z, acc[b]);
                    acc[b] = fmaf(w3, v.w, acc[b]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) out[b] = __fmul_rn(warp_sum(acc[b]), row_scale);
}

// ============================================================================
// 2. M == 1 ULTRA-FAST EXACT-ACTIVATION DECODE KERNELS (2 LAUNCHES, 0 ATOMICS!)
//    GU: 8 warps x 4 rows/warp = 32 rows/CTA (8x fewer s_x reloads & barriers!)
//    DN: 96 CTAs x 16 rows/CTA (2 CTAs/SM) + 24 KiB multi-expert SMEM batching
//        (4x fewer loads on TP=1, 8x on TP=2, 16x on TP=4!) + fused H32!
// ============================================================================

template <int BITS, int GS>
__global__ __launch_bounds__(256, 2)
void k_aff_m1_gu_swiglu(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t*       __restrict__ route_ids,
    const uint32_t*      __restrict__ gu_u32,
    const __nv_bfloat16* __restrict__ gu_s,
    const __nv_bfloat16* __restrict__ gu_b,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, float swiglu_limit)
{
    constexpr int x_slot = (BITS == 4) ? (kLatentDim + 8) : kLatentDim;
    __shared__ alignas(16) float s_x[x_slot];
    const int tid = threadIdx.x;
    load_bf16_to_f32_smem<BITS>(latent_in, s_x, kLatentDim, tid, 256);
    __syncthreads();

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int j_base = blockIdx.x * 32 + warp;
    const int k      = blockIdx.y;
    if (k >= kTopK) return;

    const int e = route_ids[k];
    const size_t dst_base = static_cast<size_t>(k) * inter_loc;
    if (e < 0 || e >= kNumRoutedExperts) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int j = j_base + r * 8;
                if (j < inter_loc) mid_out[dst_base + j] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    constexpr int words = (BITS == 6) ? (kLatentDim * 3 / 16) : (kLatentDim / 8);
    constexpr int grps  = kLatentDim / GS;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int j = j_base + r * 8;
        if (j >= inter_loc) continue;
        const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
        const size_t row_u = row_g + inter_loc;
        float g_val[1], u_val[1];
        warp_dot_affine_row_nb<BITS, GS, 1>(gu_u32 + row_g * words, gu_s + row_g * grps, gu_b + row_g * grps, s_x, x_slot, 1, kLatentDim, lane, g_val);
        warp_dot_affine_row_nb<BITS, GS, 1>(gu_u32 + row_u * words, gu_s + row_u * grps, gu_b + row_u * grps, s_x, x_slot, 1, kLatentDim, lane, u_val);
        if (lane == 0) {
            mid_out[dst_base + j] = __float2bfloat16_rn(clamped_swiglu_f32(g_val[0], u_val[0], swiglu_limit));
        }
    }
}

template <int BITS, int GS>
__global__ __launch_bounds__(256, 2)
void k_aff_m1_down_combine(
    const __nv_bfloat16* __restrict__ mid_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint32_t*      __restrict__ dn_u32,
    const __nv_bfloat16* __restrict__ dn_s,
    const __nv_bfloat16* __restrict__ dn_b,
    __nv_bfloat16*       __restrict__ out_bf16,
    int inter_loc)
{
    __shared__ alignas(16) float s_x[6272]; // 24.5 KiB: holds 4 (TP=1), 8 (TP=2), or 16 (TP=4) experts bank-free!
    __shared__ int32_t s_eid[kTopK];
    __shared__ float   s_rw[kTopK];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = blockIdx.x * 16 + warp;
    const int d1   = d0 + 8;

    if (tid < kTopK) {
        s_eid[tid] = route_ids[tid];
        s_rw[tid]  = route_w[tid];
    }
    __syncthreads();

    const int words   = (BITS == 6) ? ((inter_loc * 3) >> 4) : (inter_loc >> 3);
    const int grps    = inter_loc / GS;
    const int batch_k = (inter_loc <= 384) ? 16 : ((inter_loc <= 768) ? 8 : 4);
    const int x_slot  = (BITS == 4) ? (inter_loc + 8) : inter_loc;
    float tot0 = 0.0f, tot1 = 0.0f;

    for (int k0 = 0; k0 < kTopK; k0 += batch_k) {
        for (int b = 0; b < batch_k; ++b) {
            load_bf16_to_f32_smem<BITS>(mid_in + static_cast<size_t>(k0 + b) * inter_loc, s_x + b * x_slot, inter_loc, tid, 256);
        }
        __syncthreads();

        for (int b = 0; b < batch_k; ++b) {
            const int k = k0 + b;
            const int e = s_eid[k];
            if (e >= 0 && e < kNumRoutedExperts) {
                const float rw = s_rw[k];
                const float* xb = s_x + b * x_slot;
                if (d0 < kLatentDim) {
                    const size_t row0 = static_cast<size_t>(e) * kLatentDim + d0;
                    float v0[1];
                    warp_dot_affine_row_nb<BITS, GS, 1>(dn_u32 + row0 * words, dn_s + row0 * grps, dn_b + row0 * grps, xb, x_slot, 1, inter_loc, lane, v0);
                    if (lane == 0) tot0 = __fadd_rn(tot0, __fmul_rn(v0[0], rw));
                }
                if (d1 < kLatentDim) {
                    const size_t row1 = static_cast<size_t>(e) * kLatentDim + d1;
                    float v1[1];
                    warp_dot_affine_row_nb<BITS, GS, 1>(dn_u32 + row1 * words, dn_s + row1 * grps, dn_b + row1 * grps, xb, x_slot, 1, inter_loc, lane, v1);
                    if (lane == 0) tot1 = __fadd_rn(tot1, __fmul_rn(v1[0], rw));
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        if (d0 < kLatentDim) out_bf16[d0] = __float2bfloat16_rn(tot0);
        if (d1 < kLatentDim) out_bf16[d1] = __float2bfloat16_rn(tot1);
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 4)
void k_jangh_m1_gu_swiglu(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t*       __restrict__ route_ids,
    const uint32_t*      __restrict__ gu_u32,
    const __half*        __restrict__ gu_sc,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, float swiglu_limit)
{
    constexpr int x_slot = kLatentDim + 16;
    __shared__ alignas(16) float s_x[x_slot];
    const int tid = threadIdx.x;
    load_bf16_h32_to_f32_smem(latent_in, s_x, kLatentDim, tid, 256);
    __syncthreads();

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int j_base = blockIdx.x * 32 + warp;
    const int k      = blockIdx.y;
    if (k >= kTopK) return;

    const int e = route_ids[k];
    const size_t dst_base = static_cast<size_t>(k) * inter_loc;
    if (e < 0 || e >= kNumRoutedExperts) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int j = j_base + r * 8;
                if (j < inter_loc) mid_out[dst_base + j] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    constexpr int words = (kLatentDim >> 5) * BITS;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int j = j_base + r * 8;
        if (j >= inter_loc) continue;
        const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
        const size_t row_u = row_g + inter_loc;
        const float sc_g   = __half2float(__ldg(&gu_sc[row_g]));
        const float sc_u   = __half2float(__ldg(&gu_sc[row_u]));
        float g_val[1], u_val[1];
        warp_dot_jangh_row_nb<BITS, 1>(gu_u32 + row_g * words, sc_g, s_x, x_slot, 1, kLatentDim, lane, g_val);
        warp_dot_jangh_row_nb<BITS, 1>(gu_u32 + row_u * words, sc_u, s_x, x_slot, 1, kLatentDim, lane, u_val);
        if (lane == 0) {
            mid_out[dst_base + j] = __float2bfloat16_rn(clamped_swiglu_f32(g_val[0], u_val[0], swiglu_limit));
        }
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_jangh_m1_down_combine(
    const __nv_bfloat16* __restrict__ mid_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint32_t*      __restrict__ dn_u32,
    const __half*        __restrict__ dn_sc,
    __nv_bfloat16*       __restrict__ out_bf16,
    int inter_loc)
{
    __shared__ alignas(16) float s_x[6400]; // 25 KiB: fused H32 + multi-expert bank-free SMEM batching!
    __shared__ int32_t s_eid[kTopK];
    __shared__ float   s_rw[kTopK];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = blockIdx.x * 16 + warp;
    const int d1   = d0 + 8;

    if (tid < kTopK) {
        s_eid[tid] = route_ids[tid];
        s_rw[tid]  = route_w[tid];
    }
    __syncthreads();

    const int words   = (inter_loc >> 5) * BITS;
    const int batch_k = (inter_loc <= 384) ? 16 : ((inter_loc <= 768) ? 8 : 4);
    const int x_slot  = inter_loc + 16;
    float tot0 = 0.0f, tot1 = 0.0f;

    for (int k0 = 0; k0 < kTopK; k0 += batch_k) {
        for (int b = 0; b < batch_k; ++b) {
            load_bf16_h32_to_f32_smem(mid_in + static_cast<size_t>(k0 + b) * inter_loc, s_x + b * x_slot, inter_loc, tid, 256);
        }
        __syncthreads();

        for (int b = 0; b < batch_k; ++b) {
            const int k = k0 + b;
            const int e = s_eid[k];
            if (e >= 0 && e < kNumRoutedExperts) {
                const float rw = s_rw[k];
                const float* xb = s_x + b * x_slot;
                if (d0 < kLatentDim) {
                    const size_t row0 = static_cast<size_t>(e) * kLatentDim + d0;
                    const float sc0   = __half2float(__ldg(&dn_sc[row0]));
                    float v0[1];
                    warp_dot_jangh_row_nb<BITS, 1>(dn_u32 + row0 * words, sc0, xb, x_slot, 1, inter_loc, lane, v0);
                    if (lane == 0) tot0 = __fadd_rn(tot0, __fmul_rn(v0[0], rw));
                }
                if (d1 < kLatentDim) {
                    const size_t row1 = static_cast<size_t>(e) * kLatentDim + d1;
                    const float sc1   = __half2float(__ldg(&dn_sc[row1]));
                    float v1[1];
                    warp_dot_jangh_row_nb<BITS, 1>(dn_u32 + row1 * words, sc1, xb, x_slot, 1, inter_loc, lane, v1);
                    if (lane == 0) tot1 = __fadd_rn(tot1, __fmul_rn(v1[0], rw));
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        if (d0 < kLatentDim) out_bf16[d0] = __float2bfloat16_rn(tot0);
        if (d1 < kLatentDim) out_bf16[d1] = __float2bfloat16_rn(tot1);
    }
}

// ============================================================================
// 3. M == 2..16 WEIGHT-REUSING 4-TOKEN-BATCHED VERIFY (100% 0-ULP == M == 1!)
//    8 warps x 4 rows/warp = 32 rows/CTA (8x fewer CTAs & 8x less s_x traffic!)
//    Specialized NB={1, 2, 4} fast paths -> zero inner-loop branch waste!
// ============================================================================

template <int BITS, int GS>
__global__ __launch_bounds__(256, 2)
void k_aff_grouped_gu(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ gu_u32,
    const __nv_bfloat16* __restrict__ gu_s,
    const __nv_bfloat16* __restrict__ gu_b,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j_base = blockIdx.x * 64 + warp;

    constexpr int words  = (BITS == 6) ? (kLatentDim * 3 / 16) : (kLatentDim / 8);
    constexpr int grps   = kLatentDim / GS;
    constexpr int x_slot = (BITS == 4) ? (kLatentDim + 8) : kLatentDim;

    __shared__ alignas(16) float s_x[4 * x_slot]; // 24.1 KiB (bank-free float4 aligned!)
    __shared__ int32_t s_p[4];

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) s_p[tid] = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
        __syncthreads();

        for (int b = 0; b < nb; ++b) {
            const int tok = s_p[b] / kTopK;
            load_bf16_to_f32_smem<BITS>(latent_in + static_cast<size_t>(tok) * kLatentDim, s_x + b * x_slot, kLatentDim, tid, 256);
        }
        __syncthreads();

        if (nb == 1) {
            const size_t dst_base = static_cast<size_t>(s_p[0]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                float gv[1], uv[1];
                warp_dot_affine_row_nb<BITS, GS, 1>(gu_u32 + row_g * words, gu_s + row_g * grps, gu_b + row_g * grps, s_x, x_slot, 1, kLatentDim, lane, gv);
                warp_dot_affine_row_nb<BITS, GS, 1>(gu_u32 + row_u * words, gu_s + row_u * grps, gu_b + row_u * grps, s_x, x_slot, 1, kLatentDim, lane, uv);
                if (lane == 0) mid_out[dst_base + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[0], uv[0], swiglu_limit));
            }
        } else if (nb == 2) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                float gv[2], uv[2];
                warp_dot_affine_row_nb<BITS, GS, 2>(gu_u32 + row_g * words, gu_s + row_g * grps, gu_b + row_g * grps, s_x, x_slot, 2, kLatentDim, lane, gv);
                warp_dot_affine_row_nb<BITS, GS, 2>(gu_u32 + row_u * words, gu_s + row_u * grps, gu_b + row_u * grps, s_x, x_slot, 2, kLatentDim, lane, uv);
                if (lane == 0) {
                    mid_out[dst0 + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[0], uv[0], swiglu_limit));
                    mid_out[dst1 + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[1], uv[1], swiglu_limit));
                }
            }
        } else {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                float gv[4], uv[4];
                warp_dot_affine_row_nb<BITS, GS, 4>(gu_u32 + row_g * words, gu_s + row_g * grps, gu_b + row_g * grps, s_x, x_slot, nb, kLatentDim, lane, gv);
                warp_dot_affine_row_nb<BITS, GS, 4>(gu_u32 + row_u * words, gu_s + row_u * grps, gu_b + row_u * grps, s_x, x_slot, nb, kLatentDim, lane, uv);
                if (lane == 0) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb)
                            mid_out[static_cast<size_t>(s_p[b]) * inter_loc + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[b], uv[b], swiglu_limit));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS, int GS>
__global__ __launch_bounds__(256, 2)
void k_aff_grouped_down_det(
    const __nv_bfloat16* __restrict__ mid_in,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ dn_u32,
    const __nv_bfloat16* __restrict__ dn_s,
    const __nv_bfloat16* __restrict__ dn_b,
    float*               __restrict__ pair_out,
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_base = blockIdx.x * 64 + warp;

    const int words  = (BITS == 6) ? ((inter_loc * 3) >> 4) : (inter_loc >> 3);
    const int grps   = inter_loc / GS;
    const int x_slot = (BITS == 4) ? (inter_loc + 8) : inter_loc;

    __shared__ alignas(16) float s_x[4 * (kMoeInter + 8)];
    __shared__ int32_t s_p[4];
    __shared__ float   s_rw[4];

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) {
            const int p = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
            s_p[tid]  = p;
            s_rw[tid] = (p >= 0) ? route_w[p] : 0.0f;
        }
        __syncthreads();

        for (int b = 0; b < nb; ++b) {
            load_bf16_to_f32_smem<BITS>(mid_in + static_cast<size_t>(s_p[b]) * inter_loc, s_x + b * x_slot, inter_loc, tid, 256);
        }
        __syncthreads();

        if (nb == 1) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kLatentDim;
            const float rw0 = s_rw[0];
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                float val[1];
                warp_dot_affine_row_nb<BITS, GS, 1>(dn_u32 + row * words, dn_s + row * grps, dn_b + row * grps, s_x, x_slot, 1, inter_loc, lane, val);
                if (lane == 0) pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
            }
        } else if (nb == 2) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kLatentDim;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * kLatentDim;
            const float rw0 = s_rw[0], rw1 = s_rw[1];
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                float val[2];
                warp_dot_affine_row_nb<BITS, GS, 2>(dn_u32 + row * words, dn_s + row * grps, dn_b + row * grps, s_x, x_slot, 2, inter_loc, lane, val);
                if (lane == 0) {
                    pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
                    pair_out[dst1 + d] = __fmul_rn(val[1], rw1);
                }
            }
        } else {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                float val[4];
                warp_dot_affine_row_nb<BITS, GS, 4>(dn_u32 + row * words, dn_s + row * grps, dn_b + row * grps, s_x, x_slot, nb, inter_loc, lane, val);
                if (lane == 0) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb)
                            pair_out[static_cast<size_t>(s_p[b]) * kLatentDim + d] = __fmul_rn(val[b], s_rw[b]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_jangh_grouped_gu(
    const float*         __restrict__ x_rot_f32,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ gu_u32,
    const __half*        __restrict__ gu_sc,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j_base = blockIdx.x * 64 + warp;

    constexpr int words  = (kLatentDim >> 5) * BITS;
    constexpr int x_slot = kLatentDim + 16;

    __shared__ alignas(16) float s_x[4 * x_slot];
    __shared__ int32_t s_p[4];

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) s_p[tid] = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
        __syncthreads();

        for (int b = 0; b < nb; ++b) {
            const int tok = s_p[b] / kTopK;
            load_f32_to_f32_smem(x_rot_f32 + static_cast<size_t>(tok) * x_slot, s_x + b * x_slot, x_slot, tid, 256);
        }
        __syncthreads();

        if (nb == 1) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                const float sc_g = __half2float(__ldg(&gu_sc[row_g]));
                const float sc_u = __half2float(__ldg(&gu_sc[row_u]));
                float gv[1], uv[1];
                warp_dot_jangh_row_nb<BITS, 1>(gu_u32 + row_g * words, sc_g, s_x, x_slot, 1, kLatentDim, lane, gv);
                warp_dot_jangh_row_nb<BITS, 1>(gu_u32 + row_u * words, sc_u, s_x, x_slot, 1, kLatentDim, lane, uv);
                if (lane == 0) mid_out[dst0 + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[0], uv[0], swiglu_limit));
            }
        } else if (nb == 2) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                const float sc_g = __half2float(__ldg(&gu_sc[row_g]));
                const float sc_u = __half2float(__ldg(&gu_sc[row_u]));
                float gv[2], uv[2];
                warp_dot_jangh_row_nb<BITS, 2>(gu_u32 + row_g * words, sc_g, s_x, x_slot, 2, kLatentDim, lane, gv);
                warp_dot_jangh_row_nb<BITS, 2>(gu_u32 + row_u * words, sc_u, s_x, x_slot, 2, kLatentDim, lane, uv);
                if (lane == 0) {
                    mid_out[dst0 + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[0], uv[0], swiglu_limit));
                    mid_out[dst1 + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[1], uv[1], swiglu_limit));
                }
            }
        } else {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row_g = static_cast<size_t>(e) * (2 * inter_loc) + j;
                const size_t row_u = row_g + inter_loc;
                const float sc_g = __half2float(__ldg(&gu_sc[row_g]));
                const float sc_u = __half2float(__ldg(&gu_sc[row_u]));
                float gv[4], uv[4];
                warp_dot_jangh_row_nb<BITS, 4>(gu_u32 + row_g * words, sc_g, s_x, x_slot, nb, kLatentDim, lane, gv);
                warp_dot_jangh_row_nb<BITS, 4>(gu_u32 + row_u * words, sc_u, s_x, x_slot, nb, kLatentDim, lane, uv);
                if (lane == 0) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb)
                            mid_out[static_cast<size_t>(s_p[b]) * inter_loc + j] = __float2bfloat16_rn(clamped_swiglu_f32(gv[b], uv[b], swiglu_limit));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_jangh_grouped_down_det(
    const float*         __restrict__ mid_rot_f32,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ dn_u32,
    const __half*        __restrict__ dn_sc,
    float*               __restrict__ pair_out,
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_base = blockIdx.x * 64 + warp;

    const int words  = (inter_loc >> 5) * BITS;
    const int x_slot = inter_loc + 16;

    __shared__ alignas(16) float s_x[4 * (kMoeInter + 16)];
    __shared__ int32_t s_p[4];
    __shared__ float   s_rw[4];

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) {
            const int p = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
            s_p[tid]  = p;
            s_rw[tid] = (p >= 0) ? route_w[p] : 0.0f;
        }
        __syncthreads();

        for (int b = 0; b < nb; ++b) {
            load_f32_to_f32_smem(mid_rot_f32 + static_cast<size_t>(s_p[b]) * x_slot, s_x + b * x_slot, x_slot, tid, 256);
        }
        __syncthreads();

        if (nb == 1) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kLatentDim;
            const float rw0 = s_rw[0];
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                const float sc = __half2float(__ldg(&dn_sc[row]));
                float val[1];
                warp_dot_jangh_row_nb<BITS, 1>(dn_u32 + row * words, sc, s_x, x_slot, 1, inter_loc, lane, val);
                if (lane == 0) pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
            }
        } else if (nb == 2) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kLatentDim;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * kLatentDim;
            const float rw0 = s_rw[0], rw1 = s_rw[1];
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                const float sc = __half2float(__ldg(&dn_sc[row]));
                float val[2];
                warp_dot_jangh_row_nb<BITS, 2>(dn_u32 + row * words, sc, s_x, x_slot, 2, inter_loc, lane, val);
                if (lane == 0) {
                    pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
                    pair_out[dst1 + d] = __fmul_rn(val[1], rw1);
                }
            }
        } else {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int d = d_base + r * 8;
                if (d >= kLatentDim) continue;
                const size_t row = static_cast<size_t>(e) * kLatentDim + d;
                const float sc = __half2float(__ldg(&dn_sc[row]));
                float val[4];
                warp_dot_jangh_row_nb<BITS, 4>(dn_u32 + row * words, sc, s_x, x_slot, nb, inter_loc, lane, val);
                if (lane == 0) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nb)
                            pair_out[static_cast<size_t>(s_p[b]) * kLatentDim + d] = __fmul_rn(val[b], s_rw[b]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. M > 16 EXTREME COLD PREFILL: BM=64 x BN=64 (8 WARPS = 256 THREADS!)
//    Blackwell INT8 TC (JANG_4M) & FP8 TC (JANGH2), 2x less weight DRAM!
// ============================================================================

template <int GS>
__global__ __launch_bounds__(256, 4)
void k_jmoe_quant_bf16_to_q8(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ xq,
    float*  __restrict__ dx,
    float*  __restrict__ sx,
    int rows, int K)
{
    const int grps_per_row = K / GS;
    const int wg   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wg >= rows * grps_per_row) return;
    const int row  = wg / grps_per_row;
    const int grp  = wg - row * grps_per_row;
    const size_t base = static_cast<size_t>(row) * K + static_cast<size_t>(grp) * GS;

    if constexpr (GS == 32) {
        const float v = __bfloat162float(x[base + lane]);
        const float amax = warp_max(fabsf(v));
        const float sum  = warp_sum(v);
        const float d   = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xq[base + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
        if (lane == 0) { dx[wg] = d; sx[wg] = sum; }
    } else {
        const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(x + base)[lane];
        const float v0 = __bfloat162float(b2.x);
        const float v1 = __bfloat162float(b2.y);
        const float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sum  = warp_sum(v0 + v1);
        const float d   = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint8_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv)));
        const uint8_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv)));
        reinterpret_cast<uint16_t*>(xq + base)[lane] = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        if (lane == 0) { dx[wg] = d; sx[wg] = sum; }
    }
}

__global__ __launch_bounds__(256, 4)
void k_jmoe_h32_quant_fp8(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int rows, int K)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ alignas(16) float s_rot[kLatentDim];
    __shared__ float s_wmax[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = K >> 5;
    const __nv_bfloat16* xr = in_bf16 + static_cast<size_t>(row) * K;

    float lmax = 0.0f;
    for (int blk = warp; blk < n_blks; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    lmax = warp_max(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        float rmax = warp_max(m);
        if (lane == 0) s_wmax[0] = rmax;
    }
    __syncthreads();
    const float rmax = s_wmax[0];
    const float sc   = (rmax > 1e-8f) ? (rmax / 448.0f) : 1.0f;
    const float inv  = (rmax > 1e-8f) ? (448.0f / rmax) : 0.0f;
    if (tid == 0) out_sc[row] = sc;

    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 f = *reinterpret_cast<const float4*>(s_rot + (i << 2));
        const uint16_t lo = f32x2_to_e4m3x2_u16(f.x * inv, f.y * inv);
        const uint16_t hi = f32x2_to_e4m3x2_u16(f.z * inv, f.w * inv);
        dst4[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

// 256-thread coalesced loader for [BN=64, 64] zero-centered affine weights (1 pass for BOTH 4-bit & 6-bit!)
// Stores scales/biases in [2][64] layout so (nc, nc+1) are contiguous 8-byte float2 loads (2x fewer LDS)!
template <int BITS, int GS>
__device__ __forceinline__ void load_aff_w_tile_64x64_256t(
    const uint32_t*      __restrict__ w_exp,
    const __nv_bfloat16* __restrict__ s_exp,
    const __nv_bfloat16* __restrict__ b_exp,
    uint8_t (&s_wq)[64][64],
    float   (&s_sc)[2][64],
    float   (&s_zb)[2][64],
    int col0, int N, int kt, int row_words, int grps, int tid)
{
    constexpr float z_half = static_cast<float>(1 << (BITS - 1));
    if constexpr (BITS == 6) {
        // 256 threads = 64 rows * 4 lanes (1 pass, 128-bit coalesced LDG + 3 shfl_up + 128-bit STS!)
        const int n_loc = tid >> 2;
        const int c16   = tid & 3;
        const int col   = col0 + n_loc;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (col < N && c16 < 3) {
            const uint4* wp4 = reinterpret_cast<const uint4*>(w_exp + static_cast<size_t>(col) * row_words + kt * 12);
            raw = __ldg(&wp4[c16]);
        }
        const uint32_t py = __shfl_up_sync(0xFFFFFFFFu, raw.y, 1);
        const uint32_t pz = __shfl_up_sync(0xFFFFFFFFu, raw.z, 1);
        const uint32_t pw = __shfl_up_sync(0xFFFFFFFFu, raw.w, 1);
        uint32_t u0, u1, u2;
        if (c16 == 0)      { u0 = raw.x; u1 = raw.y; u2 = raw.z; }
        else if (c16 == 1) { u0 = pw;    u1 = raw.x; u2 = raw.y; }
        else if (c16 == 2) { u0 = pz;    u1 = pw;    u2 = raw.x; }
        else               { u0 = py;    u1 = pz;    u2 = pw;    }
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (col < N) {
            const uint32_t g0 = u0;
            const uint32_t g1 = __funnelshift_r(u0, u1, 24);
            const uint32_t g2 = __funnelshift_r(u1, u2, 16);
            const uint32_t g3 = u2 >> 8;
            v = make_uint4(unpack4_q6_s8(g0), unpack4_q6_s8(g1), unpack4_q6_s8(g2), unpack4_q6_s8(g3));
            if (c16 == 0) {
                const float sc = __bfloat162float(__ldg(&s_exp[static_cast<size_t>(col) * grps + kt]));
                const float bi = __bfloat162float(__ldg(&b_exp[static_cast<size_t>(col) * grps + kt]));
                s_sc[0][n_loc] = sc;
                s_zb[0][n_loc] = bi + z_half * sc;
            }
        } else if (c16 == 0) {
            s_sc[0][n_loc] = 0.0f;
            s_zb[0][n_loc] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&s_wq[n_loc][swz64(n_loc, c16)]) = v;
    } else {
        // 256 threads = 64 rows * 4 chunks = EXACTLY 1 load per thread!
        const int n_loc = tid >> 2;
        const int c16   = tid & 3;
        const int col   = col0 + n_loc;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (col < N) {
            const uint32_t* wp = w_exp + static_cast<size_t>(col) * row_words + kt * 8 + c16 * 2;
            const uint2 raw = *reinterpret_cast<const uint2*>(wp);
            const uint2 a   = unpack8_q4_s8(raw.x);
            const uint2 b   = unpack8_q4_s8(raw.y);
            v = make_uint4(a.x, a.y, b.x, b.y);
            if (c16 == 0) {
                if constexpr (GS == 64) {
                    const float sc = __bfloat162float(__ldg(&s_exp[static_cast<size_t>(col) * grps + kt]));
                    const float bi = __bfloat162float(__ldg(&b_exp[static_cast<size_t>(col) * grps + kt]));
                    s_sc[0][n_loc] = sc;
                    s_zb[0][n_loc] = bi + z_half * sc;
                } else {
                    const size_t gb = static_cast<size_t>(col) * grps + kt * 2;
                    const float sc0 = __bfloat162float(__ldg(&s_exp[gb + 0]));
                    const float bi0 = __bfloat162float(__ldg(&b_exp[gb + 0]));
                    const float sc1 = __bfloat162float(__ldg(&s_exp[gb + 1]));
                    const float bi1 = __bfloat162float(__ldg(&b_exp[gb + 1]));
                    s_sc[0][n_loc] = sc0; s_zb[0][n_loc] = bi0 + z_half * sc0;
                    s_sc[1][n_loc] = sc1; s_zb[1][n_loc] = bi1 + z_half * sc1;
                }
            }
        } else if (c16 == 0) {
            s_sc[0][n_loc] = 0.0f; s_zb[0][n_loc] = 0.0f;
            s_sc[1][n_loc] = 0.0f; s_zb[1][n_loc] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&s_wq[n_loc][swz64(n_loc, c16)]) = v;
    }
}

// Blackwell 128-bit relaxed-GPU vectorized global F32 atomic reduction (4x fewer L2 atomic ops!)
__device__ __forceinline__ void red_add_f32x4(float* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
#else
    atomicAdd(ptr + 0, v.x);
    atomicAdd(ptr + 1, v.y);
    atomicAdd(ptr + 2, v.z);
    atomicAdd(ptr + 3, v.w);
#endif
}

// Work-Stealing Blackwell INT8 TC Fused Gate+Up+ClampedSwiGLU(10.0) (BM=64, BN=64, 8 warps = 256t!)
// 2-stage SMEM ping-pong halves __syncthreads() per K-tile and overlaps kt+1 global loads with kt MMA!
template <int BITS, int GS>
__global__ __launch_bounds__(256, (GS == 32 || BITS == 6) ? 1 : 2)
void k_aff_pf_int8_gu_swiglu(
    const int8_t*        __restrict__ xq,
    const float*         __restrict__ dx,
    const float*         __restrict__ sx,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ tile_meta,
    const int32_t*       __restrict__ tile_cnt,
    int32_t*             __restrict__ tile_ctr,
    const uint32_t*      __restrict__ gu_u32,
    const __nv_bfloat16* __restrict__ gu_s,
    const __nv_bfloat16* __restrict__ gu_b,
    __nv_bfloat16*       __restrict__ mid_sorted,
    int inter_loc, float swiglu_limit)
{
    __shared__ union {
        struct {
            alignas(16) uint8_t xq[64][64];
            alignas(16) uint8_t wg[64][64];
            alignas(16) uint8_t wu[64][64];
        } k[2];
        alignas(16) uint16_t out_bf16[64][64];
    } sm;
    __shared__ float s_dx[2][64][2];
    __shared__ float s_sx[2][64][2];
    __shared__ alignas(8) float s_sc_g[2][2][64];
    __shared__ alignas(8) float s_zb_g[2][2][64];
    __shared__ alignas(8) float s_sc_u[2][2][64];
    __shared__ alignas(8) float s_zb_u[2][2][64];
    __shared__ int32_t s_tok[64];
    __shared__ int4 s_meta;

    const int ntiles = *tile_cnt;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (16 rows/warp -> 64 rows!)
    const int wn   = warp & 1;  // 0..1 (32 cols/warp -> 64 cols!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    constexpr int K         = kLatentDim;
    constexpr int k_tiles   = K >> 6;
    constexpr int row_words = (BITS == 6) ? (K * 3 / 16) : (K / 8);
    constexpr int grps      = K / GS;

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(tile_ctr, 1);
            if (ti < ntiles) {
                const int idx4 = ti * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        if (s_meta.x < 0) break;

        const int e    = s_meta.x;
        const int off0 = s_meta.y;
        const int cnt  = s_meta.z;
        const int col0 = s_meta.w;

        if (tid < 64) {
            const int p = (tid < cnt) ? sorted_pairs[off0 + tid] : -1;
            s_tok[tid] = (p >= 0) ? (p / kTopK) : -1;
        }
        __syncthreads();

        const uint32_t*      eg_u32 = gu_u32 + static_cast<size_t>(e) * (2 * inter_loc) * row_words;
        const __nv_bfloat16* eg_s   = gu_s   + static_cast<size_t>(e) * (2 * inter_loc) * grps;
        const __nv_bfloat16* eg_b   = gu_b   + static_cast<size_t>(e) * (2 * inter_loc) * grps;
        const uint32_t*      eu_u32 = eg_u32 + static_cast<size_t>(inter_loc) * row_words;
        const __nv_bfloat16* eu_s   = eg_s   + static_cast<size_t>(inter_loc) * grps;
        const __nv_bfloat16* eu_b   = eg_b   + static_cast<size_t>(inter_loc) * grps;

        float acc_g[4][4], acc_u[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc_g[nt][j] = 0.0f; acc_u[nt][j] = 0.0f; }
        }

        const int wrow = wm * 16;
        const int wcol = wn * 32;
        const int ra   = wrow + (lmat & 1) * 8 + lrow;

        auto load_stage = [&](int kt, int st) {
            {
                const int r_loc = tid >> 2;
                const int c16   = tid & 3;
                const int tok   = s_tok[r_loc];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) {
                    v = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(tok) * K + kt * 64 + c16 * 16);
                    if (c16 == 0) {
                        if constexpr (GS == 64) {
                            s_dx[st][r_loc][0] = dx[static_cast<size_t>(tok) * grps + kt];
                            s_sx[st][r_loc][0] = sx[static_cast<size_t>(tok) * grps + kt];
                        } else {
                            s_dx[st][r_loc][0] = dx[static_cast<size_t>(tok) * grps + kt * 2 + 0];
                            s_sx[st][r_loc][0] = sx[static_cast<size_t>(tok) * grps + kt * 2 + 0];
                            s_dx[st][r_loc][1] = dx[static_cast<size_t>(tok) * grps + kt * 2 + 1];
                            s_sx[st][r_loc][1] = sx[static_cast<size_t>(tok) * grps + kt * 2 + 1];
                        }
                    }
                } else if (c16 == 0) {
                    s_dx[st][r_loc][0] = 0.0f; s_sx[st][r_loc][0] = 0.0f;
                    s_dx[st][r_loc][1] = 0.0f; s_sx[st][r_loc][1] = 0.0f;
                }
                *reinterpret_cast<uint4*>(&sm.k[st].xq[r_loc][swz64(r_loc, c16)]) = v;
            }
            load_aff_w_tile_64x64_256t<BITS, GS>(eg_u32, eg_s, eg_b, sm.k[st].wg, s_sc_g[st], s_zb_g[st], col0, inter_loc, kt, row_words, grps, tid);
            load_aff_w_tile_64x64_256t<BITS, GS>(eu_u32, eu_s, eu_b, sm.k[st].wu, s_sc_u[st], s_zb_u[st], col0, inter_loc, kt, row_words, grps, tid);
        };

        load_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) load_stage(kt + 1, nxt);

            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &sm.k[cur].xq[ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1, &sm.k[cur].xq[ra][swz64(ra, 2 + (lmat >> 1))]);

            auto mma_pass = [&](const uint8_t (&sw)[64][64], const float (&ssc)[2][64], const float (&szb)[2][64], float (&acc)[4][4]) {
                const float dr0_0 = s_dx[cur][wrow + g][0], dr1_0 = s_dx[cur][wrow + g + 8][0];
                const float sr0_0 = s_sx[cur][wrow + g][0], sr1_0 = s_sx[cur][wrow + g + 8][0];
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int cb = wcol + np * 16;
                    const int rc = cb + (lmat >> 1) * 8 + lrow;
                    uint32_t b0[4], b1[4];
                    ldmatrix_x4(b0, &sw[rc][swz64(rc, (lmat & 1))]);
                    ldmatrix_x4(b1, &sw[rc][swz64(rc, 2 + (lmat & 1))]);
                    const int nt0 = np * 2, nt1 = nt0 + 1;
                    const int nc0 = cb + 2 * t, nc1 = nc0 + 8;
                    if constexpr (GS == 64) {
                        int c0[4], c1[4];
                        mma_s8s8_init(c0, a0, b0[0], b0[1]);
                        mma_s8s8_init(c1, a0, b0[2], b0[3]);
                        mma_s8s8_acc(c0, a1, b1[0], b1[1]);
                        mma_s8s8_acc(c1, a1, b1[2], b1[3]);
                        const float2 sc0 = *reinterpret_cast<const float2*>(&ssc[0][nc0]);
                        const float2 zb0 = *reinterpret_cast<const float2*>(&szb[0][nc0]);
                        const float2 sc1 = *reinterpret_cast<const float2*>(&ssc[0][nc1]);
                        const float2 zb1 = *reinterpret_cast<const float2*>(&szb[0][nc1]);
                        acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_0 * sc0.x, fmaf(sr0_0, zb0.x, acc[nt0][0]));
                        acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_0 * sc0.y, fmaf(sr0_0, zb0.y, acc[nt0][1]));
                        acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_0 * sc0.x, fmaf(sr1_0, zb0.x, acc[nt0][2]));
                        acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_0 * sc0.y, fmaf(sr1_0, zb0.y, acc[nt0][3]));
                        acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_0 * sc1.x, fmaf(sr0_0, zb1.x, acc[nt1][0]));
                        acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_0 * sc1.y, fmaf(sr0_0, zb1.y, acc[nt1][1]));
                        acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_0 * sc1.x, fmaf(sr1_0, zb1.x, acc[nt1][2]));
                        acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_0 * sc1.y, fmaf(sr1_0, zb1.y, acc[nt1][3]));
                    } else {
                        int c0[4], c1[4];
                        mma_s8s8_init(c0, a0, b0[0], b0[1]);
                        mma_s8s8_init(c1, a0, b0[2], b0[3]);
                        const float2 sc0a = *reinterpret_cast<const float2*>(&ssc[0][nc0]);
                        const float2 zb0a = *reinterpret_cast<const float2*>(&szb[0][nc0]);
                        const float2 sc1a = *reinterpret_cast<const float2*>(&ssc[0][nc1]);
                        const float2 zb1a = *reinterpret_cast<const float2*>(&szb[0][nc1]);
                        acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_0 * sc0a.x, fmaf(sr0_0, zb0a.x, acc[nt0][0]));
                        acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_0 * sc0a.y, fmaf(sr0_0, zb0a.y, acc[nt0][1]));
                        acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_0 * sc0a.x, fmaf(sr1_0, zb0a.x, acc[nt0][2]));
                        acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_0 * sc0a.y, fmaf(sr1_0, zb0a.y, acc[nt0][3]));
                        acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_0 * sc1a.x, fmaf(sr0_0, zb1a.x, acc[nt1][0]));
                        acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_0 * sc1a.y, fmaf(sr0_0, zb1a.y, acc[nt1][1]));
                        acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_0 * sc1a.x, fmaf(sr1_0, zb1a.x, acc[nt1][2]));
                        acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_0 * sc1a.y, fmaf(sr1_0, zb1a.y, acc[nt1][3]));
                        mma_s8s8_init(c0, a1, b1[0], b1[1]);
                        mma_s8s8_init(c1, a1, b1[2], b1[3]);
                        const float dr0_1 = s_dx[cur][wrow + g][1], dr1_1 = s_dx[cur][wrow + g + 8][1];
                        const float sr0_1 = s_sx[cur][wrow + g][1], sr1_1 = s_sx[cur][wrow + g + 8][1];
                        const float2 sc0b = *reinterpret_cast<const float2*>(&ssc[1][nc0]);
                        const float2 zb0b = *reinterpret_cast<const float2*>(&szb[1][nc0]);
                        const float2 sc1b = *reinterpret_cast<const float2*>(&ssc[1][nc1]);
                        const float2 zb1b = *reinterpret_cast<const float2*>(&szb[1][nc1]);
                        acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_1 * sc0b.x, fmaf(sr0_1, zb0b.x, acc[nt0][0]));
                        acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_1 * sc0b.y, fmaf(sr0_1, zb0b.y, acc[nt0][1]));
                        acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_1 * sc0b.x, fmaf(sr1_1, zb0b.x, acc[nt0][2]));
                        acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_1 * sc0b.y, fmaf(sr1_1, zb0b.y, acc[nt0][3]));
                        acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_1 * sc1b.x, fmaf(sr0_1, zb1b.x, acc[nt1][0]));
                        acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_1 * sc1b.y, fmaf(sr0_1, zb1b.y, acc[nt1][1]));
                        acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_1 * sc1b.x, fmaf(sr1_1, zb1b.x, acc[nt1][2]));
                        acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_1 * sc1b.y, fmaf(sr1_1, zb1b.y, acc[nt1][3]));
                    }
                }
            };

            mma_pass(sm.k[cur].wg, s_sc_g[cur], s_zb_g[cur], acc_g);
            mma_pass(sm.k[cur].wu, s_sc_u[cur], s_zb_u[cur], acc_u);
            __syncthreads();
        }

        // Stage [64, 64] BF16 SwiGLU in sm.out_bf16 -> 128-bit coalesced stores to mid_sorted!
        const int r0 = wrow + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cl = wcol + nt * 8 + 2 * t;
            sm.out_bf16[r0][cl]     = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][0], acc_u[nt][0], swiglu_limit)));
            sm.out_bf16[r0][cl + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][1], acc_u[nt][1], swiglu_limit)));
            sm.out_bf16[r1][cl]     = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][2], acc_u[nt][2], swiglu_limit)));
            sm.out_bf16[r1][cl + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][3], acc_u[nt][3], swiglu_limit)));
        }
        __syncthreads();

        const int sr_base = tid >> 3; // 0..31
        const int sc8     = tid & 7;  // 0..7 (8 BF16 = 16B uint4!)
        if (col0 + sc8 * 8 < inter_loc) {
            if (sr_base < cnt) {
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + sr_base) * inter_loc + col0 + sc8 * 8) =
                    *reinterpret_cast<const uint4*>(&sm.out_bf16[sr_base][sc8 * 8]);
            }
            if (sr_base + 32 < cnt) {
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + sr_base + 32) * inter_loc + col0 + sc8 * 8) =
                    *reinterpret_cast<const uint4*>(&sm.out_bf16[sr_base + 32][sc8 * 8]);
            }
        }
        __syncthreads();
    }
}

// Work-Stealing Blackwell INT8 TC Down Projection (BM=64, BN=64, 8 warps = 256t!)
// Linear coalesced reads from sorted xq/dx/sx + SMEM-staged 1-warp-per-row 128B coalesced atomics!
template <int BITS, int GS, bool DET_PAIR>
__global__ __launch_bounds__(256, 2)
void k_aff_pf_int8_down(
    const int8_t*        __restrict__ xq_sorted,
    const float*         __restrict__ dx_sorted,
    const float*         __restrict__ sx_sorted,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ tile_meta,
    const int32_t*       __restrict__ tile_cnt,
    int32_t*             __restrict__ tile_ctr,
    const uint32_t*      __restrict__ dn_u32,
    const __nv_bfloat16* __restrict__ dn_s,
    const __nv_bfloat16* __restrict__ dn_b,
    float*               __restrict__ dst_f32,
    int inter_loc)
{
    __shared__ union {
        struct {
            alignas(16) uint8_t xq[64][64];
            alignas(16) uint8_t wq[64][64];
        } k[2];
        alignas(16) float out_f32[32][64];
    } sm;
    __shared__ float s_dx[2][64][2];
    __shared__ float s_sx[2][64][2];
    __shared__ alignas(8) float s_sc[2][2][64];
    __shared__ alignas(8) float s_zb[2][2][64];
    __shared__ int32_t s_pair[64];
    __shared__ float s_rw[64];
    __shared__ int4 s_meta;

    const int ntiles = *tile_cnt;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int k_tiles   = inter_loc >> 6;
    const int row_words = (BITS == 6) ? ((inter_loc * 3) >> 4) : (inter_loc >> 3);
    const int grps      = inter_loc / GS;

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(tile_ctr, 1);
            if (ti < ntiles) {
                const int idx4 = ti * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        if (s_meta.x < 0) break;

        const int e    = s_meta.x;
        const int off0 = s_meta.y;
        const int cnt  = s_meta.z;
        const int col0 = s_meta.w;

        if (tid < 64) {
            int p = (tid < cnt) ? sorted_pairs[off0 + tid] : -1;
            s_pair[tid] = p;
            s_rw[tid]   = (p >= 0) ? route_w[p] : 0.0f;
        }
        __syncthreads();

        const uint32_t*      ed_u32 = dn_u32 + static_cast<size_t>(e) * kLatentDim * row_words;
        const __nv_bfloat16* ed_s   = dn_s   + static_cast<size_t>(e) * kLatentDim * grps;
        const __nv_bfloat16* ed_b   = dn_b   + static_cast<size_t>(e) * kLatentDim * grps;

        float acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
        }

        const int wrow = wm * 16;
        const int wcol = wn * 32;
        const int ra   = wrow + (lmat & 1) * 8 + lrow;

        auto load_stage = [&](int kt, int st) {
            {
                const int r_loc = tid >> 2;
                const int c16   = tid & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r_loc < cnt) {
                    const size_t srow = static_cast<size_t>(off0 + r_loc);
                    v = *reinterpret_cast<const uint4*>(xq_sorted + srow * inter_loc + kt * 64 + c16 * 16);
                    if (c16 == 0) {
                        if constexpr (GS == 64) {
                            s_dx[st][r_loc][0] = dx_sorted[srow * grps + kt];
                            s_sx[st][r_loc][0] = sx_sorted[srow * grps + kt];
                        } else {
                            s_dx[st][r_loc][0] = dx_sorted[srow * grps + kt * 2 + 0];
                            s_sx[st][r_loc][0] = sx_sorted[srow * grps + kt * 2 + 0];
                            s_dx[st][r_loc][1] = dx_sorted[srow * grps + kt * 2 + 1];
                            s_sx[st][r_loc][1] = sx_sorted[srow * grps + kt * 2 + 1];
                        }
                    }
                } else if (c16 == 0) {
                    s_dx[st][r_loc][0] = 0.0f; s_sx[st][r_loc][0] = 0.0f;
                    s_dx[st][r_loc][1] = 0.0f; s_sx[st][r_loc][1] = 0.0f;
                }
                *reinterpret_cast<uint4*>(&sm.k[st].xq[r_loc][swz64(r_loc, c16)]) = v;
            }
            load_aff_w_tile_64x64_256t<BITS, GS>(ed_u32, ed_s, ed_b, sm.k[st].wq, s_sc[st], s_zb[st], col0, kLatentDim, kt, row_words, grps, tid);
        };

        load_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) load_stage(kt + 1, nxt);

            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &sm.k[cur].xq[ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1, &sm.k[cur].xq[ra][swz64(ra, 2 + (lmat >> 1))]);
            const float dr0_0 = s_dx[cur][wrow + g][0],     dr1_0 = s_dx[cur][wrow + g + 8][0];
            const float sr0_0 = s_sx[cur][wrow + g][0],     sr1_0 = s_sx[cur][wrow + g + 8][0];
            const float dr0_1 = (GS == 32) ? s_dx[cur][wrow + g][1] : 0.0f;
            const float dr1_1 = (GS == 32) ? s_dx[cur][wrow + g + 8][1] : 0.0f;
            const float sr0_1 = (GS == 32) ? s_sx[cur][wrow + g][1] : 0.0f;
            const float sr1_1 = (GS == 32) ? s_sx[cur][wrow + g + 8][1] : 0.0f;

#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int cb = wcol + np * 16;
                const int rc = cb + (lmat >> 1) * 8 + lrow;
                uint32_t b0[4], b1[4];
                ldmatrix_x4(b0, &sm.k[cur].wq[rc][swz64(rc, (lmat & 1))]);
                ldmatrix_x4(b1, &sm.k[cur].wq[rc][swz64(rc, 2 + (lmat & 1))]);
                const int nt0 = np * 2, nt1 = nt0 + 1;
                const int nc0 = cb + 2 * t, nc1 = nc0 + 8;
                if constexpr (GS == 64) {
                    int c0[4], c1[4];
                    mma_s8s8_init(c0, a0, b0[0], b0[1]);
                    mma_s8s8_init(c1, a0, b0[2], b0[3]);
                    mma_s8s8_acc(c0, a1, b1[0], b1[1]);
                    mma_s8s8_acc(c1, a1, b1[2], b1[3]);
                    const float2 sc0 = *reinterpret_cast<const float2*>(&s_sc[cur][0][nc0]);
                    const float2 zb0 = *reinterpret_cast<const float2*>(&s_zb[cur][0][nc0]);
                    const float2 sc1 = *reinterpret_cast<const float2*>(&s_sc[cur][0][nc1]);
                    const float2 zb1 = *reinterpret_cast<const float2*>(&s_zb[cur][0][nc1]);
                    acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_0 * sc0.x, fmaf(sr0_0, zb0.x, acc[nt0][0]));
                    acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_0 * sc0.y, fmaf(sr0_0, zb0.y, acc[nt0][1]));
                    acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_0 * sc0.x, fmaf(sr1_0, zb0.x, acc[nt0][2]));
                    acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_0 * sc0.y, fmaf(sr1_0, zb0.y, acc[nt0][3]));
                    acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_0 * sc1.x, fmaf(sr0_0, zb1.x, acc[nt1][0]));
                    acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_0 * sc1.y, fmaf(sr0_0, zb1.y, acc[nt1][1]));
                    acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_0 * sc1.x, fmaf(sr1_0, zb1.x, acc[nt1][2]));
                    acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_0 * sc1.y, fmaf(sr1_0, zb1.y, acc[nt1][3]));
                } else {
                    int c0[4], c1[4];
                    mma_s8s8_init(c0, a0, b0[0], b0[1]);
                    mma_s8s8_init(c1, a0, b0[2], b0[3]);
                    const float2 sc0a = *reinterpret_cast<const float2*>(&s_sc[cur][0][nc0]);
                    const float2 zb0a = *reinterpret_cast<const float2*>(&s_zb[cur][0][nc0]);
                    const float2 sc1a = *reinterpret_cast<const float2*>(&s_sc[cur][0][nc1]);
                    const float2 zb1a = *reinterpret_cast<const float2*>(&s_zb[cur][0][nc1]);
                    acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_0 * sc0a.x, fmaf(sr0_0, zb0a.x, acc[nt0][0]));
                    acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_0 * sc0a.y, fmaf(sr0_0, zb0a.y, acc[nt0][1]));
                    acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_0 * sc0a.x, fmaf(sr1_0, zb0a.x, acc[nt0][2]));
                    acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_0 * sc0a.y, fmaf(sr1_0, zb0a.y, acc[nt0][3]));
                    acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_0 * sc1a.x, fmaf(sr0_0, zb1a.x, acc[nt1][0]));
                    acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_0 * sc1a.y, fmaf(sr0_0, zb1a.y, acc[nt1][1]));
                    acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_0 * sc1a.x, fmaf(sr1_0, zb1a.x, acc[nt1][2]));
                    acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_0 * sc1a.y, fmaf(sr1_0, zb1a.y, acc[nt1][3]));
                    mma_s8s8_init(c0, a1, b1[0], b1[1]);
                    mma_s8s8_init(c1, a1, b1[2], b1[3]);
                    const float2 sc0b = *reinterpret_cast<const float2*>(&s_sc[cur][1][nc0]);
                    const float2 zb0b = *reinterpret_cast<const float2*>(&s_zb[cur][1][nc0]);
                    const float2 sc1b = *reinterpret_cast<const float2*>(&s_sc[cur][1][nc1]);
                    const float2 zb1b = *reinterpret_cast<const float2*>(&s_zb[cur][1][nc1]);
                    acc[nt0][0] = fmaf(static_cast<float>(c0[0]), dr0_1 * sc0b.x, fmaf(sr0_1, zb0b.x, acc[nt0][0]));
                    acc[nt0][1] = fmaf(static_cast<float>(c0[1]), dr0_1 * sc0b.y, fmaf(sr0_1, zb0b.y, acc[nt0][1]));
                    acc[nt0][2] = fmaf(static_cast<float>(c0[2]), dr1_1 * sc0b.x, fmaf(sr1_1, zb0b.x, acc[nt0][2]));
                    acc[nt0][3] = fmaf(static_cast<float>(c0[3]), dr1_1 * sc0b.y, fmaf(sr1_1, zb0b.y, acc[nt0][3]));
                    acc[nt1][0] = fmaf(static_cast<float>(c1[0]), dr0_1 * sc1b.x, fmaf(sr0_1, zb1b.x, acc[nt1][0]));
                    acc[nt1][1] = fmaf(static_cast<float>(c1[1]), dr0_1 * sc1b.y, fmaf(sr0_1, zb1b.y, acc[nt1][1]));
                    acc[nt1][2] = fmaf(static_cast<float>(c1[2]), dr1_1 * sc1b.x, fmaf(sr1_1, zb1b.x, acc[nt1][2]));
                    acc[nt1][3] = fmaf(static_cast<float>(c1[3]), dr1_1 * sc1b.y, fmaf(sr1_1, zb1b.y, acc[nt1][3]));
                }
            }
            __syncthreads();
        }

        // 2-pass SMEM-staged 1-warp-per-row 128B coalesced epilogue (zero extra SMEM!)
        const int r0 = wrow + g;
        const int r1 = r0 + 8;
        const float w0 = s_rw[r0];
        const float w1 = s_rw[r1];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r_base = half * 32;
            if ((wm >> 1) == half) {
                const int lr0 = r0 - r_base;
                const int lr1 = r1 - r_base;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = wcol + nt * 8 + 2 * t;
                    sm.out_f32[lr0][cl]     = acc[nt][0] * w0;
                    sm.out_f32[lr0][cl + 1] = acc[nt][1] * w0;
                    sm.out_f32[lr1][cl]     = acc[nt][2] * w1;
                    sm.out_f32[lr1][cl + 1] = acc[nt][3] * w1;
                }
            }
            __syncthreads();
            for (int lr = warp; lr < 32; lr += 8) {
                const int gr = r_base + lr;
                if (gr < cnt && lane < 16) {
                    const int p = s_pair[gr];
                    if (p >= 0) {
                        const float4 v4 = *reinterpret_cast<const float4*>(&sm.out_f32[lr][lane * 4]);
                        if constexpr (DET_PAIR) {
                            float* dst = dst_f32 + static_cast<size_t>(p) * kLatentDim + col0;
                            *reinterpret_cast<float4*>(dst + lane * 4) = v4;
                        } else {
                            const int tok = p / kTopK;
                            float* dst = dst_f32 + static_cast<size_t>(tok) * kLatentDim + col0;
                            red_add_f32x4(dst + lane * 4, v4);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// 256-thread coalesced loader for [BN=64, 64] JANGH2/3 weights via prmt.b32 (2 passes for 64 rows!)
template <int BITS>
__device__ __forceinline__ void load_jangh_w_tile_64x64_256t(
    const uint32_t* __restrict__ w_exp,
    uint8_t (&s_w)[64][64],
    uint32_t lut0, uint32_t lut1,
    int col0, int N, int kt, int row_words, int tid)
{
    const int qw      = tid >> 3; // 0..31 (32 rows/pass -> 2 passes = 64 rows!)
    const int ql      = tid & 7;
    const int qw_base = tid & 24;
    const int c16_ql  = ql >> 1;
    const int sub_ql  = ql & 1;
    constexpr int NW  = 2 * BITS;
    const int rel_bit = ql * (8 * BITS);
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int w0_idx  = kt * NW;

    auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
        if constexpr (BITS == 2) {
            const uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
            return prmt_b32(lut0, 0u, sel);
        } else {
            const uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
            return prmt_b32(lut0, lut1, sel);
        }
    };

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int n_loc = qw + it * 32;
        const int col   = col0 + n_loc;
        uint32_t bits;
        if constexpr (BITS == 2) {
            const uint32_t mw = (col < N && ql < NW) ? __ldg(w_exp + static_cast<size_t>(col) * row_words + w0_idx + ql) : 0u;
            bits = __shfl_sync(0xFFFFFFFFu, mw, qw_base + rel_wi) >> sh;
        } else {
            // Each lane loads the word its 24 bits begin in. Where they run on, the next lane has the next word.
            const uint32_t p0 = (col < N) ? __ldg(w_exp + static_cast<size_t>(col) * row_words + w0_idx + rel_wi) : 0u;
            const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, p0, qw_base + ((ql + 1) & 7));
            bits = __funnelshift_r(p0, p1, sh);
        }
        uint2 out = make_uint2(0u, 0u);
        if (col < N) out = make_uint2(decode4_fp8(bits), decode4_fp8(bits >> (4 * BITS)));
        *reinterpret_cast<uint2*>(&s_w[n_loc][swz64(n_loc, c16_ql) + sub_ql * 8]) = out;
    }
}

// Work-Stealing Blackwell FP8 TC Fused Gate+Up+ClampedSwiGLU(10.0) (BM=64, BN=64, 8 warps = 256t!)
// Writes sorted-expert mid_sorted[(off0 + r) * inter_loc + col0] via SMEM-staged 128-bit coalesced stores!
template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_jangh_pf_fp8_gu_swiglu(
    const uint8_t*  __restrict__ x_fp8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ sorted_pairs,
    const int32_t*  __restrict__ tile_meta,
    const int32_t*  __restrict__ tile_cnt,
    int32_t*        __restrict__ tile_ctr,
    const uint32_t* __restrict__ gu_u32,
    const __half*   __restrict__ gu_sc,
    __nv_bfloat16*  __restrict__ mid_sorted,
    int inter_loc, float swiglu_limit)
{
    __shared__ union {
        struct {
            alignas(16) uint8_t x[64][64];
            alignas(16) uint8_t wg[64][64];
            alignas(16) uint8_t wu[64][64];
        } k[2];
        alignas(16) uint16_t out_bf16[64][64];
    } sm;
    __shared__ int32_t s_tok[64];
    __shared__ float s_xsc[64];
    __shared__ int4 s_meta;

    const int ntiles = *tile_cnt;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        const float lv = (BITS == 2) ? jangh2_val(lane) : jangh3_val(lane);
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(lv * kFp8WeightScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xFFFFFFFFu, lut_u8, idx); };
    const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    const uint32_t lut1 = (BITS == 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;

    constexpr int K         = kLatentDim;
    constexpr int k_tiles   = K >> 6;
    constexpr int row_words = (K >> 5) * BITS;

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(tile_ctr, 1);
            if (ti < ntiles) {
                const int idx4 = ti * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        if (s_meta.x < 0) break;

        const int e    = s_meta.x;
        const int off0 = s_meta.y;
        const int cnt  = s_meta.z;
        const int col0 = s_meta.w;

        if (tid < 64) {
            const int p   = (tid < cnt) ? sorted_pairs[off0 + tid] : -1;
            const int tok = (p >= 0) ? (p / kTopK) : -1;
            s_tok[tid] = tok;
            s_xsc[tid] = (tok >= 0) ? (x_sc[tok] * kInvFp8WeightScale) : 0.0f;
        }
        __syncthreads();

        const uint32_t* eg_u32 = gu_u32 + static_cast<size_t>(e) * (2 * inter_loc) * row_words;
        const uint32_t* eu_u32 = eg_u32 + static_cast<size_t>(inter_loc) * row_words;
        const __half*   eg_sc  = gu_sc  + static_cast<size_t>(e) * (2 * inter_loc);
        const __half*   eu_sc  = eg_sc  + inter_loc;

        float acc_g[4][4], acc_u[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc_g[nt][j] = 0.0f; acc_u[nt][j] = 0.0f; }
        }

        const int wrow = wm * 16;
        const int wcol = wn * 32;
        const int ra   = wrow + (lmat & 1) * 8 + lrow;

        auto load_stage = [&](int kt, int st) {
            {
                const int r_loc = tid >> 2;
                const int c16   = tid & 3;
                const int tok   = s_tok[r_loc];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) {
                    v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(tok) * K + kt * 64 + c16 * 16);
                }
                *reinterpret_cast<uint4*>(&sm.k[st].x[r_loc][swz64(r_loc, c16)]) = v;
            }
            load_jangh_w_tile_64x64_256t<BITS>(eg_u32, sm.k[st].wg, lut0, lut1, col0, inter_loc, kt, row_words, tid);
            load_jangh_w_tile_64x64_256t<BITS>(eu_u32, sm.k[st].wu, lut0, lut1, col0, inter_loc, kt, row_words, tid);
        };

        load_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) load_stage(kt + 1, nxt);

            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &sm.k[cur].x[ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1, &sm.k[cur].x[ra][swz64(ra, 2 + (lmat >> 1))]);

            auto mma_pass = [&](const uint8_t (&sw)[64][64], float (&acc)[4][4]) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int cb = wcol + np * 16;
                    const int rc = cb + (lmat >> 1) * 8 + lrow;
                    uint32_t b0[4], b1[4];
                    ldmatrix_x4(b0, &sw[rc][swz64(rc, (lmat & 1))]);
                    ldmatrix_x4(b1, &sw[rc][swz64(rc, 2 + (lmat & 1))]);
                    mma_e4m3_acc(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a0, b0[0], b0[1]);
                    mma_e4m3_acc(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a0, b0[2], b0[3]);
                    mma_e4m3_acc(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a1, b1[0], b1[1]);
                    mma_e4m3_acc(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a1, b1[2], b1[3]);
                }
            };

            mma_pass(sm.k[cur].wg, acc_g);
            mma_pass(sm.k[cur].wu, acc_u);
            __syncthreads();
        }

        // Stage [64, 64] BF16 SwiGLU in sm.out_bf16 -> 128-bit coalesced stores to mid_sorted!
        const int r0 = wrow + g;
        const int r1 = r0 + 8;
        const float xs0 = s_xsc[r0];
        const float xs1 = s_xsc[r1];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cl = wcol + nt * 8 + 2 * t;
            const int c0 = col0 + cl;
            const float sg0 = (c0     < inter_loc) ? __half2float(__ldg(&eg_sc[c0]))     : 0.0f;
            const float sg1 = (c0 + 1 < inter_loc) ? __half2float(__ldg(&eg_sc[c0 + 1])) : 0.0f;
            const float su0 = (c0     < inter_loc) ? __half2float(__ldg(&eu_sc[c0]))     : 0.0f;
            const float su1 = (c0 + 1 < inter_loc) ? __half2float(__ldg(&eu_sc[c0 + 1])) : 0.0f;
            sm.out_bf16[r0][cl]     = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][0] * xs0 * sg0, acc_u[nt][0] * xs0 * su0, swiglu_limit)));
            sm.out_bf16[r0][cl + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][1] * xs0 * sg1, acc_u[nt][1] * xs0 * su1, swiglu_limit)));
            sm.out_bf16[r1][cl]     = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][2] * xs1 * sg0, acc_u[nt][2] * xs1 * su0, swiglu_limit)));
            sm.out_bf16[r1][cl + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(clamped_swiglu_f32(acc_g[nt][3] * xs1 * sg1, acc_u[nt][3] * xs1 * su1, swiglu_limit)));
        }
        __syncthreads();

        const int sr_base = tid >> 3;
        const int sc8     = tid & 7;
        if (col0 + sc8 * 8 < inter_loc) {
            if (sr_base < cnt) {
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + sr_base) * inter_loc + col0 + sc8 * 8) =
                    *reinterpret_cast<const uint4*>(&sm.out_bf16[sr_base][sc8 * 8]);
            }
            if (sr_base + 32 < cnt) {
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + sr_base + 32) * inter_loc + col0 + sc8 * 8) =
                    *reinterpret_cast<const uint4*>(&sm.out_bf16[sr_base + 32][sc8 * 8]);
            }
        }
        __syncthreads();
    }
}

// Work-Stealing Blackwell FP8 TC Down Projection (BM=64, BN=64, 8 warps = 256t!)
// Linear coalesced reads from sorted x_fp8/x_sc + SMEM-staged 1-warp-per-row 128B coalesced atomics!
template <int BITS, bool DET_PAIR>
__global__ __launch_bounds__(256, 3)
void k_jangh_pf_fp8_down(
    const uint8_t*  __restrict__ x_fp8_sorted,
    const float*    __restrict__ x_sc_sorted,
    const float*    __restrict__ route_w,
    const int32_t*  __restrict__ sorted_pairs,
    const int32_t*  __restrict__ tile_meta,
    const int32_t*  __restrict__ tile_cnt,
    int32_t*        __restrict__ tile_ctr,
    const uint32_t* __restrict__ dn_u32,
    const __half*   __restrict__ dn_sc,
    float*          __restrict__ dst_f32,
    int inter_loc)
{
    __shared__ union {
        struct {
            alignas(16) uint8_t x[64][64];
            alignas(16) uint8_t w[64][64];
        } k[2];
        alignas(16) float out_f32[32][64];
    } sm;
    __shared__ int32_t s_pair[64];
    __shared__ float s_xsc[64];
    __shared__ int4 s_meta;

    const int ntiles = *tile_cnt;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        const float lv = (BITS == 2) ? jangh2_val(lane) : jangh3_val(lane);
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(lv * kFp8WeightScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xFFFFFFFFu, lut_u8, idx); };
    const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    const uint32_t lut1 = (BITS == 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;

    const int k_tiles   = inter_loc >> 6;
    const int row_words = (inter_loc >> 5) * BITS;

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(tile_ctr, 1);
            if (ti < ntiles) {
                const int idx4 = ti * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        if (s_meta.x < 0) break;

        const int e    = s_meta.x;
        const int off0 = s_meta.y;
        const int cnt  = s_meta.z;
        const int col0 = s_meta.w;

        if (tid < 64) {
            int p = (tid < cnt) ? sorted_pairs[off0 + tid] : -1;
            s_pair[tid] = p;
            s_xsc[tid]  = (p >= 0) ? (x_sc_sorted[off0 + tid] * route_w[p] * kInvFp8WeightScale) : 0.0f;
        }
        __syncthreads();

        const uint32_t* ed_u32 = dn_u32 + static_cast<size_t>(e) * kLatentDim * row_words;
        const __half*   ed_sc  = dn_sc  + static_cast<size_t>(e) * kLatentDim;

        float acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
        }

        const int wrow = wm * 16;
        const int wcol = wn * 32;
        const int ra   = wrow + (lmat & 1) * 8 + lrow;

        auto load_stage = [&](int kt, int st) {
            {
                const int r_loc = tid >> 2;
                const int c16   = tid & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r_loc < cnt) {
                    v = *reinterpret_cast<const uint4*>(x_fp8_sorted + static_cast<size_t>(off0 + r_loc) * inter_loc + kt * 64 + c16 * 16);
                }
                *reinterpret_cast<uint4*>(&sm.k[st].x[r_loc][swz64(r_loc, c16)]) = v;
            }
            load_jangh_w_tile_64x64_256t<BITS>(ed_u32, sm.k[st].w, lut0, lut1, col0, kLatentDim, kt, row_words, tid);
        };

        load_stage(0, 0);
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) load_stage(kt + 1, nxt);

            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &sm.k[cur].x[ra][swz64(ra, (lmat >> 1))]);
            ldmatrix_x4(a1, &sm.k[cur].x[ra][swz64(ra, 2 + (lmat >> 1))]);

#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int cb = wcol + np * 16;
                const int rc = cb + (lmat >> 1) * 8 + lrow;
                uint32_t b0[4], b1[4];
                ldmatrix_x4(b0, &sm.k[cur].w[rc][swz64(rc, (lmat & 1))]);
                ldmatrix_x4(b1, &sm.k[cur].w[rc][swz64(rc, 2 + (lmat & 1))]);
                mma_e4m3_acc(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a0, b0[0], b0[1]);
                mma_e4m3_acc(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a0, b0[2], b0[3]);
                mma_e4m3_acc(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a1, b1[0], b1[1]);
                mma_e4m3_acc(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a1, b1[2], b1[3]);
            }
            __syncthreads();
        }

        // 2-pass SMEM-staged 1-warp-per-row 128-bit Blackwell v4.f32 epilogue!
        const int r0 = wrow + g;
        const int r1 = r0 + 8;
        const float xs0 = s_xsc[r0];
        const float xs1 = s_xsc[r1];
        float4 sd4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < 16) {
            const uint2 raw_h4 = __ldg(reinterpret_cast<const uint2*>(ed_sc + col0 + lane * 4));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_h4.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_h4.y));
            sd4 = make_float4(f01.x, f01.y, f23.x, f23.y);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r_base = half * 32;
            if ((wm >> 1) == half) {
                const int lr0 = r0 - r_base;
                const int lr1 = r1 - r_base;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = wcol + nt * 8 + 2 * t;
                    sm.out_f32[lr0][cl]     = acc[nt][0] * xs0;
                    sm.out_f32[lr0][cl + 1] = acc[nt][1] * xs0;
                    sm.out_f32[lr1][cl]     = acc[nt][2] * xs1;
                    sm.out_f32[lr1][cl + 1] = acc[nt][3] * xs1;
                }
            }
            __syncthreads();
            for (int lr = warp; lr < 32; lr += 8) {
                const int gr = r_base + lr;
                if (gr < cnt && lane < 16) {
                    const int p = s_pair[gr];
                    if (p >= 0) {
                        const float4 raw = *reinterpret_cast<const float4*>(&sm.out_f32[lr][lane * 4]);
                        const float4 v4  = make_float4(raw.x * sd4.x, raw.y * sd4.y, raw.z * sd4.z, raw.w * sd4.w);
                        if constexpr (DET_PAIR) {
                            float* dst = dst_f32 + static_cast<size_t>(p) * kLatentDim + col0;
                            *reinterpret_cast<float4*>(dst + lane * 4) = v4;
                        } else {
                            const int tok = p / kTopK;
                            float* dst = dst_f32 + static_cast<size_t>(tok) * kLatentDim + col0;
                            red_add_f32x4(dst + lane * 4, v4);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 5. DP-Prefill Lossless BF16 MoE AllGather Pack/Unpack (3184 B/tok)
// ============================================================================

__global__ __launch_bounds__(256)
void k_pack_moe_ag_bf16(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    uint8_t*             __restrict__ pack_out,
    int M_loc, int valid_loc)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M_loc) return;
    uint8_t* dst = pack_out + static_cast<size_t>(row) * kMoeAgPackBf16Bytes;
    const bool is_valid = (row < valid_loc);

    if (tid < 192) {
        reinterpret_cast<uint4*>(dst)[tid] = is_valid
            ? reinterpret_cast<const uint4*>(latent_in + static_cast<size_t>(row) * kLatentDim)[tid]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kTopK) {
        uint16_t* dst_id = reinterpret_cast<uint16_t*>(dst + 3072);
        float*    dst_w  = reinterpret_cast<float*>(dst + 3104);
        dst_id[tid] = is_valid ? static_cast<uint16_t>(route_ids[static_cast<size_t>(row) * kTopK + tid]) : 0xFFFFu;
        dst_w[tid]  = is_valid ? route_w[static_cast<size_t>(row) * kTopK + tid] : 0.0f;
    }
}

__global__ __launch_bounds__(256)
void k_unpack_moe_ag_bf16(
    const uint8_t* __restrict__ pack_all,
    __nv_bfloat16* __restrict__ latent_all,
    int32_t*       __restrict__ route_ids,
    float*         __restrict__ route_w,
    int M_pad)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M_pad) return;
    const uint8_t* src = pack_all + static_cast<size_t>(row) * kMoeAgPackBf16Bytes;
    if (tid < 192) {
        reinterpret_cast<uint4*>(latent_all + static_cast<size_t>(row) * kLatentDim)[tid] =
            reinterpret_cast<const uint4*>(src)[tid];
    }
    if (tid < kTopK) {
        uint16_t id16 = reinterpret_cast<const uint16_t*>(src + 3072)[tid];
        route_ids[static_cast<size_t>(row) * kTopK + tid] = (id16 == 0xFFFFu) ? -1 : static_cast<int32_t>(id16);
        route_w[static_cast<size_t>(row) * kTopK + tid]   = reinterpret_cast<const float*>(src + 3104)[tid];
    }
}

} // namespace

void launch_pack_moe_ag_bf16(
    const __nv_bfloat16* d_latent_in_loc,
    const int32_t* d_route_ids_loc, const float* d_route_w_loc,
    uint8_t* d_pack_out, int M_loc, int valid_loc, cudaStream_t stream)
{
    k_pack_moe_ag_bf16<<<M_loc, 256, 0, stream>>>(
        d_latent_in_loc, d_route_ids_loc, d_route_w_loc, d_pack_out, M_loc, valid_loc);
}

void launch_unpack_moe_ag_bf16(
    const uint8_t* d_pack_all, __nv_bfloat16* d_latent_all,
    int32_t* d_route_ids, float* d_route_w, int M_pad, cudaStream_t stream)
{
    k_unpack_moe_ag_bf16<<<M_pad, 256, 0, stream>>>(
        d_pack_all, d_latent_all, d_route_ids, d_route_w, M_pad);
}

void launch_jang_latent_moe(
    const __nv_bfloat16* d_latent_in,
    const int32_t*       d_route_ids,
    const float*         d_route_w,
    ExpertQuantKind      gu_kind,
    const uint32_t*      d_gu_u32,
    const uint16_t*      d_gu_sb,
    const uint16_t*      d_gu_bias,
    ExpertQuantKind      dn_kind,
    const uint32_t*      d_dn_u32,
    const uint16_t*      d_dn_sb,
    const uint16_t*      d_dn_bias,
    __nv_bfloat16*       d_latent_out,
    Nvfp4MoeScratch&     nv_sc,
    JangMoeScratch&      j_sc,
    int M, int inter_loc, float swiglu_limit,
    cudaStream_t stream)
{
    const auto* gu_s_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_gu_sb);
    const auto* gu_b_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_gu_bias);
    const auto* gu_s_f16  = reinterpret_cast<const __half*>(d_gu_sb);
    const auto* dn_s_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_dn_sb);
    const auto* dn_b_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_dn_bias);
    const auto* dn_s_f16  = reinterpret_cast<const __half*>(d_dn_sb);

    // ------------------------------------------------------------------------
    // REGIME 1: M == 1 Ultra-Fast Exact-Activation Streaming Decode (2 Launches, 0 Atomics!)
    // ------------------------------------------------------------------------
    if (M == 1) {
        const dim3 gu_grid((inter_loc + 31) / 32, kTopK);
        if (gu_kind == kExpAffine4G64) {
            k_aff_m1_gu_swiglu<4, 64><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, d_route_ids, d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpAffine4G32) {
            k_aff_m1_gu_swiglu<4, 32><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, d_route_ids, d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpAffine6G64) {
            k_aff_m1_gu_swiglu<6, 64><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, d_route_ids, d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpJangh2) {
            k_jangh_m1_gu_swiglu<2><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, d_route_ids, d_gu_u32, gu_s_f16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else {
            k_jangh_m1_gu_swiglu<3><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, d_route_ids, d_gu_u32, gu_s_f16, nv_sc.d_mid, inter_loc, swiglu_limit);
        }

        const int dn_ctas = (kLatentDim + 15) / 16; // 96 CTAs = 2 CTAs/SM across 48 GB10 SMs!
        if (dn_kind == kExpAffine4G64) {
            k_aff_m1_down_combine<4, 64><<<dn_ctas, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_ids, d_route_w, d_dn_u32, dn_s_bf16, dn_b_bf16, d_latent_out, inter_loc);
        } else if (dn_kind == kExpAffine4G32) {
            k_aff_m1_down_combine<4, 32><<<dn_ctas, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_ids, d_route_w, d_dn_u32, dn_s_bf16, dn_b_bf16, d_latent_out, inter_loc);
        } else if (dn_kind == kExpAffine6G64) {
            k_aff_m1_down_combine<6, 64><<<dn_ctas, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_ids, d_route_w, d_dn_u32, dn_s_bf16, dn_b_bf16, d_latent_out, inter_loc);
        } else if (dn_kind == kExpJangh2) {
            k_jangh_m1_down_combine<2><<<dn_ctas, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_ids, d_route_w, d_dn_u32, dn_s_f16, d_latent_out, inter_loc);
        } else {
            k_jangh_m1_down_combine<3><<<dn_ctas, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_ids, d_route_w, d_dn_u32, dn_s_f16, d_latent_out, inter_loc);
        }
        return;
    }

    const int total_pairs = M * kTopK;
    if (M <= 256) {
        k_jmoe_group_pairs<<<1, 256, 0, stream>>>(
            d_route_ids, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
            nv_sc.d_active_exps, nv_sc.d_num_active, total_pairs);
    } else {
        cudaMemsetAsync(nv_sc.d_exp_counts, 0, kNumRoutedExperts * sizeof(int32_t), stream);
        k_jmoe_hist_mcta<<<64, 256, 0, stream>>>(d_route_ids, nv_sc.d_exp_counts, total_pairs);
        k_jmoe_prefix_mcta<<<1, 256, 0, stream>>>(nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_active_exps, nv_sc.d_num_active);
        k_jmoe_scatter_mcta<<<64, 256, 0, stream>>>(d_route_ids, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs, total_pairs);
    }

    // ------------------------------------------------------------------------
    // REGIME 2: M == 2..16 Weight-Reusing Exact Verify (100% 0-ULP == M == 1!)
    // ------------------------------------------------------------------------
    if (M <= 16) {
        const int max_act = (total_pairs < kNumRoutedExperts) ? total_pairs : kNumRoutedExperts;
        const dim3 gu_grid((inter_loc + 63) / 64, max_act);
        float* d_h32_f32 = reinterpret_cast<float*>(j_sc.d_xq);
        if (gu_kind == kExpAffine4G64) {
            k_aff_grouped_gu<4, 64><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_gu_u32, gu_s_bf16, gu_b_bf16,
                nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpAffine4G32) {
            k_aff_grouped_gu<4, 32><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_gu_u32, gu_s_bf16, gu_b_bf16,
                nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpAffine6G64) {
            k_aff_grouped_gu<6, 64><<<gu_grid, 256, 0, stream>>>(
                d_latent_in, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_gu_u32, gu_s_bf16, gu_b_bf16,
                nv_sc.d_mid, inter_loc, swiglu_limit);
        } else if (gu_kind == kExpJangh2) {
            k_jmoe_h32_bf16_to_f32<<<M, 256, 0, stream>>>(d_latent_in, d_h32_f32, M, kLatentDim);
            k_jangh_grouped_gu<2><<<gu_grid, 256, 0, stream>>>(
                d_h32_f32, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_gu_u32, gu_s_f16,
                nv_sc.d_mid, inter_loc, swiglu_limit);
        } else {
            k_jmoe_h32_bf16_to_f32<<<M, 256, 0, stream>>>(d_latent_in, d_h32_f32, M, kLatentDim);
            k_jangh_grouped_gu<3><<<gu_grid, 256, 0, stream>>>(
                d_h32_f32, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_gu_u32, gu_s_f16,
                nv_sc.d_mid, inter_loc, swiglu_limit);
        }

        const dim3 dn_grid((kLatentDim + 63) / 64, max_act);
        if (dn_kind == kExpAffine4G64) {
            k_aff_grouped_down_det<4, 64><<<dn_grid, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_w, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_dn_u32, dn_s_bf16, dn_b_bf16,
                nv_sc.d_pair_out, inter_loc);
        } else if (dn_kind == kExpAffine4G32) {
            k_aff_grouped_down_det<4, 32><<<dn_grid, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_w, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_dn_u32, dn_s_bf16, dn_b_bf16,
                nv_sc.d_pair_out, inter_loc);
        } else if (dn_kind == kExpAffine6G64) {
            k_aff_grouped_down_det<6, 64><<<dn_grid, 256, 0, stream>>>(
                nv_sc.d_mid, d_route_w, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_dn_u32, dn_s_bf16, dn_b_bf16,
                nv_sc.d_pair_out, inter_loc);
        } else if (dn_kind == kExpJangh2) {
            k_jmoe_h32_bf16_to_f32<<<total_pairs, 256, 0, stream>>>(nv_sc.d_mid, d_h32_f32, total_pairs, inter_loc);
            k_jangh_grouped_down_det<2><<<dn_grid, 256, 0, stream>>>(
                d_h32_f32, d_route_w, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_dn_u32, dn_s_f16,
                nv_sc.d_pair_out, inter_loc);
        } else {
            k_jmoe_h32_bf16_to_f32<<<total_pairs, 256, 0, stream>>>(nv_sc.d_mid, d_h32_f32, total_pairs, inter_loc);
            k_jangh_grouped_down_det<3><<<dn_grid, 256, 0, stream>>>(
                d_h32_f32, d_route_w, nv_sc.d_exp_counts, nv_sc.d_exp_offsets, nv_sc.d_sorted_pairs,
                nv_sc.d_active_exps, nv_sc.d_num_active, d_dn_u32, dn_s_f16,
                nv_sc.d_pair_out, inter_loc);
        }
        k_jmoe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(nv_sc.d_pair_out, d_route_ids, d_latent_out, M);
        return;
    }

    // ------------------------------------------------------------------------
    // REGIME 3: M > 16 EXTREME BLACKWELL TENSOR CORE PREFILL (BM=64, BN=64!)
    //   96 persistent CTAs (2 CTAs/SM x 48 GB10 SMs, 8 warps/CTA = 256t!)
    // ------------------------------------------------------------------------
    constexpr int kWorkCtas = 96;
    const int max_t = static_cast<int>(j_sc.max_tiles);

    // 3a. Gate+Up+ClampedSwiGLU
    k_jmoe_build_tiles<64, 64><<<1, 256, 0, stream>>>(
        nv_sc.d_exp_offsets, nv_sc.d_active_exps, nv_sc.d_num_active,
        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr, inter_loc, max_t);

    if (is_affine_exp_kind(gu_kind)) {
        if (gu_kind == kExpAffine4G32) {
            const int warps = M * (kLatentDim / 32);
            k_jmoe_quant_bf16_to_q8<32><<<(warps + 7) / 8, 256, 0, stream>>>(d_latent_in, j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, M, kLatentDim);
            k_aff_pf_int8_gu_swiglu<4, 32><<<kWorkCtas, 256, 0, stream>>>(
                j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, nv_sc.d_sorted_pairs,
                j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else {
            const int warps = M * (kLatentDim / 64);
            k_jmoe_quant_bf16_to_q8<64><<<(warps + 7) / 8, 256, 0, stream>>>(d_latent_in, j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, M, kLatentDim);
            if (gu_kind == kExpAffine4G64) {
                k_aff_pf_int8_gu_swiglu<4, 64><<<kWorkCtas, 256, 0, stream>>>(
                    j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
            } else {
                k_aff_pf_int8_gu_swiglu<6, 64><<<kWorkCtas, 256, 0, stream>>>(
                    j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_gu_u32, gu_s_bf16, gu_b_bf16, nv_sc.d_mid, inter_loc, swiglu_limit);
            }
        }
    } else {
        uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(j_sc.d_xq);
        k_jmoe_h32_quant_fp8<<<M, 256, 0, stream>>>(d_latent_in, x_fp8, j_sc.d_dx, M, kLatentDim);
        if (gu_kind == kExpJangh2) {
            k_jangh_pf_fp8_gu_swiglu<2><<<kWorkCtas, 256, 0, stream>>>(
                x_fp8, j_sc.d_dx, nv_sc.d_sorted_pairs,
                j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                d_gu_u32, gu_s_f16, nv_sc.d_mid, inter_loc, swiglu_limit);
        } else {
            k_jangh_pf_fp8_gu_swiglu<3><<<kWorkCtas, 256, 0, stream>>>(
                x_fp8, j_sc.d_dx, nv_sc.d_sorted_pairs,
                j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                d_gu_u32, gu_s_f16, nv_sc.d_mid, inter_loc, swiglu_limit);
        }
    }

    // 3b. Down Projection + Weighted Combine
    k_jmoe_build_tiles<64, 64><<<1, 256, 0, stream>>>(
        nv_sc.d_exp_offsets, nv_sc.d_active_exps, nv_sc.d_num_active,
        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr, kLatentDim, max_t);

    const bool use_det = (nv_sc.d_pair_out != nullptr && M <= nv_sc.pair_out_cap);
    float* dst_f32 = use_det ? nv_sc.d_pair_out : nv_sc.d_out_f32;
    if (!use_det && !nv_sc.out_f32_prezeroed) {
        cudaMemsetAsync(nv_sc.d_out_f32, 0, static_cast<size_t>(M) * kLatentDim * sizeof(float), stream);
    }

    if (is_affine_exp_kind(dn_kind)) {
        if (dn_kind == kExpAffine4G32) {
            const int warps = total_pairs * (inter_loc / 32);
            k_jmoe_quant_bf16_to_q8<32><<<(warps + 7) / 8, 256, 0, stream>>>(nv_sc.d_mid, j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, total_pairs, inter_loc);
            if (use_det) {
                k_aff_pf_int8_down<4, 32, true><<<kWorkCtas, 256, 0, stream>>>(
                    j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
            } else {
                k_aff_pf_int8_down<4, 32, false><<<kWorkCtas, 256, 0, stream>>>(
                    j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
            }
        } else {
            const int warps = total_pairs * (inter_loc / 64);
            k_jmoe_quant_bf16_to_q8<64><<<(warps + 7) / 8, 256, 0, stream>>>(nv_sc.d_mid, j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, total_pairs, inter_loc);
            if (dn_kind == kExpAffine4G64) {
                if (use_det) {
                    k_aff_pf_int8_down<4, 64, true><<<kWorkCtas, 256, 0, stream>>>(
                        j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                        d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
                } else {
                    k_aff_pf_int8_down<4, 64, false><<<kWorkCtas, 256, 0, stream>>>(
                        j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                        d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
                }
            } else {
                if (use_det) {
                    k_aff_pf_int8_down<6, 64, true><<<kWorkCtas, 256, 0, stream>>>(
                        j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                        d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
                } else {
                    k_aff_pf_int8_down<6, 64, false><<<kWorkCtas, 256, 0, stream>>>(
                        j_sc.d_xq, j_sc.d_dx, j_sc.d_sx, d_route_w, nv_sc.d_sorted_pairs,
                        j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                        d_dn_u32, dn_s_bf16, dn_b_bf16, dst_f32, inter_loc);
                }
            }
        }
    } else {
        uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(j_sc.d_xq);
        k_jmoe_h32_quant_fp8<<<total_pairs, 256, 0, stream>>>(nv_sc.d_mid, x_fp8, j_sc.d_dx, total_pairs, inter_loc);
        constexpr int kWorkCtasJanghDn = 144; // 3 CTAs/SM x 48 GB10 SMs (80 regs, 8.7 KiB SMEM!)
        if (dn_kind == kExpJangh2) {
            if (use_det) {
                k_jangh_pf_fp8_down<2, true><<<kWorkCtasJanghDn, 256, 0, stream>>>(
                    x_fp8, j_sc.d_dx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_f16, dst_f32, inter_loc);
            } else {
                k_jangh_pf_fp8_down<2, false><<<kWorkCtasJanghDn, 256, 0, stream>>>(
                    x_fp8, j_sc.d_dx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_f16, dst_f32, inter_loc);
            }
        } else {
            if (use_det) {
                k_jangh_pf_fp8_down<3, true><<<kWorkCtasJanghDn, 256, 0, stream>>>(
                    x_fp8, j_sc.d_dx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_f16, dst_f32, inter_loc);
            } else {
                k_jangh_pf_fp8_down<3, false><<<kWorkCtasJanghDn, 256, 0, stream>>>(
                    x_fp8, j_sc.d_dx, d_route_w, nv_sc.d_sorted_pairs,
                    j_sc.d_tile_meta, j_sc.d_tile_cnt, j_sc.d_tile_ctr,
                    d_dn_u32, dn_s_f16, dst_f32, inter_loc);
            }
        }
    }

    if (use_det) {
        k_jmoe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(nv_sc.d_pair_out, d_route_ids, d_latent_out, M);
    } else {
        const size_t n_out = static_cast<size_t>(M) * kLatentDim;
        if (nv_sc.out_f32_prezeroed) {
            k_jmoe_cast_f32_to_bf16<true><<<(n_out + 255) / 256, 256, 0, stream>>>(nv_sc.d_out_f32, d_latent_out, n_out);
        } else {
            k_jmoe_cast_f32_to_bf16<false><<<(n_out + 255) / 256, 256, 0, stream>>>(nv_sc.d_out_f32, d_latent_out, n_out);
        }
    }
}

} // namespace hy41::kernels
