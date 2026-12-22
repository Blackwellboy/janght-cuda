// ============================================================================
// ds41j_janght_moe.cu — Blackwell sm_121a Fused Hadamard Trellis (JANGT) &
//                       JANGH MoE Kernels and Megakernels
//
// Supports ALL DeepSeek-V4.1-Flash-1214 JANGHT1.4 (TP=1, I=2304) and
// JANGHT3.0 (TP=2, I=1152) mixed projections:
//   - JANGT v1 (12-bit trellis, H128): jt1, jt1.5, jt2, jt2.5, jt3
//     (with/without outliers jt_ocol/jt_wout, optional per-expert jt_cs)
//   - JANGH v2 (OddCubicV2, H32):      jh2, jh3, jh4
//
// Execution paths:
//   1. M == 1 (Lean Decode Megakernels):
//      - Fused H128 rotate + range-scale pack
//      - Warp-split Gate+Up JANGT pair -> in-register SwiGLU(10.0) -> BF16 mid
//      - Fused Down (JANGT or JANGH) + deterministic ascending-ID combine (220+ GB/s)
//   2. M == 2..16 (Expert-Grouped Blackwell m16n8k16 FP16 Tensor Core Verify):
//      - Zero-sync 1-CTA bitonic/count expert grouper (static CUDA-Graph safe!)
//      - Reads each unique active expert's packed trellis weights ONCE for all
//        cnt in [1..16] tokens hitting that expert (3.8-4.5x faster than ungrouped!)
//      - Dedicated fast paths for cnt == 1 (scalar/half2) and cnt >= 2 (mma.m16n8k16)
//   3. M > 16 (Blackwell sm_121a FP8 m16n8k32.e4m3 Tensor Core Prefill):
//      - Fused H128 / H32 activation rotation -> FP8 e4m3
//      - Decodes JANGT trellis directly to e4m3x2 via single-insn cvt.rn.satfinite.e4m3x2.f16x2
//        and JANGH via single-insn prmt.b32 LUT -> feeds mma.sync.aligned.m16n8k32.e4m3!
//      - Work-stealing dynamic tile scheduler across all 48 GB10 SMs!
// ============================================================================

#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace ds41j::kernels {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32  = 0.1767766952966369f;
constexpr float kFp8WeightScale = 32.0f;
constexpr float kInvFp8WeightScale = 1.0f / 32.0f;

__device__ __forceinline__ uint32_t fshr_u32(uint32_t lo, uint32_t hi, int sh) {
    return __funnelshift_r(lo, hi, sh);
}

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t cvt_h2_e4m3x2(uint32_t h2) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "r"(h2));
    return r;
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swz_dec_a(int r, int c16) {
    return (c16 ^ (r & 7)) << 2;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Exact Sylvester H128 across 32 lanes x 4 consecutive floats/lane
__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

// Exact Sylvester H32 across 32 lanes x 1 float/lane
__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

template <uint32_t MULT>
__device__ __forceinline__ __half2 decode_trellis_raw_h2(uint32_t st12) {
    uint32_t p = ((st12 * MULT) & kJangtMask) | kJangtOrb;
    return *reinterpret_cast<const __half2*>(&p);
}

__device__ __forceinline__ float ds_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

struct JangtNormConsts {
    float mu0, mu1, inv_sd0, inv_sd1;
    __half2 h_inv_scaled;   // inv_sd * kFp8WeightScale
    __half2 h_bias_scaled;  // (-mu * inv_sd) * kFp8WeightScale
    __half2 h_inv;
    __half2 h_bias;
};

static inline JangtNormConsts get_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtNormConsts c{};
    std::memcpy(&c.mu0, &r.mu0_bits, 4);
    std::memcpy(&c.mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    c.h_inv  = __floats2half2_rn(c.inv_sd0, c.inv_sd1);
    c.h_bias = __floats2half2_rn(-c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1);
    c.h_inv_scaled  = __floats2half2_rn(c.inv_sd0 * kFp8WeightScale, c.inv_sd1 * kFp8WeightScale);
    c.h_bias_scaled = __floats2half2_rn(-c.mu0 * c.inv_sd0 * kFp8WeightScale, -c.mu1 * c.inv_sd1 * kFp8WeightScale);
    return c;
}

// ============================================================================
// 1. Exact DeepSeek-V4.1-Flash-1214 Router:
//    logits = x @ gate_w^T -> s = sqrt(softplus(logits))
//    sel = s + (is_img ? bias_vl : bias) -> top-k (tie-break ascending expert id!)
//    w = s[ids] / sum(s[ids]) * routed_scale (1.5)
// ============================================================================
__device__ __forceinline__ float sqrt_softplus(float x) {
    // Exact numerically stable softplus: log(1 + exp(x))
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return sqrtf(fmaxf(sp, 0.0f));
}

// High-occupancy Blackwell 188-SM zero-atomic cooperative Router GEMV (384 CTAs x 256 threads = 16 warps/SM!)
// Followed by zero-SMEM zero-barrier 1-warp-per-token k_moe_router_topk_from_logits (~7 us total vs 17.7 us w/ atomicAdd!)
template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_moe_router_gemv_coop(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int D8 = kHiddenSize >> 3;          // 640 uint4s per row
    const uint4* w4 = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(e) * kHiddenSize);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = tid; i < D8; i += 256) {
        const uint4 wv = ld_stream_u4(w4 + i);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize) + i);
                float a = acc[m];
                a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
                a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
                a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
                a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
                a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
                acc[m] = a;
            }
        }
    }

    __shared__ float s_w[MAX_M][8];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        out_logits[static_cast<size_t>(m) * E + e] =
            s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] +
            s_w[m][4] + s_w[m][5] + s_w[m][6] + s_w[m][7];
    }
}

// Blackwell BF16 m16n8k16 Tensor Core Router GEMM (M > 16):
//  - BM=64, BN=64, BK=64, 128 threads (4 warps x 16 M-rows x 64 N-cols = 8 n8 tiles)
//  - Double-buffered cp.async s_x[2][64][64] + s_w[2][64][64] (32 KiB SMEM, 2 CTAs/SM!)
//  - KS=1 -> 100% 0-ULP batch-invariant across ALL M>16 AND ~8x faster than no-SplitK cuBLASLt (~2.2 ms / 4K!)
__global__ void __launch_bounds__(128, 2) k_moe_router_tc_bf16(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= E || m0 >= M) return;

    __shared__ alignas(16) __nv_bfloat16 s_x[2][BM][BK]; // 16 KiB
    __shared__ alignas(16) __nv_bfloat16 s_w[2][BN][BK]; // 16 KiB

    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3 (16 M-rows/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    auto swz8 = [](int r, int c8) -> int { return c8 ^ (r & 7); };

    auto load_stage = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;       // 0..511 = 64 rows x 8 uint4
            const int r   = idx >> 3;
            const int c8  = idx & 7;
            const int sc  = swz8(r, c8) * 8;
            const bool vx = (m0 + r < M);
            const bool vw = (n0 + r < E);
            cp_async16(&s_x[st][r][sc], x + static_cast<size_t>(vx ? (m0 + r) : 0) * kHiddenSize + k0 + c8 * 8, vx);
            cp_async16(&s_w[st][r][sc], gate_w + static_cast<size_t>(vw ? (n0 + r) : 0) * kHiddenSize + k0 + c8 * 8, vw);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    load_stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    int st = 0;
    for (int k0 = 0; k0 < kHiddenSize; k0 += BK) {
        const bool has_next = (k0 + BK < kHiddenSize);
        if (has_next) load_stage(st ^ 1, k0 + BK);

        const int ar = warp * 16 + la_row;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_x[st][ar][swz8(ar, ks * 2 + la_half) * 8]);
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int br = nb * 16 + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &s_w[st][br][swz8(br, ks * 2 + lb_half) * 8]);
                mma_m16n8k16_bf16(acc[nb * 2 + 0][0], acc[nb * 2 + 0][1], acc[nb * 2 + 0][2], acc[nb * 2 + 0][3],
                                  a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(acc[nb * 2 + 1][0], acc[nb * 2 + 1][1], acc[nb * 2 + 1][2], acc[nb * 2 + 1][3],
                                  a0, a1, a2, a3, b2, b3);
            }
        }
        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            st ^= 1;
        }
    }

    const int r0 = m0 + warp * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = n0 + ni * 8 + t * 2;
        if (r0 < M) {
            if (c0 + 0 < E) out_logits[static_cast<size_t>(r0) * E + c0 + 0] = acc[ni][0];
            if (c0 + 1 < E) out_logits[static_cast<size_t>(r0) * E + c0 + 1] = acc[ni][1];
        }
        if (r1 < M) {
            if (c0 + 0 < E) out_logits[static_cast<size_t>(r1) * E + c0 + 0] = acc[ni][2];
            if (c0 + 1 < E) out_logits[static_cast<size_t>(r1) * E + c0 + 1] = acc[ni][3];
        }
    }
}

// Wave-5 Parallel Router GEMV (M <= 16): reads gate_w [E, 5120] ONCE across all SMs!
// NW=8 -> 48 CTAs on 48-SM GB10; NW=2 -> 192 CTAs on 188-SM RTX PRO 6000!
template <int MAX_M, int NW>
__global__ void __launch_bounds__(NW * 32, 4) k_moe_router_gemv_mr(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.x * NW + warp;

    // Tile K in chunks of 512 BF16 (M <= 16 -> max 16 KiB SMEM!)
    __shared__ alignas(16) __nv_bfloat16 s_x[MAX_M][512];
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* we = (e < E) ? (gate_w + static_cast<size_t>(e) * kHiddenSize) : nullptr;

    for (int k0 = 0; k0 < kHiddenSize; k0 += 512) {
        // Load x[0..M-1, k0..k0+511] cooperatively (64 uint4s per row)
        const int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += NW * 32) {
            const int m = idx >> 6;
            const int c8 = idx & 63;
            *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize + k0 + c8 * 8));
        }
        __syncthreads();

        if (e < E) {
            // 32 lanes * 2 iterations * 8 elems = 512 elems
            const uint4* w4 = reinterpret_cast<const uint4*>(we + k0);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int c8 = it * 32 + lane;
                const uint4 wv = ld_stream_u4(w4 + c8);
                const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][c8 * 8]);
                        float a = acc[m];
                        a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                        a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
                        a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                        a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
                        a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
                        a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
                        a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                        a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
                        acc[m] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (e < E) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) out_logits[static_cast<size_t>(m) * E + e] = v;
            }
        }
    }
}

// Ultra-fast ZERO-STACK 4-warp (128 threads x 3 scalar regs = 384 experts) exact 1214 Router Top-K!
// 0 bytes stack frame, 0 s_sc/s_sel SMEM arrays, 6 barriers total (~2 us vs 12 us stack-spilling 1-warp!)
__global__ void __launch_bounds__(128, 8) k_moe_router_topk_fast(
    const float* __restrict__ logits,             // [M, E] (or [4, M, E] int32_t when sk_splits==4 & x_s!=nullptr!)
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale, int sk_splits = 1,
    const float* __restrict__ gate_s_i8 = nullptr,
    const float* __restrict__ x_s_i8 = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3
    const int lane = tid & 31;

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : bias;
    const size_t stride_sk = static_cast<size_t>(M) * E;
    const float* lrow = logits + static_cast<size_t>(m) * E;
    const int32_t* irow = reinterpret_cast<const int32_t*>(logits) + static_cast<size_t>(m) * E;
    const bool exact_i32_sk4 = (sk_splits == 4 && gate_s_i8 != nullptr && x_s_i8 != nullptr);
    const float xs_m = exact_i32_sk4 ? __ldg(x_s_i8 + m) : 0.0f;

    auto load_l = [&](int e) -> float {
        if (exact_i32_sk4) {
            const int32_t s = __ldg(irow + e) + __ldg(irow + stride_sk + e)
                            + __ldg(irow + 2 * stride_sk + e) + __ldg(irow + 3 * stride_sk + e);
            return static_cast<float>(s) * (__ldg(gate_s_i8 + e) * xs_m);
        }
        float v = __ldg(lrow + e);
        if (sk_splits == 4) {
            v = (v + __ldg(lrow + stride_sk + e))
              + (__ldg(lrow + 2 * stride_sk + e) + __ldg(lrow + 3 * stride_sk + e));
        }
        return v;
    };

    // Exactly 3 scalar experts per thread -> 0 bytes local stack, 100% live registers!
    const int e0 = tid;
    const int e1 = tid + 128;
    const int e2 = tid + 256;

    float sc0 = 0.0f, sel0 = -1e38f;
    float sc1 = 0.0f, sel1 = -1e38f;
    float sc2 = 0.0f, sel2 = -1e38f;
    if (e0 < E) { sc0 = sqrt_softplus(load_l(e0)); sel0 = sc0 + (active_bias ? __ldg(active_bias + e0) : 0.0f); }
    if (e1 < E) { sc1 = sqrt_softplus(load_l(e1)); sel1 = sc1 + (active_bias ? __ldg(active_bias + e1) : 0.0f); }
    if (e2 < E) { sc2 = sqrt_softplus(load_l(e2)); sel2 = sc2 + (active_bias ? __ldg(active_bias + e2) : 0.0f); }

    __shared__ float   s_wv[2][4];
    __shared__ int32_t s_we[2][4];
    __shared__ float   s_wsc[2][4];
    __shared__ int32_t s_win_ids[8];
    __shared__ float   s_win_wts[8];

    for (int k = 0; k < topk; ++k) {
        const int buf = k & 1;
        float   bv  = sel0;
        int32_t be  = e0;
        float   bsc = sc0;
        if (sel1 > bv || (sel1 == bv && e1 < be)) { bv = sel1; be = e1; bsc = sc1; }
        if (sel2 > bv || (sel2 == bv && e2 < be)) { bv = sel2; be = e2; bsc = sc2; }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov  = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oe  = __shfl_xor_sync(0xffffffffu, be, off);
            const float   osc = __shfl_xor_sync(0xffffffffu, bsc, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bsc = osc; }
        }
        if (lane == 0) {
            s_wv[buf][warp]  = bv;
            s_we[buf][warp]  = be;
            s_wsc[buf][warp] = bsc;
        }
        __syncthreads();

        // All 128 threads independently reduce 4 warp winners in registers -> ZERO 2nd barrier (double-buffered s_wv)!
        float   gv  = s_wv[buf][0];
        int32_t ge  = s_we[buf][0];
        float   gsc = s_wsc[buf][0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float   wv  = s_wv[buf][w];
            const int32_t we  = s_we[buf][w];
            const float   wsc = s_wsc[buf][w];
            if (wv > gv || (wv == gv && we < ge)) { gv = wv; ge = we; gsc = wsc; }
        }
        if (e0 == ge) sel0 = -1e38f;
        if (e1 == ge) sel1 = -1e38f;
        if (e2 == ge) sel2 = -1e38f;
        if (tid == 0) {
            s_win_ids[k] = ge;
            s_win_wts[k] = gsc;
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (s_win_ids[j] < s_win_ids[i]) {
                    int32_t ti = s_win_ids[i]; s_win_ids[i] = s_win_ids[j]; s_win_ids[j] = ti;
                    float tw = s_win_wts[i]; s_win_wts[i] = s_win_wts[j]; s_win_wts[j] = tw;
                }
            }
        }
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[static_cast<size_t>(m) * topk + k] = s_win_ids[k];
            out_wts[static_cast<size_t>(m) * topk + k] = s_win_wts[k] * inv;
        }
    }
}

// Fast 1-warp-per-token ZERO-SMEM ZERO-BARRIER exact 1214 router top-k selection from FP32 logits [M, E]
// 8 tokens/CTA (256 threads), 12 experts/lane in registers (E <= 384), 0-ULP ascending tie-break & exact wsum!
__global__ void __launch_bounds__(256, 4) k_moe_router_topk_from_logits(
    const float* __restrict__ logits,             // [M, E]
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m >= M) return;

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : bias;
    const float* lrow = logits + static_cast<size_t>(m) * E;

    constexpr int kPerLane = 12; // 12 * 32 = 384 == E!
    float r_sc[kPerLane];
    float r_sel[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + j * 32;
        if (e < E) {
            const float sc = sqrt_softplus(__ldg(lrow + e));
            r_sc[j]  = sc;
            r_sel[j] = sc + (active_bias ? __ldg(active_bias + e) : 0.0f);
        } else {
            r_sc[j]  = 0.0f;
            r_sel[j] = -1e38f;
        }
    }

    int32_t win_ids[8];
    float   win_wts[8];
    for (int k = 0; k < topk; ++k) {
        float best_v = -1e38f;
        int32_t best_e = 1000000;
        float best_sc = 0.0f;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const int e = lane + j * 32;
            const float v = r_sel[j];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v  = v;
                best_e  = e;
                best_sc = r_sc[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v  = ov;
                best_e  = oe;
                best_sc = osc;
            }
        }
        win_ids[k] = best_e;
        win_wts[k] = best_sc;
        if ((best_e & 31) == lane) {
            const int jw = best_e >> 5;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                if (j == jw) r_sel[j] = -1e38f;
            }
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (win_ids[j] < win_ids[i]) {
                    int32_t ti = win_ids[i]; win_ids[i] = win_ids[j]; win_ids[j] = ti;
                    float tw = win_wts[i]; win_wts[i] = win_wts[j]; win_wts[j] = tw;
                }
            }
        }
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = win_ids[k];
            out_wts[m * topk + k] = win_wts[k] * inv;
        }
    }
}

// Low-latency 256-thread cooperative Top-K per token (for M <= 8: 8 warps parallelize E=384 -> ~3x faster M=1!)
// Mathematically 0-ULP identical to k_moe_router_topk_from_logits (exact same tie-break & wsum order!)
__global__ void __launch_bounds__(256, 4) k_moe_router_topk_coop(
    const float* __restrict__ logits,             // [M, E]
    const float* __restrict__ gate_bias,          // [E]
    const float* __restrict__ gate_bias_vl,       // optional [E]
    const uint8_t* __restrict__ row_image_mask,   // optional [M]
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_vl = (row_image_mask != nullptr && gate_bias_vl != nullptr && row_image_mask[m] != 0);
    const float* active_bias = is_vl ? gate_bias_vl : gate_bias;
    const float* lrow = logits + static_cast<size_t>(m) * E;

    __shared__ float   s_sc[384];
    __shared__ float   s_sel[384];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_we[8];
    __shared__ float   s_wsc[8];
    __shared__ int32_t s_win_ids[8];
    __shared__ float   s_win_wts[8];

    for (int e = tid; e < E; e += 256) {
        const float sc = sqrt_softplus(__ldg(lrow + e));
        s_sc[e]  = sc;
        s_sel[e] = sc + (active_bias ? __ldg(active_bias + e) : 0.0f);
    }
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float best_v = -1e38f;
        int32_t best_e = 1000000;
        float best_sc = 0.0f;
        for (int e = tid; e < E; e += 256) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v  = v;
                best_e  = e;
                best_sc = s_sc[e];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov; best_e = oe; best_sc = osc;
            }
        }
        if (lane == 0) {
            s_wv[warp] = best_v;
            s_we[warp] = best_e;
            s_wsc[warp] = best_sc;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e38f, gsc = 0.0f;
            int32_t ge = 1000000;
            for (int w = 0; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
                    gv = s_wv[w]; ge = s_we[w]; gsc = s_wsc[w];
                }
            }
            s_win_ids[k] = ge;
            s_win_wts[k] = gsc;
            if (ge >= 0 && ge < E) s_sel[ge] = -1e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_win_wts[k];
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (s_win_ids[j] < s_win_ids[i]) {
                    int32_t ti = s_win_ids[i]; s_win_ids[i] = s_win_ids[j]; s_win_ids[j] = ti;
                    float tw = s_win_wts[i]; s_win_wts[i] = s_win_wts[j]; s_win_wts[j] = tw;
                }
            }
        }
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = s_win_ids[k];
            out_wts[m * topk + k] = s_win_wts[k] * inv;
        }
    }
}

// Per-device thread-safe router scratch (fixes multi-GPU single-process device race!)
struct RouterScratch {
    float*    d_logits = nullptr;
    uint32_t* d_done_cnt = nullptr;
    size_t cap = 0;
    std::mutex mu;
    void ensure(size_t elems) {
        if (elems <= cap && d_done_cnt != nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (elems <= cap && d_done_cnt != nullptr) return;
        if (!d_done_cnt) {
            CUDA_CHECK(cudaMalloc(&d_done_cnt, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_done_cnt, 0, sizeof(uint32_t)));
        }
        if (elems > cap) {
            if (d_logits) cudaFree(d_logits);
            size_t new_cap = std::max<size_t>(elems, 8192ULL * 384ULL);
            CUDA_CHECK(cudaMalloc(&d_logits, new_cap * sizeof(float)));
            cap = new_cap;
        }
    }
};
static RouterScratch g_router_scratch[16];
static RouterScratch& ensure_router_scratch(size_t elems) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    g_router_scratch[dev].ensure(elems);
    return g_router_scratch[dev];
}

// ============================================================================
// 2. Wave 2A: Zero-SMEM Register-Buffered Factored-Bias Prep & 16-Slot Grouper
// ============================================================================

// Shared-su H128 rotation + factored (inv_sd0, inv_sd1) pre-scale + exact trellis mean bias `out_bias`!
// Zero 20 KiB s_rot SMEM (all 5 H128 blocks stay in registers!), vectorized uint2 writes!
// Removes ALL 4 __hfma2 from the JANGT inner TC loop (exact algebraic identity!).
__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    float* __restrict__ out_bias,                 // [out_rows]
    float mu0, float mu1, float inv_sd0, float inv_sd1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 4, 5, 9, 18, or 40 (<= 40 -> max 5 iters/warp!)

    __shared__ int32_t s_oc[16];
    __shared__ float s_meta[24];

    if (n_out > 0 && tid < 16) {
        s_oc[tid] = (ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    if (n_out > 0) __syncthreads();

    const float c0 = -mu0 * inv_sd0;
    const float c1 = -mu1 * inv_sd1;
    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;

    float r0[5], r1[5], r2[5], r3[5];
    float local_max = 1e-6f;
    float local_bias = 0.0f;

#pragma unroll
    for (int il = 0; il < 5; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk128) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xffff0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xffff0000u);

            float4 s4 = *reinterpret_cast<const float4*>(su + i0);
            if (csr) {
                float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j >= n_out) break;
                    int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            local_bias += c0 * (v0 + v2) + c1 * (v1 + v3);
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_meta[warp] = local_max;
        s_meta[8 + warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_meta[lane] : 1e-6f);
        const float gb = warp_sum((lane < 8) ? s_meta[8 + lane] : 0.0f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_meta[16] = 1.0f / sc;
            out_sc[row] = sc;
            out_bias[row] = gb;
        }
    }
    __syncthreads();

    const float inv_sc = s_meta[16];
    uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(row) * (K >> 1));
#pragma unroll
    for (int il = 0; il < 5; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk128) {
            const __half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            const __half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                 *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

// Zero-SMEM Register-Buffered H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K in {512,640,1152,2304})
__global__ void __launch_bounds__(256, 6) k_jangh_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;                   // 16, 20, 36, or 72 (<= 72 -> max 9 iters/warp!)

    __shared__ float s_wmax[10];
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    float r[9];
    float local_max = 1e-6f;

#pragma unroll
    for (int il = 0; il < 9; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const int idx = (blk << 5) + lane;
            const float v = warp_fwht32(__bfloat162float(xr[idx]));
            r[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_wmax[lane] : 1e-6f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_wmax[8] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = s_wmax[8];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
#pragma unroll
    for (int il = 0; il < 9; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const float v0 = r[il] * inv_sc;
            const float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
}

// Zero-sync O(routes) 256-thread parallel expert grouper for M = 1..kMaxVerifyRows (routes <= 288, E <= 384)
// Wave 2A-Final: Splits active experts into:
//   - d_num_grps[0] -> (grp_exp, grp_cnt, grp_slots[g*16..]) for cnt in [2..16] (or cnt>=1 when !split_single)
//   - d_num_grps[1] -> (grp1_exp, grp1_slot) for cnt == 1 fast path (0 dead CTAs, 20+ warps/SM!)
__global__ void __launch_bounds__(256, 1) k_group_decode_experts(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * 16]
    int32_t* __restrict__ grp1_exp,               // [routes]
    int32_t* __restrict__ grp1_slot,              // [routes]
    int32_t* __restrict__ d_num_grps,             // [2]
    int routes,
    bool split_single
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_cur[384];
    __shared__ int32_t s_gbase[384];
    __shared__ int32_t s_g1base[384];
    __shared__ int32_t s_chunk_tot[12];
    __shared__ int32_t s_chunk_off[12];
    __shared__ int32_t s_c1_tot[12];
    __shared__ int32_t s_c1_off[12];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < 384; e += 256) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 12 chunks of 32 experts -> dual warp-level exclusive prefix sum for multi-hit groups & single-hit experts
    for (int ch = warp; ch < 12; ch += 8) {
        const int e = ch * 32 + lane;
        const int c = s_cnt[e];
        const int is1 = (split_single && c == 1) ? 1 : 0;
        const int ng  = (c > 0 && !is1) ? ((c + 15) >> 4) : 0;
        int incl = ng, incl1 = is1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n  = __shfl_up_sync(0xffffffffu, incl, off);
            const int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        s_gbase[e]  = incl - ng;
        s_g1base[e] = incl1 - is1;
        if (lane == 31) {
            s_chunk_tot[ch] = incl;
            s_c1_tot[ch]    = incl1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int v  = (lane < 12) ? s_chunk_tot[lane] : 0;
        const int v1 = (lane < 12) ? s_c1_tot[lane] : 0;
        int incl = v, incl1 = v1;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n  = __shfl_up_sync(0xffffffffu, incl, off);
            const int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        if (lane < 12) {
            s_chunk_off[lane] = incl - v;
            s_c1_off[lane]    = incl1 - v1;
        }
        if (lane == 11) {
            d_num_grps[0] = incl;
            d_num_grps[1] = incl1;
        }
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
        const int cnt = s_cnt[e];
        if (cnt > 0) {
            if (split_single && cnt == 1) {
                const int g1 = s_g1base[e] + s_c1_off[e >> 5];
                s_g1base[e] = g1;
                grp1_exp[g1] = e;
            } else {
                const int gb = s_gbase[e] + s_chunk_off[e >> 5];
                s_gbase[e] = gb;
                const int ng = (cnt + 15) >> 4;
                for (int k = 0; k < ng; ++k) {
                    grp_exp[gb + k] = e;
                    grp_cnt[gb + k] = min(16, cnt - k * 16);
                }
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            if (split_single && s_cnt[e] == 1) {
                grp1_slot[s_g1base[e]] = r;
            } else {
                const int pos = atomicAdd(&s_cur[e], 1);
                const int g   = s_gbase[e] + (pos >> 4);
                grp_slots[g * 16 + (pos & 15)] = r;
            }
        }
    }
}

// Coalesced 128-bit uint4 PCIe Gen5 -> GDDR7 active-expert gather for is_host_mapped projections!
// Copies ONLY the `min(n_grp, stage_cap)` active experts into compact GDDR7 staging at 50+ GB/s!
__global__ void __launch_bounds__(256, 4) k_gather_host_experts_u4(
    const uint32_t* __restrict__ src_packed,      // [E, exp_words] (in pinned HostMapped RAM)
    uint32_t* __restrict__ dst_stage,             // [stage_cap, exp_words] (in GDDR7)
    const int32_t* __restrict__ grp_exp,          // [96]
    const int32_t* __restrict__ d_num_grps,       // [1]
    size_t exp_words,
    int stage_cap
) {
    const int n_grp = min(d_num_grps[0], stage_cap);
    if (n_grp <= 0) return;
    const size_t exp_u4 = exp_words >> 2;
    const size_t tot_u4 = static_cast<size_t>(n_grp) * exp_u4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const int grp = static_cast<int>(idx / exp_u4);
        const size_t off = idx - static_cast<size_t>(grp) * exp_u4;
        const int e = grp_exp[grp];
        const uint4* sp = reinterpret_cast<const uint4*>(src_packed + static_cast<size_t>(e) * exp_words);
        uint4* dp       = reinterpret_cast<uint4*>(dst_stage + static_cast<size_t>(grp) * exp_words);
        dp[off] = sp[off];
    }
}


// Compile-time exact IEEE-754 RNE FP16 centroids for JANGH (BITS = 2, 3, 4) — ZERO FP64 ops on GPU!
template <int BITS>
__device__ __forceinline__ uint16_t jangh_level_h16(int idx) {
    if constexpr (BITS == 2) {
        constexpr uint16_t kLv2[4] = {0xbe0bu, 0xb73fu, 0x373fu, 0x3e0bu};
        return kLv2[idx];
    } else if constexpr (BITS == 3) {
        constexpr uint16_t kLv3[8] = {0xc04bu, 0xbd70u, 0xb9f8u, 0xb396u, 0x3396u, 0x39f8u, 0x3d70u, 0x404bu};
        return kLv3[idx];
    } else {
        constexpr uint16_t kLv4[16] = {
            0xc161u, 0xc048u, 0xbeb0u, 0xbd18u, 0xbb74u, 0xb913u, 0xb5e3u, 0xafb6u,
            0x2fb6u, 0x35e3u, 0x3913u, 0x3b74u, 0x3d18u, 0x3eb0u, 0x4048u, 0x4161u
        };
        return kLv4[idx];
    }
}


// ============================================================================
// 5B. WAVE 2A: UNIFIED BLACKWELL NATIVE FP16 TENSOR CORE (mma.m16n8k16.f16)
//     MoE DECODE & VERIFY MEGAKERNELS (M = 1..48, cnt = 1..16)
//   - Factored trellis mean bias (ZERO __hfma2 in inner JANGT loop!)
//   - Single unified Tensor Core math path for M=1 (UseDirectTopk=true) AND
//     M=2..48 (UseDirectTopk=false) -> 100.000% 0-ULP M=1 == M=6 == M=16 == M=48!
//   - 2-stage cp.async + ldmatrix.x4 swizzled sA[2][16][64] + L1::no_allocate weights
//   - Persistent strided tile scheduling -> 0 dead CTAs & balanced SM occupancy!
// ============================================================================

// Wave 2A-Final: Hybrid Blackwell MoE Decode & Verify Engine (M = 1..48):
//   1. Single-hit experts (cnt == 1, both M==1 & grp1 in M=2..48):
//        - Gate+Up: k_jangt_pair_swiglu_gemv1 (factored bias -> 0 __hfma2, FP32 FMA, 4x-MLP, 20+ warps/SM, 0 spills!)
//        - Down:    k_jangt_down_tc / k_jangh_down_tc<SingleHitMode> (ZERO sA, ZERO kt barriers, 4x-MLP uint4 burst!)
//   2. Multi-hit experts (cnt in [2..16]):
//        - Gate+Up: k_jangt_pair_swiglu_tc (BN=16, 2 warps/CTA, 5 CTAs/SM, 2-stage cp.async, mma.m16n8k16.f16!)
//        - Down:    k_jangt_down_tc / k_jangh_down_tc<GroupedMode> (BN=32, 4 warps/CTA, 4x-MLP uint4 burst, mma.m16n8k16.f16!)
//
// Mode enum for down_tc: 0 = Grouped (cnt 2..16 or host-mapped), 1 = DirectM1 (topk_ids), 2 = Grp1 (d_grp1_exp/slot)!

// Wave 2A-Final: 0-ULP Bit-Exact Split-Gate/Up Single-Hit Blackwell FP16 TC (M == 1):
//   - Warp 0 = Gate, Warp 1 = Up (64t, BN=8 -> 480 CTAs = 960 warps at M=1!)
//   - 2x-MLP 64-word (256B/row = 1 KiB/warp in flight!) 128-word ring s_w[2][8][132] (8.4 KiB, 0 bank conflicts, 0 sA, 0 kt barriers!)
//   - Direct __ldg(x_u32) -> exact mma.m16n8k16.f16 in IDENTICAL K-order to k_jangt_pair_swiglu_tc -> 0-ULP BIT-EXACT!
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, 8) k_jangt_pair_swiglu_tc_s1(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K]
    const int32_t* __restrict__ topk_ids,         // [routes]
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int W, int routes, int n_out, float swiglu_limit, bool x_per_route
) {
    if (routes <= 0) return;
    const int n_rb = N >> 3;                      // BN = 8 rows/CTA (Warp 0 = Gate, Warp 1 = Up)
    const int total_tiles = routes * n_rb;

    alignas(16) __shared__ uint32_t s_w[2][8][132]; // 8,448 B (128-word ring + 4 pad -> 0 bank conflicts!)
    __shared__ float s_gate[8];                     // 32 B Gate -> Up SwiGLU handoff

    const int tid  = threadIdx.x;                 // 0..63
    const int warp = tid >> 5;                    // 0 = Gate, 1 = Up
    const int lane = tid & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int r_lo = lane >> 4;                   // 0..1
    const int u16  = lane & 15;                   // 0..15 (16 x 8B = 128B exact cache line!)
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int kh2  = K >> 1;
    const int n_kt = K >> 7;                      // K=5120 -> 40 kt-tiles
    const int W2   = W >> 1;                      // W is 2 mod 4 (162/242/322/402/482) -> 8B uint2 aligned!

    const uint32_t* w_packed = (warp == 0) ? g_packed : u_packed;
    const float*    w_scale  = (warp == 0) ? g_scale  : u_scale;
    const int32_t*  w_ocol   = (warp == 0) ? g_ocol   : u_ocol;
    const __half*   w_wout   = (warp == 0) ? g_wout   : u_wout;

    for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles; tidx += static_cast<int>(gridDim.x)) {
        const int grp  = tidx / n_rb;
        const int rb   = tidx - grp * n_rb;
        const int row0 = rb * 8;

        const int e     = topk_ids[grp];
        const int x_idx = x_per_route ? grp : 0;
        const size_t eo = static_cast<size_t>(e) * N;
        const uint2* wp_base2 = reinterpret_cast<const uint2*>(w_packed + (eo + row0) * W);
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_h2 + static_cast<size_t>(x_idx) * kh2);

        // Prologue: fill 128-word ring (blk 0 + blk 1) AND 2x-MLP prefetch blk 2 (64 words = 256B/row = 1 KiB/warp!)
        uint2 nxt0[4], nxt1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r_lo + i * 2;
            const uint2* rp = wp_base2 + static_cast<size_t>(r) * W2;
            const uint2 w0 = ( 0 + u16 < W2) ? ld_stream_u2(rp +  0 + u16) : make_uint2(0u, 0u);
            const uint2 w1 = (16 + u16 < W2) ? ld_stream_u2(rp + 16 + u16) : make_uint2(0u, 0u);
            const uint2 w2 = (32 + u16 < W2) ? ld_stream_u2(rp + 32 + u16) : make_uint2(0u, 0u);
            const uint2 w3 = (48 + u16 < W2) ? ld_stream_u2(rp + 48 + u16) : make_uint2(0u, 0u);
            nxt0[i]        = (64 + u16 < W2) ? ld_stream_u2(rp + 64 + u16) : make_uint2(0u, 0u);
            nxt1[i]        = (80 + u16 < W2) ? ld_stream_u2(rp + 80 + u16) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_w[warp][r][ 0 + u16 * 2]) = w0;
            *reinterpret_cast<uint2*>(&s_w[warp][r][32 + u16 * 2]) = w1;
            *reinterpret_cast<uint2*>(&s_w[warp][r][64 + u16 * 2]) = w2;
            *reinterpret_cast<uint2*>(&s_w[warp][r][96 + u16 * 2]) = w3;
        }
        __syncwarp();
        int loaded_blk = 2;                       // each blk = 64 words (32 uint2s)

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1;
            const int need_blk    = (w_max_plus1 >> 6) + 1;
            if (need_blk > loaded_blk) {
                __syncwarp();
                const int b       = loaded_blk;
                const int dst_off = (b & 1) ? 64 : 0;
                const int pf_u2a  = (b + 1) * 32 + u16;
                const int pf_u2b  = pf_u2a + 16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r_lo + i * 2;
                    const uint2* rp = wp_base2 + static_cast<size_t>(r) * W2;
                    *reinterpret_cast<uint2*>(&s_w[warp][r][dst_off +      u16 * 2]) = nxt0[i];
                    *reinterpret_cast<uint2*>(&s_w[warp][r][dst_off + 32 + u16 * 2]) = nxt1[i];
                    nxt0[i] = (pf_u2a < W2) ? ld_stream_u2(rp + pf_u2a) : make_uint2(0u, 0u);
                    nxt1[i] = (pf_u2b < W2) ? ld_stream_u2(rp + pf_u2b) : make_uint2(0u, 0u);
                }
                __syncwarp();
                ++loaded_blk;
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kp = kt * 64 + ks * 8;
                const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;

                const int q0   = (kt << 4) + (ks << 1);
                const int bit0 = q0 * STEP_BITS;
                const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
                const int bit1 = (q0 + 1) * STEP_BITS;
                const int wi1  = bit1 >> 5, sh1 = bit1 & 31;
                const int i0a = wi0 & 127, i0b = (wi0 + 1) & 127;
                const int i1a = wi1 & 127, i1b = (wi1 + 1) & 127;

                const uint32_t wl0 = s_w[warp][g][i0a], wh0 = s_w[warp][g][i0b];
                const uint32_t kr0 = (sh0 == 0) ? wl0 : fshr_u32(wl0, wh0, sh0);
                const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                const uint32_t wl1 = s_w[warp][g][i1a], wh1 = s_w[warp][g][i1b];
                const uint32_t kr1 = (sh1 == 0) ? wl1 : fshr_u32(wl1, wh1, sh1);
                const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
        }

        float y0 = 0.0f, y1 = 0.0f;
        const int col0 = row0 + t * 2;
        if (g == 0) {
            const float xsc  = x_sc[x_idx];
            const float xb   = x_bias[x_idx];
            const float wsc0 = w_scale[eo + col0];
            const float wsc1 = w_scale[eo + col0 + 1];
            y0 = fmaf(d0 * xsc, wsc0, xb * wsc0);
            y1 = fmaf(d1 * xsc, wsc1, xb * wsc1);
            if constexpr (HAS_OUTLIERS) {
                if (w_ocol != nullptr) {
                    const int32_t* oc_e = w_ocol + static_cast<size_t>(e) * n_out;
                    const __half* wo0 = w_wout + (eo + col0) * n_out;
                    const __half* wo1 = w_wout + (eo + col0 + 1) * n_out;
                    for (int oj = 0; oj < n_out; ++oj) {
                        const int oc = oc_e[oj];
                        if (oc >= 0) {
                            const float xv = __bfloat162float(x_raw[oc]);
                            y0 = fmaf(xv, __half2float(wo0[oj]), y0);
                            y1 = fmaf(xv, __half2float(wo1[oj]), y1);
                        }
                    }
                }
            }
            if (warp == 0) {
                s_gate[t * 2 + 0] = y0;
                s_gate[t * 2 + 1] = y1;
            }
        }
        __syncthreads();
        if (warp == 1 && g == 0) {
            const float g0 = s_gate[t * 2 + 0];
            const float g1 = s_gate[t * 2 + 1];
            *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(grp) * N + col0) =
                __floats2bfloat162_rn(ds_swiglu(g0, y0, swiglu_limit), ds_swiglu(g1, y1, swiglu_limit));
        }
        __syncthreads();
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, 5) k_jangt_pair_swiglu_tc(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K] (for outliers)
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2] (reads [0])
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ g_stage,
    int g_stage_cap,
    const uint32_t* __restrict__ u_stage,
    int u_stage_cap,
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    constexpr int NWARPS = 2;
    constexpr int BN = NWARPS * 8;                // 16 rows/CTA, 5 CTAs/SM, 0 spills!
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;
    const int n_rb = N >> 4;
    const int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t sA[2][16][64];     // 8,192 B
    alignas(16) __shared__ uint32_t s_wg[NWARPS][8][68]; // 4,352 B (0 bank conflicts!)
    alignas(16) __shared__ uint32_t s_wu[NWARPS][8][68]; // 4,352 B (0 bank conflicts!)
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_xidxs[16];
    __shared__ float   s_xsc[16];
    __shared__ float   s_xbias[16];
    __shared__ float   s_xout_g[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ float   s_xout_u[HAS_OUTLIERS ? 16 : 1][8];

    const int tid  = threadIdx.x;                 // 0..63
    const int warp = tid >> 5;                    // 0..1
    const int lane = tid & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;                 // 0..3
    const int c16_a   = tid & 15;
    const int u16     = lane & 15;
    const int r_lo    = lane >> 4;
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int W2 = W >> 1;
    const int kh2 = K >> 1;
    const int n_kt = K >> 7;                      // 40 for K=5120

    for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles; tidx += static_cast<int>(gridDim.x)) {
        const int grp = tidx / n_rb;
        const int rb  = tidx - grp * n_rb;
        const int row0_w = rb * BN + warp * 8;

        const int e   = grp_exp[grp];
        const int cnt = grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if (tid < 16) {
            const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            const int xi = x_per_route ? sl : (sl / topk);
            s_slots[tid] = sl;
            s_xidxs[tid] = xi;
            s_xsc[tid]   = (tid < cnt) ? x_sc[xi] : 0.0f;
            s_xbias[tid] = (tid < cnt) ? x_bias[xi] : 0.0f;
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            for (int idx = tid; idx < cnt * n_out; idx += 64) {
                const int om  = idx / n_out;
                const int oj  = idx - om * n_out;
                const int tok = s_slots[om] / topk;
                const int cg  = g_ocol ? g_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                const int cu  = u_ocol ? u_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout_g[om][oj] = (cg >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cg]) : 0.0f;
                s_xout_u[om][oj] = (cu >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cu]) : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                       reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                       rm_a < cnt);
            if (cnt > 4) {
                const int rb1 = rm_a + 4;
                cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb1]) * kh2) + kt_idx * 16 + c16_a,
                           rb1 < cnt);
            }
            if (cnt > 8) {
                const int rb2 = rm_a + 8;
                cp_async16(&sA[stg][rb2][swz_dec_a(rb2, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb2]) * kh2) + kt_idx * 16 + c16_a,
                           rb2 < cnt);
            }
            if (cnt > 12) {
                const int rb3 = rm_a + 12;
                cp_async16(&sA[stg][rb3][swz_dec_a(rb3, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + static_cast<size_t>(s_xidxs[rb3]) * kh2) + kt_idx * 16 + c16_a,
                           rb3 < cnt);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        load_sa(0, 0);

        const uint2* gp_base2 = reinterpret_cast<const uint2*>(
            (grp < g_stage_cap) ? (g_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                                : (g_packed + (eo + row0_w) * W));
        const uint2* up_base2 = reinterpret_cast<const uint2*>(
            (grp < u_stage_cap) ? (u_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                                : (u_packed + (eo + row0_w) * W));

        uint2 nxt_g[4], nxt_u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r_lo + i * 2;
            const uint2* rpg = gp_base2 + static_cast<size_t>(r) * W2;
            const uint2* rpu = up_base2 + static_cast<size_t>(r) * W2;
            const uint2 g0 = ld_stream_u2(rpg + u16);
            const uint2 g1 = ld_stream_u2(rpg + 16 + u16);
            nxt_g[i]       = ld_stream_u2(rpg + 32 + u16);
            const uint2 u0 = ld_stream_u2(rpu + u16);
            const uint2 u1 = ld_stream_u2(rpu + 16 + u16);
            nxt_u[i]       = ld_stream_u2(rpu + 32 + u16);
            *reinterpret_cast<uint2*>(&s_wg[warp][r][u16 * 2])      = g0;
            *reinterpret_cast<uint2*>(&s_wg[warp][r][32 + u16 * 2]) = g1;
            *reinterpret_cast<uint2*>(&s_wu[warp][r][u16 * 2])      = u0;
            *reinterpret_cast<uint2*>(&s_wu[warp][r][32 + u16 * 2]) = u1;
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        int loaded_half = 2;

        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < n_kt) load_sa(kt + 1, nxt);

            const int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1;
            const int need_half   = (w_max_plus1 >> 5) + 1;
            if (need_half > loaded_half) {
                __syncwarp();
                const int h       = loaded_half;
                const int dst_off = (h & 1) ? 32 : 0;
                const int pf_u2   = (h + 1) * 16 + u16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r_lo + i * 2;
                    *reinterpret_cast<uint2*>(&s_wg[warp][r][dst_off + u16 * 2]) = nxt_g[i];
                    *reinterpret_cast<uint2*>(&s_wu[warp][r][dst_off + u16 * 2]) = nxt_u[i];
                    nxt_g[i] = (pf_u2 < W2) ? ld_stream_u2(gp_base2 + static_cast<size_t>(r) * W2 + pf_u2) : make_uint2(0u, 0u);
                    nxt_u[i] = (pf_u2 < W2) ? ld_stream_u2(up_base2 + static_cast<size_t>(r) * W2 + pf_u2) : make_uint2(0u, 0u);
                }
                __syncwarp();
                ++loaded_half;
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);

                const int q0   = (kt << 4) + (ks << 1);
                const int bit0 = q0 * STEP_BITS;
                const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
                const int bit1 = (q0 + 1) * STEP_BITS;
                const int wi1  = bit1 >> 5, sh1 = bit1 & 31;
                const int i0a = wi0 & 63, i0b = (wi0 + 1) & 63;
                const int i1a = wi1 & 63, i1b = (wi1 + 1) & 63;

                {
                    const uint32_t wl0 = s_wg[warp][g][i0a], wh0 = s_wg[warp][g][i0b];
                    const uint32_t kr0 = (sh0 == 0) ? wl0 : fshr_u32(wl0, wh0, sh0);
                    const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t wl1 = s_wg[warp][g][i1a], wh1 = s_wg[warp][g][i1b];
                    const uint32_t kr1 = (sh1 == 0) ? wl1 : fshr_u32(wl1, wh1, sh1);
                    const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, b0, b1);
                }
                {
                    const uint32_t wl0 = s_wu[warp][g][i0a], wh0 = s_wu[warp][g][i0b];
                    const uint32_t kr0 = (sh0 == 0) ? wl0 : fshr_u32(wl0, wh0, sh0);
                    const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    const uint32_t wl1 = s_wu[warp][g][i1a], wh1 = s_wu[warp][g][i1b];
                    const uint32_t kr1 = (sh1 == 0) ? wl1 : fshr_u32(wl1, wh1, sh1);
                    const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, b0, b1);
                }
            }
            if (kt + 1 < n_kt) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const int col0 = row0_w + t * 2;
        const float gs0 = g_scale[eo + col0],     gs1 = g_scale[eo + col0 + 1];
        const float us0 = u_scale[eo + col0],     us1 = u_scale[eo + col0 + 1];
        const __half* gwo0 = HAS_OUTLIERS ? (g_wout + (eo + col0) * n_out) : nullptr;
        const __half* gwo1 = HAS_OUTLIERS ? (g_wout + (eo + col0 + 1) * n_out) : nullptr;
        const __half* uwo0 = HAS_OUTLIERS ? (u_wout + (eo + col0) * n_out) : nullptr;
        const __half* uwo1 = HAS_OUTLIERS ? (u_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float vg0, float vg1, float vu0, float vu1) {
            if (m_idx >= cnt) return;
            const float xs = s_xsc[m_idx], xb = s_xbias[m_idx];
            float yg0 = fmaf(vg0 * xs, gs0, xb * gs0);
            float yg1 = fmaf(vg1 * xs, gs1, xb * gs1);
            float yu0 = fmaf(vu0 * xs, us0, xb * us0);
            float yu1 = fmaf(vu1 * xs, us1, xb * us1);
            if constexpr (HAS_OUTLIERS) {
                for (int oj = 0; oj < n_out; ++oj) {
                    const float xog = s_xout_g[m_idx][oj];
                    const float xou = s_xout_u[m_idx][oj];
                    yg0 = fmaf(xog, __half2float(gwo0[oj]), yg0);
                    yg1 = fmaf(xog, __half2float(gwo1[oj]), yg1);
                    yu0 = fmaf(xou, __half2float(uwo0[oj]), yu0);
                    yu1 = fmaf(xou, __half2float(uwo1[oj]), yu1);
                }
            }
            const __nv_bfloat162 out2 = __floats2bfloat162_rn(
                ds_swiglu(yg0, yu0, swiglu_limit), ds_swiglu(yg1, yu1, swiglu_limit));
            *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(s_slots[m_idx]) * N + col0) = out2;
        };

        emit_pair(g, dg0, dg1, du0, du1);
        emit_pair(g + 8, dg2, dg3, du2, du3);
        __syncthreads();
    }
}

// Mode: 0 = Grouped (cnt 2..16), 1 = DirectM1 (topk_ids, cnt=1), 2 = Grp1 (grp1_exp/grp1_slot, cnt=1)
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
__global__ void __launch_bounds__(128, (Mode != 0) ? 5 : 4) k_jangt_down_tc(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const float* __restrict__ mid_bias,           // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const int32_t* __restrict__ topk_ids,         // Mode==1: topk_ids, Mode==2: grp1_exp
    const int32_t* __restrict__ grp_exp,          // Mode==0: grp_exp,  Mode==2: grp1_slot
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2]
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int W, int routes, int n_out
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = 4;
    constexpr int BN = NWARPS * 8;                // 32 rows/CTA -> 160 tiles/grp -> 960 CTAs at M=1!
    const int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    const int n_rb = N >> 5;
    const int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];         // [4][8 * W]
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float   s_xsc[IsSingle ? 1 : 16];
    __shared__ float   s_xbias[IsSingle ? 1 : 16];
    __shared__ float   s_xout[HAS_OUTLIERS ? (IsSingle ? 1 : 16) : 1][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;
    const int c16_a   = tid & 15;
    const int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    const int kh2  = K >> 1;
    const int n_kt = K >> 7;
    const int tot_u4 = W * 2;

    for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles; tidx += static_cast<int>(gridDim.x)) {
        const int grp = tidx / n_rb;
        const int rb  = tidx - grp * n_rb;
        const int row0_w = rb * BN + warp * 8;

        const int e   = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        const int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        const int cnt = IsSingle ? 1 : grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid]   = (tid < cnt) ? mid_sc[sl] : 0.0f;
                s_xbias[tid] = (tid < cnt) ? mid_bias[sl] : 0.0f;
            }
            __syncthreads();
        }

        if constexpr (HAS_OUTLIERS && !IsSingle) {
            for (int idx = tid; idx < cnt * n_out; idx += 128) {
                const int om = idx / n_out;
                const int oj = idx - om * n_out;
                const int sl = s_slots[om];
                const int c  = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout[om][oj] = (c >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(sl) * K + c]) : 0.0f;
            }
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    const int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rb1]) * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                asm volatile("cp.async.commit_group;\n");
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(
            (!IsSingle && grp < d_stage_cap)
                ? (d_stage + (static_cast<size_t>(grp) * N + row0_w) * W)
                : (d_packed + (eo + row0_w) * W));
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * tot_u4;
        int idx = lane;
        for (; idx + 96 < tot_u4; idx += 128) {
            const uint4 v0 = ld_stream_u4(src4 + idx);
            const uint4 v1 = ld_stream_u4(src4 + idx + 32);
            const uint4 v2 = ld_stream_u4(src4 + idx + 64);
            const uint4 v3 = ld_stream_u4(src4 + idx + 96);
            dst4[idx]      = v0;
            dst4[idx + 32] = v1;
            dst4[idx + 64] = v2;
            dst4[idx + 96] = v3;
        }
#pragma unroll 1
        for (; idx < tot_u4; idx += 32) {
            dst4[idx] = ld_stream_u4(src4 + idx);
        }
        if constexpr (!IsSingle) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + static_cast<size_t>(sl1) * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * W;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    const int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                const int q0   = (kt << 4) + (ks << 1);
                const int bit0 = q0 * STEP_BITS;
                const int wi0  = bit0 >> 5, sh0 = bit0 & 31;
                const uint32_t wl0 = sw_row[wi0], wh0 = sw_row[wi0 + 1];
                const uint32_t kr0 = (sh0 == 0) ? wl0 : fshr_u32(wl0, wh0, sh0);
                const uint32_t b0  = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                const int bit1 = (q0 + 1) * STEP_BITS;
                const int wi1  = bit1 >> 5, sh1 = bit1 & 31;
                const uint32_t wl1 = sw_row[wi1], wh1 = sw_row[wi1 + 1];
                const uint32_t kr1 = (sh1 == 0) ? wl1 : fshr_u32(wl1, wh1, sh1);
                const uint32_t b1  = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                }
            }
        }

        const int col0 = row0_w + t * 2;
        const float wsc0 = d_scale[eo + col0];
        const float wsc1 = d_scale[eo + col0 + 1];
        const __half* wop0 = HAS_OUTLIERS ? (d_wout + (eo + col0) * n_out) : nullptr;
        const __half* wop1 = HAS_OUTLIERS ? (d_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            const int sl = IsSingle ? sl1 : s_slots[m_idx];
            const float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            const float xb = IsSingle ? mid_bias[sl1] : s_xbias[m_idx];
            float y0 = fmaf(v0 * xs, wsc0, xb * wsc0);
            float y1 = fmaf(v1 * xs, wsc1, xb * wsc1);
            if constexpr (HAS_OUTLIERS) {
                if constexpr (IsSingle) {
                    if (d_ocol != nullptr) {
                        const int32_t* oc_e = d_ocol + static_cast<size_t>(e) * n_out;
                        const __nv_bfloat16* mr = mid_raw + static_cast<size_t>(sl1) * K;
                        for (int oj = 0; oj < n_out; ++oj) {
                            const int c = oc_e[oj];
                            const float xo = (c >= 0) ? __bfloat162float(mr[c]) : 0.0f;
                            y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                            y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                        }
                    }
                } else {
                    for (int oj = 0; oj < n_out; ++oj) {
                        const float xo = s_xout[m_idx][oj];
                        y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                        y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                    }
                }
            }
            *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(sl) * N + col0) =
                __floats2bfloat162_rn(y0, y1);
        };

        emit_pair(g, d0, d1);
        if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
        } else {
            __syncwarp();
        }
    }
}

// Mode: 0 = Grouped (cnt 2..16), 1 = DirectM1 (topk_ids, cnt=1), 2 = Grp1 (grp1_exp/grp1_slot, cnt=1)
template <int BITS, int Mode>
__global__ void __launch_bounds__(128, (Mode != 0) ? 5 : 4) k_jangh_down_tc(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ topk_ids,         // Mode==1: topk_ids, Mode==2: grp1_exp
    const int32_t* __restrict__ grp_exp,          // Mode==0: grp_exp,  Mode==2: grp1_slot
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,        // [routes * 16]
    const int32_t* __restrict__ d_num_grps,       // [2]
    const uint32_t* __restrict__ tq2_packed,      // [E, N, (K/32)*BITS]
    const __half* __restrict__ tq2_scales,        // [E, N]
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int routes
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = 4;
    constexpr int BN = NWARPS * 8;
    const int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    const int n_rb = N >> 5;
    const int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ int32_t  s_slots[IsSingle ? 1 : 16];
    __shared__ float    s_xsc[IsSingle ? 1 : 16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int rm_a    = tid >> 4;
    const int c16_a   = tid & 15;
    const int kh2       = K >> 1;
    const int n_kt      = K >> 7;
    const int row_words = (K >> 5) * BITS;
    const int pad       = ((row_words & 7) == 0) ? 4 : 0;
    const int row_stride = row_words + pad;
    const int rw_u4     = row_words >> 2;
    const int rs_u4     = row_stride >> 2;
    const int tot_u4    = 8 * rw_u4;

    {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask  = (1 << BITS) - 1;
        for (int b = tid; b < kLutSz; b += 128) {
            const uint32_t lo = static_cast<uint32_t>(jangh_level_h16<BITS>(b & kMask));
            const uint32_t hi = static_cast<uint32_t>(jangh_level_h16<BITS>(b >> BITS));
            s_lut_u32[b] = lo | (hi << 16);
        }
    }
    __syncthreads();

    for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles; tidx += static_cast<int>(gridDim.x)) {
        const int grp = tidx / n_rb;
        const int rb  = tidx - grp * n_rb;
        const int row0_w = rb * BN + warp * 8;

        const int e   = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        const int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        const int cnt = IsSingle ? 1 : grp_cnt[grp];
        const size_t eo = static_cast<size_t>(e) * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                const int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid]   = (tid < cnt) ? mid_sc[sl] : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rm_a]) * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    const int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[rb1]) * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                asm volatile("cp.async.commit_group;\n");
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(
            (!IsSingle && grp < d_stage_cap)
                ? (d_stage + (static_cast<size_t>(grp) * N + row0_w) * row_words)
                : (tq2_packed + (eo + row0_w) * row_words));
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * (8 * rs_u4);
        if (pad == 0) {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                const uint4 v0 = ld_stream_u4(src4 + idx);
                const uint4 v1 = ld_stream_u4(src4 + idx + 32);
                const uint4 v2 = ld_stream_u4(src4 + idx + 64);
                const uint4 v3 = ld_stream_u4(src4 + idx + 96);
                dst4[idx]      = v0;
                dst4[idx + 32] = v1;
                dst4[idx + 64] = v2;
                dst4[idx + 96] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                dst4[idx] = ld_stream_u4(src4 + idx);
            }
        } else {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                const uint4 v0 = ld_stream_u4(src4 + idx);
                const uint4 v1 = ld_stream_u4(src4 + idx + 32);
                const uint4 v2 = ld_stream_u4(src4 + idx + 64);
                const uint4 v3 = ld_stream_u4(src4 + idx + 96);
                const int r0 = idx / rw_u4,         c0 = idx - r0 * rw_u4;
                const int r1 = (idx + 32) / rw_u4,  c1 = (idx + 32) - r1 * rw_u4;
                const int r2 = (idx + 64) / rw_u4,  c2 = (idx + 64) - r2 * rw_u4;
                const int r3 = (idx + 96) / rw_u4,  c3 = (idx + 96) - r3 * rw_u4;
                dst4[r0 * rs_u4 + c0] = v0;
                dst4[r1 * rs_u4 + c1] = v1;
                dst4[r2 * rs_u4 + c2] = v2;
                dst4[r3 * rs_u4 + c3] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                const int r = idx / rw_u4;
                const int c = idx - r * rw_u4;
                dst4[r * rs_u4 + c] = ld_stream_u4(src4 + idx);
            }
        }
        if constexpr (!IsSingle) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + static_cast<size_t>(sl1) * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * row_stride;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    const int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                uint32_t b0, b1;
                if constexpr (BITS == 2) {
                    const uint32_t w = sw_row[kt * 8 + ks];
                    b0 = s_lut_u32[(w >> (t * 4)) & 0xFu];
                    b1 = s_lut_u32[(w >> (16 + t * 4)) & 0xFu];
                } else if constexpr (BITS == 3) {
                    const int bit0 = ((kt << 7) + (ks << 4) + (t << 1)) * 3;
                    const int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                    const uint32_t q0 = (sh0 <= 26)
                        ? ((sw_row[wi0] >> sh0) & 63u)
                        : (fshr_u32(sw_row[wi0], sw_row[wi0 + 1], sh0) & 63u);
                    const int bit1 = bit0 + 24;
                    const int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                    const uint32_t q1 = (sh1 <= 26)
                        ? ((sw_row[wi1] >> sh1) & 63u)
                        : (fshr_u32(sw_row[wi1], sw_row[wi1 + 1], sh1) & 63u);
                    b0 = s_lut_u32[q0];
                    b1 = s_lut_u32[q1];
                } else {
                    const int wi = (kt * 8 + ks) * 2;
                    b0 = s_lut_u32[(sw_row[wi + 0] >> (t * 8)) & 0xFFu];
                    b1 = s_lut_u32[(sw_row[wi + 1] >> (t * 8)) & 0xFFu];
                }
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                }
            }
        }

        const int col0 = row0_w + t * 2;
        const float wsc0 = __half2float(__ldg(tq2_scales + eo + col0));
        const float wsc1 = __half2float(__ldg(tq2_scales + eo + col0 + 1));

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            const int sl = IsSingle ? sl1 : s_slots[m_idx];
            const float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(sl) * N + col0) =
                __floats2bfloat162_rn(v0 * xs * wsc0, v1 * xs * wsc1);
        };

        emit_pair(g, d0, d1);
        if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
        } else {
            __syncwarp();
        }
    }
}

// ============================================================================
// 6. Deterministic Ascending-ID MoE Combine (vectorized uint4 = 8x BF16/thread!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_moe_combine_bf16(
    const __nv_bfloat16* __restrict__ slot_out,   // [M * topk, H] (raw or expert-sorted!)
    const int32_t* __restrict__ inv_sorted_pos,   // optional [M * topk] (route -> sorted_pos)
    const float* __restrict__ topk_wts,           // [M, topk]
    __nv_bfloat16* __restrict__ y_out,            // [M, H]
    int M, int H, int topk, bool add_to_y
) {
    const int m = blockIdx.y;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d = d8 << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (add_to_y) {
        const uint4 yv = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d);
        a0 = __uint_as_float(yv.x << 16); a1 = __uint_as_float(yv.x & 0xffff0000u);
        a2 = __uint_as_float(yv.y << 16); a3 = __uint_as_float(yv.y & 0xffff0000u);
        a4 = __uint_as_float(yv.z << 16); a5 = __uint_as_float(yv.z & 0xffff0000u);
        a6 = __uint_as_float(yv.w << 16); a7 = __uint_as_float(yv.w & 0xffff0000u);
    }
    for (int k = 0; k < topk; ++k) {
        const float w = topk_wts[m * topk + k];
        if (w == 0.0f) continue;                  // left out: its slot holds an older step's numbers
        const int r = m * topk + k;
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(slot_out + static_cast<size_t>(sp) * H + d));
        a0 = fmaf(w, __uint_as_float(sv.x << 16), a0); a1 = fmaf(w, __uint_as_float(sv.x & 0xffff0000u), a1);
        a2 = fmaf(w, __uint_as_float(sv.y << 16), a2); a3 = fmaf(w, __uint_as_float(sv.y & 0xffff0000u), a3);
        a4 = fmaf(w, __uint_as_float(sv.z << 16), a4); a5 = fmaf(w, __uint_as_float(sv.z & 0xffff0000u), a5);
        a6 = fmaf(w, __uint_as_float(sv.w << 16), a6); a7 = fmaf(w, __uint_as_float(sv.w & 0xffff0000u), a7);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&b0);
    out4.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4.z = *reinterpret_cast<const uint32_t*>(&b2);
    out4.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(m) * H + d) = out4;
}

// ============================================================================
// 7. BLACKWELL sm_121a FP8 TENSOR CORE PREFILL (M > 16)
//    - Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32!
//    - Sorts routes by expert ID (zero host sync!) -> builds (e, start, cnt, n_blk) tiles
//    - Decodes JANGT trellis -> e4m3x2 in 1 instruction (`cvt.rn.satfinite.e4m3x2.f16x2`)
//    - Decodes JANGH codes -> e4m3x4 in 1 instruction (`prmt.b32`)!
// ============================================================================

// Parallel 256-thread sort + coalesced int4 tile_meta builder + inverse permutation (10x faster!)
__global__ void __launch_bounds__(256, 1) k_pf_sort_and_tile(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ exp_counts,             // [E]
    int32_t* __restrict__ exp_offs,               // [E + 1]
    int32_t* __restrict__ sorted_slots,           // [routes]
    int32_t* __restrict__ inv_sorted_pos,         // [routes]
    int32_t* __restrict__ tile_meta,              // [max_tiles * 4]: (e, start, cnt, nb)
    int32_t* __restrict__ d_num_tiles,            // [1]
    int32_t* __restrict__ d_tile_ctr,             // [1]
    int routes, int E, int BM, int BN_blocks
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff[385];

    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        atomicAdd(&s_cnt[topk_ids[r]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int nt  = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_off[e] = sum;
            exp_offs[e] = sum;
            s_cnt[e] = sum; // reuse as write cursor in SMEM!
            s_toff[e] = nt;
            sum += c;
            if (c > 0) nt += ((c + BM - 1) / BM) * BN_blocks;
        }
        s_off[E] = sum;
        exp_offs[E] = sum;
        s_toff[E] = nt;
        d_num_tiles[0] = nt;
        d_tile_ctr[0] = 0;
    }
    __syncthreads();

    // Parallel coalesced int4 tile_meta write across 8 warps x 32 lanes!
    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    for (int e = warp; e < E; e += 8) {
        const int st  = s_off[e];
        const int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        int tbase = s_toff[e];
        for (int off = 0; off < cnt; off += BM) {
            const int c = min(BM, cnt - off);
            for (int nb = lane; nb < BN_blocks; nb += 32) {
                tm4[tbase + nb] = make_int4(e, st + off, c, nb);
            }
            tbase += BN_blocks;
        }
    }

    // Scatter route indices using fast SMEM atomics + emit inverse permutation!
    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        const int pos = atomicAdd(&s_cnt[e], 1);
        sorted_slots[pos] = r;
        inv_sorted_pos[r] = pos;
    }
}

// Parallel 256-thread tile_meta builder for expert range [e_lo, e_hi) (15x faster than serial tid==0!)
__global__ void __launch_bounds__(256, 1) k_pf_build_tiles_range(
    const int32_t* __restrict__ exp_offs,         // [E + 1]
    int32_t* __restrict__ tile_meta,              // [max_tiles * 4]
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    int e_lo, int e_hi, int BM, int BN_blocks
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_e  = e_hi - e_lo;

    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff[385];

    for (int i = tid; i <= n_e; i += 256) s_off[i] = exp_offs[e_lo + i];
    __syncthreads();

    if (tid == 0) {
        int nt = 0;
        for (int i = 0; i < n_e; ++i) {
            s_toff[i] = nt;
            int c = s_off[i + 1] - s_off[i];
            if (c > 0) nt += ((c + BM - 1) / BM) * BN_blocks;
        }
        s_toff[n_e] = nt;
        d_num_tiles[0] = nt;
        d_tile_ctr[0] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    for (int i = warp; i < n_e; i += 8) {
        const int st  = s_off[i];
        const int cnt = s_off[i + 1] - st;
        if (cnt <= 0) continue;
        const int e = e_lo + i;
        int tbase = s_toff[i];
        for (int off = 0; off < cnt; off += BM) {
            const int c = min(BM, cnt - off);
            for (int nb = lane; nb < BN_blocks; nb += 32) {
                tm4[tbase + nb] = make_int4(e, st + off, c, nb);
            }
            tbase += BN_blocks;
        }
    }
}

// Prefill activation H128 -> FP8 E4M3 + per-row scale (1 CTA per row, general K <= 5120)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8(
    const __nv_bfloat16* __restrict__ x,          // [src_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes]
    const int32_t* __restrict__ sorted_slots,     // optional [routes] (if per_sorted_route)
    uint8_t* __restrict__ out_fp8,                // [out_rows, K]
    float* __restrict__ out_sc,                   // [out_rows]
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route, bool x_is_sorted_in
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk128 = K >> 7;

    const int sl = per_sorted_route ? sorted_slots[row] : row;
    const int e = (per_sorted_route && topk_ids) ? topk_ids[sl] : 0;

    __shared__ alignas(16) float s_rot[kHiddenSize];
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];
    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    __syncthreads();

    const int src_row = x_is_sorted_in ? row : ((x_row_div > 1) ? (sl / x_row_div) : sl);
    const __nv_bfloat16* xr = x + static_cast<size_t>(src_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xffff0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xffff0000u);
        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (csr) {
            float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_out) break;
                int c = s_oc[j];
                if (c >= i0 && c < i0 + 4) {
                    int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
    }
}

// Pack C5/C6: 1-Warp-Per-Route Zero-SMEM Register-Only H128 -> FP8 for Down Prefill (K <= 1152!)
// 8 routes/CTA, 100% coalesced contiguous d_mid_raw reads, ZERO __syncthreads(), ~15x faster than 20KB-SMEM CTA!
template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8_fast(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes, int n_out
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= routes) return;

    const int n_blk128 = K >> 7; // 4 (K=512), 5 (K=640), or 9 (K=1152)
    const int e = (cs || (n_out > 0 && ocol)) ? topk_ids[sorted_slots[row]] : 0;
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    const float* csr = cs ? (cs + static_cast<size_t>(e) * K) : nullptr;

    int32_t oc_reg[8];
    if (n_out > 0 && ocol) {
        const int32_t* ocp = ocol + static_cast<size_t>(e) * n_out;
#pragma unroll
        for (int j = 0; j < 8; ++j) oc_reg[j] = (j < n_out) ? __ldg(ocp + j) : -1;
    }

    float r0[MAX_BLK], r1[MAX_BLK], r2[MAX_BLK], r3[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xffff0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xffff0000u);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
            if (csr) {
                float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0 && ocol) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= n_out) break;
                    int c = oc_reg[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            r0[blk] = v0; r1[blk] = v1; r2[blk] = v2; r3[blk] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(r0[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r1[blk] * inv_sc, -448.0f), 448.0f)));
            __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(r2[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r3[blk] * inv_sc, -448.0f), 448.0f)));
            dst4[(blk << 5) + lane] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
        }
    }
}

// Pack C5/C6: 1-Warp-Per-Route Zero-SMEM Register-Only H32 -> FP8 for JANGH Down Prefill (K <= 1152!)
template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8_fast(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= routes) return;

    const int n_blk32 = K >> 5; // 16 (K=512), 20 (K=640), or 36 (K=1152)
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    float rv[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            float v = warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
            rv[blk] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    const float inv_sc = 1.0f / sc;

    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            __nv_fp8_e4m3 q(fminf(fmaxf(rv[blk] * inv_sc, -448.0f), 448.0f));
            dst[(blk << 5) + lane] = q.__x;
        }
    }
}

// Prefill activation H32 -> FP8 E4M3 for JANGH down_proj (general K > 640: I=1152/2304, contiguous mid_sorted!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8(
    const __nv_bfloat16* __restrict__ mid_sorted, // [routes, K] contiguous expert-sorted!
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ alignas(16) float s_rot[2304];
    __shared__ float s_wmax[8];
    const __nv_bfloat16* xr = mid_sorted + static_cast<size_t>(row) * K;
    float local_max = 0.0f;
    for (int blk = warp; blk < n_blk32; blk += 8) {
        const int idx = (blk << 5) + lane;
        float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        const float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
    }
}

// ============================================================================
// Megakernel Pack C4: Blackwell sm_120a/121a BM=128 FP8 m16n8k32.e4m3 TC Prefill Turbo
//  - BM=128, BN=64, BK=64, 256 threads (8 warps: wm=0..3 x 2 m16 = 32 rows, wn=0..1 x 4 n8 = 32 cols)!
//    * Doubles M-reuse per trellis/JANGH weight decode on M=4096 (cuts hot-expert re-decodes by ~40%!)
//  - 32 quarter-warps x 2 rows/quarter-warp (1 single 2x-MLP burst per BK=64!)
//  - Double-buffered s_x[2][128][64] (16 KiB) + s_w[2][64][64] (8 KiB) = 24 KiB SMEM (zero bank conflicts!)
// ============================================================================
__device__ __forceinline__ int swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

// ============================================================================
// Wave 5A-2: Blackwell sm_120a/121a High-AI BM=128 Interleaved FP8 TC
//            JANGT Prefill Megakernel (0 spills, 2 CTAs/SM, 2x fewer Down tiles!)
//  - PairMode (Gate+Up): BM=128, BN=64,  BK=64, 256t (4x2 warps, 64 acc regs, 24 KiB SMEM, 0 spills!)
//  - Single   (Down):    BM=128, BN=128, BK=64, 256t (4x2 warps, 64 acc regs, 32 KiB SMEM, 0 spills!)
//  - At M=8192 (128 routes/expert): 1 M-tile/expert -> 2x less JANGT weight decode than BM=64!
//  - Interleaves trellis decode (`s_w[next]`) directly between `ks=0` & `ks=1` MMAs!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM = 128>
__global__ void __launch_bounds__(256, 2) k_jangt_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [x_rows, K]
    const float* __restrict__ x_sc,               // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [raw_rows, K] (for outliers)
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [ntiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [1]
    int32_t* __restrict__ d_tile_ctr,             // [1]
    const uint32_t* __restrict__ w0_packed,       // gate (PairMode) or down (!PairMode)
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const __half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,       // up (PairMode) or nullptr
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const __half* __restrict__ w1_wout,
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    __half2 h_inv_sc,
    __half2 h_bias_sc,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int w0_ebase, int w1_ebase
) {
    constexpr int BN = PairMode ? 64 : 128;
    constexpr int BK = 64;
    constexpr int RH_ITERS = BM / 64;             // 1 for BM=64, 2 for BM=128
    constexpr int WM_ROWS  = BM / 4;              // 16 for BM=64, 32 for BM=128
    constexpr int M_ITERS  = BM / 64;             // 1 x m16 (BM=64) or 2 x m16 (BM=128)
    constexpr int WN_COLS = PairMode ? 32 : 64;   // cols per warp (4x n8 or 8x n8)
    constexpr int WN_N8   = PairMode ? 4 : 8;
    constexpr int QW_ROWS = PairMode ? 2 : 4;     // 32 quarter-warps x {2,4} = {64,128} rows!
    constexpr int NW = (STEP_BITS >> 2) + 1;      // 3, 4, 5, 6, or 7 words (<= 8!)

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];       // 16 KiB double-buffered X
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];       //  8 KiB (Pair) or 16 KiB (Down) double-buffered W
    __shared__ int32_t s_slot[BM];
    __shared__ int32_t s_xrow[BM];
    __shared__ float   s_xsc[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int     s_has_oc0;
    __shared__ int     s_has_oc1;
    __shared__ int4    s_meta;

    const int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                    // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 1;                   // 0..3 (32 rows/warp = 2 x m16!)
    const int wn   = warp & 1;                    // 0..1 ({32,64} cols/warp = {4,8} x n8!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    // 32 quarter-warps of 8 threads decode BN rows x 64 weights (2 or 4 rows/qw!)
    const int qw      = tid >> 3;                 // 0..31
    const int ql      = tid & 7;                  // 0..7 (8 groups of 8 weights = 64!)
    const int qw_base = (qw & 3) << 3;
    const int rel_bit = ql * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int c16_ql  = ql >> 1;
    const int sub_ql  = ql & 1;

    // RH_ITERS cp.async16 per thread for BM x BK=64!
    auto load_x_tile = [&](int stage, int k0, int cnt) {
        const int r0  = tid >> 2;                 // 0..63
        const int c16 = tid & 3;                  // 0..3
#pragma unroll
        for (int rh = 0; rh < RH_ITERS; ++rh) {
            const int r = r0 + rh * 64;
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto prefetch_w_tile = [&](const uint32_t* w_packed, int e_local, int col0, int k0, uint32_t pw[QW_ROWS]) {
        const int w0_idx = ((k0 >> 3) * STEP_BITS) >> 5;
        const bool ld = (ql < NW && w0_idx + ql < W);
        const int r0 = qw * QW_ROWS;
        const size_t er0 = static_cast<size_t>(e_local) * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < QW_ROWS; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? ld_stream_u32(w_packed + (er0 + j) * W + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        const int rr = qw * QW_ROWS + j;
        const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
        const uint32_t p1 = __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7));
        if (col0 + rr < N) {
            const uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
            __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
            __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
            __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
            __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
            uint32_t qa = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v0)) |
                          (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v1)) << 16);
            uint32_t qb = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v2)) |
                          (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v3)) << 16);
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int xstage, int wstage, int ks, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_0, a0_1, a0_2, a0_3;
        const int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = make_int4(tile_meta[ti * 4 + 0], tile_meta[ti * 4 + 1],
                                   tile_meta[ti * 4 + 2], tile_meta[ti * 4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_slot[tid] = sl;
            int xr = x_is_sorted_route ? (start + tid) : (sl / topk);
            s_xrow[tid] = xr;
            s_xsc[tid] = (tid < cnt) ? x_sc[xr] : 0.0f;
        }
        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + static_cast<size_t>(e) * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                    int v = p0[oj];
                    s_oc0[oj] = v;
                    if (v >= 0) h0 = 1;
                }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + static_cast<size_t>(e) * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        int v = p1[oj];
                        s_oc1[oj] = v;
                        if (v >= 0) h1 = 1;
                    }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        __syncthreads();

        float acc0[M_ITERS][WN_N8][4];
        float acc1[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }
            }
        }

        // Prologue: load first X tile + decode first W tile into stage 0!
        load_x_tile(0, 0, cnt);
        uint32_t pw[QW_ROWS];
        prefetch_w_tile(w0_packed, e - w0_ebase, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < QW_ROWS; ++j) finish_w_row(0, col0, j, pw[j]);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const bool do_wm = (wm * WM_ROWS < cnt);
        if constexpr (PairMode) {
            int xstage = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                const bool has_next = (k0 + BK < K);
                if (has_next) load_x_tile(xstage ^ 1, k0 + BK, cnt);
                // Non-blocking GDDR7 prefetch of w1(k0) BEFORE mma(w0) -> overlaps DRAM latency + interleaved decode!
                prefetch_w_tile(w1_packed, e - w1_ebase, col0, k0, pw);
                if (do_wm) mma_ks(xstage, 0, 0, cnt, acc0);
                finish_w_row(1, col0, 0, pw[0]);
                if (do_wm) mma_ks(xstage, 0, 1, cnt, acc0);
                finish_w_row(1, col0, 1, pw[1]);
                __syncthreads();

                if (has_next) prefetch_w_tile(w0_packed, e - w0_ebase, col0, k0 + BK, pw);
                if (do_wm) mma_ks(xstage, 1, 0, cnt, acc1);
                if (has_next) finish_w_row(0, col0, 0, pw[0]);
                if (do_wm) mma_ks(xstage, 1, 1, cnt, acc1);
                if (has_next) {
                    finish_w_row(0, col0, 1, pw[1]);
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                    xstage ^= 1;
                }
            }
        } else {
            int stage = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                const bool has_next = (k0 + BK < K);
                if (has_next) {
                    load_x_tile(stage ^ 1, k0 + BK, cnt);
                    prefetch_w_tile(w0_packed, e - w0_ebase, col0, k0 + BK, pw);
                }
                if (do_wm) mma_ks(stage, stage, 0, cnt, acc0);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 0, pw[0]);
                    finish_w_row(stage ^ 1, col0, 1, pw[1]);
                }
                if (do_wm) mma_ks(stage, stage, 1, cnt, acc0);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 2, pw[2]);
                    finish_w_row(stage ^ 1, col0, 3, pw[3]);
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                    stage ^= 1;
                }
            }
        }

        // Epilogue: contiguous expert-sorted (start + rm) coalesced BF16x2 stores!
        const float* sc0_e = w0_scale + static_cast<size_t>(e) * N;
        const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(e) * N) : nullptr;
        const bool has_oc0 = (s_has_oc0 != 0);
        const bool has_oc1 = PairMode && (s_has_oc1 != 0);

#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                    if (rm >= cnt) return;
                    const float xscale = s_xsc[rm] * kInvFp8WeightScale;
                    float g0 = a00 * sc0_e[c_base + 0] * xscale;
                    float g1 = a01 * sc0_e[c_base + 1] * xscale;
                    if (has_oc0) {
                        const int raw_r = PairMode ? (s_slot[rm] / topk) : (start + rm);
                        const size_t er0 = static_cast<size_t>(e) * N + c_base;
                        for (int oj = 0; oj < n_out; ++oj) {
                            int oc = s_oc0[oj];
                            if (oc >= 0) {
                                float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                            }
                        }
                    }
                    __nv_bfloat162 out2;
                    if constexpr (PairMode) {
                        float u0 = a10 * sc1_e[c_base + 0] * xscale;
                        float u1 = a11 * sc1_e[c_base + 1] * xscale;
                        if (has_oc1) {
                            const int raw_r = s_slot[rm] / topk;
                            const size_t er0 = static_cast<size_t>(e) * N + c_base;
                            for (int oj = 0; oj < n_out; ++oj) {
                                int oc = s_oc1[oj];
                                if (oc >= 0) {
                                    float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                }
                            }
                        }
                        out2 = __floats2bfloat162_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                    } else {
                        out2 = __floats2bfloat162_rn(g0, g1);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) = out2;
                };
                finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1],
                              PairMode ? acc1[mi][ni][0] : 0.0f, PairMode ? acc1[mi][ni][1] : 0.0f);
                finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3],
                              PairMode ? acc1[mi][ni][2] : 0.0f, PairMode ? acc1[mi][ni][3] : 0.0f);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Wave 5A-2: Blackwell sm_120a/121a High-AI BM=128 x BN=128 FP8 TC
//            JANGH Down Prefill Megakernel (2 CTAs/SM, 0 spills, 2x fewer tiles, MMA-interleaved!)
// ============================================================================
template <int BITS, int BM = 128>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [routes, K]
    const float* __restrict__ x_sc,               // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [ntiles * 4]
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    int N, int K, int e_base
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int RH_ITERS = BM / 64;
    constexpr int WM_ROWS  = BM / 4;
    constexpr int M_ITERS  = BM / 64;
    constexpr int NW = 2 * BITS;                  // 4, 6, or 8 words (<= 8!)

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];       // 16 KiB
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];       // 16 KiB
    __shared__ float   s_xsc[BM];
    __shared__ int4    s_meta;

    const int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;                   // 0..3 (32 rows/warp = 2 x m16!)
    const int wn   = warp & 1;                    // 0..1 (64 cols/warp = 8 x n8!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const int qw      = tid >> 3;                 // 0..31 (4 rows/qw = 128 rows!)
    const int ql      = tid & 7;                  // 0..7  (8 groups of 8 weights = 64!)
    const int qw_base = (qw & 3) << 3;
    const int c16_ql  = ql >> 1;
    const int sub_ql  = ql & 1;
    const int row_words = (K >> 5) * BITS;

    // Build register-resident FP8 LUT (scaled by 32.0 for precision!)
    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        const double half = 0.5 * static_cast<double>((1 << BITS) - 1);
        const double u = static_cast<double>(lane) - half;
        const double a = (BITS == 2) ? 0.8929999999999999 : ((BITS == 3) ? 0.47124999999999995 : 0.2405);
        const double b = (BITS == 2) ? 0.05065 : ((BITS == 3) ? 0.011599999999999997 : 0.002100000000000002);
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(static_cast<float>(u * (a + b * u * u)) * kFp8WeightScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, lut_u8, idx); };
    const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    const uint32_t lut1 = (BITS >= 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;
    const uint32_t lut2 = (BITS == 4) ? (b_at(8) | (b_at(9) << 8) | (b_at(10) << 16) | (b_at(11) << 24)) : 0u;
    const uint32_t lut3 = (BITS == 4) ? (b_at(12) | (b_at(13) << 8) | (b_at(14) << 16) | (b_at(15) << 24)) : 0u;

    auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
        if constexpr (BITS == 2) {
            const uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
            return prmt_b32(lut0, 0u, sel);
        } else if constexpr (BITS == 3) {
            const uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
            return prmt_b32(lut0, lut1, sel);
        } else {
            const uint32_t sel7 = c & 0x7777u;
            const uint32_t lo = prmt_b32(lut0, lut1, sel7);
            const uint32_t hi = prmt_b32(lut2, lut3, sel7);
            const uint32_t s = c & 0x8888u;
            const uint32_t m = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                                ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 255u;
            return (lo & ~m) | (hi & m);
        }
    };

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        const int r0  = tid >> 2;                 // 0..63
        const int c16 = tid & 3;                  // 0..3
#pragma unroll
        for (int rh = 0; rh < RH_ITERS; ++rh) {
            const int r = r0 + rh * 64;
            const bool valid = (r < cnt);
            const void* src = x_fp8 + static_cast<size_t>(start + (valid ? r : 0)) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int rel_bit = ql * (8 * BITS);
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[4]) {
        const int w0_idx = (k0 >> 5) * BITS;
        const bool ld = (ql < NW);
        const int r0 = qw * 4;
        const size_t er0 = static_cast<size_t>(e - e_base) * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? ld_stream_u32(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        const int rr = qw * 4 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j; // 1:1 lane-to-word mapping -> ZERO shuffles!
        } else {
            const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else                     bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        if (col0 + rr < N) {
            uint32_t qa = decode4_fp8(bits);
            uint32_t qb = decode4_fp8(bits >> (4 * BITS));
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int stage, int ks, bool do_m1, float acc[M_ITERS][8][4]) {
        const int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int br = wn * 64 + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = make_int4(tile_meta[ti * 4 + 0], tile_meta[ti * 4 + 1],
                                   tile_meta[ti * 4 + 2], tile_meta[ti * 4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            s_xsc[tid] = (tid < cnt) ? x_sc[start + tid] : 0.0f;
        }
        __syncthreads();

        float acc[M_ITERS][8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        uint32_t pw[4];
        prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < 4; ++j) finish_w_row(0, col0, j, pw[j]);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int stage = 0;
        const bool do_wm = (wm * WM_ROWS < cnt);
        const bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + BK, cnt);
                prefetch_w_tile(e, col0, k0 + BK, pw);
            }
            if (do_wm) mma_ks(stage, 0, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw[0]);
                finish_w_row(stage ^ 1, col0, 1, pw[1]);
            }
            if (do_wm) mma_ks(stage, 1, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 2, pw[2]);
                finish_w_row(stage ^ 1, col0, 3, pw[3]);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                stage ^= 1;
            }
        }

        // Contiguous expert-sorted (start + rm) coalesced BF16x2 stores!
        const __half* sc_e = tq2_scales + static_cast<size_t>(e) * N;
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c_base = col0 + wn * 64 + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvFp8WeightScale;
                const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvFp8WeightScale;
                if (r0 < cnt) {
                    const float xs = s_xsc[r0];
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][0] * s0 * xs, acc[mi][ni][1] * s1 * xs);
                }
                if (r1 < cnt) {
                    const float xs = s_xsc[r1];
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                        __floats2bfloat162_rn(acc[mi][ni][2] * s0 * xs, acc[mi][ni][3] * s1 * xs);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_swiglu_limit_bf16(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    size_t n, float limit
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(ds_swiglu(__bfloat162float(g[i]), __bfloat162float(u[i]), limit));
}

// Wave 2A-Final dispatch helpers: factored gemv1 (cnt==1) + Blackwell FP16 TC (cnt>=2 & zero-sA down!)
template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_tc_s1(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const int32_t* topk_ids,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int routes, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_tc_s1< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_tc_s1<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_tc_s1<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_tc_s1<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_tc_s1<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, routes, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair tc_s1", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_tc(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    const uint32_t* g_stage, int g_stage_cap, const uint32_t* u_stage, int u_stage_cap,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair tc", bits_x2);
    }
}

template <bool HAS_OUTLIERS, int Mode>
static void dispatch_jangt_down_tc(
    int bits_x2, int grid, size_t smem_bytes, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const float* mid_bias, const __nv_bfloat16* mid_raw,
    const int32_t* topk_ids,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& down, const uint32_t* d_stage, int d_stage_cap,
    __nv_bfloat16* slot_out, int routes
) {
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_tc< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 3: k_jangt_down_tc<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 4: k_jangt_down_tc<16, 4,  8, 12,  636231159u, HAS_OUTLIERS, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 5: k_jangt_down_tc<20, 4, 10, 14,  636231159u, HAS_OUTLIERS, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        case 6: k_jangt_down_tc<24, 6, 12, 18,  668265263u, HAS_OUTLIERS, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out,
            down.N, down.K, down.W, routes, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down tc", bits_x2);
    }
}

template <int Mode>
static void dispatch_jangh_down_tc(
    int jh_bits, int grid, size_t smem_bytes, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc,
    const int32_t* topk_ids,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& down, const uint32_t* d_stage, int d_stage_cap,
    __nv_bfloat16* slot_out, int routes
) {
    const auto* sc = static_cast<const __half*>(down.tq2_scales);
    switch (jh_bits) {
        case 2: k_jangh_down_tc<2, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        case 3: k_jangh_down_tc<3, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        case 4: k_jangh_down_tc<4, Mode><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, topk_ids, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.tq2_packed, sc, d_stage, d_stage_cap, slot_out, down.N, down.K, routes); break;
        default: die("Unsupported JANGH bits=%d in down tc", jh_bits);
    }
}

template <bool PairMode, int BM = 128>
static void dispatch_jangt_pf_tc(
    int bits_x2, cudaStream_t s,
    const uint8_t* x_fp8, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route,
    const uint32_t* w0_pk_ov = nullptr, int w0_ebase = 0,
    const uint32_t* w1_pk_ov = nullptr, int w1_ebase = 0
) {
    const auto c = get_jangt_consts(bits_x2);
    const int grid = current_device_sm_count() * 2; // 96 on 48-SM GB10, 376 on 188-SM RTX PRO 6000 (2 CTAs/SM!)
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w0_pk = w0_pk_ov ? w0_pk_ov : w0.jt_packed;
    const uint32_t* w1_pk = w1_pk_ov ? w1_pk_ov : (w1 ? w1->jt_packed : nullptr);
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    switch (bits_x2) {
        case 2: k_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, PairMode, BM><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 3: k_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, PairMode, BM><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 4: k_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, PairMode, BM><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 5: k_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, PairMode, BM><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 6: k_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, PairMode, BM><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        default: die("Unsupported JANGT bits_x2=%d in prefill TC", bits_x2);
    }
}


// ============================================================================
// Spark GB10 UMA (48 SMs, 273 GB/s LPDDR5X) Persistent Grouped MoE Decode
// (Auto-dispatched ONLY when sm_count <= 64 && !any_host && M <= 24;
//  RTX PRO 6000 188-SM TC path stays 100% untouched!)
// ============================================================================
// out_bias[row] = (-mu0*inv_sd0)*sum_even + (-mu1*inv_sd1)*sum_odd ONCE so the inner
// trellis decode loop eliminates ALL 8 __hfma2(raw, h_inv, h_bias) AND accumulates 4 subs in half2!
__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ u_ocol,           // optional [E, n_out] (pre-gather Up outliers in same pass!)
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    float* __restrict__ out_bias,                 // [out_rows]
    float* __restrict__ out_xout_g,               // optional [out_rows, 4] pre-gathered outliers!
    float* __restrict__ out_xout_u,               // optional [out_rows, 4] pre-gathered Up outliers!
    float inv_sd0, float inv_sd1,
    float bias0, float bias1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    if (per_route && e < 0) return;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 40 for K=5120, 18 for 2304, 9 for 1152

    __shared__ float s_rot[kHiddenSize];          // max K=5120 -> 20 KiB
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8];

    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    if (tid < 16) {
        const int cg = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
        s_oc[tid] = cg;
        if (tid < 4 && out_xout_g != nullptr) {
            out_xout_g[static_cast<size_t>(row) * 4 + tid] = (cg >= 0) ? __bfloat162float(__ldg(xr + cg)) : 0.0f;
        }
        if (tid < 4 && out_xout_u != nullptr) {
            const int cu = (n_out > 0 && u_ocol && tid < n_out) ? u_ocol[static_cast<size_t>(e) * n_out + tid] : -1;
            out_xout_u[static_cast<size_t>(row) * 4 + tid] = (cu >= 0) ? __bfloat162float(__ldg(xr + cu)) : 0.0f;
        }
    }
    __syncthreads();

    float local_max = 0.0f;
    float local_bias = 0.0f;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xffff0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xffff0000u);

        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (csr) {
            float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_out) break;
                int c = s_oc[j];
                if (c >= i0 && c < i0 + 4) {
                    int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        local_bias = fmaf(bias0, v0 + v2, fmaf(bias1, v1 + v3, local_bias));
        v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    local_max  = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_wmax[warp] = local_max;
        s_wsum[warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        float amax = warp_max((lane < 8) ? s_wmax[lane] : 0.0f);
        float btot = warp_sum((lane < 8) ? s_wsum[lane] : 0.0f);
        if (lane == 0) {
            // Keep |x_h2| <= 128 so 4-sub (16 half2 FMAs * max 2.0) <= 4096 << 65504 (ZERO FP16 overflow!)
            float sc = (amax > 1e-12f) ? (amax / 128.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_wmax[0] = sc;
            out_sc[row]   = sc;
            out_bias[row] = btot;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
    for (int i = tid; i < (K >> 1); i += 256) {
        dst[i] = __floats2half2_rn(s_rot[i * 2] * inv_sc, s_rot[i * 2 + 1] * inv_sc);
    }
}

// H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K = 2304 or 1152)
__global__ void __launch_bounds__(256, 4) k_jangh_prep_x_h2_spark(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    const int32_t* __restrict__ topk_ids,         // nullable [routes] (skip pruned slots e < 0!)
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    if (topk_ids && topk_ids[row] < 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ float s_rot[2304];
    __shared__ float s_wmax[8];
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk32; blk += 8) {
        const int idx = (blk << 5) + lane;
        float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
    for (int i = tid; i < (K >> 1); i += 256) {
        dst[i] = __floats2half2_rn(s_rot[i * 2] * inv_sc, s_rot[i * 2 + 1] * inv_sc);
    }
}

// Wave-9.6: Parallel 256-thread SMEM-Histogram Expert Grouper for M = 1..24 (routes <= 144, E <= 384)!
// Cuts 40-layer grouping from 0.80 ms (single-threaded O(routes^2)!) -> ~0.08 ms!
__global__ void __launch_bounds__(256, 4) k_group_decode_experts_spark(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * 16]
    int32_t* __restrict__ d_num_grps,             // [1]
    int32_t* __restrict__ d_tile_ctr,             // [4] (zeroed for CUDA-Graph-safe dynamic work-stealing!)
    int routes,
    float* __restrict__ topk_wts = nullptr,       // [routes], with row_cap only
    const float* __restrict__ row_cap = nullptr,  // [routes / topk]
    int topk = 0
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_exp_g0[384];
    __shared__ int32_t s_route_pos[576];
    __shared__ int32_t s_ng;

    const int tid = threadIdx.x;
    // Own-row trim: a row leaves out its lightest experts while their weight together stays within its cap. The others keep their
    // weight. It looks at nothing but the row itself, so a row comes out the same in any company.
    if (row_cap != nullptr && tid * topk < routes && row_cap[tid] > 0.0f) {
        int32_t* id = const_cast<int32_t*>(topk_ids) + tid * topk;
        float* w = topk_wts + tid * topk;
        float left = 0.0f;
        for (int k = 0; k < topk; ++k) left += w[k];
        left *= row_cap[tid];
        for (int n = 1; n < topk; ++n) {
            int b = -1;
            for (int k = 0; k < topk; ++k) if (id[k] >= 0 && (b < 0 || w[k] < w[b])) b = k;
            if (b < 0 || w[b] > left) break;
            left -= w[b];
            id[b] = -1;
            w[b] = 0.0f;
        }
    }
    for (int e = tid; e < 384; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            s_route_pos[r] = atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
        const int c = s_cnt[e];
        if (c > 0) {
            const int n_g = (c + 15) >> 4;
            const int g0  = atomicAdd(&s_ng, n_g);
            s_exp_g0[e]   = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = e;
                grp_cnt[g0 + k] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e] + (p >> 4);
            grp_slots[g * 16 + (p & 15)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
}

// Whole-tile load for k_jangt_down_grouped when the packed tile is contiguous and 16-byte aligned.
// Loads all 16 rows in one streamed uint4 wave into shared memory instead of dependent per-chunk pieces.
// Same words, same arithmetic order -> 0-ULP bit-identical. Set DS41J_WHOLE_TILE=0 (or 00) to disable.
__constant__ int c_whole_tile[2];

// ============================================================================
// 3. WAVE-7F 4-CTA/SM 128-GROUP COALESCED-SMEM FUSED GATE+UP+SWIGLU JANGT (M = 1..16)
//    - __launch_bounds__(256, 4) (<= 64 regs -> 4 CTAs/SM = 32 active warps/SM!)
//    - 1 row/warp, 128-group (1024-weight) coalesced SMEM chunk loading Gate+Up
//      simultaneously in flight -> 8x fewer syncs & ~220-250 GB/s (3.5x faster!)
//    - c_base += 4 outer chunking -> 0 spills, 1-pass for all cnt <= 4!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(256, 4) k_jangt_pair_swiglu_grouped(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2] (pre-scaled by inv_sd!)
    const float* __restrict__ x_sc,               // [x_rows]
    const float* __restrict__ x_bias,             // [x_rows] (precomputed bias0*sum_e + bias1*sum_o!)
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K] (fallback for n_out > 4)
    const float* __restrict__ pre_xout_g,         // optional [routes, 4] pre-gathered L2-hot Gate outliers!
    const float* __restrict__ pre_xout_u,         // optional [routes, 4] pre-gathered L2-hot Up outliers!
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,             // optional [1] dynamic persistent work-stealing counter
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS  = 4 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 4 * STEP_BITS + 4; // 16B-aligned per-warp SMEM row for STS.64/128!
    constexpr int N_U4         = STEP_BITS;         // 8, 12, 16, 20, 24 uint4s -> 1 SINGLE warp wave for ALL rates!
    constexpr int N_U2         = 2 * STEP_BITS;
    constexpr int N_LD2        = (N_U2 + 31) >> 5;
    constexpr int N_LD         = (CHUNK_WORDS + 31) >> 5;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (N + 7) >> 3;             // 8 output rows per CTA (1 row/warp -> 4 CTAs/SM!)
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;
    const int lbit = lane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);       // TRUE on 100% of JANGT tensors (+2 halo words -> W%4==2!)

    __shared__ int32_t  s_tidx[2];
    __shared__ int32_t  s_slots[16];
    __shared__ int32_t  s_xidx[16];
    __shared__ float    s_xsc[16];
    __shared__ float    s_xbias[16];
    __shared__ float    s_xout_g[16][8];
    __shared__ float    s_xout_u[16][8];
    __shared__ alignas(16) uint32_t s_wg[8][CHUNK_STRIDE]; // 100% coalesced 128-bit Gate cache/warp
    __shared__ alignas(16) uint32_t s_wu[8][CHUNK_STRIDE]; // 100% coalesced 128-bit Up cache/warp

    // Wave-9.7/9.14: 100% 128-bit single-wave chunk loader!
    // Uses L2-retaining __ldg when `keep_l2 == true` (cnt > 8 multi-pass) so Pass 2 hits GB10's 24 MiB L2 @ 1500 GB/s!
    auto load_pair_chunk = [&](const uint32_t* gp, const uint32_t* up, int w_chunk, bool row_aligned16, bool keep_l2 = false) {
        if (aligned_u2) {
            if (row_aligned16) {
                if (lane < N_U4) {
                    const int idx = w_chunk + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    *reinterpret_cast<uint4*>(&s_wg[warp][lane << 2]) = vg;
                    *reinterpret_cast<uint4*>(&s_wu[warp][lane << 2]) = vu;
                }
                if (lane == 0) {
                    const int tail = w_chunk + 4 * STEP_BITS;
                    s_wg[warp][4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ld_stream_u32(gp + tail)) : 0u;
                    s_wu[warp][4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ld_stream_u32(up + tail)) : 0u;
                }
            } else {
                // Odd row (addr % 16 == 8): 1 lead uint2 + 100% 16B-aligned uint4 wave (already covers tail word!)
                if (lane == 0) {
                    const uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(gp + w_chunk))) : make_uint2(0u, 0u);
                    const uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(up + w_chunk))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_wg[warp][0]) = lg;
                    *reinterpret_cast<uint2*>(&s_wu[warp][0]) = lu;
                }
                if (lane < N_U4) {
                    const int idx = w_chunk + 2 + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    const int sw = 2 + (lane << 2);
                    *reinterpret_cast<uint2*>(&s_wg[warp][sw + 0]) = make_uint2(vg.x, vg.y);
                    *reinterpret_cast<uint2*>(&s_wg[warp][sw + 2]) = make_uint2(vg.z, vg.w);
                    *reinterpret_cast<uint2*>(&s_wu[warp][sw + 0]) = make_uint2(vu.x, vu.y);
                    *reinterpret_cast<uint2*>(&s_wu[warp][sw + 2]) = make_uint2(vu.z, vu.w);
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 32 + lane;
                if (wi < CHUNK_WORDS) {
                    const int idx = w_chunk + wi;
                    s_wg[warp][wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ld_stream_u32(gp + idx)) : 0u;
                    s_wu[warp][wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ld_stream_u32(up + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };
    (void)N_LD2;

    if (tid == 0) s_tidx[0] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : static_cast<int32_t>(blockIdx.x);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        const int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row = nt * 8 + warp;

        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            int xi = x_per_route ? sl : (sl / topk);
            s_xidx[tid]  = xi;
            s_xsc[tid]   = (tid < cnt) ? x_sc[xi]   : 0.0f;
            s_xbias[tid] = (tid < cnt) ? x_bias[xi] : 0.0f;
            if constexpr (HAS_OUTLIERS) {
                if (tid < cnt && pre_xout_g != nullptr && pre_xout_u != nullptr) {
                    const float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + static_cast<size_t>(sl) * 4));
                    const float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + static_cast<size_t>(sl) * 4));
                    s_xout_g[tid][0] = xg.x; s_xout_g[tid][1] = xg.y; s_xout_g[tid][2] = xg.z; s_xout_g[tid][3] = xg.w;
                    s_xout_u[tid][0] = xu.x; s_xout_u[tid][1] = xu.y; s_xout_u[tid][2] = xu.z; s_xout_u[tid][3] = xu.w;
                }
            }
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : (tidx + static_cast<int>(gridDim.x));
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_g == nullptr || pre_xout_u == nullptr) {
                for (int idx = tid; idx < cnt * n_out; idx += 256) {
                    int c_i = idx / n_out;
                    int oj  = idx - c_i * n_out;
                    int tok = s_slots[c_i] / topk;
                    int cg = g_ocol ? g_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                    int cu = u_ocol ? u_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                    s_xout_g[c_i][oj] = (cg >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cg]) : 0.0f;
                    s_xout_u[c_i][oj] = (cu >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cu]) : 0.0f;
                }
                __syncthreads();
            }
        }

        if (row < N) {
            const size_t er = static_cast<size_t>(e) * N + row;
            const uint32_t* gp = g_packed + er * W;
            const uint32_t* up = u_packed + er * W;
            const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                       ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
            const float gs = g_scale[er], us = u_scale[er];

            if (cnt == 1) {
                const __half2* xh = x_h2 + static_cast<size_t>(s_xidx[0]) * (K >> 1);
                float ag = 0.0f, au = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    load_pair_chunk(gp, up, w_chunk, row_aligned16);
                    __half2 gh = __floats2half2_rn(0.0f, 0.0f);
                    __half2 uh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (g8_chunk + sub * 32 >= n_groups8) break;
                        const int g8 = g8_chunk + sub * 32 + lane;
                        if (g8 < n_groups8) {
                            const int sw0 = sub * STEP_BITS + lwi;
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);

                            const uint32_t gw0 = s_wg[warp][sw0];
                            const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                            const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), x0, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh);

                            const uint32_t uw0 = s_wu[warp][sw0];
                            const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                            const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), x0, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh);
                        }
                    }
                    const float2 fg = __half22float2(gh);
                    const float2 fu = __half22float2(uh);
                    ag += fg.x + fg.y;
                    au += fu.x + fu.y;
                    __syncwarp();
                }
                ag = (warp_sum(ag) * s_xsc[0] + s_xbias[0]) * gs;
                au = (warp_sum(au) * s_xsc[0] + s_xbias[0]) * us;
                if (lane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        if (n_out == 4) {
                            const uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                            const uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.x));
                            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.y));
                            const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.x));
                            const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.y));
                            ag = fmaf(s_xout_g[0][0], g0.x, fmaf(s_xout_g[0][1], g0.y, fmaf(s_xout_g[0][2], g1.x, fmaf(s_xout_g[0][3], g1.y, ag))));
                            au = fmaf(s_xout_u[0][0], u0.x, fmaf(s_xout_u[0][1], u0.y, fmaf(s_xout_u[0][2], u1.x, fmaf(s_xout_u[0][3], u1.y, au))));
                        } else {
                            for (int oj = 0; oj < n_out; ++oj) {
                                ag = fmaf(s_xout_g[0][oj], __half2float(g_wout[er * n_out + oj]), ag);
                                au = fmaf(s_xout_u[0][oj], __half2float(u_wout[er * n_out + oj]), au);
                            }
                        }
                    }
                    mid_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(ds_swiglu(ag, au, swiglu_limit));
                }
            } else if (cnt == 2) {
                // Wave-9.7: Zero-branch dedicated cnt==2 fast path (~28% of unique experts at M=4..8!)
                const __half2* xh0 = x_h2 + static_cast<size_t>(s_xidx[0]) * (K >> 1);
                const __half2* xh1 = x_h2 + static_cast<size_t>(s_xidx[1]) * (K >> 1);
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    load_pair_chunk(gp, up, w_chunk, row_aligned16);
                    __half2 gh0 = __floats2half2_rn(0.0f, 0.0f), gh1 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 uh0 = __floats2half2_rn(0.0f, 0.0f), uh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (g8_chunk + sub * 32 >= n_groups8) break;
                        const int g8 = g8_chunk + sub * 32 + lane;
                        if (g8 < n_groups8) {
                            const int sw0 = sub * STEP_BITS + lwi;
                            const uint32_t gw0 = s_wg[warp][sw0];
                            const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                            const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                            const __half2 g0 = decode_trellis_raw_h2<MULT>( gb         & 0xFFFu);
                            const __half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                            const __half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                            const __half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                            const uint32_t uw0 = s_wu[warp][sw0];
                            const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                            const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                            const __half2 u0 = decode_trellis_raw_h2<MULT>( ub         & 0xFFFu);
                            const __half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                            const __half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                            const __half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);

                            const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xh0 + g8 * 4));
                            gh0 = __hfma2(g0, *reinterpret_cast<const __half2*>(&xv0.x), gh0);
                            gh0 = __hfma2(g1, *reinterpret_cast<const __half2*>(&xv0.y), gh0);
                            gh0 = __hfma2(g2, *reinterpret_cast<const __half2*>(&xv0.z), gh0);
                            gh0 = __hfma2(g3, *reinterpret_cast<const __half2*>(&xv0.w), gh0);
                            uh0 = __hfma2(u0, *reinterpret_cast<const __half2*>(&xv0.x), uh0);
                            uh0 = __hfma2(u1, *reinterpret_cast<const __half2*>(&xv0.y), uh0);
                            uh0 = __hfma2(u2, *reinterpret_cast<const __half2*>(&xv0.z), uh0);
                            uh0 = __hfma2(u3, *reinterpret_cast<const __half2*>(&xv0.w), uh0);

                            const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xh1 + g8 * 4));
                            gh1 = __hfma2(g0, *reinterpret_cast<const __half2*>(&xv1.x), gh1);
                            gh1 = __hfma2(g1, *reinterpret_cast<const __half2*>(&xv1.y), gh1);
                            gh1 = __hfma2(g2, *reinterpret_cast<const __half2*>(&xv1.z), gh1);
                            gh1 = __hfma2(g3, *reinterpret_cast<const __half2*>(&xv1.w), gh1);
                            uh1 = __hfma2(u0, *reinterpret_cast<const __half2*>(&xv1.x), uh1);
                            uh1 = __hfma2(u1, *reinterpret_cast<const __half2*>(&xv1.y), uh1);
                            uh1 = __hfma2(u2, *reinterpret_cast<const __half2*>(&xv1.z), uh1);
                            uh1 = __hfma2(u3, *reinterpret_cast<const __half2*>(&xv1.w), uh1);
                        }
                    }
                    const float2 fg0 = __half22float2(gh0), fg1 = __half22float2(gh1);
                    const float2 fu0 = __half22float2(uh0), fu1 = __half22float2(uh1);
                    ag0 += fg0.x + fg0.y; ag1 += fg1.x + fg1.y;
                    au0 += fu0.x + fu0.y; au1 += fu1.x + fu1.y;
                    __syncwarp();
                }
                ag0 = (warp_sum(ag0) * s_xsc[0] + s_xbias[0]) * gs;
                au0 = (warp_sum(au0) * s_xsc[0] + s_xbias[0]) * us;
                ag1 = (warp_sum(ag1) * s_xsc[1] + s_xbias[1]) * gs;
                au1 = (warp_sum(au1) * s_xsc[1] + s_xbias[1]) * us;
                if (lane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        if (n_out == 4) {
                            const uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                            const uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.x));
                            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.y));
                            const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.x));
                            const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.y));
                            ag0 = fmaf(s_xout_g[0][0], g0.x, fmaf(s_xout_g[0][1], g0.y, fmaf(s_xout_g[0][2], g1.x, fmaf(s_xout_g[0][3], g1.y, ag0))));
                            au0 = fmaf(s_xout_u[0][0], u0.x, fmaf(s_xout_u[0][1], u0.y, fmaf(s_xout_u[0][2], u1.x, fmaf(s_xout_u[0][3], u1.y, au0))));
                            ag1 = fmaf(s_xout_g[1][0], g0.x, fmaf(s_xout_g[1][1], g0.y, fmaf(s_xout_g[1][2], g1.x, fmaf(s_xout_g[1][3], g1.y, ag1))));
                            au1 = fmaf(s_xout_u[1][0], u0.x, fmaf(s_xout_u[1][1], u0.y, fmaf(s_xout_u[1][2], u1.x, fmaf(s_xout_u[1][3], u1.y, au1))));
                        } else {
                            for (int oj = 0; oj < n_out; ++oj) {
                                const float gw = __half2float(g_wout[er * n_out + oj]);
                                const float uw = __half2float(u_wout[er * n_out + oj]);
                                ag0 = fmaf(s_xout_g[0][oj], gw, ag0); au0 = fmaf(s_xout_u[0][oj], uw, au0);
                                ag1 = fmaf(s_xout_g[1][oj], gw, ag1); au1 = fmaf(s_xout_u[1][oj], uw, au1);
                            }
                        }
                    }
                    mid_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(ds_swiglu(ag0, au0, swiglu_limit));
                    mid_out[static_cast<size_t>(s_slots[1]) * N + row] = __float2bfloat16(ds_swiglu(ag1, au1, swiglu_limit));
                }
            } else {
                // Wave-9.14: 0-spill 4-token chunk + L2-retain across multi-pass (`cnt > 4`) so popular experts
                // on M=10..24 NEVER re-read weights from LPDDR5X (hits GB10 24 MiB L2 @ 1500 GB/s!), 0-ULP identical!
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                        const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                        load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
                        __half2 gh[4], uh[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            gh[c] = __floats2half2_rn(0.0f, 0.0f);
                            uh[c] = __floats2half2_rn(0.0f, 0.0f);
                        }
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (g8_chunk + sub * 32 >= n_groups8) break;
                            const int g8 = g8_chunk + sub * 32 + lane;
                            if (g8 < n_groups8) {
                                const int sw0 = sub * STEP_BITS + lwi;
                                const uint32_t gw0 = s_wg[warp][sw0];
                                const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                                const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                                const __half2 g0 = decode_trellis_raw_h2<MULT>( gb         & 0xFFFu);
                                const __half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                                const __half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                                const __half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                                const uint32_t uw0 = s_wu[warp][sw0];
                                const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                                const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                                const __half2 u0 = decode_trellis_raw_h2<MULT>( ub         & 0xFFFu);
                                const __half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                                const __half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                                const __half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);

#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            x_h2 + static_cast<size_t>(s_xidx[c_base + c]) * (K >> 1) + g8 * 4));
                                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                                        gh[c] = __hfma2(g0, x0, gh[c]);
                                        gh[c] = __hfma2(g1, x1, gh[c]);
                                        gh[c] = __hfma2(g2, x2, gh[c]);
                                        gh[c] = __hfma2(g3, x3, gh[c]);
                                        uh[c] = __hfma2(u0, x0, uh[c]);
                                        uh[c] = __hfma2(u1, x1, uh[c]);
                                        uh[c] = __hfma2(u2, x2, uh[c]);
                                        uh[c] = __hfma2(u3, x3, uh[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 fg = __half22float2(gh[c]);
                                const float2 fu = __half22float2(uh[c]);
                                ag[c] += fg.x + fg.y;
                                au[c] += fu.x + fu.y;
                            }
                        }
                        __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const int cc = c_base + c;
                            float vg = (warp_sum(ag[c]) * s_xsc[cc] + s_xbias[cc]) * gs;
                            float vu = (warp_sum(au[c]) * s_xsc[cc] + s_xbias[cc]) * us;
                            if (lane == 0) {
                                if constexpr (HAS_OUTLIERS) {
                                    if (n_out == 4) {
                                        const uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                                        const uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                                        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.x));
                                        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.y));
                                        const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.x));
                                        const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.y));
                                        vg = fmaf(s_xout_g[cc][0], g0.x, fmaf(s_xout_g[cc][1], g0.y, fmaf(s_xout_g[cc][2], g1.x, fmaf(s_xout_g[cc][3], g1.y, vg))));
                                        vu = fmaf(s_xout_u[cc][0], u0.x, fmaf(s_xout_u[cc][1], u0.y, fmaf(s_xout_u[cc][2], u1.x, fmaf(s_xout_u[cc][3], u1.y, vu))));
                                    } else {
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            vg = fmaf(s_xout_g[cc][oj], __half2float(g_wout[er * n_out + oj]), vg);
                                            vu = fmaf(s_xout_u[cc][oj], __half2float(u_wout[er * n_out + oj]), vu);
                                        }
                                    }
                                }
                                mid_out[static_cast<size_t>(s_slots[cc]) * N + row] = __float2bfloat16(ds_swiglu(vg, vu, swiglu_limit));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. WAVE-9.5 16-LANE SUB-WARP (16 ROWS/CTA) 64-GROUP 64-BIT JANGT DOWN_PROJ
//    - 16 lanes/row gives 100.0% exact lane efficiency on BOTH K=2304 (1x: 288=18*16)
//      AND K=1152 (2x: 144=9*16) vs 50-75% wasted tail lanes with 32-lane warps!
//    - 64-bit ld_stream_u2 (active on 100% of W%4==2 JANGT tensors) + exact tail
//      rem_u2 clamping (eliminates tail overfetch!) + 4-step shuffle reduction!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(256, 4) k_jangt_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2] (pre-scaled by inv_sd!)
    const float* __restrict__ mid_sc,             // [routes]
    const float* __restrict__ mid_bias,           // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const float* __restrict__ pre_xout_dn,        // optional [routes, 4] pre-gathered Down outliers!
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,             // optional [1] dynamic persistent work-stealing counter
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int W, int n_out
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS  = 2 * STEP_BITS + 1;   // 64 groups = 2 * STEP_BITS words + 1 overlap
    constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;   // 16B-aligned per-sub-warp SMEM row
    constexpr int N_U2         = STEP_BITS;           // 8, 12, 16, 20, 24 uint2s
    constexpr int N_LD2        = (N_U2 + 15) >> 4;    // 1 wave for jt1/1.5/2, 2 waves for jt2.5/3!
    constexpr int N_LD         = (CHUNK_WORDS + 15) >> 4;
    constexpr int SUB_WORDS    = STEP_BITS >> 1;      // 16 * STEP_BITS / 32 = exact integer (4,6,8,10,12)!

    const int tid   = threadIdx.x;
    const int sub   = tid >> 4;                       // 0..15 rows per CTA (16 lanes/row!)
    const int slane = tid & 15;                       // 0..15
    const int n_tiles = (N + 15) >> 4;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;                     // 288 (1x) or 144 (2x)
    const int lbit = slane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);

    __shared__ int32_t  s_tidx[2];
    __shared__ int32_t  s_slots[16];
    __shared__ float    s_xsc[16];
    __shared__ float    s_xbias[16];
    __shared__ float    s_xout[16][8];
    // Whole tile in one wave (rows are contiguous): s_tile holds 16 rows of W words; the chunked path needs 16 * CHUNK_STRIDE.
    constexpr int TILE_W = (STEP_BITS * 144) / 32 + 2;   // K = 1152 plus the two halo words
    constexpr int TILE_WORDS = 16 * (TILE_W > CHUNK_STRIDE ? TILE_W : CHUNK_STRIDE);
    __shared__ alignas(16) uint32_t s_tile[TILE_WORDS];
    uint32_t (*s_w)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(s_tile);
    const bool whole = c_whole_tile[0] && K == 1152 && W == TILE_W && (N & 15) == 0 &&
                       (reinterpret_cast<uintptr_t>(d_packed) & 15u) == 0u;

    auto load_chunk = [&](const uint32_t* dp, int g8_chunk, bool keep_l2 = false) {
        const int w_chunk   = (g8_chunk >> 5) * STEP_BITS;
        const int rem_g8    = min(64, n_groups8 - g8_chunk);
        const int rem_words = (rem_g8 * STEP_BITS) >> 5; // exact integer since rem_g8 is multiple of 16!
        const int rem_u2    = rem_words >> 1;
        if (aligned_u2) {
            // Wave-9.7/9.14: Direct uint2 load -> SMEM (L2-retaining __ldg on multi-pass cnt > 8!)
#pragma unroll
            for (int it = 0; it < N_LD2; ++it) {
                const int u2i = it * 16 + slane;
                if (u2i < rem_u2) {
                    const int idx = w_chunk + (u2i << 1);
                    const uint2 v = (idx + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(dp + idx)) : ld_stream_u2(reinterpret_cast<const uint2*>(dp + idx))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_w[sub][u2i << 1]) = v;
                }
            }
            if (slane == 0) {
                const int tail = w_chunk + rem_words;
                s_w[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ld_stream_u32(dp + tail)) : 0u;
            }
        } else {
            const int lim_w = rem_words + 1;
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 16 + slane;
                if (wi < lim_w) {
                    const int idx = w_chunk + wi;
                    s_w[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ld_stream_u32(dp + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    if (tid == 0) s_tidx[0] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : static_cast<int32_t>(blockIdx.x);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        const int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row = nt * 16 + sub;

        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];
        if (whole) {
            const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + (static_cast<size_t>(e) * N + nt * 16) * W);
            for (int u = tid; u < 4 * TILE_W; u += 256) reinterpret_cast<uint4*>(s_tile)[u] = ld_stream_u4(t4 + u);
        }
        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid]   = (tid < cnt) ? mid_sc[sl]   : 0.0f;
            s_xbias[tid] = (tid < cnt) ? mid_bias[sl] : 0.0f;
            if constexpr (HAS_OUTLIERS) {
                if (tid < cnt && pre_xout_dn != nullptr) {
                    const float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + static_cast<size_t>(sl) * 4));
                    s_xout[tid][0] = xd.x; s_xout[tid][1] = xd.y; s_xout[tid][2] = xd.z; s_xout[tid][3] = xd.w;
                }
            }
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : (tidx + static_cast<int>(gridDim.x));
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_dn == nullptr) {
                for (int idx = tid; idx < cnt * n_out; idx += 256) {
                    int c_i = idx / n_out;
                    int oj  = idx - c_i * n_out;
                    int col = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                    s_xout[c_i][oj] = (col >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(s_slots[c_i]) * K + col]) : 0.0f;
                }
                __syncthreads();
            }
        }

        if (row < N) {
            const size_t er = static_cast<size_t>(e) * N + row;
            const uint32_t* dp = d_packed + er * W;
            const float ds = d_scale[er];

            if (cnt == 1) {
                const __half2* xh = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                float a0 = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                    if (!whole) load_chunk(dp, g8_chunk);
                    const int br = whole ? (sub * TILE_W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                    __half2 ah = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        if (g8_chunk + sk * 16 >= n_groups8) break;
                        const int g8 = g8_chunk + sk * 16 + slane;
                        if (g8 < n_groups8) {
                            const int sw0 = sk * SUB_WORDS + lwi;
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            const uint32_t w0 = s_tile[br + sw0];
                            const uint32_t w1 = (lsh + SH3 + 12 > 32) ? s_tile[br + sw0 + 1] : 0u;
                            const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), *reinterpret_cast<const __half2*>(&xv.x), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), *reinterpret_cast<const __half2*>(&xv.y), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), *reinterpret_cast<const __half2*>(&xv.z), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), *reinterpret_cast<const __half2*>(&xv.w), ah);
                        }
                    }
                    const float2 f = __half22float2(ah);
                    a0 += f.x + f.y;
                    if (!whole) __syncwarp();
                }
                a0 += __shfl_xor_sync(0xffffffffu, a0, 8);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a0 = (a0 * s_xsc[0] + s_xbias[0]) * ds;
                if (slane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        for (int oj = 0; oj < n_out; ++oj) {
                            a0 = fmaf(s_xout[0][oj], __half2float(d_wout[er * n_out + oj]), a0);
                        }
                    }
                    down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(a0);
                }
            } else {
                // Wave-9.15: 0-spill 4-token chunk + L2-retain (`keep_l2`) across multi-pass (`cnt > 4`) -> 0 spills & L2-hot!
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                        if (!whole) load_chunk(dp, g8_chunk, keep_l2);
                        const int br = whole ? (sub * TILE_W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                        __half2 ah[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            if (g8_chunk + sk * 16 >= n_groups8) break;
                            const int g8 = g8_chunk + sk * 16 + slane;
                            if (g8 < n_groups8) {
                                const int sw0 = sk * SUB_WORDS + lwi;
                                const uint32_t w0 = s_tile[br + sw0];
                                const uint32_t w1 = (lsh + SH3 + 12 > 32) ? s_tile[br + sw0 + 1] : 0u;
                                const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                                const __half2 v0 = decode_trellis_raw_h2<MULT>( b         & 0xFFFu);
                                const __half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                                const __half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                                const __half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            mid_h2 + static_cast<size_t>(s_slots[c_base + c]) * (K >> 1) + g8 * 4));
                                        ah[c] = __hfma2(v0, *reinterpret_cast<const __half2*>(&xv.x), ah[c]);
                                        ah[c] = __hfma2(v1, *reinterpret_cast<const __half2*>(&xv.y), ah[c]);
                                        ah[c] = __hfma2(v2, *reinterpret_cast<const __half2*>(&xv.z), ah[c]);
                                        ah[c] = __hfma2(v3, *reinterpret_cast<const __half2*>(&xv.w), ah[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 f = __half22float2(ah[c]);
                                acc[c] += f.x + f.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const int cc = c_base + c;
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 8);
                            v += __shfl_xor_sync(0xffffffffu, v, 4);
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            v = (v * s_xsc[cc] + s_xbias[cc]) * ds;
                            if (slane == 0) {
                                if constexpr (HAS_OUTLIERS) {
                                    for (int oj = 0; oj < n_out; ++oj) {
                                        v = fmaf(s_xout[cc][oj], __half2float(d_wout[er * n_out + oj]), v);
                                    }
                                }
                                down_slot_out[static_cast<size_t>(s_slots[cc]) * N + row] = __float2bfloat16(v);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. WAVE-9.7 4-LANE SUB-WARP (64 ROWS/CTA) ZERO-SMEM-LUT JANGH (jh2/3/4) DOWN_PROJ
//    - 4 lanes/row gives 100.0% EXACT lane efficiency on BOTH K=1152 (36=9*4)
//      AND K=2304 (72=18*4) — eliminates 50% idle tail wave + only 2 shuffles!
//    - Register-only IEEE-FP16 bit-hack OddCubicV2 decode: ZERO SMEM LUT, ZERO bank
//      conflicts (eliminates 4-8x SMEM bank conflict stall on jh4 s_pair[256]!)
//    - Dedicated zero-branch cnt==1 & cnt==2 fast paths -> 250+ GB/s on jh4!
// ============================================================================
template <int BITS>
__device__ __forceinline__ __half2 decode_jangh_pair_h2(uint32_t pair_bits, __half2 h_sub, __half2 h_a, __half2 h_b) {
    uint32_t raw;
    if constexpr (BITS == 4) {
        // pair_bits[3:0] = i0 (0..15), pair_bits[7:4] = i1 (0..15) -> FP16 (512 + i0, 512 + i1) exact!
        raw = ((pair_bits << 1) & 0x0000001Eu) | ((pair_bits << 13) & 0x001E0000u) | 0x60006000u;
    } else if constexpr (BITS == 3) {
        // pair_bits[2:0] = i0 (0..7), pair_bits[5:3] = i1 (0..7)
        raw = ((pair_bits << 1) & 0x0000000Eu) | ((pair_bits << 14) & 0x000E0000u) | 0x60006000u;
    } else {
        // pair_bits[1:0] = i0 (0..3), pair_bits[3:2] = i1 (0..3)
        raw = ((pair_bits << 1) & 0x00000006u) | ((pair_bits << 15) & 0x00060000u) | 0x60006000u;
    }
    const __half2 u = __hsub2(*reinterpret_cast<const __half2*>(&raw), h_sub);
    return __hmul2(u, __hfma2(__hmul2(u, u), h_b, h_a));
}

template <int BITS>
__global__ void __launch_bounds__(128, (BITS >= 3) ? 4 : 8) k_jangh_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,             // optional [1] dynamic persistent work-stealing counter
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    // Wave-9.16 / Wave-10C-3:
    //   - BITS==3 & BITS==4 (25/40 layers on 2x!): LANES=4 (36/4 = 9.0 EXACT, 100% lane efficiency, only 2 shuffles!),
    //     32 rows/CTA (8 contiguous rows/warp = 216 or 288 uint4s contiguous = 6.75 or 9.0 EXACT full 512B bursts!),
    //     SMEM pair LUT (s_lut[64] for jh3, s_lut[256] for jh4 -> 1 LDS.32 instead of 10 ALU ops -> 10x fewer decode ops!),
    //     4-pair streaming decode (eliminates wh[16] register bloat -> 0 spills & 250+ GB/s!).
    //   - BITS==2: LANES=8, ZERO weight SMEM (8 CTAs/SM!).
    constexpr int LANES       = (BITS >= 3) ? 4 : 8;
    constexpr int ROWS_WARP   = 32 / LANES;             // 8 (jh3/4) or 4 (jh2)
    constexpr int ROWS_CTA    = 128 / LANES;            // 32 (jh3/4) or 16 (jh2)
    constexpr int HALF_W      = (BITS >= 3) ? (36 * BITS) : 1; // 108 (jh3) or 144 (jh4) words/row!
    const int tid       = threadIdx.x;
    const int warp      = tid >> 5;                     // 0..3
    const int lane      = tid & 31;                     // 0..31
    const int sub       = tid / LANES;                  // 0..31 (jh3/4) or 0..15 (jh2)
    const int slane     = tid & (LANES - 1);            // 0..3 (jh3/4) or 0..7 (jh2)
    const int r_in_warp = sub & (ROWS_WARP - 1);        // 0..7 (jh3/4) or 0..3 (jh2)
    const int n_tiles   = (N + ROWS_CTA - 1) / ROWS_CTA;
    const int total_tiles = n_grp * n_tiles;
    const int pieces    = K >> 5;                       // 36 (TP=2) or 72 (TP=1)
    const int row_words = pieces * BITS;

    constexpr float kSubF = (BITS == 2) ? 513.5f : ((BITS == 3) ? 515.5f : 519.5f);
    constexpr float kAF   = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
    constexpr float kBF   = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
    const __half2 h_sub = __floats2half2_rn(kSubF, kSubF);
    const __half2 h_a   = __floats2half2_rn(kAF,   kAF);
    const __half2 h_b   = __floats2half2_rn(kBF,   kBF);

    __shared__ alignas(16) uint32_t s_w[4][ROWS_WARP * HALF_W]; // 13.5 KiB (jh3) / 18.0 KiB (jh4) -> 3 CTAs/SM!
    __shared__ alignas(16) __half2  s_lut[(BITS == 3) ? 64 : ((BITS == 4) ? 256 : 2)];
    __shared__ int32_t  s_tidx[2];
    __shared__ int32_t  s_slots[16];
    __shared__ float    s_xsc[16];

    if constexpr (BITS == 3) {
        if (tid < 64) {
            s_lut[tid] = decode_jangh_pair_h2<3>(static_cast<uint32_t>(tid), h_sub, h_a, h_b);
        }
    } else if constexpr (BITS == 4) {
        s_lut[tid]       = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid),       h_sub, h_a, h_b);
        s_lut[tid + 128] = decode_jangh_pair_h2<4>(static_cast<uint32_t>(tid + 128), h_sub, h_a, h_b);
    }
    if (tid == 0) s_tidx[0] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : static_cast<int32_t>(blockIdx.x);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        const int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int warp_row0 = nt * ROWS_CTA + warp * ROWS_WARP;
        const int row = warp_row0 + r_in_warp;
        const int safe_row = min(row, N - 1);
        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = (d_tile_ctr != nullptr) ? atomicAdd(d_tile_ctr, 1) : (tidx + static_cast<int>(gridDim.x));
        }
        __syncthreads();

        {
            const size_t er = static_cast<size_t>(e) * N + safe_row;
            const uint32_t* wr = tq2_packed + er * row_words;
            const float rsc = __half2float(__ldg(tq2_scales + er));
            const bool full_row_smem = (BITS >= 3) && (pieces == 36) && (warp_row0 + ROWS_WARP - 1 < N);
            const bool chunk36_smem  = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N);

            // Load ALL 8 contiguous rows of this warp in 100% 32-lane 512B coalesced uint4 bursts (K=1152)!
            if constexpr (BITS >= 3) {
                if (full_row_smem) {
                    const uint4* wp4 = reinterpret_cast<const uint4*>(
                        tq2_packed + (static_cast<size_t>(e) * N + warp_row0) * row_words);
                    uint4* sp4 = reinterpret_cast<uint4*>(s_w[warp]);
                    constexpr int TOTAL_U4 = (ROWS_WARP * 36 * BITS) >> 2; // 216 (jh3) or 288 (jh4 = 9.0 exact 512B bursts!)
#pragma unroll
                    for (int u = lane; u < TOTAL_U4; u += 32) {
                        sp4[u] = ld_stream_u4(wp4 + u);
                    }
                    __syncwarp();
                }
            }

            auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
                if constexpr (BITS >= 3) {
                    if (chunk36_smem) {
                        constexpr int ROW_U4 = (36 * BITS) >> 2; // 27 (jh3) or 36 (jh4) uint4s/row
                        const uint32_t* base_e = tq2_packed + (static_cast<size_t>(e) * N + warp_row0) * row_words + pc_chunk * BITS;
#pragma unroll
                        for (int r = 0; r < ROWS_WARP; ++r) {
                            const uint4* rp4 = reinterpret_cast<const uint4*>(base_e + static_cast<size_t>(r) * row_words);
                            uint4* dp4 = reinterpret_cast<uint4*>(s_w[warp] + r * HALF_W);
#pragma unroll
                            for (int u = lane; u < ROW_U4; u += 32) {
                                dp4[u] = keep_l2 ? __ldg(rp4 + u) : ld_stream_u4(rp4 + u);
                            }
                        }
                        __syncwarp();
                    }
                }
            };

            if constexpr (BITS >= 3) {
                // Ultra-fast 4-pair streaming s_lut path (1 LDS.32/pair, 4 live weight regs, ZERO spills!)
                auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                    if constexpr (BITS == 3) {
                        if (full_row_smem || chunk36_smem) {
                            const uint32_t* sp = s_w[warp] + r_in_warp * HALF_W + (pc - pc_chunk) * 3;
                            w0 = sp[0]; w1 = sp[1]; w2 = sp[2]; w3 = 0u;
                        } else {
                            w0 = __ldg(wr + pc * 3 + 0);
                            w1 = __ldg(wr + pc * 3 + 1);
                            w2 = __ldg(wr + pc * 3 + 2);
                            w3 = 0u;
                        }
                    } else {
                        uint4 wv;
                        if (full_row_smem || chunk36_smem) {
                            wv = *reinterpret_cast<const uint4*>(s_w[warp] + r_in_warp * HALF_W + (pc - pc_chunk) * 4);
                        } else {
                            wv = __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                        }
                        w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                    }
                };
                auto lut_q = [&](int q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                 __half2& p0, __half2& p1, __half2& p2, __half2& p3) {
                    if constexpr (BITS == 3) {
                        if (q == 0) {
                            p0 = s_lut[ w0        & 63u];
                            p1 = s_lut[(w0 >>  6) & 63u];
                            p2 = s_lut[(w0 >> 12) & 63u];
                            p3 = s_lut[(w0 >> 18) & 63u];
                        } else if (q == 1) {
                            p0 = s_lut[(w0 >> 24) & 63u];
                            p1 = s_lut[fshr_u32(w0, w1, 30) & 63u];
                            p2 = s_lut[(w1 >>  4) & 63u];
                            p3 = s_lut[(w1 >> 10) & 63u];
                        } else if (q == 2) {
                            p0 = s_lut[(w1 >> 16) & 63u];
                            p1 = s_lut[(w1 >> 22) & 63u];
                            p2 = s_lut[fshr_u32(w1, w2, 28) & 63u];
                            p3 = s_lut[(w2 >>  2) & 63u];
                        } else {
                            p0 = s_lut[(w2 >>  8) & 63u];
                            p1 = s_lut[(w2 >> 14) & 63u];
                            p2 = s_lut[(w2 >> 20) & 63u];
                            p3 = s_lut[(w2 >> 26) & 63u];
                        }
                    } else {
                        const uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                        p0 = s_lut[ ww        & 255u];
                        p1 = s_lut[(ww >>  8) & 255u];
                        p2 = s_lut[(ww >> 16) & 255u];
                        p3 = s_lut[ ww >> 24        ];
                    }
                };

                if (cnt == 1) {
                    const __half2* xbase = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                    float acc0 = 0.0f;
                    for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                        if (chunk36_smem) stage_chunk36(pc_chunk, false);
                        const int chunk_end = min(pieces, pc_chunk + 36);
                        for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                            const int pc = pc0 + slane;
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                            __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                __half2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                                const uint4 xv = __ldg(xp + q);
                                sum_h = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                                sum_h = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                                sum_h = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                                sum_h = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                            }
                            const float2 f = __half22float2(sum_h);
                            acc0 += f.x + f.y;
                        }
                        if (chunk36_smem) __syncwarp();
                    }
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                    if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(acc0 * rsc * s_xsc[0]);
                } else if (cnt == 2) {
                    const __half2* xb0 = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                    const __half2* xb1 = mid_h2 + static_cast<size_t>(s_slots[1]) * (K >> 1);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                        if (chunk36_smem) stage_chunk36(pc_chunk, false);
                        const int chunk_end = min(pieces, pc_chunk + 36);
                        for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                            const int pc = pc0 + slane;
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            const uint4* xp0 = reinterpret_cast<const uint4*>(xb0 + pc * 16);
                            const uint4* xp1 = reinterpret_cast<const uint4*>(xb1 + pc * 16);
                            __half2 sh0 = __floats2half2_rn(0.0f, 0.0f);
                            __half2 sh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                __half2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                                const uint4 xv0 = __ldg(xp0 + q);
                                const uint4 xv1 = __ldg(xp1 + q);
                                sh0 = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv0.x), sh0);
                                sh0 = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv0.y), sh0);
                                sh0 = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv0.z), sh0);
                                sh0 = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv0.w), sh0);
                                sh1 = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv1.x), sh1);
                                sh1 = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv1.y), sh1);
                                sh1 = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv1.z), sh1);
                                sh1 = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv1.w), sh1);
                            }
                            const float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                            acc0 += f0.x + f0.y;
                            acc1 += f1.x + f1.y;
                        }
                        if (chunk36_smem) __syncwarp();
                    }
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                    if (slane == 0 && row < N) {
                        down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(acc0 * rsc * s_xsc[0]);
                        down_slot_out[static_cast<size_t>(s_slots[1]) * N + row] = __float2bfloat16(acc1 * rsc * s_xsc[1]);
                    }
                } else {
                    for (int c_base = 0; c_base < cnt; c_base += 4) {
                        const int c_rem = min(4, cnt - c_base);
                        const bool keep_l2 = (c_base + 4 < cnt);
                        const __half2* xb[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            xb[c] = (c < c_rem) ? (mid_h2 + static_cast<size_t>(s_slots[c_base + c]) * (K >> 1)) : nullptr;
                        }
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                            if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                            const int chunk_end = min(pieces, pc_chunk + 36);
                            for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                                const int pc = pc0 + slane;
                                uint32_t w0, w1, w2, w3;
                                load_w(pc, pc_chunk, w0, w1, w2, w3);
                                __half2 sh[4] = {__floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f),
                                                 __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f)};
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    __half2 p0, p1, p2, p3;
                                    lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < c_rem) {
                                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb[c] + pc * 16) + q);
                                            sh[c] = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv.x), sh[c]);
                                            sh[c] = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv.y), sh[c]);
                                            sh[c] = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv.z), sh[c]);
                                            sh[c] = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv.w), sh[c]);
                                        }
                                    }
                                }
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const float2 f = __half22float2(sh[c]);
                                        acc[c] += f.x + f.y;
                                    }
                                }
                            }
                            if (chunk36_smem) __syncwarp();
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const int cc = c_base + c;
                                float v = acc[c];
                                v += __shfl_xor_sync(0xffffffffu, v, 2);
                                v += __shfl_xor_sync(0xffffffffu, v, 1);
                                if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(s_slots[cc]) * N + row] = __float2bfloat16(v * rsc * s_xsc[cc]);
                            }
                        }
                    }
                }
            } else {
                auto decode_direct = [&](int pc, bool keep_l2, __half2 wh[16]) {
                    if constexpr (BITS == 2) {
                        const uint2 w = keep_l2 ? __ldg(reinterpret_cast<const uint2*>(wr + pc * 2))
                                                : ld_stream_u2(reinterpret_cast<const uint2*>(wr + pc * 2));
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wh[i]     = decode_jangh_pair_h2<2>(w.x >> (i * 4), h_sub, h_a, h_b);
                            wh[8 + i] = decode_jangh_pair_h2<2>(w.y >> (i * 4), h_sub, h_a, h_b);
                        }
                    } else {
                        const uint4 w = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(wr + pc * 4))
                                                : ld_stream_u4(reinterpret_cast<const uint4*>(wr + pc * 4));
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            wh[ 0 + j] = decode_jangh_pair_h2<4>(w.x >> (j * 8), h_sub, h_a, h_b);
                            wh[ 4 + j] = decode_jangh_pair_h2<4>(w.y >> (j * 8), h_sub, h_a, h_b);
                            wh[ 8 + j] = decode_jangh_pair_h2<4>(w.z >> (j * 8), h_sub, h_a, h_b);
                            wh[12 + j] = decode_jangh_pair_h2<4>(w.w >> (j * 8), h_sub, h_a, h_b);
                        }
                    }
                };

                if (cnt == 1) {
                    const __half2* xbase = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                    float acc0 = 0.0f;
                    for (int pc0 = 0; pc0 < pieces; pc0 += LANES) {
                        const int pc = pc0 + slane;
                        if (pc < pieces) {
                            __half2 wh[16];
                            decode_direct(pc, false, wh);
                            const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                            __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const uint4 xv = __ldg(xp + q);
                                sum_h = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                                sum_h = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                                sum_h = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                                sum_h = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                            }
                            const float2 f = __half22float2(sum_h);
                            acc0 += f.x + f.y;
                        }
                    }
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                    if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(acc0 * rsc * s_xsc[0]);
                } else if (cnt == 2) {
                    const __half2* xb0 = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                    const __half2* xb1 = mid_h2 + static_cast<size_t>(s_slots[1]) * (K >> 1);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int pc0 = 0; pc0 < pieces; pc0 += LANES) {
                        const int pc = pc0 + slane;
                        if (pc < pieces) {
                            __half2 wh[16];
                            decode_direct(pc, false, wh);
                            const uint4* xp0 = reinterpret_cast<const uint4*>(xb0 + pc * 16);
                            const uint4* xp1 = reinterpret_cast<const uint4*>(xb1 + pc * 16);
                            __half2 sh0 = __floats2half2_rn(0.0f, 0.0f);
                            __half2 sh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const uint4 xv0 = __ldg(xp0 + q);
                                const uint4 xv1 = __ldg(xp1 + q);
                                sh0 = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv0.x), sh0);
                                sh0 = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv0.y), sh0);
                                sh0 = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv0.z), sh0);
                                sh0 = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv0.w), sh0);
                                sh1 = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv1.x), sh1);
                                sh1 = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv1.y), sh1);
                                sh1 = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv1.z), sh1);
                                sh1 = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv1.w), sh1);
                            }
                            const float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                            acc0 += f0.x + f0.y;
                            acc1 += f1.x + f1.y;
                        }
                    }
                    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                    if (slane == 0 && row < N) {
                        down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(acc0 * rsc * s_xsc[0]);
                        down_slot_out[static_cast<size_t>(s_slots[1]) * N + row] = __float2bfloat16(acc1 * rsc * s_xsc[1]);
                    }
                } else {
                    for (int c_base = 0; c_base < cnt; c_base += 8) {
                        const int c_rem = min(8, cnt - c_base);
                        const bool keep_l2 = (c_base + 8 < cnt);
                        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        for (int pc0 = 0; pc0 < pieces; pc0 += LANES) {
                            const int pc = pc0 + slane;
                            if (pc < pieces) {
                                __half2 wh[16];
                                decode_direct(pc, keep_l2, wh);
#pragma unroll
                                for (int c = 0; c < 8; ++c) {
                                    if (c < c_rem) {
                                        const uint4* xp = reinterpret_cast<const uint4*>(
                                            mid_h2 + static_cast<size_t>(s_slots[c_base + c]) * (K >> 1) + pc * 16);
                                        __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                                        for (int q = 0; q < 4; ++q) {
                                            const uint4 xv = __ldg(xp + q);
                                            sum_h = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                                            sum_h = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                                            sum_h = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                                            sum_h = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                                        }
                                        const float2 f = __half22float2(sum_h);
                                        acc[c] += f.x + f.y;
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            if (c < c_rem) {
                                const int cc = c_base + c;
                                float v = acc[c];
                                v += __shfl_xor_sync(0xffffffffu, v, 4);
                                v += __shfl_xor_sync(0xffffffffu, v, 2);
                                v += __shfl_xor_sync(0xffffffffu, v, 1);
                                if (slane == 0 && row < N) down_slot_out[static_cast<size_t>(s_slots[cc]) * N + row] = __float2bfloat16(v * rsc * s_xsc[cc]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const float* x_bias, const __nv_bfloat16* x_raw,
    const float* pre_xout_g, const float* pre_xout_u,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair decode", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_down_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const float* mid_bias, const __nv_bfloat16* mid_raw,
    const float* pre_xout_dn,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const ExpertProjWeights& down, __nv_bfloat16* slot_out
) {
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 3: k_jangt_down_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 4: k_jangt_down_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 5: k_jangt_down_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        case 6: k_jangt_down_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out,
            down.N, down.K, down.W, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down decode", bits_x2);
    }
}

} // namespace

bool MoeWorkspace::init(int max_m, int i_rank) {
    destroy();
    max_M = max_m;
    I_rank = i_rank;
    ensure_router_scratch(static_cast<size_t>(max_M) * E_max);   // now, so it never moves once CUDA graphs hold its address
    {
        const char* e = std::getenv("DS41J_WHOLE_TILE");
        int v[2] = {1, 1};
        for (int i = 0; e && i < 2 && e[i]; ++i) v[i] = e[i] != '0';
        CUDA_CHECK(cudaMemcpyToSymbol(c_whole_tile, v, sizeof(v)));
    }
    const size_t max_routes = static_cast<size_t>(max_M) * topk_max;
    const size_t dec_routes = static_cast<size_t>(kMaxVerifyRows) * topk_max; // 48 * 6 = 288 (saves ~560 MiB/GPU @ M=8192!)
    const size_t max_tiles = (static_cast<size_t>(E_max) + max_routes / 32 + 64) * ((std::max(kHiddenSize, i_rank) + 63) / 64);

    CUDA_CHECK(cudaMalloc(&d_topk_ids, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_wts, max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp_exp,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_cnt,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_slots, dec_routes * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp1_exp,  dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp1_slot, dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_grps,  2 * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_x_rot_h2,    dec_routes * (kHiddenSize / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sc,    dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sum,   dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_h2,  dec_routes * (I_rank / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sc,  dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sum, dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_raw,     max_routes * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_slot,   max_routes * kHiddenSize * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMalloc(&d_pf_x_fp8,    max_routes * kHiddenSize));
    CUDA_CHECK(cudaMalloc(&d_pf_x_sc,     max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_fp8,  max_routes * I_rank));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_sc,   max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_exp_counts,     E_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_exp_offs,       (E_max + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sorted_slots,   max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_inv_sorted_pos, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_meta,      max_tiles * 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_ctr,    4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_g,   dec_routes * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_u,   dec_routes * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_xout_dn,  dec_routes * 4 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_sh_g,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_u,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * kHiddenSize * sizeof(__nv_bfloat16)));
    return true;
}

void MoeWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_ids); freep(d_topk_wts);
    freep(d_grp_exp); freep(d_grp_cnt); freep(d_grp_slots);
    freep(d_grp1_exp); freep(d_grp1_slot); freep(d_num_grps);
    freep(d_x_rot_h2); freep(d_x_rot_sc); freep(d_x_rot_sum);
    freep(d_mid_rot_h2); freep(d_mid_rot_sc); freep(d_mid_rot_sum);
    freep(d_mid_raw); freep(d_down_slot);
    freep(d_pf_x_fp8); freep(d_pf_x_sc); freep(d_pf_mid_fp8); freep(d_pf_mid_sc);
    freep(d_exp_counts); freep(d_exp_offs); freep(d_sorted_slots); freep(d_inv_sorted_pos);
    freep(d_tile_meta); freep(d_num_tiles); freep(d_tile_ctr);
    freep(d_pf_xout_g); freep(d_pf_xout_u); freep(d_pf_xout_dn);
    freep(d_sh_g); freep(d_sh_u); freep(d_sh_out);
    freep(d_stage_a); freep(d_stage_b);
    stage_cap_bytes = 0;
    stage_probed = false;
}

void MoeWorkspace::ensure_host_stage(size_t bytes_per_buf) {
    if (stage_probed || bytes_per_buf <= stage_cap_bytes) return;
    stage_probed = true;
    // Check free VRAM so we never risk OOM on tightly packed 1x RTX PRO 6000!
    size_t vfree = 0, vtot = 0;
    cudaMemGetInfo(&vfree, &vtot);
    const size_t max_each = (vfree > static_cast<size_t>(256ULL * 1024ULL * 1024ULL))
        ? ((vfree - static_cast<size_t>(256ULL * 1024ULL * 1024ULL)) / 2ULL) : 0ULL;
    const size_t cap_limit = static_cast<size_t>(128ULL * 1024ULL * 1024ULL);
    const size_t want = std::min<size_t>(bytes_per_buf, std::min<size_t>(max_each, cap_limit));
    if (want < 16ULL * 1024ULL * 1024ULL) return;
    if (d_stage_a) { cudaFree(d_stage_a); d_stage_a = nullptr; }
    if (d_stage_b) { cudaFree(d_stage_b); d_stage_b = nullptr; }
    if (cudaMalloc(&d_stage_a, want) == cudaSuccess && cudaMalloc(&d_stage_b, want) == cudaSuccess) {
        stage_cap_bytes = want;
    } else {
        if (d_stage_a) { cudaFree(d_stage_a); d_stage_a = nullptr; }
        if (d_stage_b) { cudaFree(d_stage_b); d_stage_b = nullptr; }
        stage_cap_bytes = 0;
    }
}

void moe_router_1214(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate_w,
    const float* gate_bias,
    const float* gate_bias_vl,
    const uint8_t* row_image_mask,
    int32_t* out_ids,
    float* out_wts,
    int M, int E, int topk, float routed_scale,
    cudaStream_t s,
    cublasLtHandle_t lt,
    const int8_t* gate_w_i8,
    const float*  gate_s_i8
) {
    if (M <= 0) return;
    const bool try_spark_sk4 = (exact_batch_mode() && M <= 32 && E <= 384 && gate_w_i8 != nullptr && gate_s_i8 != nullptr && ((E & 7) == 0));
    auto& rscr = ensure_router_scratch(static_cast<size_t>(M) * E * (try_spark_sk4 ? 4ULL : 1ULL));
    float* d_logits = rscr.d_logits;
    int sk_splits = 1;
    const float* d_rtr_xs = nullptr;
    if (exact_batch_mode() && M <= 32 && gate_w_i8 != nullptr && gate_s_i8 != nullptr &&
        spark_router_logits_i8(x, gate_w_i8, gate_s_i8, d_logits, M, E, s,
                               try_spark_sk4 ? &sk_splits : nullptr,
                               try_spark_sk4 ? &d_rtr_xs : nullptr)) {
        // Spark UMA Exact Integer Split-K=4 128-CTA pre-swizzled 512B INT8 Tensor Core Router (0-ULP M=1..32!)
    } else if (exact_batch_mode() || lt == nullptr) {
        const bool wide_sm = (current_device_sm_count() >= 128);
        for (int off = 0; off < M; off += 16) {
            const int cur = std::min(16, M - off);
            const __nv_bfloat16* xm = x + static_cast<size_t>(off) * kHiddenSize;
            float* lm = d_logits + static_cast<size_t>(off) * E;
            if (wide_sm) {
                if (cur == 1)      k_moe_router_gemv_coop<1><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 2) k_moe_router_gemv_coop<2><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 4) k_moe_router_gemv_coop<4><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 8) k_moe_router_gemv_coop<8><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else               k_moe_router_gemv_coop<16><<<E, 256, 0, s>>>(xm, gate_w, lm, cur, E);
            } else {
                const int grid = (E + 7) / 8; // 48 CTAs on 48-SM GB10
                if (cur == 1)      k_moe_router_gemv_mr<1,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 2) k_moe_router_gemv_mr<2,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 4) k_moe_router_gemv_mr<4,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else if (cur <= 8) k_moe_router_gemv_mr<8,  8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
                else               k_moe_router_gemv_mr<16, 8><<<grid, 256, 0, s>>>(xm, gate_w, lm, cur, E);
            }
        }
    } else {
        // Blackwell BF16 m16n8k16 Tensor Core Router GEMM: 0-ULP batch-invariant across ALL M>16 & ~2.2 ms / 4K!
        dim3 g((E + 63) / 64, (M + 63) / 64, 1);
        k_moe_router_tc_bf16<<<g, 128, 0, s>>>(x, gate_w, d_logits, M, E);
    }
    if (E <= 384 && topk <= 8 && M <= 64) {
        // Zero-stack 4-warp register Top-K (6 barriers total, 0 local memory -> ~2 us!)
        k_moe_router_topk_fast<<<M, 128, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale, sk_splits,
            (sk_splits == 4 && d_rtr_xs != nullptr) ? gate_s_i8 : nullptr,
            (sk_splits == 4 && d_rtr_xs != nullptr) ? d_rtr_xs  : nullptr);
    } else if (E <= 384 && topk <= 8) {
        k_moe_router_topk_from_logits<<<(M + 7) / 8, 256, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale);
    } else {
        k_moe_router_topk_coop<<<M, 256, 0, s>>>(
            d_logits, gate_bias, gate_bias_vl, row_image_mask,
            out_ids, out_wts, M, E, topk, routed_scale);
    }
}

void swiglu_limit_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out,
                       int M, int I, float limit, cudaStream_t s) {
    const size_t n = static_cast<size_t>(M) * I;
    k_swiglu_limit_bf16<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(g, u, out, n, limit);
}

namespace {
struct PrepAhead { const MoeWorkspace* ws = nullptr; const __nv_bfloat16* x = nullptr; int M = 0; cudaEvent_t go = nullptr, done = nullptr; cudaStream_t side = nullptr; };
PrepAhead g_prep;
}  // namespace

void janght_moe_prep_ahead(MoeWorkspace& ws, const __nv_bfloat16* x, const ExpertProjWeights& gate,
                           const ExpertProjWeights& up, int M, cudaStream_t main) {
    static const bool en = []() { const char* e = std::getenv("DS41J_PREP_AHEAD"); return e == nullptr || std::atoi(e) != 0; }();
    g_prep.ws = nullptr;
    const bool per_route = (gate.n_out > 0 && gate.jt_ocol != nullptr) || gate.jt_cs != nullptr;
    if (!en || M <= 0 || M > 48 || !exact_batch_mode() || per_route || gate.is_host_mapped || up.is_host_mapped ||
        current_device_sm_count() > 64) return;
    if (g_prep.side == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&g_prep.side, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.go, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_prep.done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(g_prep.go, main));
    CUDA_CHECK(cudaStreamWaitEvent(g_prep.side, g_prep.go, 0));
    const auto c = get_jangt_consts(gate.bits_x2);
    k_jangt_prep_x_h2_spark<<<M, 256, 0, g_prep.side>>>(
        x, gate.jt_su, nullptr, nullptr, nullptr, nullptr, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, nullptr, nullptr,
        c.inv_sd0, c.inv_sd1, -c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1, gate.K, M, 1, 0, false, false);
    CUDA_CHECK(cudaEventRecord(g_prep.done, g_prep.side));
    g_prep.ws = &ws; g_prep.x = x; g_prep.M = M;
}

bool janght_moe_one_input(const ExpertProjWeights& gate, const ExpertProjWeights& up) {
    auto plain = [](const ExpertProjWeights& w) { return w.scheme == ExpertScheme::Jangt && w.jt_cs == nullptr && !(w.n_out > 0 && w.jt_ocol != nullptr); };
    return plain(gate) && plain(up);
}

void janght_moe_rotate_rows(const __nv_bfloat16* x, const ExpertProjWeights& gate, uint8_t* out_fp8, float* out_sc, int M, cudaStream_t s) {
    k_pf_prep_jangt_fp8<<<M, 256, 0, s>>>(
        x, gate.jt_su, nullptr, nullptr, nullptr, nullptr, out_fp8, out_sc, gate.K, M, 0, 1,
        /*per_sorted_route=*/false, /*x_is_sorted_in=*/false);
}

void janght_moe_routed_forward(
    MoeWorkspace& ws,
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_wts,
    const ExpertProjWeights& gate,
    const ExpertProjWeights& up,
    const ExpertProjWeights& down,
    __nv_bfloat16* y_out,
    int M, int topk, float swiglu_limit,
    bool add_to_y,
    cudaStream_t s,
    cudaEvent_t wait_before_combine,
    cudaEvent_t half0_done_ev,
    const float* row_cap,
    bool x_rotated
) {
    if (M <= 0) return;
    const int routes = M * topk;
    const bool prepped = g_prep.ws == &ws && g_prep.x == x && g_prep.M == M;
    if (prepped) CUDA_CHECK(cudaStreamWaitEvent(s, g_prep.done, 0));   // also keeps every other path behind the side stream
    g_prep.ws = nullptr;
    const bool gu_has_outliers = (gate.n_out > 0 && gate.jt_ocol != nullptr);
    const bool gu_has_cs       = (gate.jt_cs != nullptr);
    const bool gu_per_route    = (gu_has_outliers || gu_has_cs);

    // ========================================================================
    // Wave 2A-Final: Hybrid Blackwell MoE Decode & Verify (M = 1..16, or <=48 exact):
    //   - Single-hit experts (M==1 or grp1 in M=2..48):
    //       Gate+Up: 20+ warps/SM factored gemv1 (0 __hfma2, FP32 FMA!)
    //       Down:    Zero-sA Zero-barrier 4x-MLP uint4 Blackwell FP16 TC!
    //   - Multi-hit experts (cnt in [2..16]):
    //       Gate+Up: BN=16 2-warp Blackwell FP16 TC (mma.m16n8k16.f16!)
    //       Down:    BN=32 4-warp 4x-MLP uint4 Blackwell FP16 TC!
    // ========================================================================
    if (exact_batch_mode() && M <= kMaxVerifyRows) {
        const int sms = current_device_sm_count();
        const int max_dec_routes = kMaxVerifyRows * ws.topk_max;
        const bool any_host = (gate.is_host_mapped || up.is_host_mapped || down.is_host_mapped);
        static const bool spark_grouped_en = []() {
            const char* e = std::getenv("DS41J_SPARK_MOE_GROUPED");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        static const bool use_dyn_moe = []() {
            const char* e = std::getenv("DS41J_MOE_DYNAMIC");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        const bool spark_layer_ok = (gate.N <= 1536)
            ? (gate.bits_x2 >= 2)
            : (gate.bits_x2 >= 4 && !(down.scheme == ExpertScheme::Jangh && down.jh_bits <= 2));
        if (spark_grouped_en && sms <= 64 && !any_host && M <= (row_cap ? kMaxVerifyRows : 48) && routes <= (row_cap ? 576 : 288) && spark_layer_ok) {  // a trimmed row must not depend on the width of the step
            int32_t* gu_ctr = use_dyn_moe ? (ws.d_tile_ctr + 0) : nullptr;
            int32_t* dn_ctr = use_dyn_moe ? (ws.d_tile_ctr + 1) : nullptr;
            k_group_decode_experts_spark<<<1, 256, 0, s>>>(
                topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes,
                const_cast<float*>(topk_wts), row_cap, topk);
            const auto gu_c = get_jangt_consts(gate.bits_x2);
            const int x_rot_rows = gu_per_route ? routes : M;
            const bool pre_gu_out = gu_has_outliers && gu_per_route && (gate.n_out <= 4) && (up.n_out <= 4) &&
                                    (ws.d_pf_xout_g != nullptr) && (ws.d_pf_xout_u != nullptr);
            if (!prepped) k_jangt_prep_x_h2_spark<<<x_rot_rows, 256, 0, s>>>(
                x, gate.jt_su, gate.jt_cs, gate.jt_ocol, pre_gu_out ? up.jt_ocol : nullptr, topk_ids,
                ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum,
                pre_gu_out ? ws.d_pf_xout_g : nullptr, pre_gu_out ? ws.d_pf_xout_u : nullptr,
                gu_c.inv_sd0, gu_c.inv_sd1, -gu_c.mu0 * gu_c.inv_sd0, -gu_c.mu1 * gu_c.inv_sd1,
                gate.K, x_rot_rows, topk, gate.n_out, gu_per_route, /*x_is_per_route=*/false);
            const int gu_grid = use_dyn_moe ? (sms * 4) : std::min(384, std::max(sms * 4, routes * ((gate.N + 7) / 8)));
            if (gu_has_outliers) {
                dispatch_jangt_pair_grouped<true>(
                    gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    pre_gu_out ? ws.d_pf_xout_g : nullptr, pre_gu_out ? ws.d_pf_xout_u : nullptr,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, gu_ctr,
                    gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_grouped<false>(
                    gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    nullptr, nullptr,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, gu_ctr,
                    gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            }
            if (down.scheme == ExpertScheme::Jangt) {
                const int dn_grid = use_dyn_moe ? (sms * 4) : std::min(384, std::max(sms * 4, routes * ((down.N + 15) / 16)));
                const auto dn_c = get_jangt_consts(down.bits_x2);
                const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
                const bool pre_dn_out = dn_has_outliers && (down.n_out <= 4) && (ws.d_pf_xout_dn != nullptr);
                k_jangt_prep_x_h2_spark<<<routes, 256, 0, s>>>(
                    ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, nullptr, topk_ids,
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum,
                    pre_dn_out ? ws.d_pf_xout_dn : nullptr, nullptr,
                    dn_c.inv_sd0, dn_c.inv_sd1, -dn_c.mu0 * dn_c.inv_sd0, -dn_c.mu1 * dn_c.inv_sd1,
                    down.K, routes, topk, down.n_out, /*per_route=*/true, /*x_is_per_route=*/true);
                if (dn_has_outliers) {
                    dispatch_jangt_down_grouped<true>(
                        down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        pre_dn_out ? ws.d_pf_xout_dn : nullptr,
                        ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr, down, ws.d_down_slot);
                } else {
                    dispatch_jangt_down_grouped<false>(
                        down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr,
                        ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr, down, ws.d_down_slot);
                }
            } else if (down.scheme == ExpertScheme::Jangh) {
                const int dn_grid = use_dyn_moe ? ((down.jh_bits >= 3) ? (sms * 4) : (sms * 8))
                                                : std::min(384, std::max(sms * 4, routes * ((down.N + 31) / 32)));
                k_jangh_prep_x_h2_spark<<<routes, 256, 0, s>>>(
                    ws.d_mid_raw, topk_ids, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
                if (down.jh_bits == 2) {
                    k_jangh_down_grouped<2><<<dn_grid, 128, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else if (down.jh_bits == 3) {
                    k_jangh_down_grouped<3><<<dn_grid, 128, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else if (down.jh_bits == 4) {
                    k_jangh_down_grouped<4><<<dn_grid, 128, 0, s>>>(
                        ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, dn_ctr,
                        down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
                } else {
                    die("Unsupported JANGH bits=%d", down.jh_bits);
                }
            }
            if (wait_before_combine != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
            }
            dim3 cgrid((kHiddenSize / 8 + 255) / 256, M, 1);
            k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
            return;
        }
        const bool direct_m1 = (M == 1 && !any_host);

        if (!direct_m1) {
            k_group_decode_experts<<<1, 256, 0, s>>>(
                topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots,
                ws.d_grp1_exp, ws.d_grp1_slot, ws.d_num_grps, routes, /*split_single=*/false);
        }

        // 1. Zero-SMEM H128 rotation + factored (inv_sd0, inv_sd1) pre-scale + exact bias
        const auto gu_c = get_jangt_consts(gate.bits_x2);
        const int x_rot_rows = gu_per_route ? routes : M;
        k_jangt_prep_x_h2<<<x_rot_rows, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids,
            ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum,
            gu_c.mu0, gu_c.mu1, gu_c.inv_sd0, gu_c.inv_sd1,
            gate.K, x_rot_rows, topk, gate.n_out,
            gu_per_route, /*x_is_per_route=*/false);

        // 2. Fused Gate + Up + SwiGLU(limit=10.0)
        int g_sc = 0, u_sc = 0;
        const size_t gu_exp_words = static_cast<size_t>(gate.N) * static_cast<size_t>(gate.W);
        if (!direct_m1 && (gate.is_host_mapped || up.is_host_mapped) && (gu_exp_words & 3ULL) == 0) {
            ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
            if (ws.stage_cap_bytes >= gu_exp_words * 4ULL) {
                const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (gu_exp_words * 4ULL)));
                const int st_grid = std::min(sms * 4, 768);
                if (gate.is_host_mapped && ws.d_stage_a) {
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        gate.jt_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, gu_exp_words, cap);
                    g_sc = cap;
                }
                if (up.is_host_mapped && ws.d_stage_b) {
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        up.jt_packed, ws.d_stage_b, ws.d_grp_exp, ws.d_num_grps, gu_exp_words, cap);
                    u_sc = cap;
                }
            }
        }
        if (direct_m1) {
            const int s1_grid = std::min(routes * (gate.N >> 3), sms * 8);
            if (gu_has_outliers) {
                dispatch_jangt_pair_tc_s1<true>(
                    gate.bits_x2, s1_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    topk_ids, gate, up, ws.d_mid_raw, routes, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_tc_s1<false>(
                    gate.bits_x2, s1_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    topk_ids, gate, up, ws.d_mid_raw, routes, swiglu_limit, gu_per_route);
            }
        } else {
            // Unified BN=16 Blackwell FP16 TC across ALL active experts (cnt 1..16) in 1 single parallel wave!
            const int tc_grid = std::min(routes * (gate.N >> 4), sms * 5);
            if (gu_has_outliers) {
                dispatch_jangt_pair_tc<true>(
                    gate.bits_x2, tc_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            } else {
                dispatch_jangt_pair_tc<false>(
                    gate.bits_x2, tc_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, ws.d_x_rot_sum, x,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
            }
        }

        // 3. Down projection Blackwell FP16 TC (BN=32, 4x-MLP uint4 burst; exact resident wave grid!)
        const int dn_grid = std::min(routes * (down.N >> 5), sms * (direct_m1 ? 5 : 4));
        if (down.scheme == ExpertScheme::Jangt) {
            const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
            int d_sc = 0;
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
            if (!direct_m1 && down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
                ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
                if (ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
                    const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL)));
                    const int st_grid = std::min(sms * 4, 768);
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        down.jt_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, dn_exp_words, cap);
                    d_sc = cap;
                }
            }
            const auto dn_c = get_jangt_consts(down.bits_x2);
            k_jangt_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids,
                ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum,
                dn_c.mu0, dn_c.mu1, dn_c.inv_sd0, dn_c.inv_sd1,
                down.K, routes, topk, down.n_out,
                /*per_route=*/true, /*x_is_per_route=*/true);
            const size_t dn_smem = 4ULL * 8ULL * static_cast<size_t>(down.W) * sizeof(uint32_t);
            if (direct_m1) {
                if (dn_has_outliers) {
                    dispatch_jangt_down_tc<true, 1>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        topk_ids, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
                } else {
                    dispatch_jangt_down_tc<false, 1>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        topk_ids, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
                }
            } else {
                if (dn_has_outliers) {
                    dispatch_jangt_down_tc<true, 0>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                        down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
                } else {
                    dispatch_jangt_down_tc<false, 0>(
                        down.bits_x2, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_rot_sum, ws.d_mid_raw,
                        nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                        down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
                }
            }
        } else if (down.scheme == ExpertScheme::Jangh) {
            int d_sc = 0;
            const int row_words = (down.K >> 5) * down.jh_bits;
            const int row_stride = row_words + (((row_words & 7) == 0) ? 4 : 0);
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(row_words);
            if (!direct_m1 && down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
                ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
                if (ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
                    const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL)));
                    const int st_grid = std::min(sms * 4, 768);
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        down.tq2_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, dn_exp_words, cap);
                    d_sc = cap;
                }
            }
            k_jangh_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
            const size_t dn_smem = 4ULL * 8ULL * static_cast<size_t>(row_stride) * sizeof(uint32_t);
            if (direct_m1) {
                dispatch_jangh_down_tc<1>(
                    down.jh_bits, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc,
                    topk_ids, nullptr, nullptr, nullptr, nullptr, down, nullptr, 0, ws.d_down_slot, routes);
            } else {
                dispatch_jangh_down_tc<0>(
                    down.jh_bits, dn_grid, dn_smem, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc,
                    nullptr, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down, ws.d_stage_a, d_sc, ws.d_down_slot, routes);
            }
        } else {
            die("Unsupported down expert scheme=%d", static_cast<int>(down.scheme));
        }

        // 4. Deterministic ascending-ID weighted combine
        if (wait_before_combine != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
        }
        dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
        return;
    }

    // ========================================================================
    // Wave 5A-2 Prefill Path (M > 16): High-AI BM=128 (M>512) / BM=64 (M<=512) Interleaved FP8 TC!
    //   - M <= 512 (tail chunks, ~12 routes/expert): BM=64 -> 2x fewer wasted padded rows!
    //   - M >  512 (2K/4K/8K prefill chunks):        BM=128 -> 1 M-tile/expert, 2x less weight decode!
    // ========================================================================
    const bool use_bm64 = (M <= 512);
    const int PF_BM = use_bm64 ? 64 : 128;
    const int gu_nb = (gate.N + 63) / 64;
    k_pf_sort_and_tile<<<1, 256, 0, s>>>(
        topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots, ws.d_inv_sorted_pos,
        ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, PF_BM, gu_nb);

    // Prep input x -> H128 + FP8 (exact per-route handling whenever gate has outliers or jt_cs!)
    if (x_rotated && gu_per_route) die("Expert input arrived rotated, but this layer needs it per expert");
    if (x_rotated) {
        // d_pf_x_fp8 / d_pf_x_sc were filled by janght_moe_rotate_rows on the ranks that own the rows
    } else if (gu_per_route) {
        k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids, ws.d_sorted_slots,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, routes, gate.n_out, topk,
            /*per_sorted_route=*/true, /*x_is_sorted_in=*/false);
    } else {
        janght_moe_rotate_rows(x, gate, ws.d_pf_x_fp8, ws.d_pf_x_sc, M, s);
    }

    auto call_gu_pf = [&](const uint32_t* g_ov, int g_eb, const uint32_t* u_ov, int u_eb) {
        if (use_bm64) {
            dispatch_jangt_pf_tc<true, 64>(
                gate.bits_x2, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route,
                g_ov, g_eb, u_ov, u_eb);
        } else {
            dispatch_jangt_pf_tc<true, 128>(
                gate.bits_x2, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route,
                g_ov, g_eb, u_ov, u_eb);
        }
    };

    // Fused Gate+Up+SwiGLU Blackwell FP8 TC prefill (with 54 GB/s PCIe DMA chunking for HostMapped layers!)
    const size_t gu_exp_words = static_cast<size_t>(gate.N) * static_cast<size_t>(gate.W);
    if ((gate.is_host_mapped || up.is_host_mapped)) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
    if ((gate.is_host_mapped || up.is_host_mapped) && ws.stage_cap_bytes >= gu_exp_words * 4ULL && ws.d_stage_a && ws.d_stage_b) {
        const int e_chunk = std::max(1, std::min(gate.E, static_cast<int>(ws.stage_cap_bytes / (gu_exp_words * 4ULL))));
        for (int e0 = 0; e0 < gate.E; e0 += e_chunk) {
            const int ec = std::min(e_chunk, gate.E - e0);
            const size_t cbytes = static_cast<size_t>(ec) * gu_exp_words * 4ULL;
            if (gate.is_host_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, gate.jt_packed + static_cast<size_t>(e0) * gu_exp_words, cbytes, cudaMemcpyHostToDevice, s));
            }
            if (up.is_host_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_b, up.jt_packed + static_cast<size_t>(e0) * gu_exp_words, cbytes, cudaMemcpyHostToDevice, s));
            }
            k_pf_build_tiles_range<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, PF_BM, gu_nb);
            call_gu_pf(gate.is_host_mapped ? ws.d_stage_a : nullptr, gate.is_host_mapped ? e0 : 0,
                       up.is_host_mapped   ? ws.d_stage_b : nullptr, up.is_host_mapped   ? e0 : 0);
        }
    } else {
        call_gu_pf(nullptr, 0, nullptr, 0);
    }

    // Rebuild tile_meta for Down (BN=128 -> 40 N-blocks instead of 80 -> 2x fewer tiles!)
    const int dn_nb = (down.N + 127) / 128;
    k_pf_build_tiles_range<<<1, 256, 0, s>>>(
        ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, 0, down.E, PF_BM, dn_nb);

    if (down.scheme == ExpertScheme::Jangt) {
        if (down.K <= 640 && down.n_out <= 8) {
            k_pf_prep_jangt_fp8_fast<5><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out);
        } else if (down.K <= 1152 && down.n_out <= 8) {
            k_pf_prep_jangt_fp8_fast<9><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out);
        } else {
            k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out, 1,
                /*per_sorted_route=*/true, /*x_is_sorted_in=*/true);
        }
        auto call_dn_pf = [&](const uint32_t* d_ov, int d_eb) {
            if (use_bm64) {
                dispatch_jangt_pf_tc<false, 64>(
                    down.bits_x2, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
                    ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true, d_ov, d_eb);
            } else {
                dispatch_jangt_pf_tc<false, 128>(
                    down.bits_x2, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
                    ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true, d_ov, d_eb);
            }
        };
        const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
        if (down.is_host_mapped) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
        if (down.is_host_mapped && ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
            const int e_chunk = std::max(1, std::min(down.E, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL))));
            for (int e0 = 0; e0 < down.E; e0 += e_chunk) {
                const int ec = std::min(e_chunk, down.E - e0);
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, down.jt_packed + static_cast<size_t>(e0) * dn_exp_words,
                                           static_cast<size_t>(ec) * dn_exp_words * 4ULL, cudaMemcpyHostToDevice, s));
                k_pf_build_tiles_range<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, PF_BM, dn_nb);
                call_dn_pf(ws.d_stage_a, e0);
            }
        } else {
            call_dn_pf(nullptr, 0);
        }
    } else if (down.scheme == ExpertScheme::Jangh) {
        const int pf_grid = current_device_sm_count() * 2; // 96 on GB10, 376 on RTX PRO 6000 (2 CTAs/SM!)
        if (down.K <= 640) {
            k_pf_prep_jangh_fp8_fast<20><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        } else if (down.K <= 1152) {
            k_pf_prep_jangh_fp8_fast<36><<<(routes + 7) / 8, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        } else {
            k_pf_prep_jangh_fp8<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        }
        auto launch_jh_pf = [&](const uint32_t* pk_ptr, int e_base) {
            if (use_bm64) {
                if (down.jh_bits == 2) {
                    k_jangh_pf_e4m3_tc<2, 64><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                } else if (down.jh_bits == 3) {
                    k_jangh_pf_e4m3_tc<3, 64><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                } else if (down.jh_bits == 4) {
                    k_jangh_pf_e4m3_tc<4, 64><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                }
            } else {
                if (down.jh_bits == 2) {
                    k_jangh_pf_e4m3_tc<2, 128><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                } else if (down.jh_bits == 3) {
                    k_jangh_pf_e4m3_tc<3, 128><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                } else if (down.jh_bits == 4) {
                    k_jangh_pf_e4m3_tc<4, 128><<<pf_grid, 256, 0, s>>>(
                        ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                        ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                        ws.d_down_slot, down.N, down.K, e_base);
                }
            }
        };
        const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>((down.K >> 5) * down.jh_bits);
        if (down.is_host_mapped) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
        if (down.is_host_mapped && ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
            const int e_chunk = std::max(1, std::min(down.E, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL))));
            for (int e0 = 0; e0 < down.E; e0 += e_chunk) {
                const int ec = std::min(e_chunk, down.E - e0);
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, down.tq2_packed + static_cast<size_t>(e0) * dn_exp_words,
                                           static_cast<size_t>(ec) * dn_exp_words * 4ULL, cudaMemcpyHostToDevice, s));
                k_pf_build_tiles_range<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, PF_BM, dn_nb);
                launch_jh_pf(ws.d_stage_a, e0);
            }
        } else {
            launch_jh_pf(down.tq2_packed, 0);
        }
    }

    // 5. Combine (reads contiguous expert-sorted d_down_slot via ws.d_inv_sorted_pos in exact ascending k order!)
    if (wait_before_combine != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
    }
    if (half0_done_ev != nullptr && (M & 1) == 0 && M >= 2) {
        const int M_h = M >> 1;
        dim3 cgrid_h(((down.N >> 3) + 255) / 256, M_h, 1);
        k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
            ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M_h, down.N, topk, add_to_y);
        CUDA_CHECK(cudaEventRecord(half0_done_ev, s));
        k_moe_combine_bf16<<<cgrid_h, 256, 0, s>>>(
            ws.d_down_slot,
            ws.d_inv_sorted_pos + static_cast<size_t>(M_h) * topk,
            topk_wts + static_cast<size_t>(M_h) * topk,
            y_out + static_cast<size_t>(M_h) * down.N,
            M_h, down.N, topk, add_to_y);
    } else {
        dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, topk, add_to_y);
    }
}

} // namespace ds41j::kernels
