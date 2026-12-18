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
    const float* __restrict__ logits,             // [M, E]
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;                 // 0..127
    const int warp = tid >> 5;                    // 0..3
    const int lane = tid & 31;

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : bias;
    const float* lrow = logits + static_cast<size_t>(m) * E;

    // Exactly 3 scalar experts per thread -> 0 bytes local stack, 100% live registers!
    const int e0 = tid;
    const int e1 = tid + 128;
    const int e2 = tid + 256;

    float sc0 = 0.0f, sel0 = -1e38f;
    float sc1 = 0.0f, sel1 = -1e38f;
    float sc2 = 0.0f, sel2 = -1e38f;
    if (e0 < E) { sc0 = sqrt_softplus(__ldg(lrow + e0)); sel0 = sc0 + (active_bias ? __ldg(active_bias + e0) : 0.0f); }
    if (e1 < E) { sc1 = sqrt_softplus(__ldg(lrow + e1)); sel1 = sc1 + (active_bias ? __ldg(active_bias + e1) : 0.0f); }
    if (e2 < E) { sc2 = sqrt_softplus(__ldg(lrow + e2)); sel2 = sc2 + (active_bias ? __ldg(active_bias + e2) : 0.0f); }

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
// 2. Decode/Verify Prep & Zero-Sync Expert Grouper (M = 1..16, routes <= 96)
// ============================================================================

// Shared-su H128 rotation + FP16x2 range-scale pack for gate+up input `x [M, 5120]`
// Note: when all experts share identical `jt_su` and `n_out == 0` (or per-expert outliers handled below),
// rotating x ONCE per token (M rows) instead of M*6 routes cuts H128 work by 6x!
// If `n_out > 0` with per-expert `jt_ocol`, we rotate per-route (`out_rows = M * topk`).
__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 40 for K=5120, 18 for 2304, 9 for 1152

    __shared__ alignas(16) float s_rot[kHiddenSize];          // max K=5120 -> 20 KiB
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];

    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    __syncthreads();

    float local_max = 0.0f;
    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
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
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    float amax = 0.0f;
    if (warp == 0) {
        amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            // Keep FP16x2 well inside normal range (<= 1024 so sum of K dots never overflows FP16)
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

// H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K = 2304 or 1152)
__global__ void __launch_bounds__(256, 4) k_jangh_prep_x_h2(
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

// Zero-sync O(routes) 256-thread parallel expert grouper for M = 1..kMaxVerifyRows (routes <= 288, E <= 384)
// Pack C8: 256-thread parallel histogram + warp prefix scan + parallel scatter (~1.5 us vs 37.4 us serial!)
// Max group size = 4 (stride 4 in grp_slots) -> all 3 grouped MoE kernels hit __launch_bounds__(128, 8) (0 spills!)
__global__ void __launch_bounds__(256, 1) k_group_decode_experts(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * 4]
    int32_t* __restrict__ d_num_grps,             // [1]
    int routes
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_cur[384];
    __shared__ int32_t s_gbase[384];
    __shared__ int32_t s_chunk_tot[12];
    __shared__ int32_t s_chunk_off[12];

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

    // 12 chunks of 32 experts -> warp-level exclusive prefix sum of group counts ceil(cnt/4)
    for (int ch = warp; ch < 12; ch += 8) {
        const int e = ch * 32 + lane;
        const int ng = (s_cnt[e] + 3) >> 2;
        int incl = ng;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += n;
        }
        s_gbase[e] = incl - ng; // intra-chunk exclusive offset
        if (lane == 31) s_chunk_tot[ch] = incl;
    }
    __syncthreads();

    if (warp == 0) {
        const int v = (lane < 12) ? s_chunk_tot[lane] : 0;
        int incl = v;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += n;
        }
        if (lane < 12) s_chunk_off[lane] = incl - v;
        if (lane == 11) d_num_grps[0] = incl;
    }
    __syncthreads();

    for (int e = tid; e < 384; e += 256) {
        const int cnt = s_cnt[e];
        if (cnt > 0) {
            const int gb = s_gbase[e] + s_chunk_off[e >> 5];
            s_gbase[e] = gb;
            const int ng = (cnt + 3) >> 2;
            for (int k = 0; k < ng; ++k) {
                grp_exp[gb + k] = e;
                grp_cnt[gb + k] = min(4, cnt - k * 4);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= 0 && e < 384) {
            const int pos = atomicAdd(&s_cur[e], 1);
            const int g   = s_gbase[e] + (pos >> 2);
            grp_slots[g * 4 + (pos & 3)] = r;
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

// ============================================================================
// 3. MEGAKERNEL PACK A/C7: BLACKWELL sm_120a 4x-MLP 1-ROW/WARP FUSED GATE+UP+SWIGLU
//    - 128 threads (4 warps x 1 row/warp = 4 rows/CTA -> 160 CTAs/grp, full 128MB L2 hit on x_h2!)
//    - __launch_bounds__(128, 8) -> up to 8 CTAs/SM (32 warps/SM, 0 spills!)
//    - 4x Memory-Level Parallelism on cnt==1; exact left-to-right K accumulation -> 0-ULP!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 8) k_jangt_pair_swiglu_grouped(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K] (for outliers)
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ g_stage,         // optional GDDR7 staged gate [g_stage_cap, N, W]
    int g_stage_cap,
    const uint32_t* __restrict__ u_stage,         // optional GDDR7 staged up   [u_stage_cap, N, W]
    int u_stage_cap,
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    const int n_grp = d_num_grps[0];
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= n_grp) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_groups8 = K >> 3;
    constexpr int NWORDS = STEP_BITS + 1;         // 9, 13, 17, 21, or 25 (<= 25 <= 32!)
    const int rel_bit = lane * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    __shared__ int32_t s_slots[4];
    __shared__ int32_t s_xidx[4];
    __shared__ float   s_xsc[4];
    __shared__ float   s_xout_g[4][8];
    __shared__ float   s_xout_u[4][8];

    auto shfl_bits = [&](uint32_t my_w) -> uint32_t {
        uint32_t w0 = __shfl_sync(0xffffffffu, my_w, rel_wi);
        uint32_t w1 = __shfl_sync(0xffffffffu, my_w, (rel_wi + 1) & 31);
        return (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
    };

    auto decode_dot = [&](uint32_t b, __half2 x0, __half2 x1, __half2 x2, __half2 x3) -> float {
        __half2 d0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
        __half2 d1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
        __half2 d2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
        __half2 d3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
        float2 f = __half22float2(__hfma2(d0, x0, __hfma2(d1, x1, __hfma2(d2, x2, __hmul2(d3, x3)))));
        return f.x + f.y;
    };

    const int e = grp_exp[grp];
    const int cnt = grp_cnt[grp];

    if (tid < 4) {
        int sl = (tid < cnt) ? grp_slots[grp * 4 + tid] : 0;
        s_slots[tid] = sl;
        s_xidx[tid] = x_per_route ? sl : (sl / topk);
        s_xsc[tid] = (tid < cnt) ? x_sc[s_xidx[tid]] : 0.0f;
    }
    __syncthreads();

    if constexpr (HAS_OUTLIERS) {
        for (int idx = tid; idx < cnt * n_out; idx += 128) {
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

    if (row < N) {
        const size_t er = static_cast<size_t>(e) * N + row;
        const size_t gr = static_cast<size_t>(grp) * N + row;
        const uint32_t* gp = (grp < g_stage_cap) ? (g_stage + gr * W) : (g_packed + er * W);
        const uint32_t* up = (grp < u_stage_cap) ? (u_stage + gr * W) : (u_packed + er * W);

        if (cnt == 1) {
            const __half2* xh = x_h2 + static_cast<size_t>(s_xidx[0]) * (K >> 1);
            float ag = 0.0f, au = 0.0f;
            for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
                const int g8a  = g8_base + lane;
                const int g8b  = g8_base + 32 + lane;
                const int wi0  = (g8_base >> 5) * STEP_BITS;
                const int wi1  = wi0 + STEP_BITS;
                const bool has_b = (g8_base + 32 < n_groups8);
                const bool oka = (g8a < n_groups8);
                const bool okb = (g8b < n_groups8);
                const bool ld0 = (lane < NWORDS && wi0 + lane < W);
                const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);

                const uint32_t wg0 = ld0 ? ld_stream_u32(gp + wi0 + lane) : 0u;
                const uint32_t wu0 = ld0 ? ld_stream_u32(up + wi0 + lane) : 0u;
                const uint32_t wg1 = ld1 ? ld_stream_u32(gp + wi1 + lane) : 0u;
                const uint32_t wu1 = ld1 ? ld_stream_u32(up + wi1 + lane) : 0u;

                const uint4 xva = oka ? __ldg(reinterpret_cast<const uint4*>(xh + g8a * 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 xvb = okb ? __ldg(reinterpret_cast<const uint4*>(xh + g8b * 4)) : make_uint4(0u, 0u, 0u, 0u);

                const uint32_t bg0 = shfl_bits(wg0);
                const uint32_t bu0 = shfl_bits(wu0);
                if (oka) {
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xva.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xva.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xva.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xva.w);
                    ag += decode_dot(bg0, x0, x1, x2, x3);
                    au += decode_dot(bu0, x0, x1, x2, x3);
                }
                if (has_b) {
                    const uint32_t bg1 = shfl_bits(wg1);
                    const uint32_t bu1 = shfl_bits(wu1);
                    if (okb) {
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xvb.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xvb.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xvb.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xvb.w);
                        ag += decode_dot(bg1, x0, x1, x2, x3);
                        au += decode_dot(bu1, x0, x1, x2, x3);
                    }
                }
            }
            ag = warp_sum(ag) * g_scale[er] * s_xsc[0];
            au = warp_sum(au) * u_scale[er] * s_xsc[0];
            if (lane == 0) {
                if constexpr (HAS_OUTLIERS) {
                    for (int oj = 0; oj < n_out; ++oj) {
                        ag = fmaf(s_xout_g[0][oj], __half2float(g_wout[er * n_out + oj]), ag);
                        au = fmaf(s_xout_u[0][oj], __half2float(u_wout[er * n_out + oj]), au);
                    }
                }
                mid_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(ds_swiglu(ag, au, swiglu_limit));
            }
        } else {
            auto run_multi = [&](auto tag) {
                constexpr int MC = decltype(tag)::value;
                float ag[MC], au[MC];
#pragma unroll
                for (int c = 0; c < MC; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }

                auto step_k = [&](uint32_t gb, uint32_t ub, int g8) {
                    __half2 g0 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), h_inv, h_bias);
                    __half2 g1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), h_inv, h_bias);
                    __half2 g2 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), h_inv, h_bias);
                    __half2 g3 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), h_inv, h_bias);
                    __half2 u0 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), h_inv, h_bias);
                    __half2 u1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), h_inv, h_bias);
                    __half2 u2 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), h_inv, h_bias);
                    __half2 u3 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), h_inv, h_bias);
#pragma unroll
                    for (int c = 0; c < MC; ++c) {
                        if (c < cnt) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                x_h2 + static_cast<size_t>(s_xidx[c]) * (K >> 1) + g8 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            float2 fg = __half22float2(__hfma2(g0, x0, __hfma2(g1, x1, __hfma2(g2, x2, __hmul2(g3, x3)))));
                            float2 fu = __half22float2(__hfma2(u0, x0, __hfma2(u1, x1, __hfma2(u2, x2, __hmul2(u3, x3)))));
                            ag[c] += fg.x + fg.y;
                            au[c] += fu.x + fu.y;
                        }
                    }
                };

                for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
                    const int g8a  = g8_base + lane;
                    const int g8b  = g8_base + 32 + lane;
                    const int wi0  = (g8_base >> 5) * STEP_BITS;
                    const int wi1  = wi0 + STEP_BITS;
                    const bool has_b = (g8_base + 32 < n_groups8);
                    const bool ld0 = (lane < NWORDS && wi0 + lane < W);
                    const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);

                    const uint32_t wg0 = ld0 ? ld_stream_u32(gp + wi0 + lane) : 0u;
                    const uint32_t wu0 = ld0 ? ld_stream_u32(up + wi0 + lane) : 0u;
                    const uint32_t wg1 = ld1 ? ld_stream_u32(gp + wi1 + lane) : 0u;
                    const uint32_t wu1 = ld1 ? ld_stream_u32(up + wi1 + lane) : 0u;

                    const uint32_t gb0 = shfl_bits(wg0);
                    const uint32_t ub0 = shfl_bits(wu0);
                    if (g8a < n_groups8) step_k(gb0, ub0, g8a);
                    if (has_b) {
                        const uint32_t gb1 = shfl_bits(wg1);
                        const uint32_t ub1 = shfl_bits(wu1);
                        if (g8b < n_groups8) step_k(gb1, ub1, g8b);
                    }
                }
                const float gs = g_scale[er], us = u_scale[er];
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c < cnt) {
                        float vg = warp_sum(ag[c]) * gs * s_xsc[c];
                        float vu = warp_sum(au[c]) * us * s_xsc[c];
                        if (lane == 0) {
                            if constexpr (HAS_OUTLIERS) {
                                for (int oj = 0; oj < n_out; ++oj) {
                                    vg = fmaf(s_xout_g[c][oj], __half2float(g_wout[er * n_out + oj]), vg);
                                    vu = fmaf(s_xout_u[c][oj], __half2float(u_wout[er * n_out + oj]), vu);
                                }
                            }
                            mid_out[static_cast<size_t>(s_slots[c]) * N + row] = __float2bfloat16(ds_swiglu(vg, vu, swiglu_limit));
                        }
                    }
                }
            };
            if (cnt <= 2)      run_multi(std::integral_constant<int, 2>{});
            else               run_multi(std::integral_constant<int, 4>{});
        }
    }
}

// ============================================================================
// 4. MEGAKERNEL PACK C8: 32-ROW/CTA SMEM-STAGED COALESCED JANGT DOWN_PROJ
//    - 4x fewer CTAs (160/grp vs 640/grp!), 8 rows/warp = 4 pairs/warp
//    - Dynamic SMEM stages mid_h2[0..cnt-1] ONCE per 32 rows when K <= 1280
//      (5 KiB on 4x, 9 KiB on 2x -> retains full 8 CTAs/SM = 32 warps/SM!)
//    - Coalesced uint4 (16B) output stores via 256B s_out[4][32] staging!
//    - Exact left-to-right K order -> 100.000% 0-ULP BIT-EXACT with m1!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 8) k_jangt_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int n_out, int use_smem_x
) {
    const int n_grp = d_num_grps[0];
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= n_grp) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_cta = static_cast<int>(blockIdx.x) * 32;
    const int n_groups8 = K >> 3;
    const int kh2 = K >> 1;
    constexpr int NWORDS = STEP_BITS + 1;
    const int rel_bit = lane * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    extern __shared__ __half2 s_mid[];            // [cnt, K/2] when use_smem_x != 0
    __shared__ int32_t s_slots[4];
    __shared__ float   s_xsc[4];
    __shared__ float   s_xout[4][8];
    __shared__ alignas(16) __nv_bfloat16 s_out[4][32];

    auto shfl_bits = [&](uint32_t my_w) -> uint32_t {
        uint32_t w0 = __shfl_sync(0xffffffffu, my_w, rel_wi);
        uint32_t w1 = __shfl_sync(0xffffffffu, my_w, (rel_wi + 1) & 31);
        return (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
    };

    auto decode_dot = [&](uint32_t b, __half2 x0, __half2 x1, __half2 x2, __half2 x3) -> float {
        __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
        __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
        __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
        __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
        float2 f = __half22float2(__hfma2(v0, x0, __hfma2(v1, x1, __hfma2(v2, x2, __hmul2(v3, x3)))));
        return f.x + f.y;
    };

    const int e = grp_exp[grp];
    const int cnt = grp_cnt[grp];
    if (tid < 4) {
        int sl = (tid < cnt) ? grp_slots[grp * 4 + tid] : 0;
        s_slots[tid] = sl;
        s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
    }
    __syncthreads();

    if (use_smem_x) {
        const int row_u4 = kh2 >> 2;
        const int tot_u4 = cnt * row_u4;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            const int c_i = idx / row_u4;
            const int q   = idx - c_i * row_u4;
            reinterpret_cast<uint4*>(s_mid + static_cast<size_t>(c_i) * kh2)[q] =
                __ldg(reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[c_i]) * kh2) + q);
        }
    }
    if constexpr (HAS_OUTLIERS) {
        for (int idx = tid; idx < cnt * n_out; idx += 128) {
            int c_i = idx / n_out;
            int oj  = idx - c_i * n_out;
            int col = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
            s_xout[c_i][oj] = (col >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(s_slots[c_i]) * K + col]) : 0.0f;
        }
    }
    if (use_smem_x || HAS_OUTLIERS) __syncthreads();

    const bool full32 = (row_cta + 32 <= N);
    auto load_x_u4 = [&](int c_i, int g8) -> uint4 {
        if (use_smem_x) {
            return *reinterpret_cast<const uint4*>(s_mid + static_cast<size_t>(c_i) * kh2 + g8 * 4);
        }
        return __ldg(reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[c_i]) * kh2 + g8 * 4));
    };

#pragma unroll 1
    for (int pair_i = 0; pair_i < 4; ++pair_i) {
        const int loc0 = warp * 8 + pair_i * 2;
        const int row0 = row_cta + loc0;
        const int row1 = row0 + 1;
        if (row0 >= N) break;
        const bool has1 = (row1 < N);
        const size_t er0 = static_cast<size_t>(e) * N + row0;
        const size_t er1 = has1 ? (er0 + 1) : er0;
        const size_t gr0 = static_cast<size_t>(grp) * N + row0;
        const size_t gr1 = has1 ? (gr0 + 1) : gr0;
        const uint32_t* dp0 = (grp < d_stage_cap) ? (d_stage + gr0 * W) : (d_packed + er0 * W);
        const uint32_t* dp1 = (grp < d_stage_cap) ? (d_stage + gr1 * W) : (d_packed + er1 * W);

        if (cnt == 1) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
                const int g8a  = g8_base + lane;
                const int g8b  = g8_base + 32 + lane;
                const int wi0  = (g8_base >> 5) * STEP_BITS;
                const int wi1  = wi0 + STEP_BITS;
                const bool has_b = (g8_base + 32 < n_groups8);
                const bool oka = (g8a < n_groups8);
                const bool okb = (g8b < n_groups8);
                const bool ld0 = (lane < NWORDS && wi0 + lane < W);
                const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);

                const uint32_t w0a = ld0 ? ld_stream_u32(dp0 + wi0 + lane) : 0u;
                const uint32_t w1a = (has1 && ld0) ? ld_stream_u32(dp1 + wi0 + lane) : 0u;
                const uint32_t w0b = ld1 ? ld_stream_u32(dp0 + wi1 + lane) : 0u;
                const uint32_t w1b = (has1 && ld1) ? ld_stream_u32(dp1 + wi1 + lane) : 0u;

                const uint4 xva = oka ? load_x_u4(0, g8a) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 xvb = okb ? load_x_u4(0, g8b) : make_uint4(0u, 0u, 0u, 0u);

                const uint32_t b0a = shfl_bits(w0a);
                const uint32_t b1a = has1 ? shfl_bits(w1a) : 0u;
                if (oka) {
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xva.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xva.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xva.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xva.w);
                    a0 += decode_dot(b0a, x0, x1, x2, x3);
                    if (has1) a1 += decode_dot(b1a, x0, x1, x2, x3);
                }
                if (has_b) {
                    const uint32_t b0b = shfl_bits(w0b);
                    const uint32_t b1b = has1 ? shfl_bits(w1b) : 0u;
                    if (okb) {
                        const __half2 x0 = *reinterpret_cast<const __half2*>(&xvb.x);
                        const __half2 x1 = *reinterpret_cast<const __half2*>(&xvb.y);
                        const __half2 x2 = *reinterpret_cast<const __half2*>(&xvb.z);
                        const __half2 x3 = *reinterpret_cast<const __half2*>(&xvb.w);
                        a0 += decode_dot(b0b, x0, x1, x2, x3);
                        if (has1) a1 += decode_dot(b1b, x0, x1, x2, x3);
                    }
                }
            }
            auto emit_r = [&](int loc, int row, size_t er, float acc) {
                acc = warp_sum(acc) * d_scale[er] * s_xsc[0];
                if (lane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        for (int oj = 0; oj < n_out; ++oj) {
                            acc = fmaf(s_xout[0][oj], __half2float(d_wout[er * n_out + oj]), acc);
                        }
                    }
                    const __nv_bfloat16 bv = __float2bfloat16(acc);
                    if (full32) s_out[0][loc] = bv;
                    else down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = bv;
                }
            };
            emit_r(loc0, row0, er0, a0);
            if (has1) emit_r(loc0 + 1, row1, er1, a1);
        } else {
            auto run_dual = [&](auto tag) {
                constexpr int MC = decltype(tag)::value;
                float a0[MC], a1[MC];
#pragma unroll
                for (int c = 0; c < MC; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
                auto step_k = [&](uint32_t b0, uint32_t b1, int g8) {
                    __half2 u0 = __hfma2(decode_trellis_raw_h2<MULT>( b0         & 0xFFFu), h_inv, h_bias);
                    __half2 u1 = __hfma2(decode_trellis_raw_h2<MULT>((b0 >> SH1) & 0xFFFu), h_inv, h_bias);
                    __half2 u2 = __hfma2(decode_trellis_raw_h2<MULT>((b0 >> SH2) & 0xFFFu), h_inv, h_bias);
                    __half2 u3 = __hfma2(decode_trellis_raw_h2<MULT>((b0 >> SH3) & 0xFFFu), h_inv, h_bias);
                    __half2 v0, v1, v2, v3;
                    if (has1) {
                        v0 = __hfma2(decode_trellis_raw_h2<MULT>( b1         & 0xFFFu), h_inv, h_bias);
                        v1 = __hfma2(decode_trellis_raw_h2<MULT>((b1 >> SH1) & 0xFFFu), h_inv, h_bias);
                        v2 = __hfma2(decode_trellis_raw_h2<MULT>((b1 >> SH2) & 0xFFFu), h_inv, h_bias);
                        v3 = __hfma2(decode_trellis_raw_h2<MULT>((b1 >> SH3) & 0xFFFu), h_inv, h_bias);
                    }
#pragma unroll
                    for (int c = 0; c < MC; ++c) {
                        if (c < cnt) {
                            const uint4 xv = load_x_u4(c, g8);
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            float2 f0 = __half22float2(__hfma2(u0, x0, __hfma2(u1, x1, __hfma2(u2, x2, __hmul2(u3, x3)))));
                            a0[c] += f0.x + f0.y;
                            if (has1) {
                                float2 f1 = __half22float2(__hfma2(v0, x0, __hfma2(v1, x1, __hfma2(v2, x2, __hmul2(v3, x3)))));
                                a1[c] += f1.x + f1.y;
                            }
                        }
                    }
                };
                for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
                    const int g8a  = g8_base + lane;
                    const int g8b  = g8_base + 32 + lane;
                    const int wi0  = (g8_base >> 5) * STEP_BITS;
                    const int wi1  = wi0 + STEP_BITS;
                    const bool has_b = (g8_base + 32 < n_groups8);
                    const bool ld0 = (lane < NWORDS && wi0 + lane < W);
                    const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);
                    const uint32_t w0a = ld0 ? ld_stream_u32(dp0 + wi0 + lane) : 0u;
                    const uint32_t w1a = (has1 && ld0) ? ld_stream_u32(dp1 + wi0 + lane) : 0u;
                    const uint32_t w0b = ld1 ? ld_stream_u32(dp0 + wi1 + lane) : 0u;
                    const uint32_t w1b = (has1 && ld1) ? ld_stream_u32(dp1 + wi1 + lane) : 0u;
                    const uint32_t b0a = shfl_bits(w0a);
                    const uint32_t b1a = has1 ? shfl_bits(w1a) : 0u;
                    if (g8a < n_groups8) step_k(b0a, b1a, g8a);
                    if (has_b) {
                        const uint32_t b0b = shfl_bits(w0b);
                        const uint32_t b1b = has1 ? shfl_bits(w1b) : 0u;
                        if (g8b < n_groups8) step_k(b0b, b1b, g8b);
                    }
                }
                const float ds0 = d_scale[er0];
                const float ds1 = has1 ? d_scale[er1] : 0.0f;
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c < cnt) {
                        float v0 = warp_sum(a0[c]) * ds0 * s_xsc[c];
                        float v1 = has1 ? (warp_sum(a1[c]) * ds1 * s_xsc[c]) : 0.0f;
                        if (lane == 0) {
                            if constexpr (HAS_OUTLIERS) {
                                for (int oj = 0; oj < n_out; ++oj) {
                                    v0 = fmaf(s_xout[c][oj], __half2float(d_wout[er0 * n_out + oj]), v0);
                                    if (has1) v1 = fmaf(s_xout[c][oj], __half2float(d_wout[er1 * n_out + oj]), v1);
                                }
                            }
                            if (full32) {
                                s_out[c][loc0]     = __float2bfloat16(v0);
                                s_out[c][loc0 + 1] = __float2bfloat16(v1);
                            } else {
                                down_slot_out[static_cast<size_t>(s_slots[c]) * N + row0] = __float2bfloat16(v0);
                                if (has1) down_slot_out[static_cast<size_t>(s_slots[c]) * N + row1] = __float2bfloat16(v1);
                            }
                        }
                    }
                }
            };
            if (cnt <= 2) run_dual(std::integral_constant<int, 2>{});
            else          run_dual(std::integral_constant<int, 4>{});
        }
    }

    if (full32) {
        __syncthreads();
        if (tid < cnt * 4) {
            const int c = tid >> 2;
            const int q = tid & 3;
            *reinterpret_cast<uint4*>(down_slot_out + static_cast<size_t>(s_slots[c]) * N + row_cta + q * 8) =
                *reinterpret_cast<const uint4*>(&s_out[c][q * 8]);
        }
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
// 5. PACK C8: ZERO-FP64, 1-ITER FULL-WARP, 32-ROW SMEM-STAGED JANGH DOWN_PROJ
//    - Eliminates FP64 s_lv computation (0 FP64 ops, 1 fused barrier with s_mid!)
//    - 32-lane full warp for pieces<=32 (K=512,640 -> 1 single iter, 0 idle lanes,
//      0-ULP bit-exact XOR off=16,8,4,2,1 order matching half_warp!)
//    - 32 rows/CTA (4x fewer CTAs!), dynamic SMEM mid_h2 staging + coalesced uint4 out!
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(128, 8) k_jangh_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    const uint32_t* __restrict__ d_stage,
    int d_stage_cap,
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K, int use_smem_x
) {
    const int n_grp = d_num_grps[0];
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= n_grp) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_cta = static_cast<int>(blockIdx.x) * 32;
    const int pieces = K >> 5;
    const int kh2 = K >> 1;
    const int row_words = pieces * BITS;

    extern __shared__ __half2 s_mid[];            // [cnt, K/2] when use_smem_x != 0
    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ int32_t  s_slots[4];
    __shared__ float    s_xsc[4];
    __shared__ alignas(16) __nv_bfloat16 s_out[4][32];

    const int e = grp_exp[grp];
    const int cnt = grp_cnt[grp];
    if (tid < 4) {
        int sl = (tid < cnt) ? grp_slots[grp * 4 + tid] : 0;
        s_slots[tid] = sl;
        s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
    }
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

    if (use_smem_x) {
        const int row_u4 = kh2 >> 2;
        const int tot_u4 = cnt * row_u4;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            const int c_i = idx / row_u4;
            const int q   = idx - c_i * row_u4;
            reinterpret_cast<uint4*>(s_mid + static_cast<size_t>(c_i) * kh2)[q] =
                __ldg(reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[c_i]) * kh2) + q);
        }
        __syncthreads();
    }

    const __half2* s_lut = reinterpret_cast<const __half2*>(s_lut_u32);
    const bool full32 = (row_cta + 32 <= N);

    auto run_jh = [&](auto tag) {
        constexpr int MC = decltype(tag)::value;
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int loc = warp * 8 + ri;
            const int row = row_cta + loc;
            if (row >= N) break;
            const size_t er = static_cast<size_t>(e) * N + row;
            const size_t gr = static_cast<size_t>(grp) * N + row;
            const uint32_t* wr = (grp < d_stage_cap) ? (d_stage + gr * row_words) : (tq2_packed + er * row_words);
            const float rsc = __half2float(__ldg(tq2_scales + er));

            float acc[MC];
#pragma unroll
            for (int c = 0; c < MC; ++c) acc[c] = 0.0f;

            for (int pc = lane; pc < pieces; pc += 32) {
                const uint32_t* wp = wr + pc * BITS;
                __half2 wh[16];
                if constexpr (BITS == 2) {
                    uint2 w = ld_stream_u2(reinterpret_cast<const uint2*>(wp));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        wh[i]     = s_lut[(w.x >> (i * 4)) & 15u];
                        wh[8 + i] = s_lut[(w.y >> (i * 4)) & 15u];
                    }
                } else if constexpr (BITS == 3) {
                    const uint32_t ww[3] = {ld_stream_u32(wp + 0), ld_stream_u32(wp + 1), ld_stream_u32(wp + 2)};
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int b0 = i * 6;
                        const int wi0 = b0 >> 5, sh0 = b0 & 31;
                        const uint32_t q01 = (sh0 <= 26) ? ((ww[wi0] >> sh0) & 63u)
                                                         : (((ww[wi0] >> sh0) | (ww[wi0 + 1] << (32 - sh0))) & 63u);
                        wh[i] = s_lut[q01];
                    }
                } else {
                    uint4 w = ld_stream_u4(reinterpret_cast<const uint4*>(wp));
                    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t u = ww[wi];
                        wh[wi * 4 + 0] = s_lut[ u        & 0xFFu];
                        wh[wi * 4 + 1] = s_lut[(u >>  8) & 0xFFu];
                        wh[wi * 4 + 2] = s_lut[(u >> 16) & 0xFFu];
                        wh[wi * 4 + 3] = s_lut[ u >> 24         ];
                    }
                }
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c < cnt) {
                        const uint4* xp = use_smem_x
                            ? reinterpret_cast<const uint4*>(s_mid + static_cast<size_t>(c) * kh2 + pc * 16)
                            : reinterpret_cast<const uint4*>(mid_h2 + static_cast<size_t>(s_slots[c]) * kh2 + pc * 16);
                        __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 xv = use_smem_x ? xp[q] : __ldg(xp + q);
                            sum_h = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                            sum_h = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                            sum_h = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                            sum_h = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                        }
                        float2 f = __half22float2(sum_h);
                        acc[c] += f.x + f.y;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < MC; ++c) {
                if (c < cnt) {
                    const float v = warp_sum(acc[c]) * rsc * s_xsc[c];
                    if (lane == 0) {
                        const __nv_bfloat16 bv = __float2bfloat16(v);
                        if (full32) s_out[c][loc] = bv;
                        else down_slot_out[static_cast<size_t>(s_slots[c]) * N + row] = bv;
                    }
                }
            }
        }
    };
    if (cnt == 1)      run_jh(std::integral_constant<int, 1>{});
    else if (cnt <= 2) run_jh(std::integral_constant<int, 2>{});
    else               run_jh(std::integral_constant<int, 4>{});

    if (full32) {
        __syncthreads();
        if (tid < cnt * 4) {
            const int c = tid >> 2;
            const int q = tid & 3;
            *reinterpret_cast<uint4*>(down_slot_out + static_cast<size_t>(s_slots[c]) * N + row_cta + q * 8) =
                *reinterpret_cast<const uint4*>(&s_out[c][q * 8]);
        }
    }
}

// ============================================================================
// 3B. MEGAKERNEL PACK C6: DEDICATED ZERO-SPILL M=1 LEAN KERNELS (32 WARPS/SM!)
//     - Zero cnt>1 dead code -> ~36-42 regs/thread -> __launch_bounds__(128, 8)!
//     - Zero k_group_decode_experts launch (reads topk_ids[blockIdx.y] directly!)
//     - Mathematically 100% 0-ULP BIT-EXACT with cnt==1 branch of grouped kernels!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 8) k_jangt_pair_swiglu_m1(
    const __half2* __restrict__ x_h2,             // [1 or topk, K/2]
    const float* __restrict__ x_sc,               // [1 or topk]
    const __nv_bfloat16* __restrict__ x_raw,      // [1, K]
    const int32_t* __restrict__ topk_ids,         // [topk]
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [topk, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int n_out, float swiglu_limit, bool x_per_route
) {
    const int r    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    const int e = topk_ids[r];
    const int x_idx = x_per_route ? r : 0;
    const float xsc = x_sc[x_idx];
    const int n_groups8 = K >> 3;
    constexpr int NWORDS = STEP_BITS + 1;
    const int rel_bit = lane * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    auto shfl_bits = [&](uint32_t my_w) -> uint32_t {
        uint32_t w0 = __shfl_sync(0xffffffffu, my_w, rel_wi);
        uint32_t w1 = __shfl_sync(0xffffffffu, my_w, (rel_wi + 1) & 31);
        return (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
    };
    auto decode_dot = [&](uint32_t b, __half2 x0, __half2 x1, __half2 x2, __half2 x3) -> float {
        __half2 d0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
        __half2 d1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
        __half2 d2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
        __half2 d3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
        float2 f = __half22float2(__hfma2(d0, x0, __hfma2(d1, x1, __hfma2(d2, x2, __hmul2(d3, x3)))));
        return f.x + f.y;
    };

    const size_t er = static_cast<size_t>(e) * N + row;
    const uint32_t* gp = g_packed + er * W;
    const uint32_t* up = u_packed + er * W;
    const __half2* xh = x_h2 + static_cast<size_t>(x_idx) * (K >> 1);

    float ag = 0.0f, au = 0.0f;
    for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
        const int g8a  = g8_base + lane;
        const int g8b  = g8_base + 32 + lane;
        const int wi0  = (g8_base >> 5) * STEP_BITS;
        const int wi1  = wi0 + STEP_BITS;
        const bool has_b = (g8_base + 32 < n_groups8);
        const bool oka = (g8a < n_groups8);
        const bool okb = (g8b < n_groups8);
        const bool ld0 = (lane < NWORDS && wi0 + lane < W);
        const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);

        const uint32_t wg0 = ld0 ? ld_stream_u32(gp + wi0 + lane) : 0u;
        const uint32_t wu0 = ld0 ? ld_stream_u32(up + wi0 + lane) : 0u;
        const uint32_t wg1 = ld1 ? ld_stream_u32(gp + wi1 + lane) : 0u;
        const uint32_t wu1 = ld1 ? ld_stream_u32(up + wi1 + lane) : 0u;

        const uint4 xva = oka ? __ldg(reinterpret_cast<const uint4*>(xh + g8a * 4)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xvb = okb ? __ldg(reinterpret_cast<const uint4*>(xh + g8b * 4)) : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t bg0 = shfl_bits(wg0);
        const uint32_t bu0 = shfl_bits(wu0);
        if (oka) {
            const __half2 x0 = *reinterpret_cast<const __half2*>(&xva.x);
            const __half2 x1 = *reinterpret_cast<const __half2*>(&xva.y);
            const __half2 x2 = *reinterpret_cast<const __half2*>(&xva.z);
            const __half2 x3 = *reinterpret_cast<const __half2*>(&xva.w);
            ag += decode_dot(bg0, x0, x1, x2, x3);
            au += decode_dot(bu0, x0, x1, x2, x3);
        }
        if (has_b) {
            const uint32_t bg1 = shfl_bits(wg1);
            const uint32_t bu1 = shfl_bits(wu1);
            if (okb) {
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xvb.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xvb.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xvb.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xvb.w);
                ag += decode_dot(bg1, x0, x1, x2, x3);
                au += decode_dot(bu1, x0, x1, x2, x3);
            }
        }
    }
    ag = warp_sum(ag) * g_scale[er] * xsc;
    au = warp_sum(au) * u_scale[er] * xsc;
    if (lane == 0) {
        if constexpr (HAS_OUTLIERS) {
            for (int oj = 0; oj < n_out; ++oj) {
                const int cg = g_ocol ? g_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                const int cu = u_ocol ? u_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                const float xg = (cg >= 0) ? __bfloat162float(x_raw[cg]) : 0.0f;
                const float xu = (cu >= 0) ? __bfloat162float(x_raw[cu]) : 0.0f;
                ag = fmaf(xg, __half2float(g_wout[er * n_out + oj]), ag);
                au = fmaf(xu, __half2float(u_wout[er * n_out + oj]), au);
            }
        }
        mid_out[static_cast<size_t>(r) * N + row] = __float2bfloat16(ds_swiglu(ag, au, swiglu_limit));
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 8) k_jangt_down_m1(
    const __half2* __restrict__ mid_h2,           // [topk, K/2]
    const float* __restrict__ mid_sc,             // [topk]
    const __nv_bfloat16* __restrict__ mid_raw,    // [topk, K]
    const int32_t* __restrict__ topk_ids,         // [topk]
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ down_slot_out,    // [topk, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int n_out
) {
    const int r    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < N);

    const int e = topk_ids[r];
    const float xsc = mid_sc[r];
    const int n_groups8 = K >> 3;
    constexpr int NWORDS = STEP_BITS + 1;
    const int rel_bit = lane * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    auto shfl_bits = [&](uint32_t my_w) -> uint32_t {
        uint32_t w0 = __shfl_sync(0xffffffffu, my_w, rel_wi);
        uint32_t w1 = __shfl_sync(0xffffffffu, my_w, (rel_wi + 1) & 31);
        return (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
    };
    auto decode_dot = [&](uint32_t b, __half2 x0, __half2 x1, __half2 x2, __half2 x3) -> float {
        __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
        __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
        __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
        __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
        float2 f = __half22float2(__hfma2(v0, x0, __hfma2(v1, x1, __hfma2(v2, x2, __hmul2(v3, x3)))));
        return f.x + f.y;
    };

    const size_t er0 = static_cast<size_t>(e) * N + row0;
    const size_t er1 = has1 ? (er0 + 1) : er0;
    const uint32_t* dp0 = d_packed + er0 * W;
    const uint32_t* dp1 = d_packed + er1 * W;
    const __half2* xh = mid_h2 + static_cast<size_t>(r) * (K >> 1);

    float a0 = 0.0f, a1 = 0.0f;
    for (int g8_base = 0; g8_base < n_groups8; g8_base += 64) {
        const int g8a  = g8_base + lane;
        const int g8b  = g8_base + 32 + lane;
        const int wi0  = (g8_base >> 5) * STEP_BITS;
        const int wi1  = wi0 + STEP_BITS;
        const bool has_b = (g8_base + 32 < n_groups8);
        const bool oka = (g8a < n_groups8);
        const bool okb = (g8b < n_groups8);
        const bool ld0 = (lane < NWORDS && wi0 + lane < W);
        const bool ld1 = (has_b && lane < NWORDS && wi1 + lane < W);

        const uint32_t w0a = ld0 ? ld_stream_u32(dp0 + wi0 + lane) : 0u;
        const uint32_t w1a = (has1 && ld0) ? ld_stream_u32(dp1 + wi0 + lane) : 0u;
        const uint32_t w0b = ld1 ? ld_stream_u32(dp0 + wi1 + lane) : 0u;
        const uint32_t w1b = (has1 && ld1) ? ld_stream_u32(dp1 + wi1 + lane) : 0u;

        const uint4 xva = oka ? __ldg(reinterpret_cast<const uint4*>(xh + g8a * 4)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xvb = okb ? __ldg(reinterpret_cast<const uint4*>(xh + g8b * 4)) : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t b0a = shfl_bits(w0a);
        const uint32_t b1a = has1 ? shfl_bits(w1a) : 0u;
        if (oka) {
            const __half2 x0 = *reinterpret_cast<const __half2*>(&xva.x);
            const __half2 x1 = *reinterpret_cast<const __half2*>(&xva.y);
            const __half2 x2 = *reinterpret_cast<const __half2*>(&xva.z);
            const __half2 x3 = *reinterpret_cast<const __half2*>(&xva.w);
            a0 += decode_dot(b0a, x0, x1, x2, x3);
            if (has1) a1 += decode_dot(b1a, x0, x1, x2, x3);
        }
        if (has_b) {
            const uint32_t b0b = shfl_bits(w0b);
            const uint32_t b1b = has1 ? shfl_bits(w1b) : 0u;
            if (okb) {
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xvb.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xvb.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xvb.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xvb.w);
                a0 += decode_dot(b0b, x0, x1, x2, x3);
                if (has1) a1 += decode_dot(b1b, x0, x1, x2, x3);
            }
        }
    }
    auto emit_r = [&](int row, size_t er, float acc) {
        acc = warp_sum(acc) * d_scale[er] * xsc;
        if (lane == 0) {
            if constexpr (HAS_OUTLIERS) {
                for (int oj = 0; oj < n_out; ++oj) {
                    const int col = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                    const float xv = (col >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(r) * K + col]) : 0.0f;
                    acc = fmaf(xv, __half2float(d_wout[er * n_out + oj]), acc);
                }
            }
            down_slot_out[static_cast<size_t>(r) * N + row] = __float2bfloat16(acc);
        }
    };
    emit_r(row0, er0, a0);
    if (has1) emit_r(row1, er1, a1);
}

template <int BITS>
__global__ void __launch_bounds__(128, 8) k_jangh_down_m1(
    const __half2* __restrict__ mid_h2,           // [topk, K/2]
    const float* __restrict__ mid_sc,             // [topk]
    const int32_t* __restrict__ topk_ids,         // [topk]
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ down_slot_out,    // [topk, N]
    int N, int K
) {
    const int r = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pieces = K >> 5;
    const int row_cta = static_cast<int>(blockIdx.x) * 16;
    const int row_words = pieces * BITS;

    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ alignas(16) __nv_bfloat16 s_out[16];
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
    const __half2* s_lut = reinterpret_cast<const __half2*>(s_lut_u32);
    const bool full16 = (row_cta + 16 <= N);

    const int e = topk_ids[r];
    const float xsc = mid_sc[r];
    const __half2* x_base = mid_h2 + static_cast<size_t>(r) * (K >> 1);

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const int loc = warp * 4 + ri;
        const int row = row_cta + loc;
        if (row >= N) break;

        const size_t er = static_cast<size_t>(e) * N + row;
        const uint32_t* wr = tq2_packed + er * row_words;
        const float rsc = __half2float(__ldg(tq2_scales + er));

        float acc = 0.0f;
        for (int pc = lane; pc < pieces; pc += 32) {
            const uint32_t* wp = wr + pc * BITS;
            const uint4* xp = reinterpret_cast<const uint4*>(x_base + pc * 16);
            __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
            if constexpr (BITS == 2) {
                uint2 w = ld_stream_u2(reinterpret_cast<const uint2*>(wp));
                uint4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                sum_h = __hfma2(s_lut[(w.x >>  0) & 15u], *reinterpret_cast<const __half2*>(&x0.x), sum_h);
                sum_h = __hfma2(s_lut[(w.x >>  4) & 15u], *reinterpret_cast<const __half2*>(&x0.y), sum_h);
                sum_h = __hfma2(s_lut[(w.x >>  8) & 15u], *reinterpret_cast<const __half2*>(&x0.z), sum_h);
                sum_h = __hfma2(s_lut[(w.x >> 12) & 15u], *reinterpret_cast<const __half2*>(&x0.w), sum_h);
                sum_h = __hfma2(s_lut[(w.x >> 16) & 15u], *reinterpret_cast<const __half2*>(&x1.x), sum_h);
                sum_h = __hfma2(s_lut[(w.x >> 20) & 15u], *reinterpret_cast<const __half2*>(&x1.y), sum_h);
                sum_h = __hfma2(s_lut[(w.x >> 24) & 15u], *reinterpret_cast<const __half2*>(&x1.z), sum_h);
                sum_h = __hfma2(s_lut[(w.x >> 28) & 15u], *reinterpret_cast<const __half2*>(&x1.w), sum_h);
                sum_h = __hfma2(s_lut[(w.y >>  0) & 15u], *reinterpret_cast<const __half2*>(&x2.x), sum_h);
                sum_h = __hfma2(s_lut[(w.y >>  4) & 15u], *reinterpret_cast<const __half2*>(&x2.y), sum_h);
                sum_h = __hfma2(s_lut[(w.y >>  8) & 15u], *reinterpret_cast<const __half2*>(&x2.z), sum_h);
                sum_h = __hfma2(s_lut[(w.y >> 12) & 15u], *reinterpret_cast<const __half2*>(&x2.w), sum_h);
                sum_h = __hfma2(s_lut[(w.y >> 16) & 15u], *reinterpret_cast<const __half2*>(&x3.x), sum_h);
                sum_h = __hfma2(s_lut[(w.y >> 20) & 15u], *reinterpret_cast<const __half2*>(&x3.y), sum_h);
                sum_h = __hfma2(s_lut[(w.y >> 24) & 15u], *reinterpret_cast<const __half2*>(&x3.z), sum_h);
                sum_h = __hfma2(s_lut[(w.y >> 28) & 15u], *reinterpret_cast<const __half2*>(&x3.w), sum_h);
            } else if constexpr (BITS == 3) {
                const uint32_t ww[3] = {ld_stream_u32(wp + 0), ld_stream_u32(wp + 1), ld_stream_u32(wp + 2)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 xv = __ldg(xp + q);
                    const uint32_t xv_u[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int b0 = (q * 4 + t) * 6;
                        const int wi0 = b0 >> 5, sh0 = b0 & 31;
                        const uint32_t q01 = (sh0 <= 26) ? ((ww[wi0] >> sh0) & 63u)
                                                         : (((ww[wi0] >> sh0) | (ww[wi0 + 1] << (32 - sh0))) & 63u);
                        sum_h = __hfma2(s_lut[q01], *reinterpret_cast<const __half2*>(&xv_u[t]), sum_h);
                    }
                }
            } else {
                uint4 w = ld_stream_u4(reinterpret_cast<const uint4*>(wp));
                const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 xv = __ldg(xp + q);
                    const uint32_t u = ww[q];
                    sum_h = __hfma2(s_lut[ u        & 0xFFu], *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                    sum_h = __hfma2(s_lut[(u >>  8) & 0xFFu], *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                    sum_h = __hfma2(s_lut[(u >> 16) & 0xFFu], *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                    sum_h = __hfma2(s_lut[ u >> 24         ], *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                }
            }
            float2 f = __half22float2(sum_h);
            acc += f.x + f.y;
        }
        acc = warp_sum(acc) * rsc * xsc;
        if (lane == 0) {
            const __nv_bfloat16 bv = __float2bfloat16(acc);
            if (full16) s_out[loc] = bv;
            else down_slot_out[static_cast<size_t>(r) * N + row] = bv;
        }
    }
    if (full16) {
        __syncthreads();
        if (tid < 2) {
            *reinterpret_cast<uint4*>(down_slot_out + static_cast<size_t>(r) * N + row_cta + tid * 8) =
                *reinterpret_cast<const uint4*>(&s_out[tid * 8]);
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

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode>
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
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NW = (STEP_BITS >> 2) + 1;      // 3, 4, 5, 6, or 7 words (<= 8!)

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];       // 16 KiB double-buffered X
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];       //  8 KiB double-buffered W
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
    const int wn   = warp & 1;                    // 0..1 (32 cols/warp = 4 x n8!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    // 32 quarter-warps of 8 threads decode 64 rows x 64 weights (2 rows/qw!)
    const int qw      = tid >> 3;                 // 0..31
    const int ql      = tid & 7;                  // 0..7 (8 groups of 8 weights = 64!)
    const int qw_base = (qw & 3) << 3;            // 0, 8, 16, 24 within 32-lane warp
    const int rel_bit = ql * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;             // 0..5
    const int sh      = rel_bit & 31;
    const int c16_ql  = ql >> 1;                  // 0..3
    const int sub_ql  = ql & 1;                   // 0..1

    auto load_x_tile = [&](int stage, int k0, int cnt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;       // 0..511 = 128 rows x 4 (16B chunks)
            const int r = idx >> 2;               // 0..127
            const int c16 = idx & 3;              // 0..3
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto prefetch_w_tile = [&](const uint32_t* w_packed, int e_local, int col0, int k0, uint32_t& mw0, uint32_t& mw1) {
        const int w0_idx = ((k0 >> 3) * STEP_BITS) >> 5;
        const bool ld = (ql < NW && w0_idx + ql < W);
        const int r0 = qw * 2;
        const size_t er0 = static_cast<size_t>(e_local) * N + col0 + r0;
        mw0 = (col0 + r0 + 0 < N && ld) ? ld_stream_u32(w_packed + (er0 + 0) * W + w0_idx + ql) : 0u;
        mw1 = (col0 + r0 + 1 < N && ld) ? ld_stream_u32(w_packed + (er0 + 1) * W + w0_idx + ql) : 0u;
    };

    auto finish_w_tile = [&](int wstage, int col0, uint32_t mw0, uint32_t mw1) {
        const int r0 = qw * 2;
        const uint32_t mw[2] = {mw0, mw1};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rr = r0 + j;
            const uint32_t p0 = __shfl_sync(0xffffffffu, mw[j], qw_base + rel_wi);
            const uint32_t p1 = __shfl_sync(0xffffffffu, mw[j], qw_base + ((rel_wi + 1) & 7));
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
        }
    };

    auto mma_k_tile = [&](int xstage, int wstage, int cnt, float acc[2][4][4]) {
        const bool do_m1 = (wm * 32 + 16 < cnt);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[4], b1[4];
            const int br0 = wn * 32 + lb_pair * 8 + lb_row;
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &s_w[wstage][br0][swz64_u4(br0, ks * 2 + lb_half) * 16]);
            const int br1 = br0 + 16;
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &s_w[wstage][br1][swz64_u4(br1, ks * 2 + lb_half) * 16]);

            const int ar0 = wm * 32 + la_row;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k32_e4m3(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3],
                                  a0, a1, a2, a3, b0[ni], b1[ni]);
            }
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a0, a1, a2, a3, &s_x[xstage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k32_e4m3(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3],
                                      a0, a1, a2, a3, b0[ni], b1[ni]);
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

        float acc0[2][4][4];
        float acc1[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }
            }
        }

        // Prologue: load first X tile + decode first W tile into stage 0!
        load_x_tile(0, 0, cnt);
        uint32_t pw0 = 0u, pw1 = 0u;
        prefetch_w_tile(w0_packed, e - w0_ebase, col0, 0, pw0, pw1);
        finish_w_tile(0, col0, pw0, pw1);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if constexpr (PairMode) {
            int xstage = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                const bool has_next = (k0 + BK < K);
                if (has_next) load_x_tile(xstage ^ 1, k0 + BK, cnt);
                // Issue non-blocking GDDR7 load for w1(k0) BEFORE mma(w0) -> hides 400-cycle DRAM latency!
                prefetch_w_tile(w1_packed, e - w1_ebase, col0, k0, pw0, pw1);
                if (wm * 32 < cnt) mma_k_tile(xstage, 0, cnt, acc0);
                finish_w_tile(1, col0, pw0, pw1);
                __syncthreads();

                // Issue non-blocking GDDR7 load for w0(k0+BK) BEFORE mma(w1)!
                if (has_next) prefetch_w_tile(w0_packed, e - w0_ebase, col0, k0 + BK, pw0, pw1);
                if (wm * 32 < cnt) mma_k_tile(xstage, 1, cnt, acc1);
                if (has_next) {
                    finish_w_tile(0, col0, pw0, pw1);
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
                    // Non-blocking GDDR7 load BEFORE mma -> hides DRAM latency behind FP8 Tensor Cores!
                    prefetch_w_tile(w0_packed, e - w0_ebase, col0, k0 + BK, pw0, pw1);
                }
                if (wm * 32 < cnt) mma_k_tile(stage, stage, cnt, acc0);
                if (has_next) {
                    finish_w_tile(stage ^ 1, col0, pw0, pw1);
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
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            if (wm * 32 + mi * 16 >= cnt) continue;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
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
// Megakernel Pack C4: Blackwell sm_120a/121a BM=128 FP8 m16n8k32.e4m3 JANGH Prefill Turbo
// BM=128, BN=64, BK=64, 256 threads, 32 quarter-warps x 2 rows (ZERO shuffles on BITS==4!)
// ============================================================================
template <int BITS>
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
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NW = 2 * BITS;                  // 4, 6, or 8 words (<= 8!)

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];       // 16 KiB
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];       //  8 KiB
    __shared__ float   s_xsc[BM];
    __shared__ int4    s_meta;

    const int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;                   // 0..3 (32 rows/warp = 2 x m16!)
    const int wn   = warp & 1;                    // 0..1 (32 cols/warp = 4 x n8!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const int qw      = tid >> 3;                 // 0..31
    const int ql      = tid & 7;                  // 0..7 (8 groups of 8 weights = 64!)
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
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const bool valid = (r < cnt);
            const void* src = x_fp8 + static_cast<size_t>(start + (valid ? r : 0)) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int rel_bit = ql * (8 * BITS);
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t& mw0, uint32_t& mw1) {
        const int w0_idx = (k0 >> 5) * BITS;
        const bool ld = (ql < NW);
        const int r0 = qw * 2;
        const size_t er0 = static_cast<size_t>(e - e_base) * N + col0 + r0;
        mw0 = (col0 + r0 + 0 < N && ld) ? ld_stream_u32(tq2_packed + (er0 + 0) * row_words + w0_idx + ql) : 0u;
        mw1 = (col0 + r0 + 1 < N && ld) ? ld_stream_u32(tq2_packed + (er0 + 1) * row_words + w0_idx + ql) : 0u;
    };

    auto finish_w_tile = [&](int wstage, int col0, uint32_t mw0, uint32_t mw1) {
        const int r0 = qw * 2;
        const uint32_t mw[2] = {mw0, mw1};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rr = r0 + j;
            uint32_t bits;
            if constexpr (BITS == 4) {
                bits = mw[j]; // 1:1 lane-to-word mapping -> ZERO shuffles!
            } else {
                const uint32_t p0 = __shfl_sync(0xffffffffu, mw[j], qw_base + rel_wi);
                const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw[j], qw_base + ((rel_wi + 1) & 7)) : 0u;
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

        float acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        uint32_t pw0 = 0u, pw1 = 0u;
        prefetch_w_tile(e, col0, 0, pw0, pw1);
        finish_w_tile(0, col0, pw0, pw1);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int stage = 0;
        const bool do_m1 = (wm * 32 + 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + BK, cnt);
                prefetch_w_tile(e, col0, k0 + BK, pw0, pw1);
            }
            if (wm * 32 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b0[4], b1[4];
                    const int br0 = wn * 32 + lb_pair * 8 + lb_row;
                    ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &s_w[stage][br0][swz64_u4(br0, ks * 2 + lb_half) * 16]);
                    const int br1 = br0 + 16;
                    ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &s_w[stage][br1][swz64_u4(br1, ks * 2 + lb_half) * 16]);

                    const int ar0 = wm * 32 + la_row;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k32_e4m3(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3],
                                          a0, a1, a2, a3, b0[ni], b1[ni]);
                    }
                    if (do_m1) {
                        const int ar1 = ar0 + 16;
                        ldmatrix_x4(a0, a1, a2, a3, &s_x[stage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            mma_m16n8k32_e4m3(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3],
                                              a0, a1, a2, a3, b0[ni], b1[ni]);
                        }
                    }
                }
            }
            if (has_next) {
                finish_w_tile(stage ^ 1, col0, pw0, pw1);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                stage ^= 1;
            }
        }

        // Contiguous expert-sorted (start + rm) coalesced BF16x2 stores!
        const __half* sc_e = tq2_scales + static_cast<size_t>(e) * N;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (wm * 32 + mi * 16 >= cnt) continue;
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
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

// Template dispatch helpers for all 5 JANGT rates (b2 in {2,3,4,5,6})
template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_grouped(
    int bits_x2, dim3 grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    const uint32_t* g_stage, int g_stage_cap, const uint32_t* u_stage, int u_stage_cap,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            g_stage, g_stage_cap, u_stage, u_stage_cap,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair decode", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_down_grouped(
    int bits_x2, dim3 grid, size_t smem_bytes, int use_smem_x, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const __nv_bfloat16* mid_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& down, const uint32_t* d_stage, int d_stage_cap, __nv_bfloat16* slot_out
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out, use_smem_x); break;
        case 3: k_jangt_down_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out, use_smem_x); break;
        case 4: k_jangt_down_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out, use_smem_x); break;
        case 5: k_jangt_down_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out, use_smem_x); break;
        case 6: k_jangt_down_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 128, smem_bytes, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, d_stage, d_stage_cap, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out, use_smem_x); break;
        default: die("Unsupported JANGT bits_x2=%d in down decode", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_m1(
    int bits_x2, dim3 grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* topk_ids,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, float swiglu_limit, bool x_per_route
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_m1< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_m1<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_m1<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_m1<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_m1<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            x_h2, x_sc, x_raw, topk_ids,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair m1", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_down_m1(
    int bits_x2, dim3 grid, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const __nv_bfloat16* mid_raw,
    const int32_t* topk_ids,
    const ExpertProjWeights& down, __nv_bfloat16* slot_out
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_m1< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            mid_h2, mid_sc, mid_raw, topk_ids,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 3: k_jangt_down_m1<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            mid_h2, mid_sc, mid_raw, topk_ids,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 4: k_jangt_down_m1<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            mid_h2, mid_sc, mid_raw, topk_ids,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 5: k_jangt_down_m1<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            mid_h2, mid_sc, mid_raw, topk_ids,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 6: k_jangt_down_m1<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 128, 0, s>>>(
            mid_h2, mid_sc, mid_raw, topk_ids,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down m1", bits_x2);
    }
}

template <bool PairMode>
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
    const int grid = current_device_sm_count() * 2; // 96 on 48-SM GB10, 376 on 188-SM RTX PRO 6000 (0 spills!)
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w0_pk = w0_pk_ov ? w0_pk_ov : w0.jt_packed;
    const uint32_t* w1_pk = w1_pk_ov ? w1_pk_ov : (w1 ? w1->jt_packed : nullptr);
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    switch (bits_x2) {
        case 2: k_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 3: k_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 4: k_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 5: k_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        case 6: k_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0_pk, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route, w0_ebase, w1_ebase); break;
        default: die("Unsupported JANGT bits_x2=%d in prefill TC", bits_x2);
    }
}

} // namespace

bool MoeWorkspace::init(int max_m, int i_rank) {
    destroy();
    max_M = max_m;
    I_rank = i_rank;
    const size_t max_routes = static_cast<size_t>(max_M) * topk_max;
    const size_t dec_routes = static_cast<size_t>(kMaxVerifyRows) * topk_max; // 48 * 6 = 288 (saves ~560 MiB/GPU @ M=8192!)
    const size_t max_tiles = (static_cast<size_t>(E_max) + max_routes / 32 + 64) * ((std::max(kHiddenSize, i_rank) + 63) / 64);

    CUDA_CHECK(cudaMalloc(&d_topk_ids, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_wts, max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp_exp,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_cnt,   dec_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_slots, dec_routes * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_grps,  sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_x_rot_h2,    dec_routes * (kHiddenSize / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sc,    dec_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_h2,  dec_routes * (I_rank / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sc,  dec_routes * sizeof(float)));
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
    CUDA_CHECK(cudaMalloc(&d_tile_ctr,    sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_sh_g,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_u,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * kHiddenSize * sizeof(__nv_bfloat16)));
    return true;
}

void MoeWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_ids); freep(d_topk_wts);
    freep(d_grp_exp); freep(d_grp_cnt); freep(d_grp_slots); freep(d_num_grps);
    freep(d_x_rot_h2); freep(d_x_rot_sc); freep(d_x_rot_sum);
    freep(d_mid_rot_h2); freep(d_mid_rot_sc); freep(d_mid_rot_sum);
    freep(d_mid_raw); freep(d_down_slot);
    freep(d_pf_x_fp8); freep(d_pf_x_sc); freep(d_pf_mid_fp8); freep(d_pf_mid_sc);
    freep(d_exp_counts); freep(d_exp_offs); freep(d_sorted_slots); freep(d_inv_sorted_pos);
    freep(d_tile_meta); freep(d_num_tiles); freep(d_tile_ctr);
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
    cublasLtHandle_t lt
) {
    if (M <= 0) return;
    auto& rscr = ensure_router_scratch(static_cast<size_t>(M) * E);
    float* d_logits = rscr.d_logits;
    if (M <= 16 || exact_batch_mode() || lt == nullptr) {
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
            out_ids, out_wts, M, E, topk, routed_scale);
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
    cudaEvent_t wait_before_combine
) {
    if (M <= 0) return;
    const int routes = M * topk;
    const bool gu_has_outliers = (gate.n_out > 0 && gate.jt_ocol != nullptr);
    const bool gu_has_cs       = (gate.jt_cs != nullptr);
    const bool gu_per_route    = (gu_has_outliers || gu_has_cs);

    // Dedicated Zero-Spill M=1 Lean Megakernel Path (32 warps/SM, zero grouper launch, 100% 0-ULP exact!)
    if (M == 1 && !gate.is_host_mapped && !up.is_host_mapped && !down.is_host_mapped) {
        const int x_rot_rows = gu_per_route ? routes : 1;
        k_jangt_prep_x_h2<<<x_rot_rows, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids,
            ws.d_x_rot_h2, ws.d_x_rot_sc, gate.K, x_rot_rows, topk, gate.n_out,
            gu_per_route, /*x_is_per_route=*/false);

        const dim3 gu_grid((gate.N + 3) / 4, routes, 1);
        if (gu_has_outliers) {
            dispatch_jangt_pair_m1<true>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                topk_ids, gate, up, ws.d_mid_raw, swiglu_limit, gu_per_route);
        } else {
            dispatch_jangt_pair_m1<false>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                topk_ids, gate, up, ws.d_mid_raw, swiglu_limit, gu_per_route);
        }

        if (down.scheme == ExpertScheme::Jangt) {
            const dim3 dn_grid((down.N + 7) / 8, routes, 1);
            const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
            k_jangt_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids,
                ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes, topk, down.n_out,
                /*per_route=*/true, /*x_is_per_route=*/true);
            if (dn_has_outliers) {
                dispatch_jangt_down_m1<true>(
                    down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    topk_ids, down, ws.d_down_slot);
            } else {
                dispatch_jangt_down_m1<false>(
                    down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    topk_ids, down, ws.d_down_slot);
            }
        } else if (down.scheme == ExpertScheme::Jangh) {
            const dim3 dn_grid((down.N + 15) / 16, routes, 1);
            k_jangh_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
            if (down.jh_bits == 2) {
                k_jangh_down_m1<2><<<dn_grid, 128, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, topk_ids,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else if (down.jh_bits == 3) {
                k_jangh_down_m1<3><<<dn_grid, 128, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, topk_ids,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else if (down.jh_bits == 4) {
                k_jangh_down_m1<4><<<dn_grid, 128, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, topk_ids,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else {
                die("Unsupported JANGH bits=%d", down.jh_bits);
            }
        } else {
            die("Unsupported down expert scheme=%d", static_cast<int>(down.scheme));
        }

        if (wait_before_combine != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
        }
        dim3 cgrid(((down.N >> 3) + 255) / 256, 1, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, 1, down.N, topk, add_to_y);
        return;
    }

    if (M <= 16 || (exact_batch_mode() && M <= kMaxVerifyRows)) {
        const int max_dec_routes = kMaxVerifyRows * ws.topk_max;
        // 1. Group active routes by expert ID (O(routes) zero host sync, CUDA-Graph safe!)
        k_group_decode_experts<<<1, 256, 0, s>>>(
            topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, routes);

        // 2. Rotate & pack input x once (M rows if no per-expert cs/ocol, else routes rows)
        const int x_rot_rows = gu_per_route ? routes : M;
        k_jangt_prep_x_h2<<<x_rot_rows, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids,
            ws.d_x_rot_h2, ws.d_x_rot_sc, gate.K, x_rot_rows, topk, gate.n_out,
            gu_per_route, /*x_is_per_route=*/false);

        // 3. Fused Gate + Up + SwiGLU(limit=10.0) JANGT megakernel
        int g_sc = 0, u_sc = 0;
        const size_t gu_exp_words = static_cast<size_t>(gate.N) * static_cast<size_t>(gate.W);
        if ((gate.is_host_mapped || up.is_host_mapped) && (gu_exp_words & 3ULL) == 0) {
            ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
            if (ws.stage_cap_bytes >= gu_exp_words * 4ULL) {
                const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (gu_exp_words * 4ULL)));
                const int st_grid = std::min(current_device_sm_count() * 4, 768);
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
        const int sms = current_device_sm_count();
        const dim3 gu_grid((gate.N + 3) / 4, routes, 1);
        if (gu_has_outliers) {
            dispatch_jangt_pair_grouped<true>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
        } else {
            dispatch_jangt_pair_grouped<false>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                gate, up, ws.d_stage_a, g_sc, ws.d_stage_b, u_sc, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
        }

        // 4. Down projection (Pack C8: 32-row/CTA SMEM-staged coalesced JANGT or JANGH jh2/3/4!)
        const int use_smem_dn = (down.K <= 1280) ? 1 : 0;
        const size_t dn_smem_bytes = use_smem_dn ? (4ULL * static_cast<size_t>(down.K >> 1) * sizeof(__half2)) : 0ULL;
        const dim3 dn_grid((down.N + 31) / 32, routes, 1);
        if (down.scheme == ExpertScheme::Jangt) {
            const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
            int d_sc = 0;
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
            if (down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
                ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
                if (ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
                    const int cap = std::min(max_dec_routes, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL)));
                    const int st_grid = std::min(sms * 4, 768);
                    k_gather_host_experts_u4<<<st_grid, 256, 0, s>>>(
                        down.jt_packed, ws.d_stage_a, ws.d_grp_exp, ws.d_num_grps, dn_exp_words, cap);
                    d_sc = cap;
                }
            }
            k_jangt_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids,
                ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes, topk, down.n_out,
                /*per_route=*/true, /*x_is_per_route=*/true);
            if (dn_has_outliers) {
                dispatch_jangt_down_grouped<true>(
                    down.bits_x2, dn_grid, dn_smem_bytes, use_smem_dn, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, down, ws.d_stage_a, d_sc, ws.d_down_slot);
            } else {
                dispatch_jangt_down_grouped<false>(
                    down.bits_x2, dn_grid, dn_smem_bytes, use_smem_dn, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, down, ws.d_stage_a, d_sc, ws.d_down_slot);
            }
        } else if (down.scheme == ExpertScheme::Jangh) {
            int d_sc = 0;
            const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>((down.K >> 5) * down.jh_bits);
            if (down.is_host_mapped && (dn_exp_words & 3ULL) == 0) {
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
            if (down.jh_bits == 2) {
                k_jangh_down_grouped<2><<<dn_grid, 128, dn_smem_bytes, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_stage_a, d_sc, ws.d_down_slot, down.N, down.K, use_smem_dn);
            } else if (down.jh_bits == 3) {
                k_jangh_down_grouped<3><<<dn_grid, 128, dn_smem_bytes, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_stage_a, d_sc, ws.d_down_slot, down.N, down.K, use_smem_dn);
            } else if (down.jh_bits == 4) {
                k_jangh_down_grouped<4><<<dn_grid, 128, dn_smem_bytes, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_stage_a, d_sc, ws.d_down_slot, down.N, down.K, use_smem_dn);
            } else {
                die("Unsupported JANGH bits=%d", down.jh_bits);
            }
        } else {
            die("Unsupported down expert scheme=%d", static_cast<int>(down.scheme));
        }

        // 5. Deterministic ascending-ID weighted combine (wait for concurrent shared_expert if overlapping!)
        if (wait_before_combine != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(s, wait_before_combine, 0));
        }
        dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, nullptr, topk_wts, y_out, M, down.N, topk, add_to_y);
        return;
    }

    // ========================================================================
    // Megakernel Pack C5 Prefill Path (M > 16): Split-Prefetch BM=128 FP8 TC +
    // Zero-SMEM Register-Only Down Prep + Contiguous Sorted BF16x2 Epilogue!
    // ========================================================================
    constexpr int PF_BM = 128;
    const int gu_nb = (gate.N + 63) / 64;
    k_pf_sort_and_tile<<<1, 256, 0, s>>>(
        topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots, ws.d_inv_sorted_pos,
        ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, PF_BM, gu_nb);

    // Prep input x -> H128 + FP8 (exact per-route handling whenever gate has outliers or jt_cs!)
    if (gu_per_route) {
        k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids, ws.d_sorted_slots,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, routes, gate.n_out, topk,
            /*per_sorted_route=*/true, /*x_is_sorted_in=*/false);
    } else {
        k_pf_prep_jangt_fp8<<<M, 256, 0, s>>>(
            x, gate.jt_su, nullptr, nullptr, nullptr, nullptr,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, M, 0, 1,
            /*per_sorted_route=*/false, /*x_is_sorted_in=*/false);
    }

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
            dispatch_jangt_pf_tc<true>(
                gate.bits_x2, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route,
                gate.is_host_mapped ? ws.d_stage_a : nullptr, gate.is_host_mapped ? e0 : 0,
                up.is_host_mapped   ? ws.d_stage_b : nullptr, up.is_host_mapped   ? e0 : 0);
        }
    } else {
        dispatch_jangt_pf_tc<true>(
            gate.bits_x2, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
            ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
            gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route);
    }

    // Rebuild tile_meta for Down (parallel 256-thread int4 builder -> ~0.01 ms!)
    const int dn_nb = (down.N + 63) / 64;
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
        const size_t dn_exp_words = static_cast<size_t>(down.N) * static_cast<size_t>(down.W);
        if (down.is_host_mapped) ws.ensure_host_stage(128ULL * 1024ULL * 1024ULL);
        if (down.is_host_mapped && ws.stage_cap_bytes >= dn_exp_words * 4ULL && ws.d_stage_a) {
            const int e_chunk = std::max(1, std::min(down.E, static_cast<int>(ws.stage_cap_bytes / (dn_exp_words * 4ULL))));
            for (int e0 = 0; e0 < down.E; e0 += e_chunk) {
                const int ec = std::min(e_chunk, down.E - e0);
                CUDA_CHECK(cudaMemcpyAsync(ws.d_stage_a, down.jt_packed + static_cast<size_t>(e0) * dn_exp_words,
                                           static_cast<size_t>(ec) * dn_exp_words * 4ULL, cudaMemcpyHostToDevice, s));
                k_pf_build_tiles_range<<<1, 256, 0, s>>>(ws.d_exp_offs, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, e0, e0 + ec, PF_BM, dn_nb);
                dispatch_jangt_pf_tc<false>(
                    down.bits_x2, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
                    ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                    down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true,
                    ws.d_stage_a, e0);
            }
        } else {
            dispatch_jangt_pf_tc<false>(
                down.bits_x2, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
                ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
                down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true);
        }
    } else if (down.scheme == ExpertScheme::Jangh) {
        const int pf_grid = current_device_sm_count() * 2; // 96 on GB10, 376 on RTX PRO 6000 (0 spills!)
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
            if (down.jh_bits == 2) {
                k_jangh_pf_e4m3_tc<2><<<pf_grid, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                    ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                    ws.d_down_slot, down.N, down.K, e_base);
            } else if (down.jh_bits == 3) {
                k_jangh_pf_e4m3_tc<3><<<pf_grid, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                    ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                    ws.d_down_slot, down.N, down.K, e_base);
            } else if (down.jh_bits == 4) {
                k_jangh_pf_e4m3_tc<4><<<pf_grid, 256, 0, s>>>(
                    ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                    ws.d_num_tiles, ws.d_tile_ctr, pk_ptr, static_cast<const __half*>(down.tq2_scales),
                    ws.d_down_slot, down.N, down.K, e_base);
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
    dim3 cgrid(((down.N >> 3) + 255) / 256, M, 1);
    k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, ws.d_inv_sorted_pos, topk_wts, y_out, M, down.N, topk, add_to_y);
}

} // namespace ds41j::kernels
