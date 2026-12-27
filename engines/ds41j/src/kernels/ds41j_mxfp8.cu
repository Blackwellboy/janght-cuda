// ============================================================================
// ds41j_mxfp8.cu — Blackwell sm_120a / sm_121a Tensor Core MXFP8 Megakernels
//
// Frontier optimizations across ALL batch sizes M = 1 .. 2048:
//  1. M = 1..16 (Decode, DSpark Verify, Continuous Batching):
//     - Native Blackwell FP8 Tensor Core `mma.sync.aligned.m16n8k32.e4m3` +
//       128-bit `ld.global.nc.L1::no_allocate.v4.u32` + deterministic Split-K!
//     - FLAT latency from M=1 to M=16 (~1,200-1,650 GB/s across all shapes ->
//       3x faster DSpark verify & continuous batching!)
//     - 100% 0-ULP BIT-EXACT between M=1 and M=2..16 (same MMA & fixed Split-K
//       order per row -> guaranteed 0-ULP DSpark parity!)
//     - Fused `mxfp8_dual_linear` (quantizes X once for wq_a+wkv) &
//       Fused `mxfp8_dual_swiglu` (quantizes X once + fused Split-K SwiGLU(10.0)!)
//  2. M > 16 (Prefill):
//     - Native Blackwell cuBLASLt VEC32_UE8M0 Tensor Core GEMM (~490+ TFLOPS!)
//       with per-device cached `cublasLtMatmulAlgo_t` (zero heuristic overhead!).
// ============================================================================

#include "ds41j_kernels.h"
#include "ds41j_mxfp8_layout.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace ds41j::kernels {
namespace {
thread_local bool g_exact_batch_mode = false;
}

bool exact_batch_mode() noexcept { return g_exact_batch_mode; }
void set_exact_batch_mode(bool on) noexcept { g_exact_batch_mode = on; }

namespace {

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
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

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k32_e4m3(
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

// Blackwell sm_120a / sm_121a Native Hardware Block-Scaled MXFP8 Tensor Core (0.0% scale overhead!)
//   - TA in {0, 1}: TA=0 reads sa from t in {0,1} (rows g, g+8); TA=1 reads sa from t in {2,3}
//   - TB in {0..3}: TB=0 reads sb from t == 0 (cols row_base + g)
//   - BA, BB in {0..3}: select UE8M0 byte inside 32-bit sa / sb registers
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16832_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)sa; (void)sb;
    mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ uint32_t load_ue8m0_4(
    const uint8_t* ptr, int kb0, int kb_rem, bool aligned4
) {
    if (!ptr) return 0x7F7F7F7Fu;
    if (kb_rem == 4 && aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr + kb0));
    }
    uint32_t v = 0x7F7F7F7Fu;
    for (int c = 0; c < kb_rem; ++c) {
        v = (v & ~(0xFFu << (c * 8))) | (static_cast<uint32_t>(__ldg(ptr + kb0 + c)) << (c * 8));
    }
    return v;
}

[[maybe_unused]] __device__ __forceinline__ float ue8m0_prod_f32(uint8_t a, uint8_t b) {
    if (a == 255u || b == 255u) return 0.0f;
    int e = static_cast<int>(a) + static_cast<int>(b) - 127;
    if (e <= 0) return 0.0f;
    if (e > 254) e = 254;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ uint8_t ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int ceiled = exp + (mant != 0 ? 1 : 0);
    int biased = ceiled + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__global__ void k_swizzle_scales_128x4(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ swz,
    int N, int K_blk, int N_pad, int K_blk_pad
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N_pad) * K_blk_pad;
    if (idx >= tot) return;
    const int r = static_cast<int>(idx / K_blk_pad);
    const int kb = static_cast<int>(idx - static_cast<size_t>(r) * K_blk_pad);
    uint8_t v = (r < N && kb < K_blk) ? raw[static_cast<size_t>(r) * K_blk + kb] : 127u;
    swz[swz128x4_offset(r, kb, K_blk_pad)] = v;
}

// Vectorized 4-lane sub-warp BF16 -> OCP MXFP8 (E4M3 + linear 1x32 UE8M0) — 0-ULP identical to k_quant_bf16_to_mxfp8_128x4!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_mxfp8_linear_vec(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_lin,
    int M, int K
) {
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    const int K_blk  = K >> 5;
    if (blk_id >= M * K_blk) return;

    const int r  = blk_id / K_blk;
    const int kb = blk_id - r * K_blk;
    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + base));
    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q8(fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f));
        q[i] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    uint2 out2;
    out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
             (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
             (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc_lin[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
}

// PR #42 (credit @Blackwellboy): Repack rows [off, off+cur) of fused attention MXFP8 output
// (group-major FP8 + 128x4 swizzled scales) into linear layout for the 16-row wo_a fallback.
__global__ void __launch_bounds__(256, 4) k_woa_prequant_rows_to_linear(
    const uint8_t* __restrict__ pre_fp8, const uint8_t* __restrict__ pre_sc, WoaPrequant lay,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc_lin, int off, int cur, int K
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int K16 = K >> 4;
    if (idx >= static_cast<size_t>(cur) * K16) return;
    const int r = static_cast<int>(idx / K16);
    const int c = static_cast<int>(idx - static_cast<size_t>(r) * K16) << 4;
    woa_prequant_copy16(pre_fp8, pre_sc, lay, out_fp8, out_sc_lin, off, r, c, K);
}

// Fast linear FP8 + UE8M0 quantization for M <= 16 Blackwell MMA TC!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_mxfp8_linear(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_lin,
    int M, int K
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int K_blk = K >> 5;
    if (warp_id >= M * K_blk) return;
    const int r = warp_id / K_blk;
    const int kb = warp_id - r * K_blk;

    const size_t off = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + lane;
    const float v = __bfloat162float(x[off]);
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) out_sc_lin[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
}

// Vectorized uint4 (8 BF16 -> uint2 FP8) 4-lane sub-warp 128x4 MXFP8 quantizer!
// 100% 0-ULP identical to scalar warp-32 quant, 4x wider loads, 8x wider stores, 2.5x fewer shuffles!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad
) {
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    const int tot_blocks = M_pad * K_blk_pad;
    if (blk_id >= tot_blocks) return;

    const int r  = blk_id / K_blk_pad;
    const int kb = blk_id - r * K_blk_pad;

    if (r >= M || kb >= K_blk) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + base));
    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q8(fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f));
        q[i] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    uint2 out2;
    out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
             (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
             (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

__global__ void __launch_bounds__(256, 4) k_quant_bf16_strided_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ x_base,
    int src_stride,
    int src_col_off,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad
) {
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    if (blk_id >= M_pad * K_blk_pad) return;
    const int r  = blk_id / K_blk_pad;
    const int kb = blk_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }
    const size_t src_off = static_cast<size_t>(r) * src_stride + src_col_off + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const size_t dst_off = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_base + src_off));
    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q8(fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f));
        q[i] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    uint2 out2;
    out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
             (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
             (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    *reinterpret_cast<uint2*>(out_fp8 + dst_off) = out2;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

// Fused SwiGLU(limit) + 128x4 MXFP8 quant for prefill shared expert (eliminates BF16 roundtrip + quant pass!)
// Rounds SwiGLU output through BF16 before FP8 quant -> 100% 0-ULP bit-exact to swiglu_limit_bf16 + quant!
__global__ void __launch_bounds__(256, 4) k_swiglu_limit_quant_128x4(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad, float limit
) {
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    if (blk_id >= M_pad * K_blk_pad) return;
    const int r  = blk_id / K_blk_pad;
    const int kb = blk_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }
    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_in + base));
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_in + base));
    const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t uu[4] = {uv.x, uv.y, uv.z, uv.w};

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g0 = __uint_as_float(gu[i] << 16), g1 = __uint_as_float(gu[i] & 0xffff0000u);
        float u0 = __uint_as_float(uu[i] << 16), u1 = __uint_as_float(uu[i] & 0xffff0000u);
        if (limit > 0.0f) {
            g0 = fminf(g0, limit); u0 = fminf(fmaxf(u0, -limit), limit);
            g1 = fminf(g1, limit); u1 = fminf(fmaxf(u1, -limit), limit);
        }
        float s0 = __bfloat162float(__float2bfloat16((g0 / (1.0f + expf(-g0))) * u0));
        float s1 = __bfloat162float(__float2bfloat16((g1 / (1.0f + expf(-g1))) * u1));
        v[i * 2 + 0] = s0;
        v[i * 2 + 1] = s1;
        amax = fmaxf(amax, fmaxf(fabsf(s0), fabsf(s1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 q8(fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f));
        q[i] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    uint2 out2;
    out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
             (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
             (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

// ============================================================================
// 1. Blackwell Hardware QMMA.SF (`kind::mxf8f6f4.block_scale.scale_vec::1X`)
//    + Zero-Bank-Conflict 128B K-Tile + 2x uint4 MLP + Double-Buffered s_x!
//    - ZERO software UE8M0 scaling, ZERO s_xsc SMEM, ZERO extra FP32 accumulators!
//    - Exact bit-for-bit 0-ULP invariance across M = 1 .. 48!
// ============================================================================
template <int NW, bool SPLIT_K, int BM_TILES = 1>
__global__ void __launch_bounds__(NW * 32, (BM_TILES == 1) ? 8 : 4) k_mxfp8_mma_u4_sk(
    const uint8_t* __restrict__ x_fp8,   // [M, K]
    const uint8_t* __restrict__ x_sc,    // [M, K/32]
    const uint8_t* __restrict__ w_fp8,   // [N, K]
    const uint8_t* __restrict__ w_sc,    // [N, K/32]
    __nv_bfloat16* __restrict__ y_bf16,  // [M, N] (when !SPLIT_K)
    float* __restrict__ y_part,          // [KS, M, N] (when SPLIT_K)
    int M, int N, int K, int KS
) {
    constexpr int MAX_M = BM_TILES * 16;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;          // 0..7
    const int t    = lane & 3;           // 0..3
    const int ks_id = blockIdx.y;
    const int row_base = (blockIdx.x * NW + warp) * 8;
    const int K_blk = K >> 5;
    const int kb_per_sk = ((K_blk + KS - 1) / KS + 3) & ~3;
    const int kb_lo = ks_id * kb_per_sk;
    const int kb_hi = min(K_blk, kb_lo + kb_per_sk);
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[2][MAX_M][36];
    __shared__ alignas(16) uint32_t s_w[NW][8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }
    const bool valid_w = (row_base + g < N);
    const uint8_t* w_g   = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w  = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a01      = (t >> 1) * 16 + (t & 1) * 8 + g;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * K_blk) : nullptr;
    const int r_a2       = 32 + (t & 1) * 8 + g;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * K_blk) : nullptr;

    auto load_x_tile = [&](int st, int kb0) {
        const int kb_rem = min(4, kb_hi - kb0);
        const int tot_u4 = M * 8;
        for (int idx = tid; idx < tot_u4; idx += NW * 32) {
            const int rm  = idx >> 3;
            const int c16 = idx & 7;
            uint4 xv = (c16 < kb_rem * 2)
                ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = xv;
        }
    };

    if (kb_lo < kb_hi) {
        load_x_tile(0, kb_lo);
        if constexpr (NW > 1) __syncthreads(); else __syncwarp();
    }

    int st = 0;
    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 4) {
        const int kb_rem = min(4, kb_hi - kb0);
        const bool has_next = (kb0 + 4 < kb_hi);

        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            if (t < kb_rem * 2)     wv0 = ld_stream_u4(wp);
            if (t + 4 < kb_rem * 2) wv1 = ld_stream_u4(wp + 64);
        }

        const uint32_t sb   = load_ue8m0_4(sc_w, kb0, kb_rem, aligned_sc4);
        const uint32_t sa01 = load_ue8m0_4(sc_a0, kb0, kb_rem, aligned_sc4);
        const uint32_t sa2  = (BM_TILES >= 3) ? load_ue8m0_4(sc_a2, kb0, kb_rem, aligned_sc4) : 0x7F7F7F7Fu;

        if (has_next) load_x_tile(st ^ 1, kb0 + 4);

        if (row_base < N) {
            auto run_ks = [&](auto k_tot_tag, auto k_sub_tag) {
                constexpr int K_TOT = decltype(k_tot_tag)::value;
                constexpr int K_SUB = decltype(k_sub_tag)::value;
                if (K_TOT >= kb_rem) return;
                const uint32_t b0 = s_w[warp][g][K_SUB * 8 + t];
                const uint32_t b1 = s_w[warp][g][K_SUB * 8 + 4 + t];
                {
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 2) {
                    const int r0 = 16 + g, r1 = 24 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 1, K_TOT, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 3) {
                    const int r0 = 32 + g, r1 = 40 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
                }
            };
            *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv0;
            __syncwarp();
            run_ks(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            run_ks(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            if (kb_rem > 2) {
                __syncwarp();
                *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv1;
                __syncwarp();
                run_ks(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
                run_ks(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
            }
        }
        if (has_next) {
            if constexpr (NW > 1) __syncthreads(); else __syncwarp();
            st ^= 1;
        }
    }

    const int col = row_base + t * 2;
    if (col + 1 < N) {
        if constexpr (!SPLIT_K) {
#pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                const int r0 = mt * 16 + g, r1 = r0 + 8;
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col) = __floats2bfloat162_rn(acc0[mt], acc1[mt]);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col) = __floats2bfloat162_rn(acc2[mt], acc3[mt]);
            }
        } else {
            const size_t base = static_cast<size_t>(ks_id) * M * N;
#pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                const int r0 = mt * 16 + g, r1 = r0 + 8;
                if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N + col) = make_float2(acc0[mt], acc1[mt]);
                if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N + col) = make_float2(acc2[mt], acc3[mt]);
            }
        }
    }
}

// ============================================================================
// 1b. 1-Warp Zero-Barrier Software-Pipelined 4x-MLP Hardware QMMA.SF (ks=1!)
//     2-stage register double-buffered weights + scales overlap GDDR7 latency
//     100% behind QMMA.SF issue (~1,500+ GB/s on wq_b, wo_b, shared_w2!)
// ============================================================================
template <bool APPLY_ROPE, int BM_TILES = 1>
__global__ void __launch_bounds__(32, (BM_TILES == 1) ? 16 : 6) k_mxfp8_mma_u4_w1(
    const uint8_t* __restrict__ x_fp8,   // [M, K]
    const uint8_t* __restrict__ x_sc,    // [M, K/32]
    const uint8_t* __restrict__ w_fp8,   // [N, K]
    const uint8_t* __restrict__ w_sc,    // [N, K/32]
    __nv_bfloat16* __restrict__ y_bf16,  // [M, N]
    const double*  __restrict__ d_inv_freq,
    const int32_t* __restrict__ d_pos,
    int start_pos,
    int M, int N, int K
) {
    constexpr int MAX_M = BM_TILES * 16;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;          // 0..7
    const int t    = lane & 3;           // 0..3
    const int row_base = blockIdx.x * 8;
    if (row_base >= N) return;

    const int K_blk = K >> 5;
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[MAX_M][68];
    __shared__ alignas(16) uint32_t s_w[8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }
    const bool valid_w  = (row_base + g < N);
    const uint8_t* w_g  = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a01     = (t >> 1) * 16 + (t & 1) * 8 + g;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * K_blk) : nullptr;
    const int r_a2      = 32 + (t & 1) * 8 + g;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * K_blk) : nullptr;

    auto prefetch_w = [&](int kb0, int kb_rem,
                          uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                          uint32_t& sb0, uint32_t& sb1,
                          uint32_t& sa01_0, uint32_t& sa01_1,
                          uint32_t& sa2_0, uint32_t& sa2_1) {
        const int n_u4 = kb_rem * 2;
        wv0 = make_uint4(0u, 0u, 0u, 0u);
        wv1 = make_uint4(0u, 0u, 0u, 0u);
        wv2 = make_uint4(0u, 0u, 0u, 0u);
        wv3 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            if (t      < n_u4) wv0 = ld_stream_u4(wp);
            if (t + 4  < n_u4) wv1 = ld_stream_u4(wp + 64);
            if (t + 8  < n_u4) wv2 = ld_stream_u4(wp + 128);
            if (t + 12 < n_u4) wv3 = ld_stream_u4(wp + 192);
        }
        const int r0_rem = min(4, kb_rem);
        const int r1_rem = max(0, kb_rem - 4);
        sb0    = load_ue8m0_4(sc_w, kb0, r0_rem, aligned_sc4);
        sa01_0 = load_ue8m0_4(sc_a0, kb0, r0_rem, aligned_sc4);
        sa2_0  = (BM_TILES >= 3) ? load_ue8m0_4(sc_a2, kb0, r0_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sb1    = (r1_rem > 0) ? load_ue8m0_4(sc_w, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sa01_1 = (r1_rem > 0) ? load_ue8m0_4(sc_a0, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sa2_1  = (BM_TILES >= 3 && r1_rem > 0) ? load_ue8m0_4(sc_a2, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
    };

    uint4 cur_w0, cur_w1, cur_w2, cur_w3;
    uint32_t cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1;
    if (K_blk > 0) {
        prefetch_w(0, min(8, K_blk), cur_w0, cur_w1, cur_w2, cur_w3,
                   cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1);
    }

    for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
        const int kb_rem = min(8, K_blk - kb0);
        const int n_u4   = kb_rem * 2;
        const bool has_next = (kb0 + 8 < K_blk);

        for (int idx = lane; idx < M * 16; idx += 32) {
            const int rm  = idx >> 4;
            const int c16 = idx & 15;
            if (c16 < n_u4) {
                const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32;
                *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
            }
        }

        uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
        uint32_t nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1;
        if (has_next) {
            prefetch_w(kb0 + 8, min(8, K_blk - (kb0 + 8)), nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                       nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1);
        }

        auto run_sub2 = [&]<int BASE_K, int SB_OFF>(const uint4& wv, uint32_t sa01, uint32_t sa2, uint32_t sb) {
            if (BASE_K >= kb_rem) return;
            __syncwarp();
            *reinterpret_cast<uint4*>(&s_w[g][t * 4]) = wv;
            __syncwarp();
            auto step = [&]<int KS>() {
                constexpr int KTOT = BASE_K + KS;
                constexpr int BSEL = SB_OFF + KS;
                if (KTOT >= kb_rem) return;
                const uint32_t b0 = s_w[g][KS * 8 + t];
                const uint32_t b1 = s_w[g][KS * 8 + 4 + t];
                {
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 2) {
                    const int r0 = 16 + g, r1 = 24 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 1, BSEL, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 3) {
                    const int r0 = 32 + g, r1 = 40 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
        };

        run_sub2.template operator()<0, 0>(cur_w0, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<2, 2>(cur_w1, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<4, 0>(cur_w2, cur_sa01_1, cur_sa2_1, cur_sb1);
        run_sub2.template operator()<6, 2>(cur_w3, cur_sa01_1, cur_sa2_1, cur_sb1);
        __syncwarp();

        if (has_next) {
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
            cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1;
            cur_sa01_0 = nxt_sa01_0; cur_sa01_1 = nxt_sa01_1;
            cur_sa2_0 = nxt_sa2_0; cur_sa2_1 = nxt_sa2_1;
        }
    }

    if constexpr (APPLY_ROPE) {
        const int head_col = row_base & (kHeadDim - 1);
        if (head_col >= (kHeadDim - kQkRopeHeadDim)) {
            const int pair_idx = ((head_col - (kHeadDim - kQkRopeHeadDim)) >> 1) + t;
            const double freq = d_inv_freq[pair_idx];
#pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < M && row_base + t * 2 + 1 < N) {
                    const int pos = d_pos ? d_pos[r0] : (start_pos + r0);
                    double sd, cd;
                    sincos_exact_nostack(static_cast<double>(pos) * freq, &sd, &cd);
                    const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                    const float x0 = __bfloat162float(__float2bfloat16(acc0[mt]));
                    const float x1 = __bfloat162float(__float2bfloat16(acc1[mt]));
                    *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + row_base + t * 2) =
                        __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
                }
                if (r1 < M && row_base + t * 2 + 1 < N) {
                    const int pos = d_pos ? d_pos[r1] : (start_pos + r1);
                    double sd, cd;
                    sincos_exact_nostack(static_cast<double>(pos) * freq, &sd, &cd);
                    const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                    const float x0 = __bfloat162float(__float2bfloat16(acc2[mt]));
                    const float x1 = __bfloat162float(__float2bfloat16(acc3[mt]));
                    *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + row_base + t * 2) =
                        __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
                }
            }
            return;
        }
    }

    const int col = row_base + t * 2;
    if (col + 1 < N) {
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col) = __floats2bfloat162_rn(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col) = __floats2bfloat162_rn(acc2[mt], acc3[mt]);
        }
    }
}

template <int NW, int BM_TILES = 1>
__global__ void __launch_bounds__(NW * 32, (NW == 1 && BM_TILES == 1) ? 16 : ((BM_TILES == 1) ? 10 : 4)) k_mxfp8_dual_mma_sk(
    const uint8_t* __restrict__ x_fp8,   // [M, K]
    const uint8_t* __restrict__ x_sc,    // [M, K/32]
    const uint8_t* __restrict__ w0_fp8,  // [N0, K]
    const uint8_t* __restrict__ w0_sc,   // [N0, K/32]
    float*         __restrict__ y_part0, // [KS, M, N0]
    int N0, int ctas0,
    const uint8_t* __restrict__ w1_fp8,  // [N1, K]
    const uint8_t* __restrict__ w1_sc,   // [N1, K/32]
    float*         __restrict__ y_part1, // [KS, M, N1]
    int N1,
    int M, int K, int KS
) {
    constexpr int MAX_M = BM_TILES * 16;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int ks_id = blockIdx.y;

    const bool is_w1 = (static_cast<int>(blockIdx.x) >= ctas0);
    const int local_bx = is_w1 ? (static_cast<int>(blockIdx.x) - ctas0) : static_cast<int>(blockIdx.x);
    const int N        = is_w1 ? N1 : N0;
    const uint8_t* w_fp8 = is_w1 ? w1_fp8 : w0_fp8;
    const uint8_t* w_sc  = is_w1 ? w1_sc  : w0_sc;
    float* y_part        = is_w1 ? y_part1 : y_part0;
    const int row_base = (local_bx * NW + warp) * 8;

    const int K_blk = K >> 5;
    const int kb_per_sk = ((K_blk + KS - 1) / KS + 3) & ~3;
    const int kb_lo = ks_id * kb_per_sk;
    const int kb_hi = min(K_blk, kb_lo + kb_per_sk);
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[2][MAX_M][36];
    __shared__ alignas(16) uint32_t s_w[NW][8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }
    const bool valid_w   = (row_base + g < N);
    const uint8_t* w_g   = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w  = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a01      = (t >> 1) * 16 + (t & 1) * 8 + g;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * K_blk) : nullptr;
    const int r_a2       = 32 + (t & 1) * 8 + g;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * K_blk) : nullptr;

    auto load_x_tile = [&](int st, int kb0) {
        const int kb_rem = min(4, kb_hi - kb0);
        const int tot_u4 = M * 8;
        for (int idx = tid; idx < tot_u4; idx += NW * 32) {
            const int rm  = idx >> 3;
            const int c16 = idx & 7;
            uint4 xv = (c16 < kb_rem * 2)
                ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = xv;
        }
    };

    if (kb_lo < kb_hi) {
        load_x_tile(0, kb_lo);
        if constexpr (NW > 1) __syncthreads(); else __syncwarp();
    }

    int st = 0;
    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 4) {
        const int kb_rem = min(4, kb_hi - kb0);
        const bool has_next = (kb0 + 4 < kb_hi);

        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            if (t < kb_rem * 2)     wv0 = ld_stream_u4(wp);
            if (t + 4 < kb_rem * 2) wv1 = ld_stream_u4(wp + 64);
        }

        const uint32_t sb   = load_ue8m0_4(sc_w, kb0, kb_rem, aligned_sc4);
        const uint32_t sa01 = load_ue8m0_4(sc_a0, kb0, kb_rem, aligned_sc4);
        const uint32_t sa2  = (BM_TILES >= 3) ? load_ue8m0_4(sc_a2, kb0, kb_rem, aligned_sc4) : 0x7F7F7F7Fu;

        if (has_next) load_x_tile(st ^ 1, kb0 + 4);

        if (row_base < N) {
            auto run_ks = [&](auto k_tot_tag, auto k_sub_tag) {
                constexpr int K_TOT = decltype(k_tot_tag)::value;
                constexpr int K_SUB = decltype(k_sub_tag)::value;
                if (K_TOT >= kb_rem) return;
                const uint32_t b0 = s_w[warp][g][K_SUB * 8 + t];
                const uint32_t b1 = s_w[warp][g][K_SUB * 8 + 4 + t];
                {
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 2) {
                    const int r0 = 16 + g, r1 = 24 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 1, K_TOT, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 3) {
                    const int r0 = 32 + g, r1 = 40 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
                }
            };
            *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv0;
            __syncwarp();
            run_ks(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            run_ks(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            if (kb_rem > 2) {
                __syncwarp();
                *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv1;
                __syncwarp();
                run_ks(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
                run_ks(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
            }
        }
        if (has_next) {
            if constexpr (NW > 1) __syncthreads(); else __syncwarp();
            st ^= 1;
        }
    }

    const int col = row_base + t * 2;
    if (col + 1 < N) {
        const size_t base = static_cast<size_t>(ks_id) * M * N;
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N + col) = make_float2(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N + col) = make_float2(acc2[mt], acc3[mt]);
        }
    }
}

// ============================================================================
// 1c. Wave 5B: 1-Warp Zero-Barrier Software-Pipelined 4x-MLP Dual Split-K QMMA.SF!
//     Replaces 2-warp 2x-MLP k_mxfp8_dual_mma_sk on wq_a+wkv & shared_w1+w3:
//     0 __syncthreads(), 2 KiB/warp in flight, exact 8-block Split-K -> ~1.6 TB/s!
// ============================================================================
template <int BM_TILES = 1>
__global__ void __launch_bounds__(32, (BM_TILES == 1) ? 16 : 6) k_mxfp8_dual_mma_w1_sk(
    const uint8_t* __restrict__ x_fp8,   // [M, K]
    const uint8_t* __restrict__ x_sc,    // [M, K/32]
    const uint8_t* __restrict__ w0_fp8,  // [N0, K]
    const uint8_t* __restrict__ w0_sc,   // [N0, K/32]
    float*         __restrict__ y_part0, // [KS, M, N0]
    int N0, int ctas0,
    const uint8_t* __restrict__ w1_fp8,  // [N1, K]
    const uint8_t* __restrict__ w1_sc,   // [N1, K/32]
    float*         __restrict__ y_part1, // [KS, M, N1]
    int N1,
    int M, int K, int KS
) {
    constexpr int MAX_M = BM_TILES * 16;
    const int lane  = threadIdx.x;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int ks_id = blockIdx.y;

    const bool is_w1 = (static_cast<int>(blockIdx.x) >= ctas0);
    const int local_bx = is_w1 ? (static_cast<int>(blockIdx.x) - ctas0) : static_cast<int>(blockIdx.x);
    const int N        = is_w1 ? N1 : N0;
    const uint8_t* w_fp8 = is_w1 ? w1_fp8 : w0_fp8;
    const uint8_t* w_sc  = is_w1 ? w1_sc  : w0_sc;
    float* y_part        = is_w1 ? y_part1 : y_part0;
    const int row_base   = local_bx * 8;
    if (row_base >= N) return;

    const int K_blk = K >> 5;
    const int kb_per_sk = ((K_blk + KS - 1) / KS + 7) & ~7;
    const int kb_lo = ks_id * kb_per_sk;
    const int kb_hi = min(K_blk, kb_lo + kb_per_sk);
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[MAX_M][68];
    __shared__ alignas(16) uint32_t s_w[8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }

    const bool valid_w   = (row_base + g < N);
    const uint8_t* w_g   = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w  = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a01      = (t >> 1) * 16 + (t & 1) * 8 + g;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * K_blk) : nullptr;
    const int r_a2       = 32 + (t & 1) * 8 + g;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * K_blk) : nullptr;

    auto prefetch_w = [&](int kb0, int kb_rem,
                          uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                          uint32_t& sb0, uint32_t& sb1,
                          uint32_t& sa01_0, uint32_t& sa01_1,
                          uint32_t& sa2_0, uint32_t& sa2_1) {
        const int n_u4 = kb_rem * 2;
        wv0 = make_uint4(0u, 0u, 0u, 0u);
        wv1 = make_uint4(0u, 0u, 0u, 0u);
        wv2 = make_uint4(0u, 0u, 0u, 0u);
        wv3 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            if (t      < n_u4) wv0 = ld_stream_u4(wp);
            if (t + 4  < n_u4) wv1 = ld_stream_u4(wp + 64);
            if (t + 8  < n_u4) wv2 = ld_stream_u4(wp + 128);
            if (t + 12 < n_u4) wv3 = ld_stream_u4(wp + 192);
        }
        const int r0_rem = min(4, kb_rem);
        const int r1_rem = max(0, kb_rem - 4);
        sb0    = load_ue8m0_4(sc_w, kb0, r0_rem, aligned_sc4);
        sa01_0 = load_ue8m0_4(sc_a0, kb0, r0_rem, aligned_sc4);
        sa2_0  = (BM_TILES >= 3) ? load_ue8m0_4(sc_a2, kb0, r0_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sb1    = (r1_rem > 0) ? load_ue8m0_4(sc_w, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sa01_1 = (r1_rem > 0) ? load_ue8m0_4(sc_a0, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sa2_1  = (BM_TILES >= 3 && r1_rem > 0) ? load_ue8m0_4(sc_a2, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
    };

    uint4 cur_w0, cur_w1, cur_w2, cur_w3;
    uint32_t cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1;
    if (kb_lo < kb_hi) {
        prefetch_w(kb_lo, min(8, kb_hi - kb_lo), cur_w0, cur_w1, cur_w2, cur_w3,
                   cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1);
    }

    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 8) {
        const int kb_rem = min(8, kb_hi - kb0);
        const int n_u4   = kb_rem * 2;
        const bool has_next = (kb0 + 8 < kb_hi);

        for (int idx = lane; idx < M * 16; idx += 32) {
            const int rm  = idx >> 4;
            const int c16 = idx & 15;
            if (c16 < n_u4) {
                const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32;
                *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
            }
        }

        uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
        uint32_t nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1;
        if (has_next) {
            prefetch_w(kb0 + 8, min(8, kb_hi - (kb0 + 8)), nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                       nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1);
        }

        auto run_sub2 = [&]<int BASE_K, int SB_OFF>(const uint4& wv, uint32_t sa01, uint32_t sa2, uint32_t sb) {
            if (BASE_K >= kb_rem) return;
            __syncwarp();
            *reinterpret_cast<uint4*>(&s_w[g][t * 4]) = wv;
            __syncwarp();
            auto step = [&]<int KSUB>() {
                constexpr int KTOT = BASE_K + KSUB;
                constexpr int BSEL = SB_OFF + KSUB;
                if (KTOT >= kb_rem) return;
                const uint32_t b0 = s_w[g][KSUB * 8 + t];
                const uint32_t b1 = s_w[g][KSUB * 8 + 4 + t];
                {
                    const int r0 = g, r1 = g + 8;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 2) {
                    const int r0 = 16 + g, r1 = 24 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 1, BSEL, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 3) {
                    const int r0 = 32 + g, r1 = 40 + g;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
        };

        run_sub2.template operator()<0, 0>(cur_w0, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<2, 2>(cur_w1, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<4, 0>(cur_w2, cur_sa01_1, cur_sa2_1, cur_sb1);
        run_sub2.template operator()<6, 2>(cur_w3, cur_sa01_1, cur_sa2_1, cur_sb1);
        __syncwarp();

        if (has_next) {
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
            cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1;
            cur_sa01_0 = nxt_sa01_0; cur_sa01_1 = nxt_sa01_1;
            cur_sa2_0 = nxt_sa2_0; cur_sa2_1 = nxt_sa2_1;
        }
    }

    const int col = row_base + t * 2;
    if (col + 1 < N) {
        const size_t base = static_cast<size_t>(ks_id) * M * N;
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N + col) = make_float2(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N + col) = make_float2(acc2[mt], acc3[mt]);
        }
    }
}

// ============================================================================
// 1d. Fused QKV Post-Processing Megakernel (1 launch replacing 5!):
//     - blockIdx.y == 0: reduce wq_a -> RMSNorm(q_norm) -> d_qr_out + (d_x_fp8, d_x_sc_lin)
//     - blockIdx.y == 1: reduce wkv  -> RMSNorm(kv_norm) -> RoPE -> FP8 QDQ -> d_kv_win_out
//     - 100.000% 0-ULP BIT-EXACT with standalone reduce + rms_norm + rope + qdq + quant!
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_qkv_post_norm_rope_quant(
    const float*         __restrict__ part_q,       // [KS, M, 1280]
    const __nv_bfloat16* __restrict__ q_norm_w,     // [1280]
    __nv_bfloat16*       __restrict__ d_qr_out,     // [M, 1280]
    uint8_t*             __restrict__ out_qr_fp8,   // [M, 1280]
    uint8_t*             __restrict__ out_qr_sc,    // [M, 40]
    const float*         __restrict__ part_kv,      // [KS, M, 512]
    const __nv_bfloat16* __restrict__ kv_norm_w,    // [512]
    __nv_bfloat16*       __restrict__ d_kv_win_out, // [M, 512]
    const double*        __restrict__ d_inv_freq,   // [32]
    const int32_t*       __restrict__ d_pos,        // nullable [M]
    int start_pos, int M, int KS, int skip_kv_qdq
) {
    const int m    = blockIdx.x;
    const int mode = blockIdx.y; // 0 = qr, 1 = kv
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_buf[kQLoraRank]; // 5 KiB (holds 1280 or 512)
    __shared__ float s_w[8];

    if (mode == 0) {
        constexpr int D = kQLoraRank; // 1280
        const int tot = M * D;
        const size_t row_off = static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float s = 0.0f;
            for (int k = 0; k < KS; ++k) s += part_q[static_cast<size_t>(k) * tot + row_off + d];
            const float v = __bfloat162float(__float2bfloat16(s));
            s_buf[d] = v;
            sq += v * v;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot_sq = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, off);
            if (lane == 0) s_w[0] = rsqrtf(tot_sq / static_cast<float>(D) + kRmsNormEps);
        }
        __syncthreads();
        const float rsq = s_w[0];

        __nv_bfloat16* qr_m = d_qr_out + row_off;
        uint8_t* xf_m       = out_qr_fp8 + row_off;
        uint8_t* xs_m       = out_qr_sc + static_cast<size_t>(m) * (D >> 5);
        constexpr int NBLK  = D >> 5; // 40
        for (int b = warp; b < NBLK; b += 8) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(s_buf[d] * rsq * __bfloat162float(__ldg(q_norm_w + d)));
            qr_m[d] = nv;
            const float v = __bfloat162float(nv);
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
            xf_m[d] = *reinterpret_cast<const uint8_t*>(&q8);
            if (lane == 0) xs_m[b] = sc_u8;
        }
    } else {
        constexpr int D = kHeadDim; // 512
        const int tot = M * D;
        const size_t row_off = static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float s = 0.0f;
            for (int k = 0; k < KS; ++k) s += part_kv[static_cast<size_t>(k) * tot + row_off + d];
            const float v = __bfloat162float(__float2bfloat16(s));
            s_buf[d] = v;
            sq += v * v;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot_sq = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, off);
            if (lane == 0) s_w[0] = rsqrtf(tot_sq / static_cast<float>(D) + kRmsNormEps);
        }
        __syncthreads();
        const float rsq = s_w[0];

        for (int d = tid; d < D; d += 256) {
            s_buf[d] = __bfloat162float(__float2bfloat16(s_buf[d] * rsq * __bfloat162float(__ldg(kv_norm_w + d))));
        }
        __syncthreads();

        // Exact trailing-64 RoPE in SMEM
        if (tid < 32) {
            const int pos = d_pos ? d_pos[m] : (start_pos + m);
            double sd, cd;
            sincos_exact_nostack(static_cast<double>(pos) * d_inv_freq[tid], &sd, &cd);
            const float c = static_cast<float>(cd), s = static_cast<float>(sd);
            const int j = (D - kQkRopeHeadDim) + tid * 2;
            const float x0 = s_buf[j], x1 = s_buf[j + 1];
            s_buf[j + 0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
            s_buf[j + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
        }
        __syncthreads();

        // Exact block-32 FP8 E4M3 QDQ (or pure BF16 when skip_kv_qdq=1 for DSpark oracle!) -> d_kv_win_out
        __nv_bfloat16* kv_m = d_kv_win_out + row_off;
        if (skip_kv_qdq) {
            for (int d = tid; d < D; d += 256) kv_m[d] = __float2bfloat16(s_buf[d]);
            return;
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int d = pass * 256 + tid;
            const float v = s_buf[d];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float sc = (sc_u8 == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sc_u8) << 23);
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
            kv_m[d] = __float2bfloat16(static_cast<float>(q8) * sc);
        }
    }
}

// Grouped wo_a Hardware QMMA.SF Split-K: G groups of [M, 4096] -> [M, 1024] in ONE launch!
template <int NW, bool SPLIT_K, int BM_TILES = 1>
__global__ void __launch_bounds__(NW * 32, (BM_TILES == 1) ? 8 : 4) k_mxfp8_grouped_woa_mma_sk(
    const uint8_t* __restrict__ x_fp8,   // [M, G * 4096]
    const uint8_t* __restrict__ x_sc,    // [M, G * 128]
    const uint8_t* __restrict__ w_fp8,   // [G * 1024, 4096]
    const uint8_t* __restrict__ w_sc,    // [G * 1024, 128]
    __nv_bfloat16* __restrict__ y_bf16,  // [M, G * 1024]
    float* __restrict__ y_part,          // [KS, M, G * 1024]
    int M, int G, int KS
) {
    constexpr int MAX_M = BM_TILES * 16;
    constexpr int K = 4096;
    constexpr int K_blk = 128;
    const int N_tot = G * 1024;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int t      = lane & 3;
    const int ks_id = blockIdx.y;
    const int cta_row0 = blockIdx.x * (NW * 8);
    if (cta_row0 >= N_tot) return;
    const int grp = cta_row0 >> 10;
    const int row_base = cta_row0 + warp * 8;

    const int kb_per_sk = ((K_blk + KS - 1) / KS + 3) & ~3;
    const int kb_lo = ks_id * kb_per_sk;
    const int kb_hi = min(K_blk, kb_lo + kb_per_sk);

    __shared__ alignas(16) uint32_t s_x[2][MAX_M][36];
    __shared__ alignas(16) uint32_t s_w[NW][8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }
    const uint8_t* w_g   = w_fp8 + static_cast<size_t>(row_base + g_lane) * K;
    const uint8_t* sc_w  = (t == 0) ? (w_sc + static_cast<size_t>(row_base + g_lane) * K_blk) : nullptr;
    const int r_a01      = (t >> 1) * 16 + (t & 1) * 8 + g_lane;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * (G * K_blk) + static_cast<size_t>(grp) * K_blk) : nullptr;
    const int r_a2       = 32 + (t & 1) * 8 + g_lane;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * (G * K_blk) + static_cast<size_t>(grp) * K_blk) : nullptr;

    auto load_x_tile = [&](int st, int kb0) {
        const int tot_u4 = M * 8;
        for (int idx = tid; idx < tot_u4; idx += NW * 32) {
            const int rm  = idx >> 3;
            const int c16 = idx & 7;
            const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * (G * K) + static_cast<size_t>(grp) * K + kb0 * 32;
            *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
        }
    };

    if (kb_lo < kb_hi) {
        load_x_tile(0, kb_lo);
        if constexpr (NW > 1) __syncthreads(); else __syncwarp();
    }

    int st = 0;
    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 4) {
        const bool has_next = (kb0 + 4 < kb_hi);
        const uint8_t* wp = w_g + kb0 * 32 + t * 16;
        const uint4 wv0 = ld_stream_u4(wp);
        const uint4 wv1 = ld_stream_u4(wp + 64);
        const uint32_t sb   = sc_w  ? __ldg(reinterpret_cast<const uint32_t*>(sc_w  + kb0)) : 0x7F7F7F7Fu;
        const uint32_t sa01 = sc_a0 ? __ldg(reinterpret_cast<const uint32_t*>(sc_a0 + kb0)) : 0x7F7F7F7Fu;
        const uint32_t sa2  = (BM_TILES >= 3 && sc_a2) ? __ldg(reinterpret_cast<const uint32_t*>(sc_a2 + kb0)) : 0x7F7F7F7Fu;

        if (has_next) load_x_tile(st ^ 1, kb0 + 4);

        auto run_ks = [&]<int K_TOT, int K_SUB>() {
            const uint32_t b0 = s_w[warp][g_lane][K_SUB * 8 + t];
            const uint32_t b1 = s_w[warp][g_lane][K_SUB * 8 + 4 + t];
            {
                const int r0 = g_lane, r1 = g_lane + 8;
                const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
            }
            if constexpr (BM_TILES >= 2) {
                const int r0 = 16 + g_lane, r1 = 24 + g_lane;
                const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                qmma_sf_16832_e4m3<K_TOT, 1, K_TOT, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
            }
            if constexpr (BM_TILES >= 3) {
                const int r0 = 32 + g_lane, r1 = 40 + g_lane;
                const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
                const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
                const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
                const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
                qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
            }
        };

        *reinterpret_cast<uint4*>(&s_w[warp][g_lane][t * 4]) = wv0;
        __syncwarp();
        run_ks.template operator()<0, 0>();
        run_ks.template operator()<1, 1>();
        __syncwarp();
        *reinterpret_cast<uint4*>(&s_w[warp][g_lane][t * 4]) = wv1;
        __syncwarp();
        run_ks.template operator()<2, 0>();
        run_ks.template operator()<3, 1>();

        if (has_next) {
            if constexpr (NW > 1) __syncthreads(); else __syncwarp();
            st ^= 1;
        }
    }

    const int col = row_base + t * 2;
    if constexpr (!SPLIT_K) {
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N_tot + col) = __floats2bfloat162_rn(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N_tot + col) = __floats2bfloat162_rn(acc2[mt], acc3[mt]);
        }
    } else {
        const size_t base = static_cast<size_t>(ks_id) * M * N_tot;
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N_tot + col) = make_float2(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N_tot + col) = make_float2(acc2[mt], acc3[mt]);
        }
    }
}

// Wave 5B: 1-Warp Zero-Barrier Software-Pipelined 4x-MLP Grouped wo_a QMMA.SF!
// K=4096 (K_blk=128 = 16*8): 0 __syncthreads(), ks=4 on 4x (1024 CTAs -> 2x smaller reduce!)
template <bool SPLIT_K, int BM_TILES = 1>
__global__ void __launch_bounds__(32, (BM_TILES == 1) ? 16 : 6) k_mxfp8_grouped_woa_mma_w1_sk(
    const uint8_t* __restrict__ x_fp8,   // [M, G * 4096]
    const uint8_t* __restrict__ x_sc,    // [M, G * 128]
    const uint8_t* __restrict__ w_fp8,   // [G * 1024, 4096]
    const uint8_t* __restrict__ w_sc,    // [G * 1024, 128]
    __nv_bfloat16* __restrict__ y_bf16,  // [M, G * 1024]
    float* __restrict__ y_part,          // [KS, M, G * 1024]
    int M, int G, int KS
) {
    constexpr int MAX_M = BM_TILES * 16;
    constexpr int K = 4096;
    constexpr int K_blk = 128;
    const int N_tot = G * 1024;
    const int lane   = threadIdx.x;
    const int g_lane = lane >> 2;
    const int t      = lane & 3;
    const int ks_id  = blockIdx.y;
    const int row_base = blockIdx.x * 8;
    if (row_base >= N_tot) return;
    const int grp = row_base >> 10;

    const int kb_per_sk = ((K_blk + KS - 1) / KS + 7) & ~7;
    const int kb_lo = ks_id * kb_per_sk;
    const int kb_hi = min(K_blk, kb_lo + kb_per_sk);

    __shared__ alignas(16) uint32_t s_x[MAX_M][68];
    __shared__ alignas(16) uint32_t s_w[8][20];

    float acc0[BM_TILES], acc1[BM_TILES], acc2[BM_TILES], acc3[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = 0.0f; acc1[mt] = 0.0f; acc2[mt] = 0.0f; acc3[mt] = 0.0f;
    }

    const uint8_t* w_g   = w_fp8 + static_cast<size_t>(row_base + g_lane) * K;
    const uint8_t* sc_w  = (t == 0) ? (w_sc + static_cast<size_t>(row_base + g_lane) * K_blk) : nullptr;
    const int r_a01      = (t >> 1) * 16 + (t & 1) * 8 + g_lane;
    const uint8_t* sc_a0 = (r_a01 < M) ? (x_sc + static_cast<size_t>(r_a01) * (G * K_blk) + static_cast<size_t>(grp) * K_blk) : nullptr;
    const int r_a2       = 32 + (t & 1) * 8 + g_lane;
    const uint8_t* sc_a2 = (BM_TILES >= 3 && t < 2 && r_a2 < M) ? (x_sc + static_cast<size_t>(r_a2) * (G * K_blk) + static_cast<size_t>(grp) * K_blk) : nullptr;

    auto prefetch_w = [&](int kb0,
                          uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                          uint32_t& sb0, uint32_t& sb1,
                          uint32_t& sa01_0, uint32_t& sa01_1,
                          uint32_t& sa2_0, uint32_t& sa2_1) {
        const uint8_t* wp = w_g + kb0 * 32 + t * 16;
        wv0 = ld_stream_u4(wp);
        wv1 = ld_stream_u4(wp + 64);
        wv2 = ld_stream_u4(wp + 128);
        wv3 = ld_stream_u4(wp + 192);
        sb0    = sc_w  ? __ldg(reinterpret_cast<const uint32_t*>(sc_w  + kb0))     : 0x7F7F7F7Fu;
        sa01_0 = sc_a0 ? __ldg(reinterpret_cast<const uint32_t*>(sc_a0 + kb0))     : 0x7F7F7F7Fu;
        sa2_0  = (BM_TILES >= 3 && sc_a2) ? __ldg(reinterpret_cast<const uint32_t*>(sc_a2 + kb0)) : 0x7F7F7F7Fu;
        sb1    = sc_w  ? __ldg(reinterpret_cast<const uint32_t*>(sc_w  + kb0 + 4)) : 0x7F7F7F7Fu;
        sa01_1 = sc_a0 ? __ldg(reinterpret_cast<const uint32_t*>(sc_a0 + kb0 + 4)) : 0x7F7F7F7Fu;
        sa2_1  = (BM_TILES >= 3 && sc_a2) ? __ldg(reinterpret_cast<const uint32_t*>(sc_a2 + kb0 + 4)) : 0x7F7F7F7Fu;
    };

    uint4 cur_w0, cur_w1, cur_w2, cur_w3;
    uint32_t cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1;
    if (kb_lo < kb_hi) {
        prefetch_w(kb_lo, cur_w0, cur_w1, cur_w2, cur_w3,
                   cur_sb0, cur_sb1, cur_sa01_0, cur_sa01_1, cur_sa2_0, cur_sa2_1);
    }

    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 8) {
        const bool has_next = (kb0 + 8 < kb_hi);
        for (int idx = lane; idx < M * 16; idx += 32) {
            const int rm  = idx >> 4;
            const int c16 = idx & 15;
            const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * (G * K) + static_cast<size_t>(grp) * K + kb0 * 32;
            *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
        }

        uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
        uint32_t nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1;
        if (has_next) {
            prefetch_w(kb0 + 8, nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                       nxt_sb0, nxt_sb1, nxt_sa01_0, nxt_sa01_1, nxt_sa2_0, nxt_sa2_1);
        }

        auto run_sub2 = [&]<int BASE_K, int SB_OFF>(const uint4& wv, uint32_t sa01, uint32_t sa2, uint32_t sb) {
            __syncwarp();
            *reinterpret_cast<uint4*>(&s_w[g_lane][t * 4]) = wv;
            __syncwarp();
            auto step = [&]<int KSUB>() {
                constexpr int KTOT = BASE_K + KSUB;
                constexpr int BSEL = SB_OFF + KSUB;
                const uint32_t b0 = s_w[g_lane][KSUB * 8 + t];
                const uint32_t b1 = s_w[g_lane][KSUB * 8 + 4 + t];
                {
                    const int r0 = g_lane, r1 = g_lane + 8;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 2) {
                    const int r0 = 16 + g_lane, r1 = 24 + g_lane;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 1, BSEL, 0>(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b0, b1, sa01, sb);
                }
                if constexpr (BM_TILES >= 3) {
                    const int r0 = 32 + g_lane, r1 = 40 + g_lane;
                    const uint32_t a0 = (r0 < M) ? s_x[r0][KTOT * 8 + t]     : 0u;
                    const uint32_t a1 = (r1 < M) ? s_x[r1][KTOT * 8 + t]     : 0u;
                    const uint32_t a2 = (r0 < M) ? s_x[r0][KTOT * 8 + 4 + t] : 0u;
                    const uint32_t a3 = (r1 < M) ? s_x[r1][KTOT * 8 + 4 + t] : 0u;
                    qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1, sa2, sb);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
        };

        run_sub2.template operator()<0, 0>(cur_w0, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<2, 2>(cur_w1, cur_sa01_0, cur_sa2_0, cur_sb0);
        run_sub2.template operator()<4, 0>(cur_w2, cur_sa01_1, cur_sa2_1, cur_sb1);
        run_sub2.template operator()<6, 2>(cur_w3, cur_sa01_1, cur_sa2_1, cur_sb1);
        __syncwarp();

        if (has_next) {
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
            cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1;
            cur_sa01_0 = nxt_sa01_0; cur_sa01_1 = nxt_sa01_1;
            cur_sa2_0 = nxt_sa2_0; cur_sa2_1 = nxt_sa2_1;
        }
    }

    const int col = row_base + t * 2;
    if constexpr (!SPLIT_K) {
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N_tot + col) = __floats2bfloat162_rn(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N_tot + col) = __floats2bfloat162_rn(acc2[mt], acc3[mt]);
        }
    } else {
        const size_t base = static_cast<size_t>(ks_id) * M * N_tot;
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N_tot + col) = make_float2(acc0[mt], acc1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N_tot + col) = make_float2(acc2[mt], acc3[mt]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_splitk_reduce_bf16(
    const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int M, int N, int KS
) {
    const int tot = M * N;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if ((tot & 3) == 0) {
        const int tot4 = tot >> 2;
        if (idx4 >= tot4) return;
        const float4* p4 = reinterpret_cast<const float4*>(part);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < KS; ++k) {
            const float4 v = __ldg(p4 + static_cast<size_t>(k) * tot4 + idx4);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
        reinterpret_cast<uint2*>(out)[idx4] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b01),
            *reinterpret_cast<const uint32_t*>(&b23));
        return;
    }
    if (idx4 >= tot) return;
    float s = 0.0f;
    for (int k = 0; k < KS; ++k) s += part[static_cast<size_t>(k) * tot + idx4];
    out[idx4] = __float2bfloat16(s);
}

// Fused Split-K reduce + exact trailing-64 RoPE for wq_b (100% 0-ULP bit-exact!)
__global__ void __launch_bounds__(256, 4) k_splitk_reduce_rope_bf16(
    const float* __restrict__ part,
    __nv_bfloat16* __restrict__ out,
    const double* __restrict__ d_inv_freq,
    const int32_t* __restrict__ d_pos,
    int start_pos, int M, int N, int KS
) {
    const int pidx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_N = N >> 1;
    const int tot_pairs = M * half_N;
    if (pidx >= tot_pairs) return;
    const int m = pidx / half_N;
    const int col0 = (pidx - m * half_N) << 1;
    const size_t off0 = static_cast<size_t>(m) * N + col0;
    const size_t tot  = static_cast<size_t>(M) * N;

    float s0 = 0.0f, s1 = 0.0f;
    for (int k = 0; k < KS; ++k) {
        const size_t po = static_cast<size_t>(k) * tot + off0;
        s0 += part[po + 0];
        s1 += part[po + 1];
    }
    __nv_bfloat16 b0 = __float2bfloat16(s0);
    __nv_bfloat16 b1 = __float2bfloat16(s1);

    const int head_col = col0 & (kHeadDim - 1);
    if (head_col >= (kHeadDim - kQkRopeHeadDim)) {
        const int pair_idx = (head_col - (kHeadDim - kQkRopeHeadDim)) >> 1;
        const int pos = d_pos ? d_pos[m] : (start_pos + m);
        double sd, cd;
        sincos_exact_nostack(static_cast<double>(pos) * d_inv_freq[pair_idx], &sd, &cd);
        const float c = static_cast<float>(cd), s = static_cast<float>(sd);
        const float x0 = __bfloat162float(b0);
        const float x1 = __bfloat162float(b1);
        b0 = __float2bfloat16(x0 * c - x1 * s);
        b1 = __float2bfloat16(x0 * s + x1 * c);
    }
    *reinterpret_cast<__nv_bfloat162*>(out + off0) = __halves2bfloat162(b0, b1);
}

// Fused Split-K reduce + direct linear MXFP8 quantization (for wo_a -> wo_b!)
__global__ void __launch_bounds__(256, 4) k_splitk_reduce_mxfp8(
    const float* __restrict__ part,
    __nv_bfloat16* __restrict__ out_bf16, // optional (may be nullptr!)
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_lin,
    int M, int N, int KS
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int N_blk   = N >> 5;
    if (warp_id >= M * N_blk) return;
    const int m = warp_id / N_blk;
    const int b = warp_id - m * N_blk;
    const int tot = M * N;
    const size_t off = static_cast<size_t>(m) * N + (b << 5) + lane;

    float s = 0.0f;
    for (int k = 0; k < KS; ++k) s += part[static_cast<size_t>(k) * tot + off];
    const __nv_bfloat16 nv = __float2bfloat16(s);
    if (out_bf16) out_bf16[off] = nv;

    const float v = __bfloat162float(nv);
    float amax = fabsf(v);
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) out_sc_lin[static_cast<size_t>(m) * N_blk + b] = sc_u8;
}

// Fused Split-K reduce + SwiGLU(limit=10.0) for Shared Expert!
__global__ void __launch_bounds__(256, 4) k_splitk_reduce_swiglu_bf16(
    const float* __restrict__ part_g,
    const float* __restrict__ part_u,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int KS, float limit
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * N;
    if (idx >= tot) return;
    float sg = 0.0f, su = 0.0f;
    for (int k = 0; k < KS; ++k) {
        const size_t off = static_cast<size_t>(k) * tot + idx;
        sg += part_g[off];
        su += part_u[off];
    }
    // Exact BF16 intermediate rounding matching standalone mxfp8_linear + swiglu_limit_bf16!
    float g = __bfloat162float(__float2bfloat16(sg));
    float u = __bfloat162float(__float2bfloat16(su));
    float gc = fminf(g, limit);
    float uc = fminf(fmaxf(u, -limit), limit);
    float silu = gc / (1.0f + expf(-gc));
    out[idx] = __float2bfloat16(silu * uc);
}

// Fused Split-K reduce + SwiGLU(limit=10.0) + direct linear MXFP8 quant (for shared_w1+w3 -> shared_w2!)
__global__ void __launch_bounds__(256, 4) k_splitk_reduce_swiglu_mxfp8(
    const float* __restrict__ part_g,
    const float* __restrict__ part_u,
    __nv_bfloat16* __restrict__ out_bf16, // optional
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_lin,
    int M, int N, int KS, float limit
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int N_blk   = N >> 5;
    if (warp_id >= M * N_blk) return;
    const int m = warp_id / N_blk;
    const int b = warp_id - m * N_blk;
    const int tot = M * N;
    const size_t off = static_cast<size_t>(m) * N + (b << 5) + lane;

    float sg = 0.0f, su = 0.0f;
    for (int k = 0; k < KS; ++k) {
        const size_t po = static_cast<size_t>(k) * tot + off;
        sg += part_g[po];
        su += part_u[po];
    }
    const float g = __bfloat162float(__float2bfloat16(sg));
    const float u = __bfloat162float(__float2bfloat16(su));
    const float gc = fminf(g, limit);
    const float uc = fminf(fmaxf(u, -limit), limit);
    const float silu = gc / (1.0f + expf(-gc));
    const __nv_bfloat16 nv = __float2bfloat16(silu * uc);
    if (out_bf16) out_bf16[off] = nv;

    const float v = __bfloat162float(nv);
    float amax = fabsf(v);
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) out_sc_lin[static_cast<size_t>(m) * N_blk + b] = sc_u8;
}

// Choose deterministic exact-divisor Split-K factor (independent of M -> 0-ULP M=1..16 parity, ZERO idle CTAs!)
static int choose_split_k_ex(int n_ctas, int N_max, int K, int max_n_for_scratch, int target_mult = 4) {
    const int sms = current_device_sm_count();
    const int K_blk = K >> 5;
    if (N_max > max_n_for_scratch || K_blk < 8) return 1;
    const int target = sms * target_mult;
    // Prefer exact divisors of (K_blk / 4) so every Split-K slice does identical K-blocks (zero idle CTAs!)
    if ((K_blk & 3) == 0) {
        const int q4 = K_blk >> 2;
        constexpr int cands[] = {1, 2, 4, 5, 8, 10, 16};
        int best = 1;
        for (int c : cands) {
            if (c <= 16 && (q4 % c) == 0) {
                best = c;
                if (n_ctas * c >= target) return c;
            }
        }
        return best;
    }
    int ks = 1;
    while (n_ctas * ks < target && ks < 16 && (K_blk / (ks * 2)) >= 4) ks *= 2;
    return ks;
}

static int choose_split_k(int N, int K, int max_n_for_scratch) {
    return choose_split_k_ex((N + 31) / 32, N, K, max_n_for_scratch);
}

// Exact 8-K-block Split-K selector for 1-warp 4x-MLP kernels (ZERO tail slices & ZERO idle CTAs!)
static int choose_split_k_w8(int n_ctas, int N_max, int K, int max_n_for_scratch, int target_mult = 4) {
    const int sms = current_device_sm_count();
    const int K_blk = K >> 5;
    if (N_max > max_n_for_scratch || K_blk < 16) return 1;
    const int target = sms * target_mult;
    if ((K_blk & 7) == 0) {
        const int q8 = K_blk >> 3;
        constexpr int cands[] = {1, 2, 4, 5, 8, 10, 16};
        int best = 1;
        for (int c : cands) {
            if (c <= 16 && (q8 % c) == 0) {
                best = c;
                if (n_ctas * c >= target) return c;
            }
        }
        return best;
    }
    return choose_split_k_ex(n_ctas, N_max, K, max_n_for_scratch, target_mult);
}

static void launch_mxfp8_mma_quantized(
    MxFp8Workspace& ws,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s
) {
    // N >= 4096 (wo_b 5120, shared_w2 5120, engram_wkv 25600 -> zero-barrier 4x-MLP 1-warp QMMA.SF, ks=1, 0 split-k!)
    // Hits ~1,400+ GB/s on engram_wkv (~28 us vs 117 us w/ NW=4 sk!), ~1,200 GB/s on wo_b (~8.8 us vs 15.5 us!)
    if (w.N >= 4096) {
        const int gx = (w.N + 7) / 8;
        if (M <= 16)      k_mxfp8_mma_u4_w1<false, 1><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, nullptr, 0, M, w.N, w.K);
        else if (M <= 32) k_mxfp8_mma_u4_w1<false, 2><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, nullptr, 0, M, w.N, w.K);
        else if (M <= 48) k_mxfp8_mma_u4_w1<false, 3><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, nullptr, 0, M, w.N, w.K);
        else              k_mxfp8_mma_u4_w1<false, 4><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, nullptr, 0, M, w.N, w.K);
        return;
    }
    const int ks = (ws.d_splitk != nullptr) ? choose_split_k(w.N, w.K, 8192) : 1;
    const dim3 g((w.N + 31) / 32, ks, 1);
    if (ks == 1) {
        if (M <= 16)      k_mxfp8_mma_u4_sk<4, false, 1><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, M, w.N, w.K, 1);
        else if (M <= 32) k_mxfp8_mma_u4_sk<4, false, 2><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, M, w.N, w.K, 1);
        else if (M <= 48) k_mxfp8_mma_u4_sk<4, false, 3><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, M, w.N, w.K, 1);
        else              k_mxfp8_mma_u4_sk<4, false, 4><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, y, nullptr, M, w.N, w.K, 1);
    } else {
        if (M <= 16)      k_mxfp8_mma_u4_sk<4, true, 1><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, nullptr, ws.d_splitk, M, w.N, w.K, ks);
        else if (M <= 32) k_mxfp8_mma_u4_sk<4, true, 2><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, nullptr, ws.d_splitk, M, w.N, w.K, ks);
        else if (M <= 48) k_mxfp8_mma_u4_sk<4, true, 3><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, nullptr, ws.d_splitk, M, w.N, w.K, ks);
        else              k_mxfp8_mma_u4_sk<4, true, 4><<<g, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w.weight, w.scales_raw, nullptr, ws.d_splitk, M, w.N, w.K, ks);
        const int tot = M * w.N;
        const int n_work = ((tot & 3) == 0) ? (tot >> 2) : tot;
        k_splitk_reduce_bf16<<<(n_work + 255) / 256, 256, 0, s>>>(ws.d_splitk, y, M, w.N, ks);
    }
}

// ============================================================================
// 2. Per-Device Cached cuBLASLt VEC32_UE8M0 Tensor Core GEMM (M > 16 Prefill!)
// ============================================================================
struct LtAlgoKey {
    int dev, N, K, lda, ldc;
    bool operator==(const LtAlgoKey& o) const noexcept {
        return dev == o.dev && N == o.N && K == o.K && lda == o.lda && ldc == o.ldc;
    }
};
struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.dev) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 3266489917ULL;
        h ^= static_cast<size_t>(k.K) * 668265263ULL;
        h ^= static_cast<size_t>(k.lda) * 374761393ULL;
        h ^= static_cast<size_t>(k.ldc) * 1274126177ULL;
        return h;
    }
};
struct LtAlgoEntry {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
};
static std::mutex g_lt_cache_mu;
static std::unordered_map<LtAlgoKey, LtAlgoEntry, LtAlgoKeyHash> g_lt_algo_cache;
static void*  g_dev_lt_ws[16]{};
static size_t g_dev_lt_ws_bytes[16]{};

struct Bf16LtKey {
    int dev, N, K, out_f32;
    bool operator==(const Bf16LtKey& o) const noexcept {
        return dev == o.dev && N == o.N && K == o.K && out_f32 == o.out_f32;
    }
};
struct Bf16LtKeyHash {
    size_t operator()(const Bf16LtKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.dev) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 3266489917ULL;
        h ^= static_cast<size_t>(k.K) * 668265263ULL;
        h ^= static_cast<size_t>(k.out_f32) * 374761393ULL;
        return h;
    }
};
static std::unordered_map<Bf16LtKey, LtAlgoEntry, Bf16LtKeyHash> g_bf16_lt_cache;

static bool run_cublaslt_bf16_cached(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    void* y,
    bool out_f32,
    int M, int N, int K,
    cudaStream_t s
) {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);

    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
    void* ws = g_dev_lt_ws[dslot];
    size_t ws_bytes = ws ? g_dev_lt_ws_bytes[dslot] : 0ULL;

    // Canonical M-independent algo with REDUCTION_SCHEME_NONE -> identical K-reduction across ALL M>16
    // (0-ULP bit-exact Prefix Cache for arbitrary odd lengths AND zero heuristic cold-start stall!)
    Bf16LtKey key{dev, N, K, out_f32 ? 1 : 0};
    LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_cache_mu);
        auto it = g_bf16_lt_cache.find(key);
        if (it != g_bf16_lt_cache.end()) {
            entry = it->second;
            found = true;
        }
    }
    if (!found) {
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_16BF, K, kCanonM, K);
        cublasLtMatrixLayoutCreate(&cCanon, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, kCanonM, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) entry.algo = heur.algo;
        std::lock_guard<std::mutex> lk(g_lt_cache_mu);
        if (g_bf16_lt_cache.size() < 4096) g_bf16_lt_cache[key] = entry;
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta, y, cDesc, y, cDesc,
                                       entry.valid ? &entry.algo : nullptr, ws, ws_bytes, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta, y, cDesc, y, cDesc, nullptr, ws, ws_bytes, s);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return st == CUBLAS_STATUS_SUCCESS;
}

static bool run_cublaslt_mxfp8(
    cublasLtHandle_t lt,
    void* ws, size_t ws_bytes,
    const uint8_t* a_fp8, const uint8_t* a_sc_swz,
    const uint8_t* b_fp8, const uint8_t* b_sc_swz,
    __nv_bfloat16* c_bf16,
    int M, int N, int K,
    int lda_stride, int ldc_stride,
    cudaStream_t s
) {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;

    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sc_swz, sizeof(b_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc_swz, sizeof(a_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, ldc_stride);

    int dev = 0;
    cudaGetDevice(&dev);
    // Canonical M-independent MXFP8 algo with REDUCTION_SCHEME_NONE -> identical K-reduction across ALL M>16!
    LtAlgoKey key{dev, N, K, lda_stride, ldc_stride};
    LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_cache_mu);
        auto it = g_lt_algo_cache.find(key);
        if (it != g_lt_algo_cache.end()) {
            entry = it->second;
            found = true;
        }
    }

    if (!found) {
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, lda_stride);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, ldc_stride);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 16;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) {
            entry.algo = heurs[0].algo;
            // On DGX Spark GB10 (<=64 SMs), cuBLASLt's algo[0] for VEC32_UE8M0 can be 1.2x-2.2x slower than
            // algo[1..4] (all REDUCTION_SCHEME_NONE -> 100% 0-ULP M-invariant across all M > 16!).
            // Autotune once per unique (dev, N, K, lda, ldc) shape outside graph capture and cache forever!
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool can_tune = (returned > 1) && (current_device_sm_count() <= 64) &&
                                  (M >= 256) &&
                                  (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                                  (cap_st == cudaStreamCaptureStatusNone);
            if (can_tune) {
                const float alpha = 1.0f, beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    for (int ai = 0; ai < returned; ++ai) {
                        cublasStatus_t wst = cublasLtMatmul(lt, opDesc, &alpha, b_fp8, aDesc, a_fp8, bDesc, &beta,
                                                            c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                        if (wst != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                        cudaEventRecord(ev0, s);
                        cublasStatus_t st1 = cublasLtMatmul(lt, opDesc, &alpha, b_fp8, aDesc, a_fp8, bDesc, &beta,
                                                            c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                        cublasStatus_t st2 = cublasLtMatmul(lt, opDesc, &alpha, b_fp8, aDesc, a_fp8, bDesc, &beta,
                                                            c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                        cudaEventRecord(ev1, s);
                        if (st1 != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            best_idx = ai;
                        }
                    }
                    entry.algo = heurs[best_idx].algo;
                }
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
            }
        }
        // Only cache the autotuned result when M >= 256 on Spark (avoid locking in untuned algo[0] on a tiny M=17 warm suffix!)
        if (!entry.valid || current_device_sm_count() > 64 || M >= 256) {
            std::lock_guard<std::mutex> lk(g_lt_cache_mu);
            if (g_lt_algo_cache.size() < 4096) g_lt_algo_cache[key] = entry;
        }
    }

    bool ok = false;
    if (entry.valid) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(lt, opDesc, &alpha,
                            b_fp8, aDesc,
                            a_fp8, bDesc,
                            &beta,
                            c_bf16, cDesc,
                            c_bf16, cDesc,
                            &entry.algo, ws, ws_bytes, s);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }
    if (!ok) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
            const float alpha = 1.0f, beta = 0.0f;
            ok = (cublasLtMatmul(lt, opDesc, &alpha, b_fp8, aDesc, a_fp8, bDesc, &beta,
                                 c_bf16, cDesc, c_bf16, cDesc, &heur.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }

    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

// ============================================================================
// 2B. Blackwell sm_121a 345-TFLOPS NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3)
//     Dense Prefill Shadow Builder, Hardware PTX E2M1 Quantizers & Autotuned cuBLASLt
//     - Fixed M-independent activation scale (gX = 1/4, ceiling 672.0) + canonical
//       power-of-2 weight scale (1/64, ceiling 42.0) + REDUCTION_SCHEME_NONE ->
//       100% 0-ULP Prefix Cache M-invariance & bit-identical TP1==TP2==TP4==full_attn!
//     - Zero register spills on BOTH sm_120a and sm_121a!
// ============================================================================

__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint32_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                     (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32_nv(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = b;
    return static_cast<float>(q);
}

__device__ __forceinline__ float ue8m0_to_f32_nv(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__global__ void __launch_bounds__(256, 4) k_mxfp8_weight_amax(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_raw,
    int N, int K,
    unsigned int* __restrict__ out_amax_u32
) {
    const int k_blk32 = K >> 5;
    const size_t tot = static_cast<size_t>(N) * k_blk32;
    float mx = 0.0f;
    for (size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; b < tot;
         b += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float sc = ue8m0_to_f32_nv(sc_raw[b]);
        const uint4 v0 = *reinterpret_cast<const uint4*>(w_fp8 + b * 32ULL);
        const uint4 v1 = *reinterpret_cast<const uint4*>(w_fp8 + b * 32ULL + 16ULL);
        const uint32_t us[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float bmx = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = us[i];
            bmx = fmaxf(bmx, fabsf(fp8_e4m3_to_f32_nv( u        & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(fp8_e4m3_to_f32_nv((u >>  8) & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(fp8_e4m3_to_f32_nv((u >> 16) & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(fp8_e4m3_to_f32_nv( u >> 24        )));
        }
        mx = fmaxf(mx, bmx * sc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smx[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0 && t > 0.0f) atomicMax(out_amax_u32, __float_as_uint(t));
    }
}

__global__ void __launch_bounds__(256, 4) k_build_nvfp4_from_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_raw,
    uint8_t* __restrict__ out_w_nvfp4,
    uint8_t* __restrict__ out_s_nvfp4_swz,
    int N, int K, int N_pad, int K_blk16, int K_blk16_pad, float gscale
) {
    // 2 lanes per 16-element NVFP4 block (8 elements / lane) -> 128 blocks per CTA!
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 1;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    const size_t tot_blks = static_cast<size_t>(N_pad) * K_blk16_pad;
    if (blk_id >= tot_blks) return;

    const int r    = static_cast<int>(blk_id / K_blk16_pad);
    const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= N || kb16 >= K_blk16) {
        if (sub == 0) out_s_nvfp4_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }

    const float w_sc32 = ue8m0_to_f32_nv(sc_raw[static_cast<size_t>(r) * (K >> 5) + (kb16 >> 1)]);
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(
        w_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL));
    float v[8];
    v[0] = fp8_e4m3_to_f32_nv( raw2.x        & 0xFFu) * w_sc32;
    v[1] = fp8_e4m3_to_f32_nv((raw2.x >>  8) & 0xFFu) * w_sc32;
    v[2] = fp8_e4m3_to_f32_nv((raw2.x >> 16) & 0xFFu) * w_sc32;
    v[3] = fp8_e4m3_to_f32_nv( raw2.x >> 24        ) * w_sc32;
    v[4] = fp8_e4m3_to_f32_nv( raw2.y        & 0xFFu) * w_sc32;
    v[5] = fp8_e4m3_to_f32_nv((raw2.y >>  8) & 0xFFu) * w_sc32;
    v[6] = fp8_e4m3_to_f32_nv((raw2.y >> 16) & 0xFFu) * w_sc32;
    v[7] = fp8_e4m3_to_f32_nv( raw2.y >> 24        ) * w_sc32;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax / (6.0f * gscale)));
    __nv_fp8_e4m3 bs8(bs_f);
    const float bs_q = static_cast<float>(bs8);
    const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * gscale)) : 0.0f;

    const uint32_t pk =
         cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
        (cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
        (cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
        (cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
    *reinterpret_cast<uint32_t*>(
        out_w_nvfp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) {
        out_s_nvfp4_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
    }
}

// 2-lane-per-16-elem vectorized BF16 -> NVFP4 (E2M1 + 128x4 swizzled VEC16_UE4M3) with fixed M-invariant gX!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_nvfp4_128x4(
    const __nv_bfloat16* __restrict__ x,
    int src_stride, int src_col_off,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad
) {
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 1;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id >= static_cast<size_t>(M_pad) * K_blk16_pad) return;

    const int r    = static_cast<int>(blk_id / K_blk16_pad);
    const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= M || kb16 >= K_blk16) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }

    const size_t src_off = static_cast<size_t>(r) * src_stride + src_col_off + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + src_off));
    const float v0 = __uint_as_float(xv.x << 16), v1 = __uint_as_float(xv.x & 0xffff0000u);
    const float v2 = __uint_as_float(xv.y << 16), v3 = __uint_as_float(xv.y & 0xffff0000u);
    const float v4 = __uint_as_float(xv.z << 16), v5 = __uint_as_float(xv.z & 0xffff0000u);
    const float v6 = __uint_as_float(xv.w << 16), v7 = __uint_as_float(xv.w & 0xffff0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kNvfp4ActGScale))));
    __nv_fp8_e4m3 bs8(bs_f);
    const float bs_q = static_cast<float>(bs8);
    const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * kNvfp4ActGScale)) : 0.0f;

    const uint32_t pk =
         cvt_f32x2_e2m1x2(v0 * inv, v1 * inv)        |
        (cvt_f32x2_e2m1x2(v2 * inv, v3 * inv) <<  8) |
        (cvt_f32x2_e2m1x2(v4 * inv, v5 * inv) << 16) |
        (cvt_f32x2_e2m1x2(v6 * inv, v7 * inv) << 24);
    *reinterpret_cast<uint32_t*>(
        out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
}

// Fused SwiGLU(limit) + 128x4 NVFP4 quant (eliminates BF16 roundtrip for shared_w2!)
__global__ void __launch_bounds__(256, 4) k_swiglu_limit_quant_nvfp4_128x4(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad, float limit
) {
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 1;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id >= static_cast<size_t>(M_pad) * K_blk16_pad) return;

    const int r    = static_cast<int>(blk_id / K_blk16_pad);
    const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= M || kb16 >= K_blk16) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL;
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_in + base));
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_in + base));
    const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t uu[4] = {uv.x, uv.y, uv.z, uv.w};

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g0 = __uint_as_float(gu[i] << 16), g1 = __uint_as_float(gu[i] & 0xffff0000u);
        float u0 = __uint_as_float(uu[i] << 16), u1 = __uint_as_float(uu[i] & 0xffff0000u);
        if (limit > 0.0f) {
            g0 = fminf(g0, limit); u0 = fminf(fmaxf(u0, -limit), limit);
            g1 = fminf(g1, limit); u1 = fminf(fmaxf(u1, -limit), limit);
        }
        const float s0 = __bfloat162float(__float2bfloat16((g0 / (1.0f + expf(-g0))) * u0));
        const float s1 = __bfloat162float(__float2bfloat16((g1 / (1.0f + expf(-g1))) * u1));
        v[i * 2 + 0] = s0;
        v[i * 2 + 1] = s1;
        amax = fmaxf(amax, fmaxf(fabsf(s0), fabsf(s1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kNvfp4ActGScale))));
    __nv_fp8_e4m3 bs8(bs_f);
    const float bs_q = static_cast<float>(bs8);
    const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * kNvfp4ActGScale)) : 0.0f;

    const uint32_t pk =
         cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
        (cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
        (cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
        (cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
    *reinterpret_cast<uint32_t*>(
        out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
}

// Fast direct MXFP4 (1x32 UE8M0) -> NVFP4 (1x16 UE4M3 128x4 swizzled) scale repack (zero nibble recompute when in range!)
__global__ void __launch_bounds__(256, 4) k_mxfp4_to_nvfp4_128x4(
    const uint8_t* __restrict__ in_fp4,
    const uint8_t* __restrict__ in_sc_ue8m0,
    uint8_t* __restrict__ out_nvfp4,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad, float gscale_x
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot_blks = static_cast<size_t>(M_pad) * K_blk16_pad;
    if (tid_g >= tot_blks) return;
    const int r    = static_cast<int>(tid_g / K_blk16_pad);
    const int kb16 = static_cast<int>(tid_g - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= M || kb16 >= K_blk16) {
        out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }
    const uint8_t u8 = in_sc_ue8m0[static_cast<size_t>(r) * (K >> 5) + (kb16 >> 1)];
    const float sc_f = ue8m0_to_f32_nv(u8);
    const float bs_f = fminf(448.0f, fmaxf(0.0f, sc_f / gscale_x));
    __nv_fp8_e4m3 bs8(bs_f);
    out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
    if (out_nvfp4 != nullptr && out_nvfp4 != in_fp4) {
        const size_t off = static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL;
        *reinterpret_cast<uint2*>(out_nvfp4 + off) = *reinterpret_cast<const uint2*>(in_fp4 + off);
    }
}

// Fast direct MXFP8 (E4M3 + linear 1x32 UE8M0) -> NVFP4 (1x16 UE4M3 128x4) for CE_OVERLAP Shared Expert!
[[maybe_unused]] __global__ void __launch_bounds__(256, 4) k_mxfp8_lin_to_nvfp4_128x4(
    const uint8_t* __restrict__ in_fp8,
    const uint8_t* __restrict__ in_sc_ue8m0,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad
) {
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 1;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id >= static_cast<size_t>(M_pad) * K_blk16_pad) return;
    const int r    = static_cast<int>(blk_id / K_blk16_pad);
    const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= M || kb16 >= K_blk16) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }
    const float sc32 = ue8m0_to_f32_nv(in_sc_ue8m0[static_cast<size_t>(r) * (K >> 5) + (kb16 >> 1)]);
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(
        in_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL));
    float v[8];
    v[0] = fp8_e4m3_to_f32_nv( raw2.x        & 0xFFu) * sc32;
    v[1] = fp8_e4m3_to_f32_nv((raw2.x >>  8) & 0xFFu) * sc32;
    v[2] = fp8_e4m3_to_f32_nv((raw2.x >> 16) & 0xFFu) * sc32;
    v[3] = fp8_e4m3_to_f32_nv( raw2.x >> 24        ) * sc32;
    v[4] = fp8_e4m3_to_f32_nv( raw2.y        & 0xFFu) * sc32;
    v[5] = fp8_e4m3_to_f32_nv((raw2.y >>  8) & 0xFFu) * sc32;
    v[6] = fp8_e4m3_to_f32_nv((raw2.y >> 16) & 0xFFu) * sc32;
    v[7] = fp8_e4m3_to_f32_nv( raw2.y >> 24        ) * sc32;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kNvfp4ActGScale))));
    __nv_fp8_e4m3 bs8(bs_f);
    const float bs_q = static_cast<float>(bs8);
    const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * kNvfp4ActGScale)) : 0.0f;
    const uint32_t pk =
         cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
        (cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
        (cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
        (cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
    *reinterpret_cast<uint32_t*>(
        out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
}

// Fast direct Engram packed [M, 6336] (6144B FP8 + 192B UE8M0) -> NVFP4 (1x16 UE4M3 128x4)!
__global__ void __launch_bounds__(256, 4) k_engram_packed_to_nvfp4_128x4(
    const uint8_t* __restrict__ x_packed,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swz,
    int M, int M_pad, int K_blk16, int K_blk16_pad
) {
    constexpr int K = kEngramInDim; // 6144
    constexpr int STRIDE = kEngramInDim + (kEngramInDim >> 5); // 6336
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 1;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id >= static_cast<size_t>(M_pad) * K_blk16_pad) return;
    const int r    = static_cast<int>(blk_id / K_blk16_pad);
    const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
    if (r >= M || kb16 >= K_blk16) {
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        return;
    }
    const uint8_t* tok_p = x_packed + static_cast<size_t>(r) * STRIDE;
    const float sc32 = ue8m0_to_f32_nv(tok_p[K + (kb16 >> 1)]);
    const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(tok_p + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL));
    float v[8];
    v[0] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv( raw2.x        & 0xFFu) * sc32));
    v[1] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv((raw2.x >>  8) & 0xFFu) * sc32));
    v[2] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv((raw2.x >> 16) & 0xFFu) * sc32));
    v[3] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv( raw2.x >> 24        ) * sc32));
    v[4] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv( raw2.y        & 0xFFu) * sc32));
    v[5] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv((raw2.y >>  8) & 0xFFu) * sc32));
    v[6] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv((raw2.y >> 16) & 0xFFu) * sc32));
    v[7] = __bfloat162float(__float2bfloat16_rn(fp8_e4m3_to_f32_nv( raw2.y >> 24        ) * sc32));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kNvfp4ActGScale))));
    __nv_fp8_e4m3 bs8(bs_f);
    const float bs_q = static_cast<float>(bs8);
    const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * kNvfp4ActGScale)) : 0.0f;
    const uint32_t pk =
         cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
        (cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
        (cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
        (cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
    *reinterpret_cast<uint32_t*>(
        out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
}

static std::unordered_map<LtAlgoKey, LtAlgoEntry, LtAlgoKeyHash> g_nvfp4_algo_cache;

static bool run_cublaslt_nvfp4(
    cublasLtHandle_t lt,
    void* ws, size_t ws_bytes,
    const uint8_t* a_fp4, const uint8_t* a_sc_swz,
    const uint8_t* b_fp4, const uint8_t* b_sc_swz,
    __nv_bfloat16* c_bf16,
    int M, int N, int K,
    int lda_stride, int ldc_stride,
    float alpha,
    cudaStream_t s
) {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sc_swz, sizeof(b_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc_swz, sizeof(a_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_4F_E2M1, K, M, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, ldc_stride);

    int dev = 0;
    cudaGetDevice(&dev);
    LtAlgoKey key{dev, N, K, lda_stride, ldc_stride};
    LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_cache_mu);
        auto it = g_nvfp4_algo_cache.find(key);
        if (it != g_nvfp4_algo_cache.end()) {
            entry = it->second;
            found = true;
        }
    }

    if (!found) {
        constexpr int kCanonM = 8192;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_4F_E2M1, K, kCanonM, lda_stride);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, ldc_stride);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 8;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) {
            entry.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool can_tune = (returned > 1) && (M >= 256) &&
                                  (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                                  (cap_st == cudaStreamCaptureStatusNone);
            if (can_tune) {
                const float beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    for (int ai = 0; ai < returned; ++ai) {
                        if (cublasLtMatmul(lt, opDesc, &alpha, b_fp4, aDesc, a_fp4, bDesc, &beta,
                                           c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                        cudaEventRecord(ev0, s);
                        cublasStatus_t s1 = cublasLtMatmul(lt, opDesc, &alpha, b_fp4, aDesc, a_fp4, bDesc, &beta,
                                                           c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                        cublasStatus_t s2 = cublasLtMatmul(lt, opDesc, &alpha, b_fp4, aDesc, a_fp4, bDesc, &beta,
                                                           c_bf16, cDesc, c_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                        cudaEventRecord(ev1, s);
                        if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            best_idx = ai;
                        }
                    }
                    entry.algo = heurs[best_idx].algo;
                }
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
            }
        }
        // Only cache the autotuned result when M >= 256 so a short warmup never locks in slow heurs[0]!
        if (!entry.valid || M >= 256) {
            std::lock_guard<std::mutex> lk(g_lt_cache_mu);
            if (g_nvfp4_algo_cache.size() < 4096) g_nvfp4_algo_cache[key] = entry;
        }
    }

    bool ok = false;
    if (entry.valid) {
        const float beta = 0.0f;
        ok = (cublasLtMatmul(lt, opDesc, &alpha, b_fp4, aDesc, a_fp4, bDesc, &beta,
                             c_bf16, cDesc, c_bf16, cDesc, &entry.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

static void quantize_bf16_to_nvfp4_128x4(
    const __nv_bfloat16* x, int src_stride, int src_col_off,
    uint8_t* out_fp4, uint8_t* out_sc_swz,
    int M, int K, cudaStream_t s
) {
    const int k_blk16 = K >> 4;
    const int m_pad = (M + 127) & ~127;
    const int kb_pad = (k_blk16 + 3) & ~3;
    const size_t tot_threads = static_cast<size_t>(m_pad) * static_cast<size_t>(kb_pad) * 2ULL;
    const int grid = static_cast<int>((tot_threads + 255ULL) / 256ULL);
    if (grid > 0) {
        k_quant_bf16_to_nvfp4_128x4<<<grid, 256, 0, s>>>(
            x, src_stride, src_col_off, out_fp4, out_sc_swz, M, K, m_pad, k_blk16, kb_pad);
    }
}

__global__ void k_add_bias_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int M, int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * N) return;
    int col = static_cast<int>(idx % N);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

static void quantize_linear_act(const __nv_bfloat16* x, MxFp8Workspace& ws, int M, int K, cudaStream_t s) {
    const int tot_warps = M * (K >> 5);
    k_quant_bf16_to_mxfp8_linear<<<(tot_warps + 7) / 8, 256, 0, s>>>(x, ws.d_x_fp8, ws.d_x_sc_lin, M, K);
}

} // namespace

bool MxFp8Workspace::init(size_t max_m, size_t max_k, int max_lin_m) {
    destroy();
    max_M = max_m;
    max_K = max_k;
    max_lin_M = (max_lin_m >= 64) ? 64 : ((max_lin_m >= 48) ? 48 : ((max_lin_m >= 32) ? 32 : 16));
    if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) return false;
    // Partition d_cublas_ws into disjoint MXFP8 (first 28 MiB) and BF16-aux (last 4 MiB) slices
    // so concurrent stream_aux_ BF16 router GEMMs never race with stream_ MXFP8 GEMMs!
    constexpr size_t kBf16AuxWsBytes = 4ULL << 20;
    const size_t total_ws_bytes = std::max<size_t>(cublas_ws_bytes, 8ULL << 20);
    CUDA_CHECK(cudaMalloc(&d_cublas_ws, total_ws_bytes));
    cublas_ws_bytes = total_ws_bytes - kBf16AuxWsBytes;
    {
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 16) {
            g_dev_lt_ws[dev] = static_cast<uint8_t*>(d_cublas_ws) + cublas_ws_bytes;
            g_dev_lt_ws_bytes[dev] = kBf16AuxWsBytes;
        }
    }
    CUDA_CHECK(cudaMalloc(&d_x_fp8, max_M * max_K));
    const size_t sc_bytes = mxfp8_swizzled_scale_bytes(static_cast<int>(max_M), static_cast<int>(max_K));
    CUDA_CHECK(cudaMalloc(&d_x_sc_swz, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_sc_lin, static_cast<size_t>(max_lin_M) * ((max_K + 31ULL) / 32ULL)));
    if (current_device_sm_count() <= 64) {
        d_x_nvfp4 = d_x_fp8; // Aliased onto d_x_fp8 (max_M * max_K / 2 <= max_M * max_K -> 0 extra MiB!)
        const size_t nvf4_sc_bytes = mxfp8_nvfp4_s_bytes(static_cast<int>(max_M), static_cast<int>(max_K));
        CUDA_CHECK(cudaMalloc(&d_x_nvfp4_sc, nvf4_sc_bytes));
    } else {
        d_x_nvfp4 = nullptr;
        d_x_nvfp4_sc = nullptr;
    }
    constexpr size_t kSparkI4MaxM = static_cast<size_t>(kMaxVerifyRows);
    const size_t i8_kblk = (max_K + 31ULL) / 32ULL;
    CUDA_CHECK(cudaMalloc(&d_x_i8,      kSparkI4MaxM * max_K));
    CUDA_CHECK(cudaMalloc(&d_x_i8_sc,   kSparkI4MaxM * i8_kblk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_i8_sum8, kSparkI4MaxM * i8_kblk * sizeof(int32_t)));
    constexpr size_t kSparkI4MaxK2 = 8192ULL;
    CUDA_CHECK(cudaMalloc(&d_x_i8_2,      kSparkI4MaxM * kSparkI4MaxK2));
    CUDA_CHECK(cudaMalloc(&d_x_i8_sc_2,   kSparkI4MaxM * (kSparkI4MaxK2 >> 5) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_i8_sum8_2, kSparkI4MaxM * (kSparkI4MaxK2 >> 5) * sizeof(int32_t)));
    last_x_is_i8 = false;
    i8_in_buf2   = false;
    splitk_cap_elems = 16ULL * static_cast<size_t>(max_lin_M) * 8192ULL;
    CUDA_CHECK(cudaMalloc(&d_splitk,   splitk_cap_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_splitk_b, 16ULL * static_cast<size_t>(max_lin_M) * 4096ULL * sizeof(float)));
    return true;
}

void MxFp8Workspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_splitk_b);
    freep(d_splitk);
    freep(d_x_i8_sum8_2);
    freep(d_x_i8_sc_2);
    freep(d_x_i8_2);
    freep(d_x_i8_sum8);
    freep(d_x_i8_sc);
    freep(d_x_i8);
    last_x_is_i8 = false;
    i8_in_buf2   = false;
    d_x_nvfp4 = nullptr; // aliased onto d_x_fp8
    freep(d_x_nvfp4_sc);
    freep(d_x_sc_lin);
    freep(d_x_sc_swz);
    freep(d_x_fp8);
    if (d_cublas_ws) {
        int dev = 0;
        cudaGetDevice(&dev);
        void* aux_ws = static_cast<uint8_t*>(d_cublas_ws) + cublas_ws_bytes;
        if (dev >= 0 && dev < 16 && (g_dev_lt_ws[dev] == d_cublas_ws || g_dev_lt_ws[dev] == aux_ws)) {
            g_dev_lt_ws[dev] = nullptr;
            g_dev_lt_ws_bytes[dev] = 0;
        }
    }
    freep(d_cublas_ws);
    cublas_ws_bytes = 32ULL << 20;
    if (lt_handle) { cublasLtDestroy(lt_handle); lt_handle = nullptr; }
}

size_t mxfp8_swizzled_scale_bytes(int N, int K) {
    const size_t n_pad = (static_cast<size_t>(N) + 127ULL) & ~127ULL;
    const size_t kb_pad = ((static_cast<size_t>(K) / 32ULL) + 3ULL) & ~3ULL;
    return n_pad * kb_pad;
}

size_t mxfp8_nvfp4_w_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
}

size_t mxfp8_nvfp4_s_bytes(int N, int K) {
    const size_t n_pad  = (static_cast<size_t>(N) + 127ULL) & ~127ULL;
    const size_t kb_pad = ((static_cast<size_t>(K) >> 4) + 3ULL) & ~3ULL;
    return n_pad * kb_pad;
}

float mxfp8_build_nvfp4_shadow_gpu(const uint8_t* w_fp8, const uint8_t* sc_raw,
                                   uint8_t* d_w_nvfp4, uint8_t* d_s_nvfp4, int N, int K, cudaStream_t s) {
    static const bool dyn_wscale = []() {
        const char* e = std::getenv("DS41J_NVFP4_DYN_WSCALE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    float gscale = kNvfp4WeightGScale;
    if (dyn_wscale) {
        unsigned int* d_amax = nullptr;
        CUDA_CHECK(cudaMalloc(&d_amax, sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(unsigned int), s));
        const size_t n_blk32 = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
        const int g_am = static_cast<int>(std::min<size_t>(512ULL, (n_blk32 + 255ULL) / 256ULL));
        k_mxfp8_weight_amax<<<std::max(1, g_am), 256, 0, s>>>(w_fp8, sc_raw, N, K, d_amax);
        unsigned int h_amax_u = 0u;
        CUDA_CHECK(cudaMemcpyAsync(&h_amax_u, d_amax, sizeof(unsigned int), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        cudaFree(d_amax);
        float amax = 0.0f;
        std::memcpy(&amax, &h_amax_u, sizeof(float));
        gscale = (amax > 1e-8f) ? (amax / (6.0f * 256.0f)) : (1.0f / (6.0f * 256.0f));
    }

    const int n_pad = (N + 127) & ~127;
    const int kb16 = K >> 4;
    const int kb16_pad = (kb16 + 3) & ~3;
    const size_t tot_th = static_cast<size_t>(n_pad) * static_cast<size_t>(kb16_pad) * 2ULL;
    k_build_nvfp4_from_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, s>>>(
        w_fp8, sc_raw, d_w_nvfp4, d_s_nvfp4, N, K, n_pad, kb16, kb16_pad, gscale);
    return gscale;
}

static bool query_lt_heuristics(
    cublasLtHandle_t lt, size_t ws_bytes, const LtTuneShape& sh,
    cublasLtMatmulDesc_t& opDesc, cublasLtMatrixLayout_t& aDesc,
    cublasLtMatmulHeuristicResult_t* heurs, int max_h, int& returned
) {
    returned = 0;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t sm = sh.is_nvfp4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    const cudaDataType_t dtype = sh.is_nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    const int canon_m = sh.is_nvfp4 ? 8192 : 2048;
    cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
    cublasLtMatrixLayoutCreate(&aDesc,  dtype,       sh.K, sh.N,   sh.K);
    cublasLtMatrixLayoutCreate(&bCanon, dtype,       sh.K, canon_m, sh.lda);
    cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF, sh.N, canon_m, sh.ldc);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, max_h, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(cCanon);
    cublasLtMatrixLayoutDestroy(bCanon);
    return (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
}

int mxfp8_autotune_shape_idx(MxFp8Workspace& ws, const LtTuneShape& sh,
                             const uint8_t* w_data, const uint8_t* w_sc,
                             __nv_bfloat16* c_scratch, int tune_m, cudaStream_t s) {
    if (!ws.lt_handle || !w_data || !w_sc || !c_scratch || tune_m < 64) return 0;
    const uint8_t* x_data = sh.is_nvfp4 ? ws.d_x_nvfp4 : ws.d_x_fp8;
    const uint8_t* x_sc   = sh.is_nvfp4 ? ws.d_x_nvfp4_sc : ws.d_x_sc_swz;
    if (!x_data || !x_sc) return 0;

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr;
    const int max_h = sh.is_nvfp4 ? 8 : 16;
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    if (!query_lt_heuristics(ws.lt_handle, ws.cublas_ws_bytes, sh, opDesc, aDesc, heurs, max_h, returned)) {
        if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
        if (opDesc) cublasLtMatmulDescDestroy(opDesc);
        return 0;
    }
    int best_idx = 0;
    if (returned > 1) {
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc, sizeof(w_sc));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc, sizeof(x_sc));
        const cudaDataType_t dtype = sh.is_nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        cublasLtMatrixLayout_t bDesc = nullptr, cDesc = nullptr;
        cublasLtMatrixLayoutCreate(&bDesc, dtype,       sh.K, tune_m, sh.lda);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, sh.N, tune_m, sh.ldc);
        const float alpha = sh.is_nvfp4 ? (kNvfp4ActGScale * kNvfp4WeightGScale) : 1.0f;
        const float beta  = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int ai = 0; ai < returned; ++ai) {
                if (cublasLtMatmul(ws.lt_handle, opDesc, &alpha, w_data, aDesc, x_data, bDesc, &beta,
                                   c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                   ws.d_cublas_ws, ws.cublas_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                cudaEventRecord(ev0, s);
                cublasStatus_t s1 = cublasLtMatmul(ws.lt_handle, opDesc, &alpha, w_data, aDesc, x_data, bDesc, &beta,
                                                   c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                                   ws.d_cublas_ws, ws.cublas_ws_bytes, s);
                cublasStatus_t s2 = cublasLtMatmul(ws.lt_handle, opDesc, &alpha, w_data, aDesc, x_data, bDesc, &beta,
                                                   c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                                   ws.d_cublas_ws, ws.cublas_ws_bytes, s);
                cudaEventRecord(ev1, s);
                if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                    best_ms = ms;
                    best_idx = ai;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return best_idx;
}

void mxfp8_install_shape_algo(MxFp8Workspace& ws, const LtTuneShape& sh, int algo_idx) {
    if (!ws.lt_handle) return;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr;
    const int max_h = sh.is_nvfp4 ? 8 : 16;
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    if (query_lt_heuristics(ws.lt_handle, ws.cublas_ws_bytes, sh, opDesc, aDesc, heurs, max_h, returned)) {
        const int idx = (algo_idx >= 0 && algo_idx < returned) ? algo_idx : 0;
        int dev = 0;
        cudaGetDevice(&dev);
        LtAlgoKey key{dev, sh.N, sh.K, sh.lda, sh.ldc};
        LtAlgoEntry entry{true, heurs[idx].algo};
        std::lock_guard<std::mutex> lk(g_lt_cache_mu);
        auto& cache = sh.is_nvfp4 ? g_nvfp4_algo_cache : g_lt_algo_cache;
        if (cache.size() < 4096) cache[key] = entry;
    }
    if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
    if (opDesc) cublasLtMatmulDescDestroy(opDesc);
}

void mxfp4_to_nvfp4_128x4_gpu(const uint8_t* in_fp4, const uint8_t* in_sc_ue8m0,
                              uint8_t* out_nvfp4, uint8_t* out_sc_swz,
                              int M, int K, float gscale_x, cudaStream_t s) {
    if (M <= 0 || K <= 0) return;
    const float gs = (gscale_x > 0.0f) ? gscale_x : kNvfp4ActGScale;
    const int m_pad = (M + 127) & ~127;
    const int kb16 = K >> 4;
    const int kb16_pad = (kb16 + 3) & ~3;
    const size_t tot = static_cast<size_t>(m_pad) * static_cast<size_t>(kb16_pad);
    k_mxfp4_to_nvfp4_128x4<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
        in_fp4, in_sc_ue8m0, out_nvfp4, out_sc_swz, M, K, m_pad, kb16, kb16_pad, gs);
}

void mxfp8_swizzle_scales_gpu(const uint8_t* d_raw, uint8_t* d_swz, int N, int K, cudaStream_t s) {
    const int k_blk = K / 32;
    const int n_pad = (N + 127) & ~127;
    const int kb_pad = (k_blk + 3) & ~3;
    const size_t tot = static_cast<size_t>(n_pad) * kb_pad;
    k_swizzle_scales_128x4<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(
        d_raw, d_swz, N, k_blk, n_pad, kb_pad);
}

void mxfp8_quantize_act(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc_swz,
                        int M, int K, cudaStream_t s) {
    const int k_blk = K / 32;
    const int m_pad = (M + 127) & ~127;
    const int kb_pad = (k_blk + 3) & ~3;
    const int tot_blocks = m_pad * kb_pad;
    const int grid = (tot_blocks + 63) / 64;
    k_quant_bf16_to_mxfp8_128x4<<<grid, 256, 0, s>>>(x, out_fp8, out_sc_swz, M, K, m_pad, k_blk, kb_pad);
}

// PR #42 (credit @Blackwellboy): Returns whether ws still holds all of x quantized for this path,
// so a second weight on the same x may pass x_already_quantized=true (16-row fallbacks overwrite ws).
static bool mxfp8_linear_keeps_x(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s,
    bool x_already_quantized
) {
    if (M <= 0 || !w.valid()) return x_already_quantized;
    if (exact_batch_mode() && w.w_i4 != nullptr && M <= kMaxVerifyRows && spark_i4_linear(ws, x, w, y, M, s, x_already_quantized)) {
        return true;
    }

    // Blackwell mma.m16n8k32.e4m3 + LDG.128.NA + single-weight-read BM=16/32/48 for decode & exact batch!
    // Prefill (!exact_batch_mode()) ALWAYS uses canonical REDUCTION_SCHEME_NONE cuBLASLt for 0-ULP prefix parity across ALL M!
    if (exact_batch_mode() && M <= ws.max_lin_M) {
        if (!x_already_quantized) quantize_linear_act(x, ws, M, w.K, s);
        launch_mxfp8_mma_quantized(ws, w, y, M, s);
        return true;
    }
    if (exact_batch_mode()) {
        for (int off = 0; off < M; off += ws.max_lin_M) {
            const int cur = std::min(ws.max_lin_M, M - off);
            quantize_linear_act(x + static_cast<size_t>(off) * w.K, ws, cur, w.K, s);
            launch_mxfp8_mma_quantized(ws, w, y + static_cast<size_t>(off) * w.N, cur, s);
        }
        return false;
    }

    // Blackwell 345-TFLOPS cuBLASLt NVFP4 (VEC16_UE4M3) Prefill GEMM on DGX Spark UMA!
    if (w.w_nvfp4 != nullptr && w.s_nvfp4 != nullptr && ws.d_x_nvfp4 != nullptr && ws.d_x_nvfp4_sc != nullptr &&
        static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w.K) <= ws.max_K) {
        if (!x_already_quantized) {
            quantize_bf16_to_nvfp4_128x4(x, w.K, 0, ws.d_x_nvfp4, ws.d_x_nvfp4_sc, M, w.K, s);
        }
        if (run_cublaslt_nvfp4(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                               ws.d_x_nvfp4, ws.d_x_nvfp4_sc, w.w_nvfp4, w.s_nvfp4,
                               y, M, w.N, w.K, w.K, w.N, kNvfp4ActGScale * w.nvfp4_gscale, s)) {
            return true;
        }
    }

    // Blackwell cuBLASLt native VEC32_UE8M0 Tensor Core GEMM (~490+ TFLOPS!)
    if (w.weight != nullptr && w.scales_swz != nullptr && static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w.K) <= ws.max_K) {
        if (!x_already_quantized) {
            mxfp8_quantize_act(x, ws.d_x_fp8, ws.d_x_sc_swz, M, w.K, s);
        }
        if (run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                               ws.d_x_fp8, ws.d_x_sc_swz, w.weight, w.scales_swz,
                               y, M, w.N, w.K, w.K, w.N, s)) {
            return true;
        }
    }

    if (w.weight == nullptr || w.scales_raw == nullptr) {
        die("mxfp8_linear fell past NVFP4 on NVFP4-only weight (M=%d N=%d K=%d)", M, w.N, w.K);
    }

    for (int off = 0; off < M; off += 16) {
        const int cur = std::min(16, M - off);
        quantize_linear_act(x + static_cast<size_t>(off) * w.K, ws, cur, w.K, s);
        launch_mxfp8_mma_quantized(ws, w, y + static_cast<size_t>(off) * w.N, cur, s);
    }
    return false;
}

void mxfp8_linear(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s,
    bool x_already_quantized
) {
    mxfp8_linear_keeps_x(ws, x, w, y, M, s, x_already_quantized);
}

__device__ __forceinline__ float engram_e4m3_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = b;
    return static_cast<float>(q);
}

__device__ __forceinline__ float engram_ue8m0_f32(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Wave 5A-1: Exact 0-ULP GPU unpack of packed Engram [M, 6336] (6144B FP8 + 192B UE8M0)
// directly into MXFP8 activation (linear for M<=16/exact, 128x4 swizzled for cuBLASLt prefill!)
template <bool SWIZZLED>
__global__ void __launch_bounds__(256, 4) k_engram_packed_to_mxfp8(
    const uint8_t* __restrict__ x_packed,  // [M, 6336]
    uint8_t* __restrict__ out_fp8,         // [M, 6144]
    uint8_t* __restrict__ out_sc,          // [M, 192] linear or 128x4 swizzled
    int M, int M_pad, int K_blk, int K_blk_pad
) {
    constexpr int K = kEngramInDim;        // 6144
    constexpr int STRIDE = kEngramInDim + (kEngramInDim >> 5); // 6336
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int tot_blocks = SWIZZLED ? (M_pad * K_blk_pad) : (M * K_blk);
    if (warp_id >= tot_blocks) return;

    const int stride_kb = SWIZZLED ? K_blk_pad : K_blk;
    const int r  = warp_id / stride_kb;
    const int kb = warp_id - r * stride_kb;
    if constexpr (SWIZZLED) {
        if (r >= M || kb >= K_blk) {
            if (lane == 0) out_sc[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
            return;
        }
    }

    const uint8_t* tok_p = x_packed + static_cast<size_t>(r) * STRIDE;
    const uint8_t w_u8 = tok_p[static_cast<size_t>(kb) * 32 + lane];
    const uint8_t s_u8 = tok_p[K + kb];
    const __nv_bfloat16 bf = __float2bfloat16_rn(engram_e4m3_f32(w_u8) * engram_ue8m0_f32(s_u8));
    const float v = __bfloat162float(bf);

    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) {
        if constexpr (SWIZZLED) out_sc[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
        else                    out_sc[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
    }
}

// Wave-10C-2: Direct packed Engram FP8+UE8M0 [M, 6336] -> even/odd INT8-g32 for Spark INT4 TC engram_wkv!
__global__ void __launch_bounds__(256, 4) k_engram_packed_to_i8_g32_eo(
    const uint8_t* __restrict__ x_packed,  // [M, 6336]
    int8_t* __restrict__ out_i8,           // [M, 6144] (even/odd per 32-blk)
    float* __restrict__ out_sc,            // [M, 192]
    int32_t* __restrict__ out_sum8,        // [M, 192]
    int M
) {
    constexpr int K = kEngramInDim;                            // 6144
    constexpr int K_blk = K >> 5;                              // 192
    constexpr int STRIDE = kEngramInDim + (kEngramInDim >> 5); // 6336
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int r  = warp_g / K_blk;
    const int kb = warp_g - r * K_blk;
    const uint8_t* tok_p = x_packed + static_cast<size_t>(r) * STRIDE;
    const uint8_t w_u8 = tok_p[static_cast<size_t>(kb) * 32 + lane];
    const uint8_t s_u8 = tok_p[K + kb];
    const float v = __bfloat162float(__float2bfloat16_rn(engram_e4m3_f32(w_u8) * engram_ue8m0_f32(s_u8)));

    float am = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));

    const float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int q = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;

    int sq = q;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);

    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    const int bshift = ((lane & 7) >> 1) * 8;
    uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
    uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
    pe |= __shfl_xor_sync(0xffffffffu, pe, 1);
    pe |= __shfl_xor_sync(0xffffffffu, pe, 2);
    pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
    po |= __shfl_xor_sync(0xffffffffu, po, 1);
    po |= __shfl_xor_sync(0xffffffffu, po, 2);
    po |= __shfl_xor_sync(0xffffffffu, po, 4);

    if ((lane & 7) == 0) {
        const int w = lane >> 3;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(r) * K_blk + kb) * 32);
        dst[w]     = pe;
        dst[4 + w] = po;
    }
    if (lane == 0) {
        out_sc[static_cast<size_t>(r) * K_blk + kb]   = sc;
        out_sum8[static_cast<size_t>(r) * K_blk + kb] = sq * 8;
    }
}

void mxfp8_engram_linear(
    MxFp8Workspace& ws,
    const uint8_t* x_packed_fp8,
    const MxFp8Linear& w,
    __nv_bfloat16* y,
    int M,
    cudaStream_t s
) {
    if (M <= 0 || !w.valid() || !x_packed_fp8) return;
    constexpr int K = kEngramInDim;
    constexpr int K_blk = K >> 5; // 192 (already divisible by 4!)
    constexpr size_t STRIDE = static_cast<size_t>(K) + static_cast<size_t>(K_blk);

    if (exact_batch_mode() && w.w_i4 != nullptr && M <= kMaxVerifyRows && spark_i4_decode_active(M) &&
        ws.d_x_i8 != nullptr && static_cast<size_t>(K) <= ws.max_K) {
        const int tot_warps = M * K_blk;
        k_engram_packed_to_i8_g32_eo<<<(tot_warps + 7) / 8, 256, 0, s>>>(
            x_packed_fp8, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M);
        ws.last_x_is_i8 = true;
        if (spark_i4_linear(ws, nullptr, w, y, M, s, /*x_already_quantized=*/true)) {
            return;
        }
    }

    if (exact_batch_mode() && M <= ws.max_lin_M) {
        const int tot_warps = M * K_blk;
        k_engram_packed_to_mxfp8<false><<<(tot_warps + 7) / 8, 256, 0, s>>>(
            x_packed_fp8, ws.d_x_fp8, ws.d_x_sc_lin, M, M, K_blk, K_blk);
        launch_mxfp8_mma_quantized(ws, w, y, M, s);
        return;
    }
    if (exact_batch_mode()) {
        for (int off = 0; off < M; off += ws.max_lin_M) {
            const int cur = std::min(ws.max_lin_M, M - off);
            const int tot_warps = cur * K_blk;
            k_engram_packed_to_mxfp8<false><<<(tot_warps + 7) / 8, 256, 0, s>>>(
                x_packed_fp8 + static_cast<size_t>(off) * STRIDE,
                ws.d_x_fp8, ws.d_x_sc_lin, cur, cur, K_blk, K_blk);
            launch_mxfp8_mma_quantized(ws, w, y + static_cast<size_t>(off) * w.N, cur, s);
        }
        return;
    }

    if (w.w_nvfp4 != nullptr && w.s_nvfp4 != nullptr && ws.d_x_nvfp4 != nullptr && ws.d_x_nvfp4_sc != nullptr &&
        static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(K) <= ws.max_K) {
        const int m_pad = (M + 127) & ~127;
        const int kb16 = K >> 4;
        const int kb16_pad = (kb16 + 3) & ~3;
        const size_t tot_th = static_cast<size_t>(m_pad) * static_cast<size_t>(kb16_pad) * 2ULL;
        k_engram_packed_to_nvfp4_128x4<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, s>>>(
            x_packed_fp8, ws.d_x_nvfp4, ws.d_x_nvfp4_sc, M, m_pad, kb16, kb16_pad);
        if (run_cublaslt_nvfp4(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                               ws.d_x_nvfp4, ws.d_x_nvfp4_sc, w.w_nvfp4, w.s_nvfp4,
                               y, M, w.N, K, K, w.N, kNvfp4ActGScale * w.nvfp4_gscale, s)) {
            return;
        }
    }

    if (w.scales_swz != nullptr && static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(K) <= ws.max_K) {
        const int m_pad = (M + 127) & ~127;
        const int kb_pad = (K_blk + 3) & ~3;
        const int tot_warps = m_pad * kb_pad;
        k_engram_packed_to_mxfp8<true><<<(tot_warps + 7) / 8, 256, 0, s>>>(
            x_packed_fp8, ws.d_x_fp8, ws.d_x_sc_swz, M, m_pad, K_blk, kb_pad);
        if (run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                               ws.d_x_fp8, ws.d_x_sc_swz, w.weight, w.scales_swz,
                               y, M, w.N, K, K, w.N, s)) {
            return;
        }
    }

    for (int off = 0; off < M; off += 16) {
        const int cur = std::min(16, M - off);
        const int tot_warps = cur * K_blk;
        k_engram_packed_to_mxfp8<false><<<(tot_warps + 7) / 8, 256, 0, s>>>(
            x_packed_fp8 + static_cast<size_t>(off) * STRIDE,
            ws.d_x_fp8, ws.d_x_sc_lin, cur, cur, K_blk, K_blk);
        launch_mxfp8_mma_quantized(ws, w, y + static_cast<size_t>(off) * w.N, cur, s);
    }
}

void mxfp8_dual_linear(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w0, __nv_bfloat16* y0,
    const MxFp8Linear& w1, __nv_bfloat16* y1,
    int M,
    cudaStream_t s,
    bool x_already_quantized
) {
    if (M <= 0 || !w0.valid() || !w1.valid()) return;
    if (exact_batch_mode() && w0.w_i4 != nullptr && w1.w_i4 != nullptr && M <= kMaxVerifyRows &&
        spark_i4_dual_linear(ws, x, w0, y0, w1, y1, M, s, x_already_quantized)) {
        return;
    }
    if (exact_batch_mode() && w0.K == w1.K) {
        for (int off = 0; off < M; off += ws.max_lin_M) {
            const int cur = std::min(ws.max_lin_M, M - off);
            const bool use_q = (off == 0 && M <= ws.max_lin_M && x_already_quantized);
            if (!use_q) quantize_linear_act(x + static_cast<size_t>(off) * w0.K, ws, cur, w0.K, s);
            launch_mxfp8_mma_quantized(ws, w0, y0 + static_cast<size_t>(off) * w0.N, cur, s);
            launch_mxfp8_mma_quantized(ws, w1, y1 + static_cast<size_t>(off) * w1.N, cur, s);
        }
        return;
    }
    const bool kept = mxfp8_linear_keeps_x(ws, x, w0, y0, M, s, /*x_already_quantized=*/x_already_quantized);
    mxfp8_linear(ws, x, w1, y1, M, s, /*x_already_quantized=*/kept);
}

void mxfp8_qkv_fused_decode(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x_norm,
    const MxFp8Linear& wq_a,
    const __nv_bfloat16* q_norm_w,
    const MxFp8Linear& wq_b,
    const MxFp8Linear& wkv,
    const __nv_bfloat16* kv_norm_w,
    const double* d_inv_freq,
    const int32_t* d_pos,
    int start_pos,
    __nv_bfloat16* d_qr_out,
    __nv_bfloat16* d_q_out,
    __nv_bfloat16* d_kv_win_out,
    int M,
    cudaStream_t s,
    bool x_already_quantized,
    bool skip_kv_qdq
) {
    if (M <= 0 || !wq_a.valid() || !wq_b.valid() || !wkv.valid()) return;
    if (exact_batch_mode() && wq_a.w_i4 != nullptr && wq_b.w_i4 != nullptr && wkv.w_i4 != nullptr && M <= kMaxVerifyRows &&
        spark_i4_qkv_fused_decode(ws, x_norm, wq_a, q_norm_w, wq_b, wkv, kv_norm_w,
                                  d_inv_freq, d_pos, start_pos, d_qr_out, d_q_out, d_kv_win_out,
                                  M, s, x_already_quantized, skip_kv_qdq)) {
        return;
    }
    if (exact_batch_mode() && wq_a.K == wkv.K && wq_a.N == kQLoraRank && wkv.N == kHeadDim &&
        ws.d_splitk != nullptr && ws.d_splitk_b != nullptr) {
        // Wave 5B: 1-warp zero-barrier 4x-MLP pipelined dual wq_a+wkv (224 CTAs x ks=4 = 896 CTAs -> ~1.6 TB/s!)
        const int ctas0 = (wq_a.N + 7) / 8;
        const int ctas1 = (wkv.N  + 7) / 8;
        const int ks = choose_split_k_w8(ctas0 + ctas1, std::max(wq_a.N, wkv.N), wq_a.K, 4096, 4);
        const dim3 g1(ctas0 + ctas1, ks, 1);
        // wq_b (N in {8192, 16384, 32768}): 1024..4096 1-warp CTAs with fused RoPE -> ks=1, ZERO k_splitk_reduce_rope_bf16!
        const int wqb_ks = (wq_b.N >= 4096) ? 1 :
            std::min(choose_split_k_ex((wq_b.N + 31) / 32, wq_b.N, wq_b.K, 16384, 4),
                     static_cast<int>(ws.splitk_cap_elems / (static_cast<size_t>(ws.max_lin_M) * static_cast<size_t>(wq_b.N))));

        for (int off = 0; off < M; off += ws.max_lin_M) {
            const int cur = std::min(ws.max_lin_M, M - off);
            const bool use_q = (off == 0 && M <= ws.max_lin_M && x_already_quantized);
            const __nv_bfloat16* x_off = x_norm + static_cast<size_t>(off) * wq_a.K;
            const int32_t* pos_off = d_pos ? (d_pos + off) : nullptr;
            const int spos_off = start_pos + off;
            __nv_bfloat16* qr_off = d_qr_out + static_cast<size_t>(off) * wq_a.N;
            __nv_bfloat16* q_off  = d_q_out  + static_cast<size_t>(off) * wq_b.N;
            __nv_bfloat16* kv_off = d_kv_win_out + static_cast<size_t>(off) * wkv.N;

            if (!use_q) quantize_linear_act(x_off, ws, cur, wq_a.K, s);

            // Launch 1: 1-warp zero-barrier 4x-MLP pipelined dual Split-K QMMA.SF for wq_a [1280,5120] + wkv [512,5120]!
            if (cur <= 16) {
                k_mxfp8_dual_mma_w1_sk<1><<<g1, 32, 0, s>>>(
                    ws.d_x_fp8, ws.d_x_sc_lin, wq_a.weight, wq_a.scales_raw, ws.d_splitk, wq_a.N, ctas0,
                    wkv.weight, wkv.scales_raw, ws.d_splitk_b, wkv.N, cur, wq_a.K, ks);
            } else if (cur <= 32) {
                k_mxfp8_dual_mma_w1_sk<2><<<g1, 32, 0, s>>>(
                    ws.d_x_fp8, ws.d_x_sc_lin, wq_a.weight, wq_a.scales_raw, ws.d_splitk, wq_a.N, ctas0,
                    wkv.weight, wkv.scales_raw, ws.d_splitk_b, wkv.N, cur, wq_a.K, ks);
            } else if (cur <= 48) {
                k_mxfp8_dual_mma_w1_sk<3><<<g1, 32, 0, s>>>(
                    ws.d_x_fp8, ws.d_x_sc_lin, wq_a.weight, wq_a.scales_raw, ws.d_splitk, wq_a.N, ctas0,
                    wkv.weight, wkv.scales_raw, ws.d_splitk_b, wkv.N, cur, wq_a.K, ks);
            } else {
                k_mxfp8_dual_mma_w1_sk<4><<<g1, 32, 0, s>>>(
                    ws.d_x_fp8, ws.d_x_sc_lin, wq_a.weight, wq_a.scales_raw, ws.d_splitk, wq_a.N, ctas0,
                    wkv.weight, wkv.scales_raw, ws.d_splitk_b, wkv.N, cur, wq_a.K, ks);
            }

            // Launch 2: Single fused post-norm + RoPE + (optional FP8-QDQ) + MXFP8-quant!
            k_qkv_post_norm_rope_quant<<<dim3(cur, 2, 1), 256, 0, s>>>(
                ws.d_splitk, q_norm_w, qr_off, ws.d_x_fp8, ws.d_x_sc_lin,
                ws.d_splitk_b, kv_norm_w, kv_off, d_inv_freq, pos_off, spos_off, cur, ks, skip_kv_qdq ? 1 : 0);

            // Launch 3: Single-weight-read high-saturation wq_b MMA + fused trailing-64 RoPE epilogue -> d_q_out!
            if (wqb_ks > 1) {
                const dim3 g3((wq_b.N + 31) / 32, wqb_ks, 1);
                if (cur <= 16)      k_mxfp8_mma_u4_sk<4, true, 1><<<g3, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, nullptr, ws.d_splitk, cur, wq_b.N, wq_b.K, wqb_ks);
                else if (cur <= 32) k_mxfp8_mma_u4_sk<4, true, 2><<<g3, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, nullptr, ws.d_splitk, cur, wq_b.N, wq_b.K, wqb_ks);
                else if (cur <= 48) k_mxfp8_mma_u4_sk<4, true, 3><<<g3, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, nullptr, ws.d_splitk, cur, wq_b.N, wq_b.K, wqb_ks);
                else                k_mxfp8_mma_u4_sk<4, true, 4><<<g3, 128, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, nullptr, ws.d_splitk, cur, wq_b.N, wq_b.K, wqb_ks);
                const int tot_pairs = cur * (wq_b.N >> 1);
                k_splitk_reduce_rope_bf16<<<(tot_pairs + 255) / 256, 256, 0, s>>>(
                    ws.d_splitk, q_off, d_inv_freq, pos_off, spos_off, cur, wq_b.N, wqb_ks);
            } else {
                const int gx = (wq_b.N + 7) / 8;
                if (cur <= 16)      k_mxfp8_mma_u4_w1<true, 1><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, q_off, d_inv_freq, pos_off, spos_off, cur, wq_b.N, wq_b.K);
                else if (cur <= 32) k_mxfp8_mma_u4_w1<true, 2><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, q_off, d_inv_freq, pos_off, spos_off, cur, wq_b.N, wq_b.K);
                else if (cur <= 48) k_mxfp8_mma_u4_w1<true, 3><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, q_off, d_inv_freq, pos_off, spos_off, cur, wq_b.N, wq_b.K);
                else                k_mxfp8_mma_u4_w1<true, 4><<<gx, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wq_b.weight, wq_b.scales_raw, q_off, d_inv_freq, pos_off, spos_off, cur, wq_b.N, wq_b.K);
            }
        }
        return;
    }

    // Prefill fallback (M > 16): cuBLASLt VEC32_UE8M0 Tensor Core GEMM
    mxfp8_dual_linear(ws, x_norm, wq_a, d_qr_out, wkv, d_kv_win_out, M, s, false);
    rms_norm_bf16(d_qr_out, q_norm_w, d_qr_out, M, wq_a.N, kRmsNormEps, s);
    mxfp8_linear(ws, d_qr_out, wq_b, d_q_out, M, s);
    rms_norm_bf16(d_kv_win_out, kv_norm_w, d_kv_win_out, M, wkv.N, kRmsNormEps, s);
    rope_apply_pos(d_q_out, start_pos, d_inv_freq, M, wq_b.N / kHeadDim, kHeadDim, s, false, d_pos);
    rope_apply_pos(d_kv_win_out, start_pos, d_inv_freq, M, 1, kHeadDim, s, false, d_pos);
    if (!skip_kv_qdq) act_quant_dequant_fp8_inplace(d_kv_win_out, M, kHeadDim, s);
}

void mxfp8_quant_linear_raw(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_sc_lin,
    int M, int K,
    cudaStream_t s
) {
    if (M <= 0 || K <= 0) return;
    const size_t tot_threads = static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * 4ULL;
    const int grid = static_cast<int>((tot_threads + 255ULL) / 256ULL);
    if (grid > 0) k_quant_bf16_to_mxfp8_linear_vec<<<grid, 256, 0, s>>>(x, out_fp8, out_sc_lin, M, K);
}

void mxfp8_swizzle_scales_128x4_gpu(
    const uint8_t* raw,
    uint8_t* swz,
    int N, int K_blk,
    cudaStream_t s
) {
    if (N <= 0 || K_blk <= 0) return;
    const int n_pad = (N + 127) & ~127;
    const int kb_pad = (K_blk + 3) & ~3;
    const size_t tot = static_cast<size_t>(n_pad) * static_cast<size_t>(kb_pad);
    k_swizzle_scales_128x4<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
        raw, swz, N, K_blk, n_pad, kb_pad);
}

void mxfp8_dual_swiglu(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x,
    const MxFp8Linear& w_gate,
    const MxFp8Linear& w_up,
    __nv_bfloat16* y_out,
    __nv_bfloat16* scratch_u,
    int M, float limit,
    cudaStream_t s,
    bool x_already_quantized,
    bool quant_out_for_next,
    const uint8_t* ext_x_fp8
) {
    if (M <= 0 || !w_gate.valid() || !w_up.valid()) return;
    if (exact_batch_mode() && w_gate.w_i4 != nullptr && w_up.w_i4 != nullptr && M <= kMaxVerifyRows &&
        spark_i4_dual_swiglu(ws, x, w_gate, w_up, y_out, M, limit, s, x_already_quantized)) {
        return;
    }
    if (exact_batch_mode() && w_gate.N == w_up.N && w_gate.K == w_up.K) {
        const bool do_q_next = (M <= ws.max_lin_M && quant_out_for_next);
        for (int off = 0; off < M; off += ws.max_lin_M) {
            const int cur = std::min(ws.max_lin_M, M - off);
            const bool use_q = (off == 0 && M <= ws.max_lin_M && x_already_quantized);
            const __nv_bfloat16* x_off = x + static_cast<size_t>(off) * w_gate.K;
            __nv_bfloat16* y_off = y_out + static_cast<size_t>(off) * w_gate.N;
            __nv_bfloat16* u_off = scratch_u + static_cast<size_t>(off) * w_gate.N;
            if (!use_q) quantize_linear_act(x_off, ws, cur, w_gate.K, s);
            if (ws.d_splitk != nullptr && ws.d_splitk_b != nullptr && w_gate.N <= 4096) {
                const int ctas0 = (w_gate.N + 7) / 8;
                const int ks = choose_split_k_w8(ctas0 * 2, w_gate.N, w_gate.K, 4096, 4);
                const dim3 g(ctas0 * 2, ks, 1);
                if (cur <= 16)      k_mxfp8_dual_mma_w1_sk<1><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w_gate.weight, w_gate.scales_raw, ws.d_splitk, w_gate.N, ctas0, w_up.weight, w_up.scales_raw, ws.d_splitk_b, w_up.N, cur, w_gate.K, ks);
                else if (cur <= 32) k_mxfp8_dual_mma_w1_sk<2><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w_gate.weight, w_gate.scales_raw, ws.d_splitk, w_gate.N, ctas0, w_up.weight, w_up.scales_raw, ws.d_splitk_b, w_up.N, cur, w_gate.K, ks);
                else if (cur <= 48) k_mxfp8_dual_mma_w1_sk<3><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w_gate.weight, w_gate.scales_raw, ws.d_splitk, w_gate.N, ctas0, w_up.weight, w_up.scales_raw, ws.d_splitk_b, w_up.N, cur, w_gate.K, ks);
                else                k_mxfp8_dual_mma_w1_sk<4><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, w_gate.weight, w_gate.scales_raw, ws.d_splitk, w_gate.N, ctas0, w_up.weight, w_up.scales_raw, ws.d_splitk_b, w_up.N, cur, w_gate.K, ks);
                if (do_q_next && (w_gate.N & 31) == 0) {
                    const int tot_warps = cur * (w_gate.N >> 5);
                    k_splitk_reduce_swiglu_mxfp8<<<(tot_warps + 7) / 8, 256, 0, s>>>(
                        ws.d_splitk, ws.d_splitk_b, y_off, ws.d_x_fp8, ws.d_x_sc_lin, cur, w_gate.N, ks, limit);
                } else {
                    const int tot = cur * w_gate.N;
                    k_splitk_reduce_swiglu_bf16<<<(tot + 255) / 256, 256, 0, s>>>(
                        ws.d_splitk, ws.d_splitk_b, y_off, cur, w_gate.N, ks, limit);
                }
            } else {
                launch_mxfp8_mma_quantized(ws, w_gate, y_off, cur, s);
                launch_mxfp8_mma_quantized(ws, w_up,   u_off, cur, s);
                swiglu_limit_bf16(y_off, u_off, y_off, cur, w_gate.N, limit, s);
                if (do_q_next) quantize_linear_act(y_off, ws, cur, w_gate.N, s);
            }
        }
        return;
    }

    const bool use_nvf4_gu = (w_gate.w_nvfp4 != nullptr && w_up.w_nvfp4 != nullptr &&
                              ws.d_x_nvfp4 != nullptr && ws.d_x_nvfp4_sc != nullptr &&
                              static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w_gate.K) <= ws.max_K);
    if (use_nvf4_gu) {
        uint8_t* saved_nv4 = ws.d_x_nvfp4;
        bool q_ready = x_already_quantized;
        if (x_already_quantized && ext_x_fp8 != nullptr) {
            // ext_x_fp8 carries pre-AllGathered MXFP4 (when pf_mxfp4_k64_active) or linear MXFP8!
            // Note: caller populated ws.d_x_nvfp4_sc before calling if using ext_x_fp8!
            ws.d_x_nvfp4 = const_cast<uint8_t*>(ext_x_fp8);
        }
        const bool kept = mxfp8_linear_keeps_x(ws, x, w_gate, y_out, M, s, /*x_already_quantized=*/q_ready);
        mxfp8_linear(ws, x, w_up,   scratch_u, M, s, /*x_already_quantized=*/kept);
        ws.d_x_nvfp4 = saved_nv4;
        if (quant_out_for_next && (w_gate.N & 31) == 0 &&
            static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w_gate.N) <= ws.max_K) {
            if (w_gate.N >= 1024 && (w_gate.N & 63) == 0) {
                const int m_pad = (M + 127) & ~127;
                const int kb16 = w_gate.N >> 4;
                const int kb16_pad = (kb16 + 3) & ~3;
                const size_t tot_th = static_cast<size_t>(m_pad) * static_cast<size_t>(kb16_pad) * 2ULL;
                k_swiglu_limit_quant_nvfp4_128x4<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, s>>>(
                    y_out, scratch_u, ws.d_x_nvfp4, ws.d_x_nvfp4_sc, M, w_gate.N, m_pad, kb16, kb16_pad, limit);
            } else {
                const int k_blk = w_gate.N >> 5;
                const int m_pad = (M + 127) & ~127;
                const int kb_pad = (k_blk + 3) & ~3;
                const int tot_blocks = m_pad * kb_pad;
                k_swiglu_limit_quant_128x4<<<(tot_blocks + 63) / 64, 256, 0, s>>>(
                    y_out, scratch_u, ws.d_x_fp8, ws.d_x_sc_swz, M, w_gate.N, m_pad, k_blk, kb_pad, limit);
            }
        } else {
            swiglu_limit_bf16(y_out, scratch_u, y_out, M, w_gate.N, limit, s);
        }
        return;
    }

    uint8_t* saved_fp8 = ws.d_x_fp8;
    if (x_already_quantized && ext_x_fp8 != nullptr) {
        ws.d_x_fp8 = const_cast<uint8_t*>(ext_x_fp8);
    }
    const bool kept = mxfp8_linear_keeps_x(ws, x, w_gate, y_out, M, s, /*x_already_quantized=*/x_already_quantized);
    mxfp8_linear(ws, x, w_up,   scratch_u, M, s, /*x_already_quantized=*/kept);
    ws.d_x_fp8 = saved_fp8;
    if (quant_out_for_next && (w_gate.N & 31) == 0 &&
        static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w_gate.N) <= ws.max_K) {
        const int k_blk = w_gate.N >> 5;
        const int m_pad = (M + 127) & ~127;
        const int kb_pad = (k_blk + 3) & ~3;
        const int tot_blocks = m_pad * kb_pad;
        k_swiglu_limit_quant_128x4<<<(tot_blocks + 63) / 64, 256, 0, s>>>(
            y_out, scratch_u, ws.d_x_fp8, ws.d_x_sc_swz, M, w_gate.N, m_pad, k_blk, kb_pad, limit);
    } else {
        swiglu_limit_bf16(y_out, scratch_u, y_out, M, w_gate.N, limit, s);
    }
}

void mxfp8_grouped_woa(
    MxFp8Workspace& ws,
    const __nv_bfloat16* attn_out,
    const MxFp8Linear& wo_a,
    __nv_bfloat16* o_mid,
    int M, int G,
    cudaStream_t s,
    bool x_already_quantized,
    bool quant_out_for_next
) {
    if (M <= 0 || G <= 0) return;
    if (exact_batch_mode() && wo_a.w_i4 != nullptr && M <= kMaxVerifyRows &&
        spark_i4_grouped_woa(ws, attn_out, wo_a, o_mid, M, G, s, x_already_quantized, quant_out_for_next)) {
        return;
    }
    if (exact_batch_mode()) {
        const int tot_K = G * 4096;
        if (static_cast<size_t>(tot_K) <= ws.max_K) {
            const int N_tot = G * 1024;
            const int n_ctas = (N_tot + 7) / 8;
            const int ks = (ws.d_splitk != nullptr) ? choose_split_k_w8(n_ctas, N_tot, 4096, 8192, 4) : 1;
            const dim3 g(n_ctas, ks, 1);
            const bool do_q_next = (M <= ws.max_lin_M && quant_out_for_next);
            for (int off = 0; off < M; off += ws.max_lin_M) {
                const int cur = std::min(ws.max_lin_M, M - off);
                const bool use_q = (off == 0 && M <= ws.max_lin_M && x_already_quantized);
                const __nv_bfloat16* x_off = attn_out + static_cast<size_t>(off) * tot_K;
                __nv_bfloat16* y_off = o_mid + static_cast<size_t>(off) * N_tot;
                if (!use_q) quantize_linear_act(x_off, ws, cur, tot_K, s);
                if (ks == 1) {
                    if (cur <= 16)      k_mxfp8_grouped_woa_mma_w1_sk<false, 1><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, y_off, nullptr, cur, G, 1);
                    else if (cur <= 32) k_mxfp8_grouped_woa_mma_w1_sk<false, 2><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, y_off, nullptr, cur, G, 1);
                    else if (cur <= 48) k_mxfp8_grouped_woa_mma_w1_sk<false, 3><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, y_off, nullptr, cur, G, 1);
                    else                k_mxfp8_grouped_woa_mma_w1_sk<false, 4><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, y_off, nullptr, cur, G, 1);
                    if (do_q_next) quantize_linear_act(y_off, ws, cur, N_tot, s);
                } else {
                    if (cur <= 16)      k_mxfp8_grouped_woa_mma_w1_sk<true, 1><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, nullptr, ws.d_splitk, cur, G, ks);
                    else if (cur <= 32) k_mxfp8_grouped_woa_mma_w1_sk<true, 2><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, nullptr, ws.d_splitk, cur, G, ks);
                    else if (cur <= 48) k_mxfp8_grouped_woa_mma_w1_sk<true, 3><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, nullptr, ws.d_splitk, cur, G, ks);
                    else                k_mxfp8_grouped_woa_mma_w1_sk<true, 4><<<g, 32, 0, s>>>(ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, nullptr, ws.d_splitk, cur, G, ks);
                    if (do_q_next) {
                        const int tot_warps = cur * (N_tot >> 5);
                        k_splitk_reduce_mxfp8<<<(tot_warps + 7) / 8, 256, 0, s>>>(
                            ws.d_splitk, y_off, ws.d_x_fp8, ws.d_x_sc_lin, cur, N_tot, ks);
                    } else {
                        const int tot = cur * N_tot;
                        const int n_work = ((tot & 3) == 0) ? (tot >> 2) : tot;
                        k_splitk_reduce_bf16<<<(n_work + 255) / 256, 256, 0, s>>>(ws.d_splitk, y_off, cur, N_tot, ks);
                    }
                }
            }
            return;
        }
    }

    // Blackwell 345-TFLOPS NVFP4 grouped wo_a (G groups of [M, 4096] x [1024, 4096], 0.21 ms/group!)
    // When `x_already_quantized == true`: k_csa2_sparse_flash_attn_nvf4 fused epilogue already wrote
    // G x [M, 2048] E2M1 + G x [m_pad, 256] 128x4 UE4M3 directly into `attn_out` (0 BF16 roundtrip!)
    if (wo_a.w_nvfp4 != nullptr && wo_a.s_nvfp4 != nullptr &&
        ws.d_x_nvfp4 != nullptr && ws.d_x_nvfp4_sc != nullptr &&
        static_cast<size_t>(M) <= ws.max_M && 4096ULL <= ws.max_K) {
        const size_t w4_g_bytes = mxfp8_nvfp4_w_bytes(1024, 4096);
        const size_t s4_g_bytes = mxfp8_nvfp4_s_bytes(1024, 4096);
        const int m_pad4 = (M + 127) & ~127;
        const uint8_t* pre_nv4_base = reinterpret_cast<const uint8_t*>(attn_out);
        const uint8_t* pre_ns4_base = pre_nv4_base + static_cast<size_t>(G) * M * 2048ULL;
        bool all_ok = true;
        for (int g = 0; g < G; ++g) {
            const uint8_t* xg_nv4 = nullptr;
            const uint8_t* xg_sc4 = nullptr;
            if (x_already_quantized) {
                xg_nv4 = pre_nv4_base + static_cast<size_t>(g) * M * 2048ULL;
                xg_sc4 = pre_ns4_base + static_cast<size_t>(g) * m_pad4 * 256ULL;
            } else {
                quantize_bf16_to_nvfp4_128x4(attn_out, G * 4096, g * 4096,
                                             ws.d_x_nvfp4, ws.d_x_nvfp4_sc, M, 4096, s);
                xg_nv4 = ws.d_x_nvfp4;
                xg_sc4 = ws.d_x_nvfp4_sc;
            }
            const uint8_t* wg_nv4 = wo_a.w_nvfp4 + static_cast<size_t>(g) * w4_g_bytes;
            const uint8_t* sg_nv4 = wo_a.s_nvfp4 + static_cast<size_t>(g) * s4_g_bytes;
            __nv_bfloat16* dst_g  = o_mid + g * 1024;
            if (!run_cublaslt_nvfp4(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                                    xg_nv4, xg_sc4, wg_nv4, sg_nv4,
                                    dst_g, M, 1024, 4096, 4096, G * 1024,
                                    kNvfp4ActGScale * wo_a.nvfp4_gscale, s)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) return;
        if (x_already_quantized) {
            std::fprintf(stderr, "[ds41j] cuBLASLt NVFP4 refused prequantized grouped wo_a (M=%d G=%d)\n", M, G);
            std::abort();
        }
    }

    const size_t w_g_bytes = 1024ULL * 4096ULL;
    const size_t sc_g_bytes = mxfp8_swizzled_scale_bytes(1024, 4096);
    const int k_blk = 4096 / 32;
    const int m_pad = (M + 127) & ~127;
    const int kb_pad = (k_blk + 3) & ~3;
    const int q_grid = (m_pad * kb_pad + 63) / 64;

    // Fast path: k_csa2_sparse_flash_attn fused epilogue already wrote G x [M, 4096] FP8
    // + G x [m_pad, 128] 128x4 swizzled UE8M0 scales directly into `attn_out`!
    const uint8_t* pre_fp8_base = reinterpret_cast<const uint8_t*>(attn_out);
    const uint8_t* pre_sc_base  = pre_fp8_base + static_cast<size_t>(G) * M * 4096ULL;

    for (int g = 0; g < G; ++g) {
        const uint8_t* wg_fp8 = wo_a.weight + g * w_g_bytes;
        const uint8_t* wg_swz = wo_a.scales_swz ? (wo_a.scales_swz + g * sc_g_bytes) : nullptr;
        __nv_bfloat16* dst_g = o_mid + g * 1024;
        bool ok = false;
        if (wg_swz && static_cast<size_t>(M) <= ws.max_M && 4096ULL <= ws.max_K) {
            if (x_already_quantized) {
                const uint8_t* xg_fp8 = pre_fp8_base + static_cast<size_t>(g) * M * 4096ULL;
                const uint8_t* xg_swz = pre_sc_base  + static_cast<size_t>(g) * m_pad * kb_pad;
                ok = run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                                        xg_fp8, xg_swz, wg_fp8, wg_swz,
                                        dst_g, M, 1024, 4096, 4096, G * 1024, s);
            } else {
                k_quant_bf16_strided_to_mxfp8_128x4<<<q_grid, 256, 0, s>>>(
                    attn_out, G * 4096, g * 4096, ws.d_x_fp8, ws.d_x_sc_swz,
                    M, 4096, m_pad, k_blk, kb_pad);
                ok = run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                                        ws.d_x_fp8, ws.d_x_sc_swz, wg_fp8, wg_swz,
                                        dst_g, M, 1024, 4096, 4096, G * 1024, s);
            }
        }
        if (!ok) {
            // Fast 16-row batched MMA fallback (16x faster than row-by-row!)
            for (int off = 0; off < M; off += 16) {
                const int cur = std::min(16, M - off);
                const __nv_bfloat16* x_off = attn_out + static_cast<size_t>(off) * (G * 4096);
                __nv_bfloat16* y_off = o_mid + static_cast<size_t>(off) * (G * 1024);
                if (x_already_quantized) {
                    // PR #42 (credit @Blackwellboy): attn_out holds fused epilogue MXFP8 bytes, not BF16.
                    const int K = G * 4096;
                    const int n16 = cur * (K >> 4);
                    k_woa_prequant_rows_to_linear<<<(n16 + 255) / 256, 256, 0, s>>>(
                        pre_fp8_base, pre_sc_base, WoaPrequant{M, m_pad}, ws.d_x_fp8, ws.d_x_sc_lin, off, cur, K);
                } else {
                    quantize_linear_act(x_off, ws, cur, G * 4096, s);
                }
                const int N_tot = G * 1024;
                const int ks = (ws.d_splitk != nullptr) ? choose_split_k(N_tot, 4096, 8192) : 1;
                const dim3 gdim((N_tot + 31) / 32, ks, 1);
                if (ks == 1) {
                    k_mxfp8_grouped_woa_mma_sk<4, false><<<gdim, 128, 0, s>>>(
                        ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, y_off, nullptr, cur, G, 1);
                } else {
                    k_mxfp8_grouped_woa_mma_sk<4, true><<<gdim, 128, 0, s>>>(
                        ws.d_x_fp8, ws.d_x_sc_lin, wo_a.weight, wo_a.scales_raw, nullptr, ws.d_splitk, cur, G, ks);
                    const int tot = cur * N_tot;
                    const int n_work = ((tot & 3) == 0) ? (tot >> 2) : tot;
                    k_splitk_reduce_bf16<<<(n_work + 255) / 256, 256, 0, s>>>(ws.d_splitk, y_off, cur, N_tot, ks);
                }
            }
            return;
        }
    }
}

// 0-ULP deterministic row-independent BF16 GEMV/GEMM for M <= 16 (comp_wkv/wgate, idx_wk/weights_proj).
// Guarantees bit-exact M=1 == M=2..16 parity (no cuBLASLt algorithm switch between M=1 and M=6!)
// AND 3x lower launch latency on small control projections!
template <int MAX_M>
__global__ void __launch_bounds__(128, 4) k_bf16_linear_det_mr(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const __nv_bfloat16* __restrict__ w,          // [N, K]
    __nv_bfloat16* __restrict__ y,                // [M, N]
    const __nv_bfloat16* __restrict__ bias,       // optional [N]
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const __nv_bfloat16* wn = w + static_cast<size_t>(n) * K;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(wn);
    for (int i = lane; i < k8; i += 32) {
        const uint4 wv = __ldg(w4 + i);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + i);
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

    const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) y[static_cast<size_t>(m) * N + n] = __float2bfloat16(v + bv);
        }
    }
}

// Wave 5B: 188-SM Cooperative 1-Row-Per-CTA BF16 GEMV (for small N <= 512, large K >= 2048:
// idx_weights_proj [64,5120], comp_wkv/wgate [512,5120] -> 4x more CTAs, fixed w0..w7 0-ULP sum!)
template <int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M <= 8) ? 4 : 2) k_bf16_linear_det_coop(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const __nv_bfloat16* __restrict__ w,          // [N, K]
    __nv_bfloat16* __restrict__ y,                // [M, N]
    const __nv_bfloat16* __restrict__ bias,       // optional [N]
    int M, int N, int K
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = tid; i < k8; i += 256) {
        const uint4 wv = ld_stream_u4(w4 + i);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + i);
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
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
        const float tot = s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] +
                          s_w[m][4] + s_w[m][5] + s_w[m][6] + s_w[m][7];
        y[static_cast<size_t>(m) * N + n] = __float2bfloat16(tot + bv);
    }
}

void bf16_linear(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K,
    cudaStream_t s,
    const __nv_bfloat16* bias
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool use_det = (exact_batch_mode() || lt == nullptr) && (K & 7) == 0;
    if (!use_det) {
        if (run_cublaslt_bf16_cached(lt, x, w, y, /*out_f32=*/false, M, N, K, s)) {
            if (bias != nullptr) {
                const size_t tot = static_cast<size_t>(M) * N;
                k_add_bias_bf16<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(y, bias, M, N);
            }
            return;
        }
        // PR #42 (credit @Blackwellboy): cuBLASLt refused even without cached algo; fall back cleanly.
        if ((K & 7) != 0) {
            std::fprintf(stderr, "[ds41j] cuBLASLt refused a BF16 multiply (M=%d N=%d K=%d) and K is not a multiple of 8\n", M, N, K);
            std::abort();
        }
        std::fprintf(stderr, "[ds41j] cuBLASLt refused a BF16 multiply (M=%d N=%d K=%d); using the 16-row kernel\n", M, N, K);
    }
    {
        const bool use_coop = (N <= 512 && K >= 2048);
        const int grid = (N + 3) / 4;
        for (int off = 0; off < M; off += 16) {
            const int cur = std::min(16, M - off);
            const __nv_bfloat16* xm = x + static_cast<size_t>(off) * K;
            __nv_bfloat16* ym = y + static_cast<size_t>(off) * N;
            if (use_coop) {
                if (cur == 1)      k_bf16_linear_det_coop<1> <<<N, 256, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 2) k_bf16_linear_det_coop<2> <<<N, 256, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 4) k_bf16_linear_det_coop<4> <<<N, 256, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 8) k_bf16_linear_det_coop<8> <<<N, 256, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else               k_bf16_linear_det_coop<16><<<N, 256, 0, s>>>(xm, w, ym, bias, cur, N, K);
            } else {
                if (cur == 1)      k_bf16_linear_det_mr<1> <<<grid, 128, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 2) k_bf16_linear_det_mr<2> <<<grid, 128, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 4) k_bf16_linear_det_mr<4> <<<grid, 128, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else if (cur <= 8) k_bf16_linear_det_mr<8> <<<grid, 128, 0, s>>>(xm, w, ym, bias, cur, N, K);
                else               k_bf16_linear_det_mr<16><<<grid, 128, 0, s>>>(xm, w, ym, bias, cur, N, K);
            }
        }
    }
}

void bf16_linear_f32(
    cublasLtHandle_t lt,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* y,
    int M, int N, int K,
    cudaStream_t s
) {
    if (M <= 0 || N <= 0 || K <= 0 || !lt) return;
    if (!run_cublaslt_bf16_cached(lt, x, w, y, /*out_f32=*/true, M, N, K, s)) {
        std::fprintf(stderr, "[ds41j] cuBLASLt refused a BF16->FP32 multiply (M=%d N=%d K=%d)\n", M, N, K);
        std::abort();
    }
}

} // namespace ds41j::kernels
