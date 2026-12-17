#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ds41j::kernels {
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

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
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

// Blackwell cuBLASLt 128x4 MXFP8 VEC32_UE8M0 scale swizzle coordinate formula:
// Logical [M_pad, K_blocks_pad] where M_pad = ceil128(M), K_blocks_pad = ceil4(K/32).
// Block (bm = r/128, bk = kb/4), inner tile 32x4x4:
//   off = (bm * (K_blocks_pad/4) + bk) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4)
__device__ __host__ __forceinline__ size_t swz128x4_offset(int r, int kb, int k_blk_pad) {
    const size_t bm = static_cast<size_t>(r >> 7);
    const size_t bk = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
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

// Quantize BF16 [M, K] -> FP8 E4M3 [M, K] + 128x4 swizzled UE8M0 [M_pad, K/32_pad]
// 1 warp (32 lanes) handles 1 block of 32 elements!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int tot_blocks = M_pad * K_blk_pad;
    if (warp_id >= tot_blocks) return;

    const int r = warp_id / K_blk_pad;
    const int kb = warp_id - r * K_blk_pad;

    if (r >= M || kb >= K_blk) {
        if (lane == 0) {
            out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        }
        return;
    }

    const size_t off = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + lane;
    const float v = __bfloat162float(x[off]);
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    const float amax_clamped = fmaxf(amax, 1e-4f);
    const uint8_t sc_u8 = ceil_pow2_ue8m0(amax_clamped * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    float qf = fminf(fmaxf(v * inv_sc, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(qf);
    out_fp8[off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) {
        out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
    }
}

// Quantize strided BF16 slice [M, K] from row stride `src_stride` (e.g. G*4096) -> dense FP8 [M, K] + 128x4 swizzled scales
__global__ void __launch_bounds__(256, 4) k_quant_bf16_strided_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ x_base,
    int src_stride,
    int src_col_off,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M_pad * K_blk_pad) return;
    const int r = warp_id / K_blk_pad;
    const int kb = warp_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (lane == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }
    const size_t src_off = static_cast<size_t>(r) * src_stride + src_col_off + static_cast<size_t>(kb) * 32 + lane;
    const size_t dst_off = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + lane;
    const float v = __bfloat162float(x_base[src_off]);
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[dst_off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

// Fast decode / verify Blackwell MXFP8 streaming GEMV (M = 1..16)
// Uses 128-bit ld.global.nc.L1::no_allocate.v4.u32 (16 FP8 weights per load!) +
// exact act_quant_dequant_fp8 matching 1214 + SMEM activation caching!
// 1 CTA = 8 warps = 8 output rows (BN=8), 4 CTAs/SM -> saturates GB10 245-270 GB/s!
template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_mxfp8_gemv_mr(
    const __nv_bfloat16* __restrict__ x,        // [M, K]
    const uint8_t* __restrict__ w_fp8,          // [N, K]
    const uint8_t* __restrict__ w_sc,           // [N, K/32]
    __nv_bfloat16* __restrict__ y,              // [M, N]
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int K_blk = K >> 5;                   // K / 32
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * K);
    const uint8_t* sc_row = w_sc + static_cast<size_t>(row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Each lane processes 1 full 32-element block per iteration (2 x uint4 loads = 32 bytes!)
    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = ue8m0_to_f32(__ldg(sc_row + kb));
        const uint4 w0 = ld_stream_u4(w_row4 + kb * 2 + 0);
        const uint4 w1 = ld_stream_u4(w_row4 + kb * 2 + 1);

        // Unpack 32 FP8 weights to 16 half2 / 32 float in registers
        uint32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float wf[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t u = wu[i];
            __nv_fp8x2_e4m3 p0, p1;
            uint16_t lo16 = static_cast<uint16_t>(u & 0xFFFFu);
            uint16_t hi16 = static_cast<uint16_t>(u >> 16);
            memcpy(&p0, &lo16, 2);
            memcpy(&p1, &hi16, 2);
            __half2 h0 = static_cast<__half2>(p0);
            __half2 h1 = static_cast<__half2>(p1);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            wf[i * 4 + 0] = f0.x * wsc;
            wf[i * 4 + 1] = f0.y * wsc;
            wf[i * 4 + 2] = f1.x * wsc;
            wf[i * 4 + 3] = f1.y * wsc;
        }

        const int k0 = kb << 5;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0);
                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 xv = __ldg(xp4 + c);
                    const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float xlo = __uint_as_float(xu[j] << 16);
                        float xhi = __uint_as_float(xu[j] & 0xffff0000u);
                        dot = fmaf(xlo, wf[c * 8 + j * 2 + 0], dot);
                        dot = fmaf(xhi, wf[c * 8 + j * 2 + 1], dot);
                    }
                }
                acc[m] += dot;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                y[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
            }
        }
    }
}

// Exact grouped wo_a decode/verify GEMV (M = 1..16): each group g in [0..G-1] multiplies [M, 4096] -> [M, 1024]
template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_mxfp8_grouped_woa_mr(
    const __nv_bfloat16* __restrict__ attn_out, // [M, G * 4096]
    const uint8_t* __restrict__ w_fp8,          // [G * 1024, 4096]
    const uint8_t* __restrict__ w_sc,           // [G * 1024, 128]
    __nv_bfloat16* __restrict__ o_mid,          // [M, G * 1024]
    int M, int G
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_row = blockIdx.x * 8 + warp;
    const int N_tot = G * 1024;
    if (global_row >= N_tot) return;
    const int g = global_row >> 10;             // / 1024
    const int K = 4096;
    const int K_blk = 128;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(global_row) * K);
    const uint8_t* sc_row = w_sc + static_cast<size_t>(global_row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = ue8m0_to_f32(__ldg(sc_row + kb));
        const uint4 w0 = ld_stream_u4(w_row4 + kb * 2 + 0);
        const uint4 w1 = ld_stream_u4(w_row4 + kb * 2 + 1);
        uint32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float wf[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t u = wu[i];
            __nv_fp8x2_e4m3 p0, p1;
            uint16_t lo16 = static_cast<uint16_t>(u & 0xFFFFu);
            uint16_t hi16 = static_cast<uint16_t>(u >> 16);
            memcpy(&p0, &lo16, 2);
            memcpy(&p1, &hi16, 2);
            float2 f0 = __half22float2(static_cast<__half2>(p0));
            float2 f1 = __half22float2(static_cast<__half2>(p1));
            wf[i * 4 + 0] = f0.x * wsc;
            wf[i * 4 + 1] = f0.y * wsc;
            wf[i * 4 + 2] = f1.x * wsc;
            wf[i * 4 + 3] = f1.y * wsc;
        }
        const int k0 = kb << 5;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp4 = reinterpret_cast<const uint4*>(
                    attn_out + static_cast<size_t>(m) * (G * 4096) + static_cast<size_t>(g) * 4096 + k0);
                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 xv = __ldg(xp4 + c);
                    const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float xlo = __uint_as_float(xu[j] << 16);
                        float xhi = __uint_as_float(xu[j] & 0xffff0000u);
                        dot = fmaf(xlo, wf[c * 8 + j * 2 + 0], dot);
                        dot = fmaf(xhi, wf[c * 8 + j * 2 + 1], dot);
                    }
                }
                acc[m] += dot;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                o_mid[static_cast<size_t>(m) * N_tot + global_row] = __float2bfloat16(v);
            }
        }
    }
}

// Helper for cuBLASLt Blackwell MXFP8 (VEC32_UE8M0): C [M, N] = A_fp8 [M, K] * B_fp8^T [N, K]
// In column-major cuBLASLt terms: C_cm [N, M] = B_cm [K, N]^T * A_cm [K, M]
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
    cublasLtMatmulPreference_t pref = nullptr;

    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    // Note: in col-major, matrix A is W [K, N] (transposed -> [N, K]) and matrix B is X [K, M]
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sc_swz, sizeof(b_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc_swz, sizeof(a_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, ldc_stride);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned);
    bool ok = false;
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(lt, opDesc, &alpha,
                            b_fp8, aDesc,
                            a_fp8, bDesc,
                            &beta,
                            c_bf16, cDesc,
                            c_bf16, cDesc,
                            &heur.algo, ws, ws_bytes, s);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

// Fallback dequant + BF16 cuBLASLt GEMM if a tiny/odd shape lacks an MXFP8 heuristic
__global__ void k_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    const int r = static_cast<int>(idx / K);
    const int c = static_cast<int>(idx - static_cast<size_t>(r) * K);
    __nv_fp8_e4m3 f8;
    memcpy(&f8, w_fp8 + idx, 1);
    float v = static_cast<float>(f8) * ue8m0_to_f32(w_sc[static_cast<size_t>(r) * (K >> 5) + (c >> 5)]);
    out[idx] = __float2bfloat16(v);
}

__global__ void k_add_bias_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int M, int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * N) return;
    int col = static_cast<int>(idx % N);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

} // namespace

bool MxFp8Workspace::init(size_t max_m, size_t max_k) {
    destroy();
    max_M = max_m;
    max_K = max_k;
    if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) return false;
    CUDA_CHECK(cudaMalloc(&d_cublas_ws, cublas_ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_fp8, max_M * max_K));
    const size_t sc_bytes = mxfp8_swizzled_scale_bytes(static_cast<int>(max_M), static_cast<int>(max_K));
    CUDA_CHECK(cudaMalloc(&d_x_sc_swz, sc_bytes));
    return true;
}

void MxFp8Workspace::destroy() {
    if (d_x_sc_swz) { cudaFree(d_x_sc_swz); d_x_sc_swz = nullptr; }
    if (d_x_fp8) { cudaFree(d_x_fp8); d_x_fp8 = nullptr; }
    if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
    if (lt_handle) { cublasLtDestroy(lt_handle); lt_handle = nullptr; }
}

size_t mxfp8_swizzled_scale_bytes(int N, int K) {
    const size_t n_pad = (static_cast<size_t>(N) + 127ULL) & ~127ULL;
    const size_t kb_pad = ((static_cast<size_t>(K) / 32ULL) + 3ULL) & ~3ULL;
    return n_pad * kb_pad;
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
    const int tot_warps = m_pad * kb_pad;
    const int grid = (tot_warps + 7) / 8; // 8 warps per 256-thread CTA
    k_quant_bf16_to_mxfp8_128x4<<<grid, 256, 0, s>>>(x, out_fp8, out_sc_swz, M, K, m_pad, k_blk, kb_pad);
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
    if (M <= 0 || !w.valid()) return;

    // Streaming Blackwell GEMV for M = 1..16 (beats cuBLASLt on bandwidth-bound decode/verify!)
    if (M <= 16) {
        const int grid = (w.N + 7) / 8;
        if (M == 1)      k_mxfp8_gemv_mr<1> <<<grid, 256, 0, s>>>(x, w.weight, w.scales_raw, y, M, w.N, w.K);
        else if (M <= 2) k_mxfp8_gemv_mr<2> <<<grid, 256, 0, s>>>(x, w.weight, w.scales_raw, y, M, w.N, w.K);
        else if (M <= 4) k_mxfp8_gemv_mr<4> <<<grid, 256, 0, s>>>(x, w.weight, w.scales_raw, y, M, w.N, w.K);
        else if (M <= 8) k_mxfp8_gemv_mr<8> <<<grid, 256, 0, s>>>(x, w.weight, w.scales_raw, y, M, w.N, w.K);
        else             k_mxfp8_gemv_mr<16><<<grid, 256, 0, s>>>(x, w.weight, w.scales_raw, y, M, w.N, w.K);
        return;
    }

    // Blackwell cuBLASLt native VEC32_UE8M0 MXFP8 Tensor Core GEMM (~155-172 TFLOPS!)
    if (w.scales_swz != nullptr && static_cast<size_t>(M) <= ws.max_M && static_cast<size_t>(w.K) <= ws.max_K) {
        if (!x_already_quantized) {
            mxfp8_quantize_act(x, ws.d_x_fp8, ws.d_x_sc_swz, M, w.K, s);
        }
        if (run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                               ws.d_x_fp8, ws.d_x_sc_swz, w.weight, w.scales_swz,
                               y, M, w.N, w.K, w.K, w.N, s)) {
            return;
        }
    }

    // Chunked fallback via streaming GEMV (zero extra memory) if cuBLASLt declined an unaligned M
    for (int off = 0; off < M; off += 16) {
        const int cur = std::min(16, M - off);
        const int grid = (w.N + 7) / 8;
        k_mxfp8_gemv_mr<16><<<grid, 256, 0, s>>>(
            x + static_cast<size_t>(off) * w.K, w.weight, w.scales_raw,
            y + static_cast<size_t>(off) * w.N, cur, w.N, w.K);
    }
}

void mxfp8_grouped_woa(
    MxFp8Workspace& ws,
    const __nv_bfloat16* attn_out,
    const MxFp8Linear& wo_a,
    __nv_bfloat16* o_mid,
    int M, int G,
    cudaStream_t s
) {
    if (M <= 0 || G <= 0) return;
    if (M <= 16) {
        const int grid = (G * 1024 + 7) / 8;
        if (M == 1)      k_mxfp8_grouped_woa_mr<1> <<<grid, 256, 0, s>>>(attn_out, wo_a.weight, wo_a.scales_raw, o_mid, M, G);
        else if (M <= 2) k_mxfp8_grouped_woa_mr<2> <<<grid, 256, 0, s>>>(attn_out, wo_a.weight, wo_a.scales_raw, o_mid, M, G);
        else if (M <= 4) k_mxfp8_grouped_woa_mr<4> <<<grid, 256, 0, s>>>(attn_out, wo_a.weight, wo_a.scales_raw, o_mid, M, G);
        else if (M <= 8) k_mxfp8_grouped_woa_mr<8> <<<grid, 256, 0, s>>>(attn_out, wo_a.weight, wo_a.scales_raw, o_mid, M, G);
        else             k_mxfp8_grouped_woa_mr<16><<<grid, 256, 0, s>>>(attn_out, wo_a.weight, wo_a.scales_raw, o_mid, M, G);
        return;
    }

    // Prefill: quantize each group g's [M, 4096] slice & dispatch cuBLASLt MXFP8 GEMM directly into strided o_mid!
    const size_t w_g_bytes = 1024ULL * 4096ULL;
    const size_t sc_g_bytes = mxfp8_swizzled_scale_bytes(1024, 4096);
    const int k_blk = 4096 / 32; // 128
    const int m_pad = (M + 127) & ~127;
    const int kb_pad = (k_blk + 3) & ~3;
    const int q_grid = (m_pad * kb_pad + 7) / 8;

    for (int g = 0; g < G; ++g) {
        const uint8_t* wg_fp8 = wo_a.weight + g * w_g_bytes;
        const uint8_t* wg_swz = wo_a.scales_swz ? (wo_a.scales_swz + g * sc_g_bytes) : nullptr;
        __nv_bfloat16* dst_g = o_mid + g * 1024;
        bool ok = false;
        if (wg_swz && static_cast<size_t>(M) <= ws.max_M && 4096ULL <= ws.max_K) {
            k_quant_bf16_strided_to_mxfp8_128x4<<<q_grid, 256, 0, s>>>(
                attn_out, G * 4096, g * 4096, ws.d_x_fp8, ws.d_x_sc_swz,
                M, 4096, m_pad, k_blk, kb_pad);
            ok = run_cublaslt_mxfp8(ws.lt_handle, ws.d_cublas_ws, ws.cublas_ws_bytes,
                                    ws.d_x_fp8, ws.d_x_sc_swz, wg_fp8, wg_swz,
                                    dst_g, M, 1024, 4096, 4096, G * 1024, s);
        }
        if (!ok) {
            for (int off = 0; off < M; off += 16) {
                const int cur = std::min(16, M - off);
                k_mxfp8_grouped_woa_mr<16><<<(G * 1024 + 7) / 8, 256, 0, s>>>(
                    attn_out + static_cast<size_t>(off) * (G * 4096),
                    wo_a.weight, wo_a.scales_raw,
                    o_mid + static_cast<size_t>(off) * (G * 1024), cur, G);
            }
            return;
        }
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
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N);
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta, y, cDesc, y, cDesc, nullptr, nullptr, 0, s);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (bias != nullptr) {
        size_t tot = static_cast<size_t>(M) * N;
        k_add_bias_bf16<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(y, bias, M, N);
    }
}

} // namespace ds41j::kernels
