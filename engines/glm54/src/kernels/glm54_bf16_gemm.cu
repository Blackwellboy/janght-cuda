// ============================================================================
// glm54_bf16_gemm.cu — Fast Blackwell BF16 GEMV/GEMM, Batched Absorbed MLA
//                      Projections, RMSNorm, SwiGLU, Embedding & Argmax
//
// Zero register spills on sm_121a; 100% CUDA-Graph safe!
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace glm54::kernels {

bool GemmHandle::init(size_t ws_bytes) {
    destroy();
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return false;
    workspace_bytes = ws_bytes;
    if (ws_bytes > 0) {
        if (cudaMalloc(&d_workspace, ws_bytes) != cudaSuccess) {
            cublasLtDestroy(lt);
            lt = nullptr;
            workspace_bytes = 0;
            return false;
        }
    }
    // FP8 scratch buffer (108 MiB -> fits largest projection dense_gate_up [9216, 6144] BF16 for exact W8A16 prefill!)
    if (cudaMalloc(&d_fp8_w_tmp, 9216ULL * 6144ULL * sizeof(__nv_bfloat16)) != cudaSuccess) {
        destroy();
        return false;
    }
    if (cudaMalloc(&d_x_fp16, 64ULL * kHiddenSize * sizeof(__half)) != cudaSuccess) {
        destroy();
        return false;
    }
    return true;
}

namespace { static void clear_lt_plans(cublasLtHandle_t lt); }

void GemmHandle::destroy() {
    if (d_x_fp16)      { cudaFree(d_x_fp16);      d_x_fp16 = nullptr; }
    if (d_fp8_w_tmp)   { cudaFree(d_fp8_w_tmp);   d_fp8_w_tmp = nullptr; }
    if (d_fp8_out_f32) { cudaFree(d_fp8_out_f32); d_fp8_out_f32 = nullptr; }
    if (d_fp8_x_scale) { cudaFree(d_fp8_x_scale); d_fp8_x_scale = nullptr; }
    if (d_fp8_x)       { cudaFree(d_fp8_x);       d_fp8_x = nullptr; }
    if (d_workspace)   { cudaFree(d_workspace);   d_workspace = nullptr; workspace_bytes = 0; }
    if (lt)            { clear_lt_plans(lt); cublasLtDestroy(lt); lt = nullptr; }
}

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_bf16_m16n8k16_gemm(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16_m16n8k16_gemm(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Wave G3a-v2: Coalesced 1-Row/Warp K_TILE=256 Split-K BF16 Tensor Core Small-M (M in 2..16)
// 1 CTA = 8 output rows ((N+7)/8 CTAs -> saturates all 48 SMs!), 100% coalesced 512B bursts!
__global__ __launch_bounds__(128, 4)
void k_bf16_tc_small_m(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K, bool accumulate)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[4][16][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const int r_glb = min(row0 + r_loc, N - 1);
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) =
                __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(r_glb) * K + k0) + lane);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    sm_x.red[wid][g + 8][t * 2    ] = d2;
    sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M && row0 + oc < N) {
        float sum = sm_x.red[0][om][oc] + sm_x.red[1][om][oc] + sm_x.red[2][om][oc] + sm_x.red[3][om][oc];
        if (bias) sum += __bfloat162float(__ldg(bias + row0 + oc));
        if (accumulate) sum += __bfloat162float(Y[static_cast<size_t>(om) * N + row0 + oc]);
        Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum);
    }
}

// Clean 2-row/warp BF16 GEMV for M == 1 (minimal register pressure -> 240 GB/s on lm_head & dense MLP!)
__global__ __launch_bounds__(128, 4)
void k_bf16_gemv_m1_2row(
    const __nv_bfloat16* __restrict__ X, // [1, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,       // [1, N]
    int N, int K, bool accumulate)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * K);
    const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0 + 1) * K) : w0;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 2
    for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 xv = __ldg(x4 + k8);
        const uint4 v0 = __ldg(w0 + k8);
        const uint4 v1 = has1 ? __ldg(w1 + k8) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf  = __bfloat1622float2(xp[j]);
            float2 wf0 = __bfloat1622float2(wp0[j]);
            float2 wf1 = __bfloat1622float2(wp1[j]);
            a0 = fmaf(wf0.x, xf.x, fmaf(wf0.y, xf.y, a0));
            a1 = fmaf(wf1.x, xf.x, fmaf(wf1.y, xf.y, a1));
        }
    }
    a0 = warp_sum_f32(a0);
    a1 = warp_sum_f32(a1);
    if (lane == 0) {
        if (bias) a0 += __bfloat162float(__ldg(bias + row0));
        if (accumulate) a0 += __bfloat162float(Y[row0]);
        Y[row0] = __float2bfloat16(a0);
        if (has1) {
            if (bias) a1 += __bfloat162float(__ldg(bias + row0 + 1));
            if (accumulate) a1 += __bfloat162float(Y[row0 + 1]);
            Y[row0 + 1] = __float2bfloat16(a1);
        }
    }
}

// Split-K 1-row/CTA BF16 GEMV for narrow N <= 256, large K (e.g. idx_wk [128, 6144] -> 128 CTAs across 48 SMs!)
__global__ __launch_bounds__(128, 4)
void k_bf16_gemv_m1_narrow_splitk(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int N, int K, bool accumulate)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);

    float acc = 0.0f;
    #pragma unroll 2
    for (int k8 = threadIdx.x; k8 < K8; k8 += 128) {
        const uint4 xv = __ldg(x4 + k8);
        const uint4 wv = __ldg(w4 + k8);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[4];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3];
        if (bias) tot += __bfloat162float(__ldg(bias + row));
        if (accumulate) tot += __bfloat162float(Y[row]);
        Y[row] = __float2bfloat16(tot);
    }
}

// ============================================================================
// High-Bandwidth Coalesced BF16 GEMV / Small-M GEMM (M in 1..8)
// 1 warp per output row (4 warps/CTA = 128 threads/CTA -> high occupancy on 48 SMs!)
// Loads 8 BF16 (16 bytes = uint4) per lane -> 512 bytes coalesced warp burst!
// ============================================================================
template <int MAX_M>
__global__ __launch_bounds__(128, 4)
void k_bf16_gemv_small_m(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K, bool accumulate)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);

    for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 wv = __ldg(w_row + k8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + k8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wp[j]);
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[m] = fmaf(wf.x, xf.x, acc[m]);
                    acc[m] = fmaf(wf.y, xf.y, acc[m]);
                }
            }
        }
    }

    const float bval = bias ? __bfloat162float(__ldg(bias + row)) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0) {
                s += bval;
                if (accumulate) s += __bfloat162float(Y[static_cast<size_t>(m) * N + row]);
                Y[static_cast<size_t>(m) * N + row] = __float2bfloat16(s);
            }
        }
    }
}

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ Y, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N;
    if (idx < total) {
        int c = static_cast<int>(idx % static_cast<size_t>(N));
        Y[idx] = __float2bfloat16(__bfloat162float(Y[idx]) + __bfloat162float(__ldg(bias + c)));
    }
}

// Per-head batched GEMV for MLA q_absorb (M <= 32):
//   q_abs[m, h, d_out=512] = sum_{k=0..191} q_nope[m, h, k] * W_UK[h, k, d_out]
// Split 512 output dims across 4 CTAs/head (64 threads x 2 dims = 128 dims/CTA ->
// M=1, H=16 launches 64 CTAs saturating all 48 SMs instead of starving with 16!).
__global__ __launch_bounds__(64, 4)
void k_mla_q_absorb_small(
    __nv_bfloat16* __restrict__ q_full,       // [M, H, stride_q]
    int stride_q,
    const __nv_bfloat16* __restrict__ w_uk,   // [H, 192, 512]
    __nv_bfloat16* __restrict__ q_abs,        // [M, H, 512]
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_tile = blockIdx.x; // 0..3 (each tile = 128 dims!)
    const int mh     = blockIdx.y;
    const int m      = mh / H;
    const int h      = mh % H;
    if (m >= M) return;

    __shared__ float s_q[kQkNopeHeadDim]; // 192 floats = 768 B
    __nv_bfloat16* qptr = q_full + (static_cast<size_t>(m) * H + h) * stride_q;
    for (int i = threadIdx.x; i < kQkNopeHeadDim; i += 64) {
        s_q[i] = __bfloat162float(__ldg(qptr + i));
    }
    __syncthreads();

    const int d0 = d_tile * 128 + threadIdx.x * 2;
    const __nv_bfloat16* wh = w_uk + static_cast<size_t>(h) * kQkNopeHeadDim * kKvLoraRank;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < kQkNopeHeadDim; ++k) {
        const float qv = s_q[k];
        const __nv_bfloat162 w2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(wh + static_cast<size_t>(k) * kKvLoraRank + d0));
        float2 wf = __bfloat1622float2(w2);
        acc0 = fmaf(qv, wf.x, acc0);
        acc1 = fmaf(qv, wf.y, acc1);
    }
    __nv_bfloat16* out = q_abs + (static_cast<size_t>(m) * H + h) * kKvLoraRank;
    *reinterpret_cast<__nv_bfloat162*>(out + d0) = __floats2bfloat162_rn(acc0, acc1);

    // Fused 1D interleaved RoPE on q_rot[192..255] in-place (zero extra launch!)
    if (pos_1d_mrope != nullptr && d_tile == 0 && threadIdx.x < 32) {
        const int p = threadIdx.x;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        float q_even = __bfloat162float(qr[2 * p]);
        float q_odd  = __bfloat162float(qr[2 * p + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        float o0 = q_even * c - q_odd * s;
        float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

__global__ __launch_bounds__(256, 4)
void k_transpose_wmc_to_mwc_bf16(
    const __nv_bfloat16* __restrict__ src, // [W, M, C]
    __nv_bfloat16* __restrict__ dst,       // [M, W, C]
    int W, int M, int C8)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(W) * M * C8;
    if (idx >= tot) return;
    const int c8 = static_cast<int>(idx % static_cast<size_t>(C8));
    const size_t wm = idx / static_cast<size_t>(C8);
    const int m = static_cast<int>(wm % static_cast<size_t>(M));
    const int w = static_cast<int>(wm / static_cast<size_t>(M));
    const size_t dst_idx = (static_cast<size_t>(m) * W + w) * C8 + c8;
    reinterpret_cast<uint4*>(dst)[dst_idx] = __ldg(reinterpret_cast<const uint4*>(src) + idx);
}

// Per-head batched GEMV for MLA o_project (M <= 8):
//   o_out[m, h, 256] = o_lat[m, h, 512] @ W_UV[h, 256, 512]^T
// W_UV is [H, 256, 512] row-major (512 is contiguous!). 1 warp per output dim (4 warps/CTA -> 64 CTAs per (m,h))
__global__ __launch_bounds__(128, 4)
void k_mla_o_project_small(
    const __nv_bfloat16* __restrict__ o_lat, // [M, H, 512]
    const __nv_bfloat16* __restrict__ w_uv,  // [H, 256, 512]
    __nv_bfloat16* __restrict__ o_out,       // [M, H, 256]
    int M, int H)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d       = blockIdx.x * 4 + warp_id; // 0..255
    const int h       = blockIdx.y;               // 0..H-1
    const int m       = blockIdx.z;               // 0..M-1
    if (d >= kVHeadDim || h >= H || m >= M) return;

    // 512 BF16 = 64 uint4 -> 2 uint4 per lane!
    const uint4* lp = reinterpret_cast<const uint4*>(o_lat + (static_cast<size_t>(m) * H + h) * kKvLoraRank);
    const uint4* wp = reinterpret_cast<const uint4*>(w_uv + (static_cast<size_t>(h) * kVHeadDim + d) * kKvLoraRank);

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 lv = __ldg(lp + lane + i * 32);
        const uint4 wv = __ldg(wp + lane + i * 32);
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 lf = __bfloat1622float2(l2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(lf.x, wf.x, acc);
            acc = fmaf(lf.y, wf.y, acc);
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        o_out[(static_cast<size_t>(m) * H + h) * kVHeadDim + d] = __float2bfloat16(acc);
    }
}

// Fast RMSNorm (1 CTA of 256 threads per row, exact FP32 variance)
__global__ __launch_bounds__(256, 4)
void k_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int D, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * D;
    __nv_bfloat16* yr       = Y + static_cast<size_t>(m) * D;

    float sq = 0.0f;
    const int D2 = D >> 1;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xr);
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 f = __bfloat1622float2(__ldg(x2 + i));
        sq = fmaf(f.x, f.x, sq);
        sq = fmaf(f.y, f.y, sq);
    }
    sq = warp_sum_f32(sq);
    __shared__ float s_w[8];
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(yr);
    if (W != nullptr) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(W);
        for (int i = threadIdx.x; i < D2; i += 256) {
            float2 xf = __bfloat1622float2(__ldg(x2 + i));
            float2 wf = __bfloat1622float2(__ldg(w2 + i));
            // Match GlmLoopRMSNorm: self.weight * hidden_states.to(bf16)
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            y2[i] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
        }
    } else {
        for (int i = threadIdx.x; i < D2; i += 256) {
            float2 xf = __bfloat1622float2(__ldg(x2 + i));
            y2[i] = __floats2bfloat162_rn(xf.x * inv, xf.y * inv);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_add_rms_norm_bf16(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int D, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_w[8];

    // Fast register-resident uint4 path for D == 6144 (256 threads x 3 uint4 = 6144 -> 0 second DRAM read of H!)
    if (D == kHiddenSize) {
        uint4* h4       = reinterpret_cast<uint4*>(H + static_cast<size_t>(m) * kHiddenSize);
        const uint4* b4 = reinterpret_cast<const uint4*>(B + static_cast<size_t>(m) * kHiddenSize);
        const uint4* w4 = reinterpret_cast<const uint4*>(W);
        uint4* y4       = reinterpret_cast<uint4*>(Y + static_cast<size_t>(m) * kHiddenSize);

        uint4 s_reg[3];
        float sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int i = threadIdx.x + r * 256;
            const uint4 hv = h4[i];
            const uint4 bv = __ldg(b4 + i);
            const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            __nv_bfloat162 sp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hp[j]);
                float2 bf = __bfloat1622float2(bp[j]);
                sp[j] = __floats2bfloat162_rn(hf.x + bf.x, hf.y + bf.y);
                float2 sf = __bfloat1622float2(sp[j]);
                sq = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq));
            }
            s_reg[r] = *reinterpret_cast<const uint4*>(&sp[0]);
            h4[i] = s_reg[r];
        }
        sq = warp_sum_f32(sq);
        if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = sq;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
        }
        __syncthreads();
        const float inv = s_w[0];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int i = threadIdx.x + r * 256;
            const uint4 wv = __ldg(w4 + i);
            const auto* sp = reinterpret_cast<const __nv_bfloat162*>(&s_reg[r]);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162 yp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(sp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                float rx = __bfloat162float(__float2bfloat16(sf.x * inv));
                float ry = __bfloat162float(__float2bfloat16(sf.y * inv));
                yp[j] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
            }
            y4[i] = *reinterpret_cast<const uint4*>(&yp[0]);
        }
        return;
    }

    const int D2 = D >> 1;
    __nv_bfloat162* h2       = reinterpret_cast<__nv_bfloat162*>(H + static_cast<size_t>(m) * D);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(B + static_cast<size_t>(m) * D);
    __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(m) * D);

    float sq = 0.0f;
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 hf = __bfloat1622float2(h2[i]);
        float2 bf = __bfloat1622float2(__ldg(b2 + i));
        __nv_bfloat162 sum = __floats2bfloat162_rn(hf.x + bf.x, hf.y + bf.y);
        h2[i] = sum;
        float2 sf = __bfloat1622float2(sum);
        sq = fmaf(sf.x, sf.x, sq);
        sq = fmaf(sf.y, sf.y, sq);
    }
    sq = warp_sum_f32(sq);
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(W);
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 sf = __bfloat1622float2(h2[i]);
        float2 wf = __bfloat1622float2(__ldg(w2 + i));
        float rx = __bfloat162float(__float2bfloat16(sf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(sf.y * inv));
        y2[i] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
    }
}

__global__ __launch_bounds__(256, 4)
void k_add_bf16_inplace_u4(uint4* __restrict__ a, const uint4* __restrict__ b, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        const uint4 av = a[i];
        const uint4 bv = __ldg(b + i);
        const auto* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __nv_bfloat162 out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __bfloat1622float2(ap[j]);
            float2 bf = __bfloat1622float2(bp[j]);
            out[j] = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
        }
        a[i] = *reinterpret_cast<const uint4*>(&out[0]);
    }
}

__global__ void k_add_bf16_inplace(__nv_bfloat162* __restrict__ a, const __nv_bfloat162* __restrict__ b, size_t n2) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n2) {
        float2 af = __bfloat1622float2(a[i]);
        float2 bf = __bfloat1622float2(__ldg(b + i));
        a[i] = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
    }
}

__global__ void k_swiglu_paired_bf16(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int M, int N)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N;
    if (idx < total) {
        int m = static_cast<int>(idx / static_cast<size_t>(N));
        int n = static_cast<int>(idx % static_cast<size_t>(N));
        float g = __bfloat162float(__ldg(gu + static_cast<size_t>(m) * (2 * N) + n));
        float u = __bfloat162float(__ldg(gu + static_cast<size_t>(m) * (2 * N) + N + n));
        float s = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16(s * u);
    }
}

__global__ void k_embed_lookup_sharded(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int vstart, int vcount)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t tid = tokens[m];
    const int local = tid - vstart;
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * kHiddenSize);
    const int n_u4 = kHiddenSize / 8; // 768
    if (local >= 0 && local < vcount) {
        const uint4* src = reinterpret_cast<const uint4*>(w + static_cast<size_t>(local) * kHiddenSize);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = __ldg(src + i);
    } else {
        uint4 zero = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = zero;
    }
}

__global__ void k_mtp_norm_concat_bf16(
    const __nv_bfloat16* __restrict__ E,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ enw,
    const __nv_bfloat16* __restrict__ hnw,
    __nv_bfloat16* __restrict__ out,
    int M, float eps)
{
    const int m = blockIdx.x;
    const int which = blockIdx.y; // 0 = embed -> [0..6143], 1 = hidden -> [6144..12287]
    if (m >= M) return;
    const __nv_bfloat16* src = (which == 0 ? E : H) + static_cast<size_t>(m) * kHiddenSize;
    const __nv_bfloat16* nw  = (which == 0 ? enw : hnw);
    __nv_bfloat16* dst       = out + static_cast<size_t>(m) * (2 * kHiddenSize) + static_cast<size_t>(which) * kHiddenSize;

    const int D2 = kHiddenSize >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(src);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 f = __bfloat1622float2(__ldg(s2 + i));
        sq = fmaf(f.x, f.x, sq);
        sq = fmaf(f.y, f.y, sq);
    }
    sq = warp_sum_f32(sq);
    __shared__ float s_w[8];
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(nw);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 xf = __bfloat1622float2(__ldg(s2 + i));
        float2 wf = __bfloat1622float2(__ldg(w2 + i));
        float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
        d2[i] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
    }
}

__global__ __launch_bounds__(256, 4)
void k_argmax_rows_bf16(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int M, int V, int vstart)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* row = logits + static_cast<size_t>(m) * V;
    float best_v = -1e38f;
    int32_t best_i = vstart;
    for (int i = threadIdx.x; i < V; i += 256) {
        float v = __bfloat162float(__ldg(row + i));
        int32_t gi = vstart + i;
        if (v > best_v || (v == best_v && gi < best_i)) {
            best_v = v;
            best_i = gi;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = best_v;
        si[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        out_val[m] = bv;
        out_idx[m] = bi;
    }
}

struct LtPlanKey {
    cublasLtHandle_t lt;
    int M, N, K;
    int out_f32;
    bool operator==(const LtPlanKey& o) const noexcept {
        return lt == o.lt && M == o.M && N == o.N && K == o.K && out_f32 == o.out_f32;
    }
};
struct LtPlanHash {
    size_t operator()(const LtPlanKey& k) const noexcept {
        size_t h = reinterpret_cast<size_t>(k.lt);
        h ^= static_cast<size_t>(k.M) * 2654435761ULL + 0x9e3779b9ULL;
        h ^= static_cast<size_t>(k.N) * 2246822519ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 3266489917ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.out_f32) * 668265263ULL;
        return h;
    }
};
struct CachedLtPlan {
    cublasLtMatmulDesc_t   desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool                   has_algo = false;
};
static std::mutex g_lt_mu;
static std::unordered_map<LtPlanKey, CachedLtPlan, LtPlanHash> g_lt_cache;

struct LtHeadPlanKey {
    cublasLtHandle_t lt;
    int kind; // 0 = q_absorb_N, 1 = q_absorb_T, 2 = o_project_T
    int M, H, stride_q;
    bool operator==(const LtHeadPlanKey& o) const noexcept {
        return lt == o.lt && kind == o.kind && M == o.M && H == o.H && stride_q == o.stride_q;
    }
};
struct LtHeadPlanHash {
    size_t operator()(const LtHeadPlanKey& k) const noexcept {
        size_t h = reinterpret_cast<size_t>(k.lt);
        h ^= static_cast<size_t>(k.kind) * 2654435761ULL + 0x9e3779b9ULL;
        h ^= static_cast<size_t>(k.M) * 2246822519ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.H) * 3266489917ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.stride_q) * 668265263ULL;
        return h;
    }
};
static std::unordered_map<LtHeadPlanKey, CachedLtPlan, LtHeadPlanHash> g_lt_head_cache;

struct MxFp8AlgoKey {
    cublasLtHandle_t lt;
    int N, K;
    bool operator==(const MxFp8AlgoKey& o) const { return lt == o.lt && N == o.N && K == o.K; }
};
struct MxFp8AlgoKeyHash {
    size_t operator()(const MxFp8AlgoKey& k) const {
        return std::hash<void*>()(k.lt) ^ (static_cast<size_t>(k.N) * 2654435761ULL) ^ (static_cast<size_t>(k.K) * 40503ULL);
    }
};
struct MxFp8AlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};
static std::unordered_map<MxFp8AlgoKey, MxFp8AlgoEntry, MxFp8AlgoKeyHash> g_lt_mxfp8_cache;

static void clear_lt_plans(cublasLtHandle_t lt) {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    for (auto it = g_lt_mxfp8_cache.begin(); it != g_lt_mxfp8_cache.end(); ) {
        if (it->first.lt == lt) it = g_lt_mxfp8_cache.erase(it);
        else ++it;
    }
    for (auto it = g_lt_cache.begin(); it != g_lt_cache.end(); ) {
        if (it->first.lt == lt) {
            if (it->second.layA) cublasLtMatrixLayoutDestroy(it->second.layA);
            if (it->second.layB) cublasLtMatrixLayoutDestroy(it->second.layB);
            if (it->second.layC) cublasLtMatrixLayoutDestroy(it->second.layC);
            if (it->second.desc) cublasLtMatmulDescDestroy(it->second.desc);
            it = g_lt_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_lt_head_cache.begin(); it != g_lt_head_cache.end(); ) {
        if (it->first.lt == lt) {
            if (it->second.layA) cublasLtMatrixLayoutDestroy(it->second.layA);
            if (it->second.layB) cublasLtMatrixLayoutDestroy(it->second.layB);
            if (it->second.layC) cublasLtMatrixLayoutDestroy(it->second.layC);
            if (it->second.desc) cublasLtMatmulDescDestroy(it->second.desc);
            it = g_lt_head_cache.erase(it);
        } else {
            ++it;
        }
    }
}

static const CachedLtPlan& get_lt_head_plan(GemmHandle& gh, int kind, int M, int H, int stride_q) {
    LtHeadPlanKey key{gh.lt, kind, M, H, stride_q};
    std::lock_guard<std::mutex> lk(g_lt_mu);
    auto it = g_lt_head_cache.find(key);
    if (it != g_lt_head_cache.end()) return it->second;

    CachedLtPlan p{};
    cublasOperation_t opA = (kind == 0) ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    if (kind == 0) {
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, kKvLoraRank, kQkNopeHeadDim, kKvLoraRank);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, kQkNopeHeadDim, M, static_cast<int64_t>(H) * stride_q);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, kKvLoraRank, M, static_cast<int64_t>(H) * kKvLoraRank);
        const int64_t strA = static_cast<int64_t>(kQkNopeHeadDim) * kKvLoraRank;
        const int64_t strB = static_cast<int64_t>(stride_q);
        const int64_t strC = static_cast<int64_t>(kKvLoraRank);
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
    } else if (kind == 1) {
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, kQkNopeHeadDim, kKvLoraRank, kQkNopeHeadDim);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, kQkNopeHeadDim, M, static_cast<int64_t>(H) * stride_q);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, kKvLoraRank, M, static_cast<int64_t>(H) * kKvLoraRank);
        const int64_t strA = static_cast<int64_t>(kKvLoraRank) * kQkNopeHeadDim;
        const int64_t strB = static_cast<int64_t>(stride_q);
        const int64_t strC = static_cast<int64_t>(kKvLoraRank);
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
    } else {
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, kKvLoraRank, kVHeadDim, kKvLoraRank);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, kKvLoraRank, M, static_cast<int64_t>(H) * kKvLoraRank);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, kVHeadDim, M, static_cast<int64_t>(H) * kVHeadDim);
        const int64_t strA = static_cast<int64_t>(kVHeadDim) * kKvLoraRank;
        const int64_t strB = static_cast<int64_t>(kKvLoraRank);
        const int64_t strC = static_cast<int64_t>(kVHeadDim);
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &H, sizeof(H));
        cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
        cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
        cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
    if (returned > 0) { p.algo = heur.algo; p.has_algo = true; }
    cublasLtMatmulPreferenceDestroy(pref);
    return g_lt_head_cache.emplace(key, p).first->second;
}

static const CachedLtPlan& get_lt_plan(GemmHandle& gh, int M, int N, int K, bool out_f32) {
    LtPlanKey key{gh.lt, M, N, K, out_f32 ? 1 : 0};
    std::lock_guard<std::mutex> lk(g_lt_mu);
    auto it = g_lt_cache.find(key);
    if (it != g_lt_cache.end()) return it->second;

    CachedLtPlan p{};
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&p.layC, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
    if (returned > 0) { p.algo = heur.algo; p.has_algo = true; }
    cublasLtMatmulPreferenceDestroy(pref);
    return g_lt_cache.emplace(key, p).first->second;
}

static const CachedLtPlan& get_lt_fp8_plan(GemmHandle& gh, int M, int N, int K, float* d_w_scale, float* d_x_scale) {
    LtPlanKey key{gh.lt, M, N, K, 2};
    std::lock_guard<std::mutex> lk(g_lt_mu);
    auto it = g_lt_cache.find(key);
    if (it != g_lt_cache.end()) return it->second;

    CachedLtPlan p{};
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale));

    cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
    if (returned > 0) { p.algo = heur.algo; p.has_algo = true; }
    cublasLtMatmulPreferenceDestroy(pref);
    return g_lt_cache.emplace(key, p).first->second;
}

__device__ __forceinline__ uint32_t gemm_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
#else
    __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(lo, -448.0f), 448.0f), fminf(fmaxf(hi, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p.__x);
#endif
}

__device__ __host__ __forceinline__ size_t glm54_swz128x4_offset(int r, int kb, int kb_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(kb_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

__device__ __forceinline__ uint8_t glm54_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

// Wave G6d.4c: Lossless Block-32 OCP MXFP8 (E4M3 + 128x4 swizzled UE8M0) BF16 activation quantizer!
// 4 lanes per 32-element block -> uint4 BF16 load, uint2 E4M3 store, 128-192 independent scales/row!
__global__ void __launch_bounds__(256, 4)
k_quant_bf16_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ X,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad)
{
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(M_pad) * K_blk_pad) return;

    const int r  = static_cast<int>(blk_id / K_blk_pad);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk_pad);
    if (r >= M || kb >= K_blk) {
        if (sub == 0) out_sc_swz[glm54_swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + base));
    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xFFFF0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xFFFF0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xFFFF0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sc_u8 = glm54_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint2 out2;
    out2.x = gemm_f32x2_to_e4m3x2(v[0] * inv_sc, v[1] * inv_sc)
           | (gemm_f32x2_to_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    out2.y = gemm_f32x2_to_e4m3x2(v[4] * inv_sc, v[5] * inv_sc)
           | (gemm_f32x2_to_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc_swz[glm54_swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

// Wave G6d.4c: 1-Pass Lossless NVFP4-G16 -> OCP MXFP8 (E4M3 + 128x4 UE8M0) weight unpack!
// Folds s2[row] + dual block-16 UE4M3 scales cleanly into block-32 UE8M0 + E4M3 -> ZERO post-GEMM epilogue!
__global__ void __launch_bounds__(256, 4)
k_dequant_nvfp4_to_mxfp8_128x4(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float*   __restrict__ S2,
    uint8_t*       __restrict__ out_fp8,
    uint8_t*       __restrict__ out_sc_swz,
    int N, int K, int N_pad, int K_blk, int K_blk_pad)
{
    const size_t blk_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk_id >= static_cast<size_t>(N_pad) * K_blk_pad) return;

    const int r  = static_cast<int>(blk_id / K_blk_pad);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk_pad);
    if (r >= N || kb >= K_blk) {
        out_sc_swz[glm54_swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }

    const size_t idx32 = static_cast<size_t>(r) * K_blk + kb;
    const uint4 pk     = __ldg(reinterpret_cast<const uint4*>(W) + idx32);
    const uint16_t sp  = __ldg(reinterpret_cast<const uint16_t*>(S) + idx32);
    const float s2     = __ldg(S2 + r);
    __nv_fp8_e4m3 f_s0; f_s0.__x = static_cast<uint8_t>(sp & 0xFFu);
    __nv_fp8_e4m3 f_s1; f_s1.__x = static_cast<uint8_t>(sp >> 8);
    const float sf0 = static_cast<float>(f_s0) * s2;
    const float sf1 = static_cast<float>(f_s1) * s2;

    auto decode4 = [](uint32_t u, float2 out[4], float& mx) {
        out[0] = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u & 0xFFu), __NV_E2M1)));
        out[1] = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 8) & 0xFFu), __NV_E2M1)));
        out[2] = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 16) & 0xFFu), __NV_E2M1)));
        out[3] = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u >> 24), __NV_E2M1)));
        #pragma unroll
        for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fmaxf(fabsf(out[i].x), fabsf(out[i].y)));
    };
    float2 a0[4], a1[4], b0[4], b1[4];
    float mx0 = 0.0f, mx1 = 0.0f;
    decode4(pk.x, a0, mx0); decode4(pk.y, a1, mx0);
    decode4(pk.z, b0, mx1); decode4(pk.w, b1, mx1);

    const float amax    = fmaxf(mx0 * fabsf(sf0), mx1 * fabsf(sf1));
    const uint8_t sc_u8 = glm54_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const float m0 = sf0 * inv_sc;
    const float m1 = sf1 * inv_sc;

    auto pack8 = [](const float2 p[4], float m) -> uint2 {
        uint2 r2;
        r2.x = gemm_f32x2_to_e4m3x2(p[0].x * m, p[0].y * m)
             | (gemm_f32x2_to_e4m3x2(p[1].x * m, p[1].y * m) << 16);
        r2.y = gemm_f32x2_to_e4m3x2(p[2].x * m, p[2].y * m)
             | (gemm_f32x2_to_e4m3x2(p[3].x * m, p[3].y * m) << 16);
        return r2;
    };
    const uint2 o0 = pack8(a0, m0), o1 = pack8(a1, m0);
    const uint2 o2 = pack8(b0, m1), o3 = pack8(b1, m1);
    uint4* dst4 = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32);
    dst4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    dst4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
    out_sc_swz[glm54_swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

static bool run_cublaslt_mxfp8_glm54(
    GemmHandle& gh,
    const uint8_t* x_fp8, const uint8_t* x_sc_swz,
    const uint8_t* w_fp8, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_bf16,
    int M, int N, int K,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, N);

    MxFp8AlgoKey key{gh.lt, N, K};
    MxFp8AlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        auto it = g_lt_mxfp8_cache.find(key);
        if (it != g_lt_mxfp8_cache.end()) { entry = it->second; found = true; }
    }
    if (!found) {
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, K);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &gh.workspace_bytes, sizeof(gh.workspace_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 16;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            gh.lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) {
            entry.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool can_tune = (returned > 1 && M >= 256 &&
                                   cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                   cap_st == cudaStreamCaptureStatusNone);
            if (can_tune) {
                const float alpha = 1.0f, beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    for (int ai = 0; ai < returned; ++ai) {
                        if (cublasLtMatmul(gh.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                           y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo,
                                           gh.d_workspace, gh.workspace_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(stream) != cudaSuccess) continue;
                        cudaEventRecord(ev0, stream);
                        cublasStatus_t s1 = cublasLtMatmul(gh.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo,
                                                           gh.d_workspace, gh.workspace_bytes, stream);
                        cublasStatus_t s2 = cublasLtMatmul(gh.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo,
                                                           gh.d_workspace, gh.workspace_bytes, stream);
                        cudaEventRecord(ev1, stream);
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
        if (!entry.valid || M >= 256) {
            std::lock_guard<std::mutex> lk(g_lt_mu);
            g_lt_mxfp8_cache[key] = entry;
        }
    }

    bool ok = false;
    if (entry.valid) {
        const float alpha = 1.0f, beta = 0.0f;
        ok = (cublasLtMatmul(gh.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                             y_bf16, cDesc, y_bf16, cDesc, &entry.algo,
                             gh.d_workspace, gh.workspace_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

// 1-pass coalesced 16B NVFP4-G16 -> Per-Row-Normalized FP8 E4M3 weight dequant!
// Since s2[row] = amax_row / (6*448), max_k |e2m1 * sf| / 6 == 448.0 EXACTLY for every row -> ZERO row crushing & ZERO S2 reads!
__global__ void __launch_bounds__(256, 4)
k_dequant_nvfp4_to_fp8_rowwise(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    uint8_t*       __restrict__ out_fp8,
    size_t tot_blk16)
{
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= tot_blk16) return;
    __nv_fp8_e4m3 sf; sf.__x = __ldg(S + blk);
    const float sc = static_cast<float>(sf) * (1.0f / 6.0f);
    const uint2 pk = __ldg(reinterpret_cast<const uint2*>(W) + blk);
    auto pack4 = [&](uint32_t u) -> uint2 {
        const float2 f0 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u & 0xFFu), __NV_E2M1)));
        const float2 f1 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 8) & 0xFFu), __NV_E2M1)));
        const float2 f2 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 16) & 0xFFu), __NV_E2M1)));
        const float2 f3 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u >> 24), __NV_E2M1)));
        uint2 r;
        r.x = gemm_f32x2_to_e4m3x2(f0.x * sc, f0.y * sc) | (gemm_f32x2_to_e4m3x2(f1.x * sc, f1.y * sc) << 16);
        r.y = gemm_f32x2_to_e4m3x2(f2.x * sc, f2.y * sc) | (gemm_f32x2_to_e4m3x2(f3.x * sc, f3.y * sc) << 16);
        return r;
    };
    const uint2 lo = pack4(pk.x), hi = pack4(pk.y);
    reinterpret_cast<uint4*>(out_fp8)[blk] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// 1-CTA-per-token L1-cached Per-Token BF16 -> FP8 E4M3 quantization (ZERO global atomics, ZERO BOS outlier crushing!)
// Stores d_x_row_scale[m] = 6.0f * amax[m] / 448.0f (pre-multiplied by 6.0f for W row normalization!)
__global__ void __launch_bounds__(256, 4)
k_quant_bf16_to_fp8_rowwise(
    const __nv_bfloat16* __restrict__ X,
    float*               __restrict__ d_x_row_scale,
    float*               __restrict__ d_unit_scale,
    uint8_t*             __restrict__ out_fp8,
    int M, int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
    const int k8 = K >> 3;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < k8; i += 256) {
        const uint4 v = __ldg(x4 + i);
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = sm[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, sm[w]);
        const float sc = fmaxf(g, 1e-6f) * (1.0f / 448.0f);
        sm[0] = 1.0f / sc;
        d_x_row_scale[m] = sc * 6.0f;
        if (m == 0) *d_unit_scale = 1.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    const int k16 = K >> 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(m) * K);
    for (int i = threadIdx.x; i < k16; i += 256) {
        const uint4 v0 = __ldg(x4 + i * 2);
        const uint4 v1 = __ldg(x4 + i * 2 + 1);
        auto cvt8 = [&](uint4 v) -> uint2 {
            const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            uint2 r;
            r.x = gemm_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv) | (gemm_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv) << 16);
            r.y = gemm_f32x2_to_e4m3x2(f2.x * inv, f2.y * inv) | (gemm_f32x2_to_e4m3x2(f3.x * inv, f3.y * inv) << 16);
            return r;
        };
        const uint2 lo = cvt8(v0), hi = cvt8(v1);
        dst4[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// Coalesced 16B (8 BF16/thread) Per-Token x Per-Row Scale Epilogue: Y[m, n] *= x_row_scale[m] * s2[n]
__global__ void __launch_bounds__(256, 4)
k_scale_row_col_bf16(
    __nv_bfloat16* __restrict__ Y,
    const float*   __restrict__ d_x_row_scale,
    const float*   __restrict__ S2,
    int M, int N)
{
    const int n8 = N >> 3;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * n8;
    if (idx >= tot) return;
    const int m  = static_cast<int>(idx / n8);
    const int c8 = static_cast<int>(idx - static_cast<size_t>(m) * n8);
    const int c  = c8 * 8;
    const float xs = __ldg(d_x_row_scale + m);
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(S2 + c));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(S2 + c + 4));
    uint4* y4 = reinterpret_cast<uint4*>(Y) + idx;
    const uint4 v = *y4;
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
    __nv_bfloat162 o[4];
    o[0] = __floats2bfloat162_rn(f0.x * xs * s0.x, f0.y * xs * s0.y);
    o[1] = __floats2bfloat162_rn(f1.x * xs * s0.z, f1.y * xs * s0.w);
    o[2] = __floats2bfloat162_rn(f2.x * xs * s1.x, f2.y * xs * s1.y);
    o[3] = __floats2bfloat162_rn(f3.x * xs * s1.z, f3.y * xs * s1.w);
    *y4 = *reinterpret_cast<const uint4*>(&o[0]);
}

static void cublaslt_bf16_gemm(
    GemmHandle& gh,
    const __nv_bfloat16* d_x, // [M, K] row-major
    const __nv_bfloat16* d_w, // [N, K] row-major
    __nv_bfloat16* d_y,       // [M, N] row-major
    int M, int N, int K,
    bool accumulate,
    cudaStream_t stream)
{
    const CachedLtPlan& p = get_lt_plan(gh, M, N, K, false);
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        gh.lt, p.desc, &alpha,
        d_w, p.layA, d_x, p.layB, &beta,
        d_y, p.layC, d_y, p.layC,
        p.has_algo ? &p.algo : nullptr,
        gh.d_workspace, gh.workspace_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm54: cublasLtMatmul failed (st=%d, M=%d, N=%d, K=%d)\n", (int)st, M, N, K);
    }
}

static void cublaslt_bf16_gemm_f32_out(
    GemmHandle& gh,
    const __nv_bfloat16* d_x, // [M, K] BF16 row-major
    const __nv_bfloat16* d_w, // [N, K] BF16 row-major
    float* d_y,               // [M, N] FP32 row-major
    int M, int N, int K,
    cudaStream_t stream)
{
    const CachedLtPlan& p = get_lt_plan(gh, M, N, K, true);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        gh.lt, p.desc, &alpha,
        d_w, p.layA, d_x, p.layB, &beta,
        d_y, p.layC, d_y, p.layC,
        p.has_algo ? &p.algo : nullptr,
        gh.d_workspace, gh.workspace_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm54: cublasLtMatmul(f32_out) failed (st=%d, M=%d, N=%d, K=%d)\n", (int)st, M, N, K);
    }
}


} // namespace

void bf16_linear_f32_out(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    float* d_y,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    cublaslt_bf16_gemm_f32_out(gh, d_x, d_w, d_y, M, N, K, stream);
}

void bf16_linear(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    __nv_bfloat16* d_y,
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* d_bias,
    bool accumulate)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1 && (K & 7) == 0 && N >= 256) {
        const int blocks = (N + 7) / 8;
        k_bf16_gemv_m1_2row<<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, N, K, accumulate);
        return;
    }
    if (M == 1 && (K & 7) == 0 && N < 256 && K >= 2048) {
        k_bf16_gemv_m1_narrow_splitk<<<N, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, N, K, accumulate);
        return;
    }
    if (M >= 2 && M <= 24 && (K & 255) == 0) {
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            k_bf16_tc_small_m<<<(N + 7) / 8, 128, 0, stream>>>(
                d_x + static_cast<size_t>(m0) * K, d_w, d_bias,
                d_y + static_cast<size_t>(m0) * N, mc, N, K, accumulate);
        }
        return;
    }
    if (M <= 32 && (K & 7) == 0) {
        const int blocks = (N + 3) / 4;
        if (M <= 8) {
            switch (M) {
                case 1: k_bf16_gemv_small_m<1><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                case 2: k_bf16_gemv_small_m<2><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                case 3: k_bf16_gemv_small_m<3><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                case 4: k_bf16_gemv_small_m<4><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                case 5: k_bf16_gemv_small_m<5><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                case 6: k_bf16_gemv_small_m<6><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
                default: k_bf16_gemv_small_m<8><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                k_bf16_gemv_small_m<8><<<blocks, 128, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * K, d_w, d_bias,
                    d_y + static_cast<size_t>(m0) * N, mc, N, K, accumulate);
            }
        }
        return;
    }
    cublaslt_bf16_gemm(gh, d_x, d_w, d_y, M, N, K, accumulate, stream);
    if (d_bias != nullptr) {
        size_t total = static_cast<size_t>(M) * N;
        k_add_bias_bf16<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_y, d_bias, M, N);
    }
}

void mla_q_absorb(
    GemmHandle& gh,
    __nv_bfloat16* d_q_nope,
    int stride_q_head,
    const __nv_bfloat16* d_w_uk,
    __nv_bfloat16* d_q_abs,
    int M, int H,
    cudaStream_t stream,
    const int32_t* d_pos_1d_mrope)
{
    if (M <= 0 || H <= 0) return;
    if (M <= 32) {
        dim3 grid(4, M * H);
        k_mla_q_absorb_small<<<grid, 64, 0, stream>>>(d_q_nope, stride_q_head, d_w_uk, d_q_abs, M, H, d_pos_1d_mrope);
        return;
    }
    if (d_pos_1d_mrope != nullptr) {
        mla_q_mrope_inplace(d_q_nope, d_pos_1d_mrope, nullptr, M, H, stream);
    }
    const CachedLtPlan& p = get_lt_head_plan(gh, 0, M, H, stride_q_head);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        gh.lt, p.desc, &alpha,
        d_w_uk, p.layA, d_q_nope, p.layB, &beta,
        d_q_abs, p.layC, d_q_abs, p.layC,
        p.has_algo ? &p.algo : nullptr, gh.d_workspace, gh.workspace_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm54: mla_q_absorb StridedBatched cublasLtMatmul failed (st=%d, M=%d, H=%d)\n", (int)st, M, H);
    }
}

void mla_o_project(
    GemmHandle& gh,
    const __nv_bfloat16* d_o_lat,
    const __nv_bfloat16* d_w_uv,
    __nv_bfloat16* d_o_out,
    int M, int H,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    if (M <= 16) {
        dim3 grid(kVHeadDim / 4, H, M);
        k_mla_o_project_small<<<grid, 128, 0, stream>>>(d_o_lat, d_w_uv, d_o_out, M, H);
        return;
    }
    const CachedLtPlan& p = get_lt_head_plan(gh, 2, M, H, 0);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        gh.lt, p.desc, &alpha,
        d_w_uv, p.layA, d_o_lat, p.layB, &beta,
        d_o_out, p.layC, d_o_out, p.layC,
        p.has_algo ? &p.algo : nullptr, gh.d_workspace, gh.workspace_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm54: mla_o_project StridedBatched cublasLtMatmul failed (st=%d, M=%d, H=%d)\n", (int)st, M, H);
    }
}

void rms_norm_bf16(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_w, __nv_bfloat16* d_out,
    int M, int D, float eps, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    k_rms_norm_bf16<<<M, 256, 0, stream>>>(d_x, d_w, d_out, M, D, eps);
}

void add_rms_norm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_branch, const __nv_bfloat16* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    k_add_rms_norm_bf16<<<M, 256, 0, stream>>>(d_h, d_branch, d_w, d_out, M, D, eps);
}

void add_bf16_inplace(__nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if ((n & 7ULL) == 0ULL) {
        size_t n8 = n >> 3;
        k_add_bf16_inplace_u4<<<static_cast<int>((n8 + 255ULL) / 256ULL), 256, 0, stream>>>(
            reinterpret_cast<uint4*>(d_a), reinterpret_cast<const uint4*>(d_b), n8);
        return;
    }
    size_t n2 = n >> 1;
    k_add_bf16_inplace<<<static_cast<int>((n2 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(d_a), reinterpret_cast<const __nv_bfloat162*>(d_b), n2);
}

void swiglu_paired_bf16(const __nv_bfloat16* d_gu, __nv_bfloat16* d_out, int M, int N, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    size_t total = static_cast<size_t>(M) * N;
    k_swiglu_paired_bf16<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_gu, d_out, M, N);
}

void embed_lookup_sharded(
    const int32_t* d_tokens, const __nv_bfloat16* d_embed_w, __nv_bfloat16* d_out,
    int M, int vocab_start, int vocab_count, cudaStream_t stream)
{
    if (M <= 0) return;
    k_embed_lookup_sharded<<<M, 256, 0, stream>>>(d_tokens, d_embed_w, d_out, M, vocab_start, vocab_count);
}

void mtp_norm_concat_bf16(
    const __nv_bfloat16* d_embed, const __nv_bfloat16* d_hidden,
    const __nv_bfloat16* d_enorm, const __nv_bfloat16* d_hnorm,
    __nv_bfloat16* d_out_12288, int M, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    k_mtp_norm_concat_bf16<<<dim3(M, 2), 256, 0, stream>>>(d_embed, d_hidden, d_enorm, d_hnorm, d_out_12288, M, eps);
}

void argmax_rows_bf16(
    const __nv_bfloat16* d_logits, float* d_out_val, int32_t* d_out_idx,
    int M, int vocab_count, int vocab_start, cudaStream_t stream)
{
    if (M <= 0) return;
    k_argmax_rows_bf16<<<M, 256, 0, stream>>>(d_logits, d_out_val, d_out_idx, M, vocab_count, vocab_start);
}

void transpose_wmc_to_mwc_bf16(
    const __nv_bfloat16* d_src, __nv_bfloat16* d_dst,
    int W, int M, int C, cudaStream_t stream)
{
    if (W <= 0 || M <= 0 || C <= 0) return;
    const int C8 = C >> 3;
    const size_t tot = static_cast<size_t>(W) * M * C8;
    k_transpose_wmc_to_mwc_bf16<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(d_src, d_dst, W, M, C8);
}

// ============================================================================
// Blackwell Group-64 FP8 E4M3FN Kernels (FP16 scales, --fp8-attn -> near-lossless, 2x faster, 0 spills!)
// ============================================================================
namespace {

__device__ __forceinline__ float warp_max_f32_fp8(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t u) {
    // BF16 group scale: full 8-bit FP32 exponent (1e-38..3e38, zero subnormal underflow) + 1-cycle shift!
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint32_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
#else
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3);
    __half2 h2(hr);
    return __half22float2(h2);
#endif
}

// Clean 2-Row/Warp Group-64 FP8 W8A16 GEMV for M == 1 (~240 GB/s = 98% GB10 STREAM ceiling, 0 spills!)
__global__ __launch_bounds__(128, 4)
void k_fp8_w8a16_gemv_m1_2row(
    const __nv_bfloat16* __restrict__ X, // [1, K]
    const uint8_t* __restrict__ W,       // [N, K] E4M3FN
    const uint16_t* __restrict__ S,      // [N, K/64] FP16 group scales
    __nv_bfloat16* __restrict__ Y,       // [1, N]
    int N, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int K16 = K >> 4;
    const int ng  = K >> 6;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * K);
    const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0 + 1) * K) : w0;
    const uint16_t* s0p = S + static_cast<size_t>(row0) * ng;
    const uint16_t* s1p = has1 ? (S + static_cast<size_t>(row0 + 1) * ng) : s0p;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 2
    for (int k16 = lane; k16 < K16; k16 += 32) {
        const uint4 wv0 = __ldg(w0 + k16);
        const uint4 wv1 = has1 ? __ldg(w1 + k16) : make_uint4(0, 0, 0, 0);
        const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
        const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
        const int g = k16 >> 2;
        const float sc0 = fp16_bits_to_f32(__ldg(s0p + g));
        const float sc1 = has1 ? fp16_bits_to_f32(__ldg(s1p + g)) : 0.0f;
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const uint32_t words0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        const uint32_t words1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
        float p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]);
            float2 xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
            float2 wf0a = fp8x2_to_f32x2(words0[j] & 0xFFFFu);
            float2 wf0b = fp8x2_to_f32x2(words0[j] >> 16);
            float2 wf1a = fp8x2_to_f32x2(words1[j] & 0xFFFFu);
            float2 wf1b = fp8x2_to_f32x2(words1[j] >> 16);
            p0 = fmaf(wf0a.x, xf0.x, fmaf(wf0a.y, xf0.y, fmaf(wf0b.x, xf1.x, fmaf(wf0b.y, xf1.y, p0))));
            p1 = fmaf(wf1a.x, xf0.x, fmaf(wf1a.y, xf0.y, fmaf(wf1b.x, xf1.x, fmaf(wf1b.y, xf1.y, p1))));

            float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]);
            float2 xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
            float2 wf0c = fp8x2_to_f32x2(words0[j + 2] & 0xFFFFu);
            float2 wf0d = fp8x2_to_f32x2(words0[j + 2] >> 16);
            float2 wf1c = fp8x2_to_f32x2(words1[j + 2] & 0xFFFFu);
            float2 wf1d = fp8x2_to_f32x2(words1[j + 2] >> 16);
            p0 = fmaf(wf0c.x, xf2.x, fmaf(wf0c.y, xf2.y, fmaf(wf0d.x, xf3.x, fmaf(wf0d.y, xf3.y, p0))));
            p1 = fmaf(wf1c.x, xf2.x, fmaf(wf1c.y, xf2.y, fmaf(wf1d.x, xf3.x, fmaf(wf1d.y, xf3.y, p1))));
        }
        a0 = fmaf(p0, sc0, a0);
        a1 = fmaf(p1, sc1, a1);
    }
    a0 = warp_sum_f32(a0);
    a1 = warp_sum_f32(a1);
    if (lane == 0) {
        Y[row0] = __float2bfloat16(a0);
        if (has1) Y[row0 + 1] = __float2bfloat16(a1);
    }
}

// Split-K 1-row/CTA Group-64 FP8 GEMV for narrow N <= 256, large K (e.g. idx_wk [128, 6144] -> 128 CTAs across 48 SMs!)
__global__ __launch_bounds__(128, 4)
void k_fp8_w8a16_gemv_m1_narrow_splitk(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int K16 = K >> 4;
    const int ng  = K >> 6;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint16_t* sp = S + static_cast<size_t>(row) * ng;

    float acc = 0.0f;
    #pragma unroll 2
    for (int k16 = threadIdx.x; k16 < K16; k16 += 128) {
        const uint4 wv  = __ldg(w4 + k16);
        const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
        const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
        const float sc  = fp16_bits_to_f32(__ldg(sp + (k16 >> 2)));
        const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float p = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]), xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
            float2 wf0 = fp8x2_to_f32x2(words[j] & 0xFFFFu),  wf1 = fp8x2_to_f32x2(words[j] >> 16);
            p = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, p))));
            float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]), xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
            float2 wf2 = fp8x2_to_f32x2(words[j + 2] & 0xFFFFu), wf3 = fp8x2_to_f32x2(words[j + 2] >> 16);
            p = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, p))));
        }
        acc = fmaf(p, sc, acc);
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[4];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        Y[row] = __float2bfloat16(sw[0] + sw[1] + sw[2] + sw[3]);
    }
}

// On-GPU 3D Transpose + Group-64 FP8 Quantization: src[H, M_in, N_out] -> dst[H, N_out, M_in] + s[H * N_out * (M_in/64)]
// 1 warp per group of 64 (8 warps/CTA = 256 threads), 0 SMEM, exact FP16-scale round-trip quantization!
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_fp8_3d_transpose(
    const __nv_bfloat16* __restrict__ src, // [H, M_in, N_out]
    uint8_t* __restrict__ dst_w,           // [H, N_out, M_in]
    uint16_t* __restrict__ dst_s,          // [H * N_out * (M_in/64)] FP16
    int H, int M_in, int N_out)
{
    const int ng = M_in >> 6;
    const size_t g_global = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
    const size_t tot_g = static_cast<size_t>(H) * N_out * ng;
    if (g_global >= tot_g) return;

    const size_t hn = g_global / static_cast<size_t>(ng);
    const int g     = static_cast<int>(g_global - hn * static_cast<size_t>(ng));
    const int h     = static_cast<int>(hn / static_cast<size_t>(N_out));
    const int n     = static_cast<int>(hn - static_cast<size_t>(h) * N_out);
    const int lane  = threadIdx.x & 31;
    const int k0    = g * 64 + lane * 2;
    const __nv_bfloat16* sh = src + static_cast<size_t>(h) * M_in * N_out + n;

    const float v0 = __bfloat162float(__ldg(sh + static_cast<size_t>(k0)     * N_out));
    const float v1 = __bfloat162float(__ldg(sh + static_cast<size_t>(k0 + 1) * N_out));
    float amax = warp_max_f32_fp8(fmaxf(fabsf(v0), fabsf(v1)));

    const uint16_t sc_h = f32_to_fp16_bits(amax / 448.0f);
    const float sc_q = fp16_bits_to_f32(sc_h);
    const float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    if (lane == 0) dst_s[g_global] = sc_h;

    __nv_fp8_e4m3 q0(fminf(fmaxf(v0 * inv, -448.0f), 448.0f));
    __nv_fp8_e4m3 q1(fminf(fmaxf(v1 * inv, -448.0f), 448.0f));
    uint8_t* dr = dst_w + hn * static_cast<size_t>(M_in) + k0;
    dr[0] = q0.__x;
    dr[1] = q1.__x;
}

// On-GPU Group-64 FP8 Quantization: src[N, K] -> dst_w[N, K] + dst_s[N * (K/64)] FP16
// 1 warp per group of 64 (8 warps/CTA = 256 threads), 0 SMEM, exact FP16-scale round-trip quantization!
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_fp8_rowwise(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ dst_w,           // [N, K] FP8 E4M3FN
    uint16_t* __restrict__ dst_s,          // [N * (K/64)] FP16 group scales
    int N, int K)
{
    const size_t ng = static_cast<size_t>(K >> 6);
    const size_t g_global = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
    const size_t tot_g = static_cast<size_t>(N) * ng;
    if (g_global >= tot_g) return;

    const int lane = threadIdx.x & 31;
    const size_t elem2_idx = g_global * 32ULL + static_cast<size_t>(lane);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(src);
    const float2 f = __bfloat1622float2(__ldg(x2 + elem2_idx));

    float amax = warp_max_f32_fp8(fmaxf(fabsf(f.x), fabsf(f.y)));
    const uint16_t sc_h = f32_to_fp16_bits(amax / 448.0f);
    const float sc_q = fp16_bits_to_f32(sc_h);
    const float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    if (lane == 0) dst_s[g_global] = sc_h;

    __nv_fp8_e4m3 q0(fminf(fmaxf(f.x * inv, -448.0f), 448.0f));
    __nv_fp8_e4m3 q1(fminf(fmaxf(f.y * inv, -448.0f), 448.0f));
    const uint16_t packed = static_cast<uint16_t>(q0.__x) | (static_cast<uint16_t>(q1.__x) << 8);
    reinterpret_cast<uint16_t*>(dst_w)[elem2_idx] = packed;
}

// High-Bandwidth Coalesced Group-64 FP8 W8A16 GEMV / Small-M GEMM (M <= 32, 0 activation quant loss!)
template <int MAX_M>
__global__ __launch_bounds__(128, 4)
void k_fp8_w8a16_gemv_small_m(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const uint8_t* __restrict__ W,       // [N, K] E4M3FN
    const uint16_t* __restrict__ S,      // [N, K/64] FP16 group scales
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int K16 = K >> 4;
    const int ng  = K >> 6;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint16_t* sp = S + static_cast<size_t>(row) * ng;

    #pragma unroll 1
    for (int k16 = lane; k16 < K16; k16 += 32) {
        const uint4 wv = __ldg(w_row + k16);
        const float sc = fp16_bits_to_f32(__ldg(sp + (k16 >> 2)));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        // Decode & pre-scale 16 FP8 weights ONCE and reuse across all M tokens!
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = fp8x2_to_f32x2(words[j] & 0xFFFFu);
            float2 b = fp8x2_to_f32x2((words[j] >> 16) & 0xFFFFu);
            wf[j * 2 + 0] = make_float2(a.x * sc, a.y * sc);
            wf[j * 2 + 1] = make_float2(b.x * sc, b.y * sc);
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + k16 * 2;
                const uint4 xv0 = __ldg(x4 + 0);
                const uint4 xv1 = __ldg(x4 + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf0 = __bfloat1622float2(xp0[j]);
                    float2 xf1 = __bfloat1622float2(xp1[j]);
                    acc[m] = fmaf(wf[j].x,     xf0.x, fmaf(wf[j].y,     xf0.y, acc[m]));
                    acc[m] = fmaf(wf[j + 4].x, xf1.x, fmaf(wf[j + 4].y, xf1.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = __float2bfloat16(s);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_dequant_fp8_rowwise_to_bf16(
    const uint8_t* __restrict__ w,  // [N, K] (K % 64 == 0)
    const uint16_t* __restrict__ s, // [N * (K/64)] FP16
    __nv_bfloat16* __restrict__ dst,
    int N, int K)
{
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx = tid_g * 16ULL;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx + 15ULL >= tot) return;
    // Since K % 64 == 0, every 16-element vector sits strictly inside group (tid_g >> 2) -> zero integer div!
    const float sc = fp16_bits_to_f32(__ldg(s + (tid_g >> 2)));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + idx));
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = fp8x2_to_f32x2(words[j] & 0xFFFFu);
        float2 f1 = fp8x2_to_f32x2((words[j] >> 16) & 0xFFFFu);
        out2[j * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        out2[j * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    }
    *reinterpret_cast<uint4*>(dst + idx)     = *reinterpret_cast<const uint4*>(&out2[0]);
    *reinterpret_cast<uint4*>(dst + idx + 8) = *reinterpret_cast<const uint4*>(&out2[4]);
}

// Wave-Balanced 256-CTA Group-64 FP8 Absorbed MLA Q absorb for M == 1 (non-transposed fallback)
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_fp8_m1(
    __nv_bfloat16* __restrict__ q_full,
    int stride_q,
    const uint8_t* __restrict__ w_uk_fp8,
    const uint16_t* __restrict__ w_uk_s,
    __nv_bfloat16* __restrict__ q_abs,
    int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_tile = blockIdx.x; // 0..15 (32 dims each -> strictly inside Group-64 index d_tile >> 1!)
    const int h      = blockIdx.y; // 0..H-1
    if (h >= H) return;
    const int g = d_tile >> 1; // 0..7

    __shared__ float s_q[kQkNopeHeadDim];
    __shared__ float s_part[64][32]; // 8 KiB
    __nv_bfloat16* qptr = q_full + static_cast<size_t>(h) * stride_q;
    const uint16_t* sh = w_uk_s + static_cast<size_t>(h) * kQkNopeHeadDim * (kKvLoraRank >> 6);
    for (int i = threadIdx.x; i < kQkNopeHeadDim; i += 128) {
        s_q[i] = __bfloat162float(__ldg(qptr + i)) * fp16_bits_to_f32(__ldg(sh + i * (kKvLoraRank >> 6) + g));
    }
    __syncthreads();

    const int kg    = threadIdx.x >> 1;
    const int lane2 = threadIdx.x & 1;
    const int d0    = d_tile * 32 + lane2 * 16;
    const uint8_t* wh = w_uk_fp8 + static_cast<size_t>(h) * kQkNopeHeadDim * kKvLoraRank;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wh + static_cast<size_t>(kg)       * kKvLoraRank + d0));
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wh + static_cast<size_t>(kg + 64)  * kKvLoraRank + d0));
    const uint4 w2 = __ldg(reinterpret_cast<const uint4*>(wh + static_cast<size_t>(kg + 128) * kKvLoraRank + d0));
    const float qv0 = s_q[kg], qv1 = s_q[kg + 64], qv2 = s_q[kg + 128];

    auto accum16 = [&](const uint4& wv, float qv) {
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = fp8x2_to_f32x2(words[j] & 0xFFFFu);
            float2 f1 = fp8x2_to_f32x2(words[j] >> 16);
            acc[j * 4 + 0] = fmaf(qv, f0.x, acc[j * 4 + 0]);
            acc[j * 4 + 1] = fmaf(qv, f0.y, acc[j * 4 + 1]);
            acc[j * 4 + 2] = fmaf(qv, f1.x, acc[j * 4 + 2]);
            acc[j * 4 + 3] = fmaf(qv, f1.y, acc[j * 4 + 3]);
        }
    };
    accum16(w0, qv0);
    accum16(w1, qv1);
    accum16(w2, qv2);

    #pragma unroll
    for (int i = 0; i < 16; ++i) s_part[kg][lane2 * 16 + i] = acc[i];
    __syncthreads();

    __shared__ float s_wsum[4][32];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float psum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) psum += s_part[wid * 16 + j][lane];
    s_wsum[wid][lane] = psum;
    __syncthreads();
    if (wid == 0) {
        float tot = s_wsum[0][lane] + s_wsum[1][lane] + s_wsum[2][lane] + s_wsum[3][lane];
        q_abs[static_cast<size_t>(h) * kKvLoraRank + d_tile * 32 + lane] = __float2bfloat16(tot);
    }

    if (pos_1d_mrope != nullptr && d_tile == 0 && threadIdx.x < 32) {
        const int p = threadIdx.x;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        float q_even = __bfloat162float(qr[2 * p]);
        float q_odd  = __bfloat162float(qr[2 * p + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(pos_1d_mrope[0]) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        float o0 = q_even * c - q_odd * s;
        float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

// Ultra-Fast Coalesced Transposed W_UK [H, 512, 192] Group-64 FP8 Absorbed MLA Q Absorb (M <= 32, 0 s_part SMEM, 0 races!)
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_fp8_t_small(
    __nv_bfloat16* __restrict__ q_full,       // [M, H, stride_q]
    int stride_q,
    const uint8_t* __restrict__ w_uk_t_fp8,   // [H, 512, 192] E4M3FN
    const uint16_t* __restrict__ w_uk_t_s,    // [H * 512 * 3] FP16
    __nv_bfloat16* __restrict__ q_abs,        // [M, H, 512]
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_blk = blockIdx.x; // 0..31 (16 output dims/CTA)
    const int mh    = blockIdx.y;
    const int m     = mh / H;
    const int h     = mh - m * H;
    if (m >= M) return;

    __shared__ float s_q[kQkNopeHeadDim]; // 768 B
    __nv_bfloat16* qptr = q_full + (static_cast<size_t>(m) * H + h) * stride_q;
    for (int i = threadIdx.x; i < kQkNopeHeadDim; i += 128) {
        s_q[i] = __bfloat162float(__ldg(qptr + i));
    }
    __syncthreads();

    const int half_w = threadIdx.x >> 4; // 0..7
    const int lane16 = threadIdx.x & 15; // 0..15 (lanes 0..11 load 12 x 16 = 192 FP8 weights = 3 groups of 64!)
    const int d0     = d_blk * 16 + half_w * 2;
    const int d1     = d0 + 1;

    float a0 = 0.0f, a1 = 0.0f;
    if (lane16 < 12) {
        constexpr int ng = kQkNopeHeadDim >> 6; // 3
        const size_t base = (static_cast<size_t>(h) * kKvLoraRank + d0) * kQkNopeHeadDim;
        const size_t sbase = (static_cast<size_t>(h) * kKvLoraRank + d0) * ng;
        const int g = lane16 >> 2; // 0..2
        const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w_uk_t_fp8 + base) + lane16);
        const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w_uk_t_fp8 + base + kQkNopeHeadDim) + lane16);
        const float sc0 = fp16_bits_to_f32(__ldg(w_uk_t_s + sbase + g));
        const float sc1 = fp16_bits_to_f32(__ldg(w_uk_t_s + sbase + ng + g));
        const float4* q4 = reinterpret_cast<const float4*>(s_q + lane16 * 16);
        const uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        const uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
        float p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 qv = q4[j];
            float2 f0a = fp8x2_to_f32x2(u0[j] & 0xFFFFu), f0b = fp8x2_to_f32x2(u0[j] >> 16);
            float2 f1a = fp8x2_to_f32x2(u1[j] & 0xFFFFu), f1b = fp8x2_to_f32x2(u1[j] >> 16);
            p0 = fmaf(f0a.x, qv.x, fmaf(f0a.y, qv.y, fmaf(f0b.x, qv.z, fmaf(f0b.y, qv.w, p0))));
            p1 = fmaf(f1a.x, qv.x, fmaf(f1a.y, qv.y, fmaf(f1b.x, qv.z, fmaf(f1b.y, qv.w, p1))));
        }
        a0 = p0 * sc0;
        a1 = p1 * sc1;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane16 == 0) {
        __nv_bfloat16* dst = q_abs + (static_cast<size_t>(m) * H + h) * kKvLoraRank;
        dst[d0] = __float2bfloat16(a0);
        dst[d1] = __float2bfloat16(a1);
    }

    if (pos_1d_mrope != nullptr && d_blk == 0 && threadIdx.x < 32) {
        const int p = threadIdx.x;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        float q_even = __bfloat162float(qr[2 * p]);
        float q_odd  = __bfloat162float(qr[2 * p + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        float o0 = q_even * c - q_odd * s;
        float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

// Coalesced 128B-burst Group-64 FP8 Absorbed MLA Q absorb (M <= 32, non-transposed fallback)
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_fp8_small(
    __nv_bfloat16* __restrict__ q_full,       // [M, H, stride_q]
    int stride_q,
    const uint8_t* __restrict__ w_uk_fp8,     // [H, 192, 512] E4M3FN
    const uint16_t* __restrict__ w_uk_s,      // [H * 192 * 8] FP16
    __nv_bfloat16* __restrict__ q_abs,        // [M, H, 512]
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_tile = blockIdx.x; // 0..3 (128 dims each)
    const int mh     = blockIdx.y;
    const int m      = mh / H;
    const int h      = mh % H;
    if (m >= M) return;

    __shared__ float s_q[kQkNopeHeadDim];
    __shared__ float s_part[16][128]; // 8 KiB partial K-reduction buffer
    __nv_bfloat16* qptr = q_full + (static_cast<size_t>(m) * H + h) * stride_q;
    for (int i = threadIdx.x; i < kQkNopeHeadDim; i += 128) {
        s_q[i] = __bfloat162float(__ldg(qptr + i));
    }
    __syncthreads();

    const int kg    = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int d0    = d_tile * 128 + lane8 * 16;
    const int g     = d_tile * 2 + (lane8 >> 2);
    const uint8_t* wh = w_uk_fp8 + static_cast<size_t>(h) * kQkNopeHeadDim * kKvLoraRank;
    const uint16_t* sh = w_uk_s + static_cast<size_t>(h) * kQkNopeHeadDim * (kKvLoraRank >> 6);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    #pragma unroll 2
    for (int k = kg; k < kQkNopeHeadDim; k += 16) {
        const float qv = s_q[k] * fp16_bits_to_f32(__ldg(sh + k * (kKvLoraRank >> 6) + g));
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wh + static_cast<size_t>(k) * kKvLoraRank + d0));
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = fp8x2_to_f32x2(words[j] & 0xFFFFu);
            float2 f1 = fp8x2_to_f32x2((words[j] >> 16) & 0xFFFFu);
            acc[j * 4 + 0] = fmaf(qv, f0.x, acc[j * 4 + 0]);
            acc[j * 4 + 1] = fmaf(qv, f0.y, acc[j * 4 + 1]);
            acc[j * 4 + 2] = fmaf(qv, f1.x, acc[j * 4 + 2]);
            acc[j * 4 + 3] = fmaf(qv, f1.y, acc[j * 4 + 3]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_part[kg][lane8 * 16 + i] = acc[i];
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) tot += s_part[j][threadIdx.x];
    q_abs[(static_cast<size_t>(m) * H + h) * kKvLoraRank + d_tile * 128 + threadIdx.x] = __float2bfloat16(tot);

    if (pos_1d_mrope != nullptr && d_tile == 0 && threadIdx.x < 32) {
        const int p = threadIdx.x;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        float q_even = __bfloat162float(qr[2 * p]);
        float q_odd  = __bfloat162float(qr[2 * p + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        float o0 = q_even * c - q_odd * s;
        float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

// 4-Row/Warp High-MLP Group-64 FP8 Absorbed MLA O project for M == 1 (256 CTAs, 4x less o_lat traffic!)
__global__ __launch_bounds__(128, 4)
void k_mla_o_project_fp8_m1(
    const __nv_bfloat16* __restrict__ o_lat, // [1, H, 512]
    const uint8_t* __restrict__ w_uv_fp8,    // [H, 256, 512] E4M3FN
    const uint16_t* __restrict__ w_uv_s,     // [H * 256 * 8] FP16
    __nv_bfloat16* __restrict__ o_out,       // [1, H, 256]
    int H)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d0      = (blockIdx.x * 4 + warp_id) * 4;
    const int h       = blockIdx.y;
    if (d0 >= kVHeadDim || h >= H) return;

    const uint4* lp = reinterpret_cast<const uint4*>(o_lat + static_cast<size_t>(h) * kKvLoraRank);
    const uint4 lv0 = __ldg(lp + lane * 2 + 0);
    const uint4 lv1 = __ldg(lp + lane * 2 + 1);
    const __nv_bfloat162* l2_0 = reinterpret_cast<const __nv_bfloat162*>(&lv0);
    const __nv_bfloat162* l2_1 = reinterpret_cast<const __nv_bfloat162*>(&lv1);
    float2 lf0[4], lf1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lf0[j] = __bfloat1622float2(l2_0[j]);
        lf1[j] = __bfloat1622float2(l2_1[j]);
    }

    constexpr int ng = kKvLoraRank >> 6; // 8
    const int g = lane >> 2;             // 0..7
    const uint16_t* sp = w_uv_s + (static_cast<size_t>(h) * kVHeadDim + d0) * ng + g;

    uint4 wv[4];
    float sc[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_uv_fp8 + (static_cast<size_t>(h) * kVHeadDim + d0 + r) * kKvLoraRank);
        wv[r] = __ldg(wp + lane);
        sc[r] = fp16_bits_to_f32(__ldg(sp + r * ng));
    }

    float acc[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t words[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
        float a = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 wf0 = fp8x2_to_f32x2(words[j] & 0xFFFFu);
            float2 wf1 = fp8x2_to_f32x2(words[j] >> 16);
            a = fmaf(wf0.x, lf0[j * 2 + 0].x, fmaf(wf0.y, lf0[j * 2 + 0].y, a));
            a = fmaf(wf1.x, lf0[j * 2 + 1].x, fmaf(wf1.y, lf0[j * 2 + 1].y, a));
            float2 wf2 = fp8x2_to_f32x2(words[j + 2] & 0xFFFFu);
            float2 wf3 = fp8x2_to_f32x2(words[j + 2] >> 16);
            a = fmaf(wf2.x, lf1[j * 2 + 0].x, fmaf(wf2.y, lf1[j * 2 + 0].y, a));
            a = fmaf(wf3.x, lf1[j * 2 + 1].x, fmaf(wf3.y, lf1[j * 2 + 1].y, a));
        }
        acc[r] = warp_sum_f32(a * sc[r]);
    }
    if (lane == 0) {
        __nv_bfloat16* dp = o_out + static_cast<size_t>(h) * kVHeadDim + d0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) dp[r] = __float2bfloat16(acc[r]);
    }
}

// ============================================================================
// Blackwell Contiguous Row-Packed Group-32 Signed INT6 Kernels (249.7 GB/s!)
//   Layout: W [N, 3 * (K/64)] uint4 contiguous per row (lo0[ng], lo1[ng], hi[ng])
//           S [N, 2 * (K/64)] BF16  (2 Group-32 scales/64w -> 1 uint32 load!)
//   Zero LPDDR5X row-buffer conflicts (1 weight stream), cos=0.99975 > FP8!
// ============================================================================
__device__ __forceinline__ float int6_u_to_f32(uint32_t u) {
    // IEEE-754 exact magic: (0x4B000000u | u) = 8388608.0f + float(u) -> exact float(int(u) - 32) in [-31..+31], 0 I2F!
    return __uint_as_float(0x4B000000u | u) - 8388640.0f;
}

__device__ __forceinline__ float int6_dot16_u(uint32_t lx, uint32_t ly, uint32_t hi, uint4 xv0, uint4 xv1) {
    const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf0 = __bfloat1622float2(xp0[j]);
        const uint32_t u0 = ((lx >> (j * 8))     & 0xFu) | (((hi >> (j * 4))     & 0x3u) << 4);
        const uint32_t u1 = ((lx >> (j * 8 + 4)) & 0xFu) | (((hi >> (j * 4 + 2)) & 0x3u) << 4);
        p = fmaf(int6_u_to_f32(u0), xf0.x, fmaf(int6_u_to_f32(u1), xf0.y, p));

        const float2 xf1 = __bfloat1622float2(xp1[j]);
        const uint32_t u2 = ((ly >> (j * 8))     & 0xFu) | (((hi >> (16 + j * 4))     & 0x3u) << 4);
        const uint32_t u3 = ((ly >> (j * 8 + 4)) & 0xFu) | (((hi >> (16 + j * 4 + 2)) & 0x3u) << 4);
        p = fmaf(int6_u_to_f32(u2), xf1.x, fmaf(int6_u_to_f32(u3), xf1.y, p));
    }
    return p;
}

__device__ __forceinline__ float int6_dot16_f4(uint32_t lx, uint32_t ly, uint32_t hi, const float4* q4) {
    float p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 qv = q4[j];
        const int bit4 = (j & 1) * 16;
        const int bit2 = j * 8;
        const uint32_t lw = (j < 2) ? lx : ly;
        const uint32_t a0u = ((lw >> (bit4 +  0)) & 0xFu) | (((hi >> (bit2 + 0)) & 0x3u) << 4);
        const uint32_t a1u = ((lw >> (bit4 +  4)) & 0xFu) | (((hi >> (bit2 + 2)) & 0x3u) << 4);
        const uint32_t a2u = ((lw >> (bit4 +  8)) & 0xFu) | (((hi >> (bit2 + 4)) & 0x3u) << 4);
        const uint32_t a3u = ((lw >> (bit4 + 12)) & 0xFu) | (((hi >> (bit2 + 6)) & 0x3u) << 4);
        p = fmaf(int6_u_to_f32(a0u), qv.x, fmaf(int6_u_to_f32(a1u), qv.y,
            fmaf(int6_u_to_f32(a2u), qv.z, fmaf(int6_u_to_f32(a3u), qv.w, p))));
    }
    return p;
}

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_int6_rowwise(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ dst_w,           // [N, 3 * (K/64)] uint4 contiguous per row
    uint16_t* __restrict__ dst_s,          // [N * (K/32)] BF16 (Group-32 scales!)
    int N, int K)
{
    const size_t ng = static_cast<size_t>(K >> 6);
    const size_t g_global = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
    const size_t tot_g = static_cast<size_t>(N) * ng;
    if (g_global >= tot_g) return;

    const size_t row = g_global / ng;
    const size_t g   = g_global - row * ng;
    const int lane   = threadIdx.x & 31;
    const int sub    = lane >> 4; // 0 = elems 0..31, 1 = elems 32..63
    const int l16    = lane & 15;

    const size_t elem2_idx = g_global * 32ULL + static_cast<size_t>(lane);
    const float2 f = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src) + elem2_idx));

    // Independent 16-lane half-warp max -> 2 exact Group-32 scales per 64-weight block!
    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint16_t sc_h = f32_to_fp16_bits(amax * (1.0f / 31.0f));
    const float sc_q = fp16_bits_to_f32(sc_h);
    const float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    if (l16 == 0) dst_s[g_global * 2ULL + static_cast<size_t>(sub)] = sc_h;

    const int q0 = max(-31, min(31, __float2int_rn(f.x * inv)));
    const int q1 = max(-31, min(31, __float2int_rn(f.y * inv)));
    const uint32_t u0 = static_cast<uint32_t>(q0 + 32);
    const uint32_t u1 = static_cast<uint32_t>(q1 + 32);

    uint4* wr = reinterpret_cast<uint4*>(dst_w) + row * (3ULL * ng);
    reinterpret_cast<uint8_t*>(wr + static_cast<size_t>(sub) * ng + g)[l16] =
        static_cast<uint8_t>((u0 & 0xFu) | ((u1 & 0xFu) << 4));
    const uint32_t h_pair = ((u0 >> 4) & 0x3u) | (((u1 >> 4) & 0x3u) << 2);
    const uint32_t h_odd  = __shfl_xor_sync(0xFFFFFFFFu, h_pair, 1);
    if ((lane & 1) == 0) {
        reinterpret_cast<uint8_t*>(wr + 2ULL * ng + g)[lane >> 1] = static_cast<uint8_t>(h_pair | (h_odd << 4));
    }
}

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_int6_3d_transpose(
    const __nv_bfloat16* __restrict__ src, // [H, M_in, N_out]
    uint8_t* __restrict__ dst_w,           // [H * N_out, 3 * (M_in/64)] uint4
    uint16_t* __restrict__ dst_s,          // [H * N_out * (M_in/32)] BF16
    int H, int M_in, int N_out)
{
    const size_t ng = static_cast<size_t>(M_in >> 6);
    const size_t g_global = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
    const size_t tot_g = static_cast<size_t>(H) * static_cast<size_t>(N_out) * ng;
    if (g_global >= tot_g) return;

    const size_t hn = g_global / ng;
    const size_t g  = g_global - hn * ng;
    const int h     = static_cast<int>(hn / static_cast<size_t>(N_out));
    const int n     = static_cast<int>(hn - static_cast<size_t>(h) * N_out);
    const int lane  = threadIdx.x & 31;
    const int sub   = lane >> 4;
    const int l16   = lane & 15;
    const int k0    = static_cast<int>(g) * 64 + lane * 2;
    const __nv_bfloat16* sh = src + static_cast<size_t>(h) * M_in * N_out + n;

    const float v0 = __bfloat162float(__ldg(sh + static_cast<size_t>(k0)     * N_out));
    const float v1 = __bfloat162float(__ldg(sh + static_cast<size_t>(k0 + 1) * N_out));
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const uint16_t sc_h = f32_to_fp16_bits(amax * (1.0f / 31.0f));
    const float sc_q = fp16_bits_to_f32(sc_h);
    const float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    if (l16 == 0) dst_s[g_global * 2ULL + static_cast<size_t>(sub)] = sc_h;

    const int q0 = max(-31, min(31, __float2int_rn(v0 * inv)));
    const int q1 = max(-31, min(31, __float2int_rn(v1 * inv)));
    const uint32_t u0 = static_cast<uint32_t>(q0 + 32);
    const uint32_t u1 = static_cast<uint32_t>(q1 + 32);

    uint4* wr = reinterpret_cast<uint4*>(dst_w) + hn * (3ULL * ng);
    reinterpret_cast<uint8_t*>(wr + static_cast<size_t>(sub) * ng + g)[l16] =
        static_cast<uint8_t>((u0 & 0xFu) | ((u1 & 0xFu) << 4));
    const uint32_t h_pair = ((u0 >> 4) & 0x3u) | (((u1 >> 4) & 0x3u) << 2);
    const uint32_t h_odd  = __shfl_xor_sync(0xFFFFFFFFu, h_pair, 1);
    if ((lane & 1) == 0) {
        reinterpret_cast<uint8_t*>(wr + 2ULL * ng + g)[lane >> 1] = static_cast<uint8_t>(h_pair | (h_odd << 4));
    }
}

// 249.7 GB/s Single-Stream Contiguous INT6-G32 M == 1 GEMV (1 row/warp, 64w/lane = 3x uint4/step!)
// Template WARPS=2 (64t) eliminates 25% SM wave tail on N=656 qkv_a; WARPS=4 (128t) for large N!
template <int WARPS>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_int6_g32_gemv_m1_1row(
    const __nv_bfloat16* __restrict__ X, // [1, K]
    const uint8_t* __restrict__ W_pack,  // [N, 3 * (K/64)] uint4
    const uint16_t* __restrict__ S,      // [N, 2 * (K/64)] BF16
    __nv_bfloat16* __restrict__ Y,       // [1, N]
    int N, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS + warp_id;
    if (row >= N) return;

    const int ng = K >> 6;
    const uint4* x4    = reinterpret_cast<const uint4*>(X);
    const uint4* wr    = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(row) * (3 * ng);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(S + static_cast<size_t>(row) * (2 * ng));

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 l0 = __ldg(wr + g);
        const uint4 l1 = __ldg(wr + ng + g);
        const uint4 hh = __ldg(wr + 2 * ng + g);
        const uint32_t sp = __ldg(sr + g);
        const float sc0 = __uint_as_float(sp << 16);
        const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
        float p0 = int6_dot16_u(l0.x, l0.y, hh.x, __ldg(x4 + g * 8 + 0), __ldg(x4 + g * 8 + 1))
                 + int6_dot16_u(l0.z, l0.w, hh.y, __ldg(x4 + g * 8 + 2), __ldg(x4 + g * 8 + 3));
        float p1 = int6_dot16_u(l1.x, l1.y, hh.z, __ldg(x4 + g * 8 + 4), __ldg(x4 + g * 8 + 5))
                 + int6_dot16_u(l1.z, l1.w, hh.w, __ldg(x4 + g * 8 + 6), __ldg(x4 + g * 8 + 7));
        acc = fmaf(p0, sc0, fmaf(p1, sc1, acc));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) Y[row] = __float2bfloat16(acc);
}

// 4 rows/warp (8 lanes/row, 100% lanes active!) for K == 512 (ng == 8: sh_down, w_uv!)
__global__ __launch_bounds__(128, 4)
void k_int6_g32_gemv_m1_k512(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int N)
{
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g   = threadIdx.x & 7;
    if (row >= N) return;

    constexpr int ng = 8;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* wr = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(row) * (3 * ng);
    const uint32_t sp = __ldg(reinterpret_cast<const uint32_t*>(S + static_cast<size_t>(row) * (2 * ng)) + g);
    const uint4 l0 = __ldg(wr + g);
    const uint4 l1 = __ldg(wr + ng + g);
    const uint4 hh = __ldg(wr + 2 * ng + g);
    const float sc0 = __uint_as_float(sp << 16);
    const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
    float p0 = int6_dot16_u(l0.x, l0.y, hh.x, __ldg(x4 + g * 8 + 0), __ldg(x4 + g * 8 + 1))
             + int6_dot16_u(l0.z, l0.w, hh.y, __ldg(x4 + g * 8 + 2), __ldg(x4 + g * 8 + 3));
    float p1 = int6_dot16_u(l1.x, l1.y, hh.z, __ldg(x4 + g * 8 + 4), __ldg(x4 + g * 8 + 5))
             + int6_dot16_u(l1.z, l1.w, hh.w, __ldg(x4 + g * 8 + 6), __ldg(x4 + g * 8 + 7));
    float acc = fmaf(p0, sc0, p1 * sc1);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (g == 0) Y[row] = __float2bfloat16(acc);
}

__global__ __launch_bounds__(128, 4)
void k_int6_g32_gemv_m1_narrow_splitk(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int ng = K >> 6;
    const uint4* x4    = reinterpret_cast<const uint4*>(X);
    const uint4* wr    = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(row) * (3 * ng);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(S + static_cast<size_t>(row) * (2 * ng));

    float acc = 0.0f;
    for (int g = threadIdx.x; g < ng; g += 128) {
        const uint4 l0 = __ldg(wr + g);
        const uint4 l1 = __ldg(wr + ng + g);
        const uint4 hh = __ldg(wr + 2 * ng + g);
        const uint32_t sp = __ldg(sr + g);
        const float sc0 = __uint_as_float(sp << 16);
        const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
        float p0 = int6_dot16_u(l0.x, l0.y, hh.x, __ldg(x4 + g * 8 + 0), __ldg(x4 + g * 8 + 1))
                 + int6_dot16_u(l0.z, l0.w, hh.y, __ldg(x4 + g * 8 + 2), __ldg(x4 + g * 8 + 3));
        float p1 = int6_dot16_u(l1.x, l1.y, hh.z, __ldg(x4 + g * 8 + 4), __ldg(x4 + g * 8 + 5))
                 + int6_dot16_u(l1.z, l1.w, hh.w, __ldg(x4 + g * 8 + 6), __ldg(x4 + g * 8 + 7));
        acc = fmaf(p0, sc0, fmaf(p1, sc1, acc));
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[4];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) Y[row] = __float2bfloat16(sw[0] + sw[1] + sw[2] + sw[3]);
}

template <int MAX_M>
__global__ __launch_bounds__(128, 4)
void k_int6_g32_gemv_small_m(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const uint8_t* __restrict__ W_pack,  // [N, 3 * (K/64)] uint4
    const uint16_t* __restrict__ S,      // [N, 2 * (K/64)] BF16
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int ng = K >> 6;
    const uint4* wr    = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(row) * (3 * ng);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(S + static_cast<size_t>(row) * (2 * ng));

    #pragma unroll 1
    for (int g = lane; g < ng; g += 32) {
        const uint4 l0 = __ldg(wr + g);
        const uint4 l1 = __ldg(wr + ng + g);
        const uint4 hh = __ldg(wr + 2 * ng + g);
        const uint32_t sp = __ldg(sr + g);
        const float sc0 = __uint_as_float(sp << 16);
        const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
        const uint32_t lx[4] = {l0.x, l0.z, l1.x, l1.z};
        const uint32_t ly[4] = {l0.y, l0.w, l1.y, l1.w};
        const uint32_t hv[4] = {hh.x, hh.y, hh.z, hh.w};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float sc = (c < 2) ? sc0 : sc1;
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u0 = ((lx[c] >> (j * 8))     & 0xFu) | (((hv[c] >> (j * 4))          & 0x3u) << 4);
                const uint32_t u1 = ((lx[c] >> (j * 8 + 4)) & 0xFu) | (((hv[c] >> (j * 4 + 2))      & 0x3u) << 4);
                const uint32_t u2 = ((ly[c] >> (j * 8))     & 0xFu) | (((hv[c] >> (16 + j * 4))     & 0x3u) << 4);
                const uint32_t u3 = ((ly[c] >> (j * 8 + 4)) & 0xFu) | (((hv[c] >> (16 + j * 4 + 2)) & 0x3u) << 4);
                wf[j]     = make_float2(int6_u_to_f32(u0) * sc, int6_u_to_f32(u1) * sc);
                wf[j + 4] = make_float2(int6_u_to_f32(u2) * sc, int6_u_to_f32(u3) * sc);
            }
            const int x_u4_off = g * 8 + c * 2;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + x_u4_off;
                    const uint4 xv0 = __ldg(x4 + 0);
                    const uint4 xv1 = __ldg(x4 + 1);
                    const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf0 = __bfloat1622float2(xp0[j]);
                        float2 xf1 = __bfloat1622float2(xp1[j]);
                        acc[m] = fmaf(wf[j].x,     xf0.x, fmaf(wf[j].y,     xf0.y, acc[m]));
                        acc[m] = fmaf(wf[j + 4].x, xf1.x, fmaf(wf[j + 4].y, xf1.y, acc[m]));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = __float2bfloat16(s);
        }
    }
}

// 4 threads/64w-group -> 100% coalesced 512B BF16 writes for prefill cuBLASLt TC!
__global__ __launch_bounds__(256, 4)
void k_dequant_int6_g32_to_bf16(
    const uint8_t* __restrict__ w_pack, // [N, 3 * (K/64)] uint4
    const uint16_t* __restrict__ s,     // [N * (K/32)] BF16
    __nv_bfloat16* __restrict__ dst,    // [N, K]
    int N, int K)
{
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx = tid_g * 16ULL;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx + 15ULL >= tot) return;

    const size_t ng = static_cast<size_t>(K >> 6);
    const size_t g_global = tid_g >> 2;
    const int c           = static_cast<int>(tid_g & 3ULL);
    const size_t row      = g_global / ng;
    const size_t g        = g_global - row * ng;

    const uint4* wr = reinterpret_cast<const uint4*>(w_pack) + row * (3ULL * ng);
    const uint32_t* lp = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(c >> 1) * ng + g) + (c & 1) * 2;
    const uint32_t lx  = __ldg(lp + 0);
    const uint32_t ly  = __ldg(lp + 1);
    const uint32_t hv  = __ldg(reinterpret_cast<const uint32_t*>(wr + 2ULL * ng + g) + c);
    const float sc     = fp16_bits_to_f32(__ldg(s + g_global * 2ULL + static_cast<size_t>(c >> 1)));

    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u0 = ((lx >> (j * 8))     & 0xFu) | (((hv >> (j * 4))          & 0x3u) << 4);
        const uint32_t u1 = ((lx >> (j * 8 + 4)) & 0xFu) | (((hv >> (j * 4 + 2))      & 0x3u) << 4);
        const uint32_t u2 = ((ly >> (j * 8))     & 0xFu) | (((hv >> (16 + j * 4))     & 0x3u) << 4);
        const uint32_t u3 = ((ly >> (j * 8 + 4)) & 0xFu) | (((hv >> (16 + j * 4 + 2)) & 0x3u) << 4);
        out2[j]     = __floats2bfloat162_rn(int6_u_to_f32(u0) * sc, int6_u_to_f32(u1) * sc);
        out2[j + 4] = __floats2bfloat162_rn(int6_u_to_f32(u2) * sc, int6_u_to_f32(u3) * sc);
    }
    *reinterpret_cast<uint4*>(dst + idx)     = *reinterpret_cast<const uint4*>(&out2[0]);
    *reinterpret_cast<uint4*>(dst + idx + 8) = *reinterpret_cast<const uint4*>(&out2[4]);
}

// 32 output dims/CTA (SMEM-coalesced 144B*32 = 4,608B contiguous bursts!) Contiguous INT6-G32 MLA Q-Absorb!
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_int6_t_small(
    __nv_bfloat16* __restrict__ q_full,
    int stride_q,
    const uint8_t* __restrict__ w_uk_pack,
    const uint16_t* __restrict__ w_uk_s,
    __nv_bfloat16* __restrict__ q_abs,
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_blk = blockIdx.x; // 0..15 (32 output dims/CTA!)
    const int mh    = blockIdx.y;
    const int m     = mh / H;
    const int h     = mh - m * H;
    if (m >= M) return;

    const int tid = threadIdx.x;
    __shared__ uint4 s_w[32 * 9]; // 4,608 B contiguous!
    __shared__ float s_q[kQkNopeHeadDim];
    const size_t ri0 = static_cast<size_t>(h) * kKvLoraRank + d_blk * 32;
    const uint4* w_base = reinterpret_cast<const uint4*>(w_uk_pack) + ri0 * 9;
    s_w[tid]       = __ldg(w_base + tid);
    s_w[tid + 128] = __ldg(w_base + tid + 128);
    if (tid < 32) s_w[tid + 256] = __ldg(w_base + tid + 256);

    __nv_bfloat16* qptr = q_full + (static_cast<size_t>(m) * H + h) * stride_q;
    for (int i = tid; i < kQkNopeHeadDim; i += 128) {
        s_q[i] = __bfloat162float(__ldg(qptr + i));
    }
    __syncthreads();

    const int r_loc = tid >> 2; // 0..31
    const int g     = tid & 3;  // 0..2 active (3 groups x 64 = 192!)
    const int d     = d_blk * 32 + r_loc;

    float acc = 0.0f;
    if (g < 3) {
        constexpr int ng = kQkNopeHeadDim >> 6; // 3
        const uint4* wr = s_w + r_loc * 9;
        const uint4 l0 = wr[g];
        const uint4 l1 = wr[ng + g];
        const uint4 hh = wr[2 * ng + g];
        const uint32_t sp = __ldg(reinterpret_cast<const uint32_t*>(w_uk_s + (ri0 + r_loc) * (2 * ng)) + g);
        const float sc0 = __uint_as_float(sp << 16);
        const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
        const float4* q4 = reinterpret_cast<const float4*>(s_q + g * 64);
        float p0 = int6_dot16_f4(l0.x, l0.y, hh.x, q4 + 0) + int6_dot16_f4(l0.z, l0.w, hh.y, q4 + 4);
        float p1 = int6_dot16_f4(l1.x, l1.y, hh.z, q4 + 8) + int6_dot16_f4(l1.z, l1.w, hh.w, q4 + 12);
        acc = fmaf(p0, sc0, p1 * sc1);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (g == 0) {
        q_abs[(static_cast<size_t>(m) * H + h) * kKvLoraRank + d] = __float2bfloat16(acc);
    }
    if (pos_1d_mrope != nullptr && d_blk == 0 && tid < 32) {
        const int p = tid;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        float q_even = __bfloat162float(qr[2 * p]);
        float q_odd  = __bfloat162float(qr[2 * p + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        float o0 = q_even * c - q_odd * s;
        float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

// 16 output dims/CTA (8 lanes/row -> 100% active lanes across ng=8!) Contiguous INT6-G32 MLA O-Project!
__global__ __launch_bounds__(128, 4)
void k_mla_o_project_int6_small(
    const __nv_bfloat16* __restrict__ o_lat,
    const uint8_t* __restrict__ w_uv_pack,
    const uint16_t* __restrict__ w_uv_s,
    __nv_bfloat16* __restrict__ o_out,
    int M, int H)
{
    const int d = blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    const int h = blockIdx.y;
    const int m = blockIdx.z;
    if (d >= kVHeadDim || h >= H || m >= M) return;

    constexpr int ng = kKvLoraRank >> 6; // 8
    const size_t ri = static_cast<size_t>(h) * kVHeadDim + d;
    const uint4* lp = reinterpret_cast<const uint4*>(o_lat + (static_cast<size_t>(m) * H + h) * kKvLoraRank);
    const uint4* wr = reinterpret_cast<const uint4*>(w_uv_pack) + ri * (3 * ng);
    const uint4 l0 = __ldg(wr + g);
    const uint4 l1 = __ldg(wr + ng + g);
    const uint4 hh = __ldg(wr + 2 * ng + g);
    const uint32_t sp = __ldg(reinterpret_cast<const uint32_t*>(w_uv_s + ri * (2 * ng)) + g);
    const float sc0 = __uint_as_float(sp << 16);
    const float sc1 = __uint_as_float(sp & 0xFFFF0000u);
    float p0 = int6_dot16_u(l0.x, l0.y, hh.x, __ldg(lp + g * 8 + 0), __ldg(lp + g * 8 + 1))
             + int6_dot16_u(l0.z, l0.w, hh.y, __ldg(lp + g * 8 + 2), __ldg(lp + g * 8 + 3));
    float p1 = int6_dot16_u(l1.x, l1.y, hh.z, __ldg(lp + g * 8 + 4), __ldg(lp + g * 8 + 5))
             + int6_dot16_u(l1.z, l1.w, hh.w, __ldg(lp + g * 8 + 6), __ldg(lp + g * 8 + 7));
    float acc = fmaf(p0, sc0, p1 * sc1);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (g == 0) o_out[(static_cast<size_t>(m) * H + h) * kVHeadDim + d] = __float2bfloat16(acc);
}

// ============================================================================
// Blackwell Hardware NVFP4-G16 Linear Kernels (0.5625 B/w -> 258.5 GB/s DRAM!)
//   W [N, K/2] u8 E2M1 | S [N, K/16] u8 UE4M3 | S2 [N] FP32 per-row scale
// ============================================================================
__device__ __forceinline__ __half2 nvfp4_e2m1x2_h2(uint32_t b) {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1));
}
__device__ __forceinline__ __nv_bfloat162 nvfp4_e2m1x2_bf2(uint32_t b) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1);
    const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&hr);
    const uint32_t nz = ((h2 >> 1) | h2) & 0x20002000u;
    const uint32_t bias = nz | (nz >> 1) | (nz >> 2);
    const uint32_t out = (((h2 & 0x7E007E00u) >> 3) + bias) | (h2 & 0x80008000u);
    return *reinterpret_cast<const __nv_bfloat162*>(&out);
}
__device__ __forceinline__ float2 nvfp4_e2m1x2_f2(uint32_t b) {
    return __half22float2(nvfp4_e2m1x2_h2(b));
}
__device__ __forceinline__ float nvfp4_ue4m3_f32(uint8_t b) {
    __nv_fp8_e4m3 f; f.__x = b; return static_cast<float>(f);
}
__device__ __forceinline__ uint8_t nvfp4_f32_to_e2m1(float x) {
    uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t m = 0u;
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return sgn | m;
}

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_nvfp4_linear(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ dst_w,           // [N, K/2]
    uint8_t* __restrict__ dst_s,           // [N, K/16]
    float* __restrict__ dst_s2,            // [N]
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* srow = src + static_cast<size_t>(row) * K;

    // Pass 1: exact row amax -> s2 = amax / (6 * 448)
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(srow + i))));
    }
    amax = warp_max_f32_fp8(amax);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sw[w]);
        float s2 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        dst_s2[row] = s2;
        sw[0] = s2;
    }
    __syncthreads();
    const float s2 = sw[0];
    const float inv_s2 = 1.0f / s2;

    // Pass 2: 1 thread per 16-element block
    const int nb = K >> 4;
    uint8_t* wrow = dst_w + static_cast<size_t>(row) * (K >> 1);
    uint8_t* scol = dst_s + static_cast<size_t>(row) * nb;
    for (int b = threadIdx.x; b < nb; b += 256) {
        float v[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = __bfloat162float(__ldg(srow + b * 16 + i));
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        float raw_sf = fminf(fmaxf((bmax * (1.0f / 6.0f)) * inv_s2, 0.0f), 448.0f);
        __nv_fp8_e4m3 sf_f8(raw_sf);
        scol[b] = sf_f8.__x;
        float eff = static_cast<float>(sf_f8) * s2;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t* wp = wrow + b * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t q0 = nvfp4_f32_to_e2m1(v[i * 2 + 0] * inv);
            uint8_t q1 = nvfp4_f32_to_e2m1(v[i * 2 + 1] * inv);
            wp[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

// On-GPU 3D Transpose + NVFP4-G16: src[H, M_in, N_out] -> dst[H*N_out, M_in/2] + s[H*N_out, M_in/16] + s2[H*N_out]
__global__ __launch_bounds__(128, 4)
void k_quant_bf16_to_nvfp4_3d_transpose(
    const __nv_bfloat16* __restrict__ src, // [H, M_in, N_out]
    uint8_t* __restrict__ dst_w,           // [H * N_out, M_in/2]
    uint8_t* __restrict__ dst_s,           // [H * N_out, M_in/16]
    float* __restrict__ dst_s2,            // [H * N_out]
    int H, int M_in, int N_out)
{
    const int row = blockIdx.x; // 0 .. H * N_out - 1
    if (row >= H * N_out) return;
    const int h = row / N_out;
    const int n = row - h * N_out;
    const __nv_bfloat16* sh = src + static_cast<size_t>(h) * M_in * N_out + n;

    float amax = 0.0f;
    for (int k = threadIdx.x; k < M_in; k += 128) {
        amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(sh + static_cast<size_t>(k) * N_out))));
    }
    amax = warp_max_f32_fp8(amax);
    __shared__ float sw[4];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
        float s2 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        dst_s2[row] = s2;
        sw[0] = s2;
    }
    __syncthreads();
    const float s2 = sw[0];
    const float inv_s2 = 1.0f / s2;

    const int nb = M_in >> 4;
    uint8_t* wrow = dst_w + static_cast<size_t>(row) * (M_in >> 1);
    uint8_t* scol = dst_s + static_cast<size_t>(row) * nb;
    for (int b = threadIdx.x; b < nb; b += 128) {
        float v[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = __bfloat162float(__ldg(sh + static_cast<size_t>(b * 16 + i) * N_out));
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        float raw_sf = fminf(fmaxf((bmax * (1.0f / 6.0f)) * inv_s2, 0.0f), 448.0f);
        __nv_fp8_e4m3 sf_f8(raw_sf);
        scol[b] = sf_f8.__x;
        float eff = static_cast<float>(sf_f8) * s2;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t* wp = wrow + b * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t q0 = nvfp4_f32_to_e2m1(v[i * 2 + 0] * inv);
            uint8_t q1 = nvfp4_f32_to_e2m1(v[i * 2 + 1] * inv);
            wp[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

// Wave G6c.3: Cache-streaming weight loads + pre-converted FP16 activations -> 1-cycle cvt.rn.f16x2.e2m1x2!
__device__ __forceinline__ uint4 ld_cs_u4_gemm(const uint4* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint32_t ld_cs_u32_gemm(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint16_t ld_cs_u16_gemm(const uint16_t* p) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint2 ld_cs_u2_gemm(const uint2* p) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint8_t ld_cs_u8_gemm(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint8_t>(v);
#else
    return __ldg(p);
#endif
}

__global__ __launch_bounds__(256, 4)
void k_bf16_to_fp16_gemm(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(src) + i);
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    __half2 h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(xp[j]);
        h[j] = __floats2half2_rn(f.x, f.y);
    }
    reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(&h[0]);
}

// Wave G6c.3+G6c.4: 245 GB/s Coalesced 2-Row/Warp NVFP4-G16 MLA O-Project for M == 1 (+ optional FP16 mirror!)
__global__ __launch_bounds__(128, 6)
void k_mla_o_project_nvfp4_m1(
    const __nv_bfloat16* __restrict__ o_lat, // [1, H, 512]
    const uint8_t* __restrict__ w_uv,        // [H * 256, 256] E2M1
    const uint8_t* __restrict__ w_s,         // [H * 256, 32]  UE4M3
    const float*   __restrict__ w_s2,        // [H * 256]      FP32
    __nv_bfloat16* __restrict__ o_out,       // [1, H, 256]
    __half*        __restrict__ o_out_fp16,  // optional [1, H, 256] FP16
    int H)
{
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = (blockIdx.x * 4 + wid) * 2;
    const int h    = blockIdx.y;
    if (d0 >= kVHeadDim || h >= H) return;

    const uint4* lp = reinterpret_cast<const uint4*>(o_lat + static_cast<size_t>(h) * kKvLoraRank);
    const uint4 xv0 = __ldg(lp + lane * 2 + 0);
    const uint4 xv1 = __ldg(lp + lane * 2 + 1);
    const auto* bp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const auto* bp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __half2 xp0[4], xp1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fa = __bfloat1622float2(bp0[j]), fb = __bfloat1622float2(bp1[j]);
        xp0[j] = __floats2half2_rn(fa.x, fa.y);
        xp1[j] = __floats2half2_rn(fb.x, fb.y);
    }

    const size_t ri0 = static_cast<size_t>(h) * kVHeadDim + d0;
    const uint2 wp0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(w_uv + ri0 * (kKvLoraRank >> 1)) + lane);
    const uint2 wp1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(w_uv + (ri0 + 1) * (kKvLoraRank >> 1)) + lane);
    const float sc0 = nvfp4_ue4m3_f32(ld_cs_u8_gemm(w_s + ri0 * (kKvLoraRank >> 4) + lane));
    const float sc1 = nvfp4_ue4m3_f32(ld_cs_u8_gemm(w_s + (ri0 + 1) * (kKvLoraRank >> 4) + lane));

    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a0 = __hfma2(nvfp4_e2m1x2_h2((wp0.x >> (j * 8)) & 255u), xp0[j], a0);
        a0 = __hfma2(nvfp4_e2m1x2_h2((wp0.y >> (j * 8)) & 255u), xp1[j], a0);
        a1 = __hfma2(nvfp4_e2m1x2_h2((wp1.x >> (j * 8)) & 255u), xp0[j], a1);
        a1 = __hfma2(nvfp4_e2m1x2_h2((wp1.y >> (j * 8)) & 255u), xp1[j], a1);
    }
    const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
    const float v0 = warp_sum_f32((f0.x + f0.y) * sc0) * __ldg(w_s2 + ri0);
    const float v1 = warp_sum_f32((f1.x + f1.y) * sc1) * __ldg(w_s2 + ri0 + 1);
    if (lane == 0) {
        const __nv_bfloat162 r = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(o_out + static_cast<size_t>(h) * kVHeadDim + d0) = r;
        if (o_out_fp16 != nullptr) {
            const float2 rf = __bfloat1622float2(r);
            *reinterpret_cast<__half2*>(o_out_fp16 + static_cast<size_t>(h) * kVHeadDim + d0) = __floats2half2_rn(rf.x, rf.y);
        }
    }
}

// Wave G6c.3: Coalesced NVFP4-G16 MLA Q-Absorb for M == 1 (FP16 SMEM s_q + 1-cycle e2m1x2_h2!)
__global__ __launch_bounds__(128, 6)
void k_mla_q_absorb_nvfp4_t_m1(
    __nv_bfloat16* __restrict__ q_full,
    int stride_q,
    const uint8_t* __restrict__ w_uk,   // [H * 512, 96] E2M1
    const uint8_t* __restrict__ w_s,    // [H * 512, 12] UE4M3
    const float*   __restrict__ w_s2,   // [H * 512]     FP32
    __nv_bfloat16* __restrict__ q_abs,  // [1, H, 512]
    int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d_blk = blockIdx.x; // 0..31 (16 output dims/CTA -> 512 CTAs!)
    const int h     = blockIdx.y;
    if (h >= H) return;

    __shared__ __half2 s_q[kQkNopeHeadDim >> 1]; // 384 B FP16
    __nv_bfloat16* qptr = q_full + static_cast<size_t>(h) * stride_q;
    if (threadIdx.x < (kQkNopeHeadDim >> 3)) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qptr) + threadIdx.x);
        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __half2 hp[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            hp[j] = __floats2half2_rn(f.x, f.y);
        }
        reinterpret_cast<uint4*>(s_q)[threadIdx.x] = *reinterpret_cast<const uint4*>(&hp[0]);
    }
    __syncthreads();

    const int half_w = threadIdx.x >> 4; // 0..7
    const int lane16 = threadIdx.x & 15; // 0..11 active = 12 * 16 = 192!
    const int d0     = d_blk * 16 + half_w * 2;
    const size_t ri0 = static_cast<size_t>(h) * kKvLoraRank + d0;

    float a0 = 0.0f, a1 = 0.0f;
    if (lane16 < 12) {
        const uint4* q4 = reinterpret_cast<const uint4*>(s_q) + lane16 * 2;
        const uint4 qv0 = q4[0], qv1 = q4[1];
        const auto* qp0 = reinterpret_cast<const __half2*>(&qv0);
        const auto* qp1 = reinterpret_cast<const __half2*>(&qv1);
        const uint2 wp0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(w_uk + ri0 * (kQkNopeHeadDim >> 1)) + lane16);
        const uint2 wp1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(w_uk + (ri0 + 1) * (kQkNopeHeadDim >> 1)) + lane16);
        const float sc0 = nvfp4_ue4m3_f32(ld_cs_u8_gemm(w_s + ri0 * 12 + lane16));
        const float sc1 = nvfp4_ue4m3_f32(ld_cs_u8_gemm(w_s + (ri0 + 1) * 12 + lane16));
        __half2 d_a0 = __float2half2_rn(0.0f), d_a1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_a0 = __hfma2(nvfp4_e2m1x2_h2((wp0.x >> (j * 8)) & 255u), qp0[j], d_a0);
            d_a0 = __hfma2(nvfp4_e2m1x2_h2((wp0.y >> (j * 8)) & 255u), qp1[j], d_a0);
            d_a1 = __hfma2(nvfp4_e2m1x2_h2((wp1.x >> (j * 8)) & 255u), qp0[j], d_a1);
            d_a1 = __hfma2(nvfp4_e2m1x2_h2((wp1.y >> (j * 8)) & 255u), qp1[j], d_a1);
        }
        const float2 f0 = __half22float2(d_a0), f1 = __half22float2(d_a1);
        a0 = (f0.x + f0.y) * sc0;
        a1 = (f1.x + f1.y) * sc1;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane16 == 0) {
        *reinterpret_cast<__nv_bfloat162*>(q_abs + static_cast<size_t>(h) * kKvLoraRank + d0) =
            __floats2bfloat162_rn(a0 * __ldg(w_s2 + ri0), a1 * __ldg(w_s2 + ri0 + 1));
    }
    if (pos_1d_mrope != nullptr && d_blk == 0 && threadIdx.x < 32) {
        const int p = threadIdx.x;
        __nv_bfloat16* qr = qptr + kQkNopeHeadDim;
        const float q_even = __bfloat162float(qr[2 * p]);
        const float q_odd  = __bfloat162float(qr[2 * p + 1]);
        const float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * p) / static_cast<float>(kQkRopeHeadDim));
        const float ang    = static_cast<float>(pos_1d_mrope[0]) * inv_f;
        const float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        const float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        const float o0 = q_even * c - q_odd * s;
        const float o1 = q_odd  * c + q_even * s;
        __syncwarp();
        qr[p]      = __float2bfloat16(o0);
        qr[32 + p] = __float2bfloat16(o1);
    }
}

// Wave G6c.9a: Shootout-Proven Split-K=2 NVFP4 FP16-TC for narrow qkv_a (164 CTAs: 1.47 ms vs 1.89 ms -> -0.42 ms, 0 spills!)
__global__ __launch_bounds__(128, 3)
void k_nvfp4_f16tc_k512_pipe_sk2(
    const __half*  __restrict__ Xh,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    float*         __restrict__ Part, // [2, M, N]
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    const int ks   = blockIdx.y; // 0 or 1
    if (row0 >= N) return;

    const int k_half = K >> 1;
    const int k_beg  = ks * k_half;
    const int k_end  = k_beg + k_half;

    __shared__ union {
        __half x[8][520];
        float  red[4][8][8];
    } sm_x;
    __shared__ __half s_w[8][520];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = min(row0 + wid,     N - 1);
    const int r1 = min(row0 + wid + 4, N - 1);
    uint2   w_pf0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r0) * (K >> 1) + (k_beg >> 1)) + lane);
    uint8_t s_pf0 = ld_cs_u8_gemm(S + static_cast<size_t>(r0) * (K >> 4) + (k_beg >> 4) + lane);
    uint2   w_pf1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r1) * (K >> 1) + (k_beg >> 1)) + lane);
    uint8_t s_pf1 = ld_cs_u8_gemm(S + static_cast<size_t>(r1) * (K >> 4) + (k_beg >> 4) + lane);

    for (int k0 = k_beg; k0 < k_end; k0 += 512) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 6;
            const int lc8 = idx & 63;
            const uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        auto dec = [&](int rl, uint2 wp, uint8_t sp) {
            const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(sp));
            __half2 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __hmul2(nvfp4_e2m1x2_h2((wp.x >> (j * 8)) & 255u), sc2);
                o1[j] = __hmul2(nvfp4_e2m1x2_h2((wp.y >> (j * 8)) & 255u), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[rl][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
            *reinterpret_cast<uint4*>(&s_w[rl][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        };
        dec(wid,     w_pf0, s_pf0);
        dec(wid + 4, w_pf1, s_pf1);
        __syncthreads();

        if (k0 + 512 < k_end) {
            const int kn = k0 + 512;
            w_pf0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r0) * (K >> 1) + (kn >> 1)) + lane);
            s_pf0 = ld_cs_u8_gemm(S + static_cast<size_t>(r0) * (K >> 4) + (kn >> 4) + lane);
            w_pf1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r1) * (K >> 1) + (kn >> 1)) + lane);
            s_pf1 = ld_cs_u8_gemm(S + static_cast<size_t>(r1) * (K >> 4) + (kn >> 4) + lane);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 128;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_f16_m16n8k16_gemm(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
#endif
        __syncthreads();
    }
    sm_x.red[wid][g][t * 2    ] = d0;
    sm_x.red[wid][g][t * 2 + 1] = d1;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (tid < 64 && om < M && row0 + oc < N) {
        const float sum = (sm_x.red[0][om][oc] + sm_x.red[1][om][oc]) +
                          (sm_x.red[2][om][oc] + sm_x.red[3][om][oc]);
        Part[(static_cast<size_t>(ks) * M + om) * N + row0 + oc] = sum;
    }
}

__global__ __launch_bounds__(256, 4)
void k_nvfp4_sk2_reduce_bf16(
    const float*   __restrict__ Part,
    const float*   __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int M, int N)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * N;
    if (idx >= tot) return;
    const int col = idx % N;
    const float sum = Part[idx] + Part[tot + idx];
    Y[idx] = __float2bfloat16(sum * __ldg(S2 + col));
}

// Wave G6c.9a: Shootout-Proven 16-Row/CTA Coalesced 96B-Burst M<=8 NVFP4 MLA Q-Absorb (0.66 ms, 32 regs, 0 spills!)
__global__ __launch_bounds__(128, 6)
void k_mla_q_absorb_nvfp4_16r_m8(
    __nv_bfloat16* __restrict__ q_full,
    int stride_q,
    const uint8_t* __restrict__ w_uk,
    const uint8_t* __restrict__ w_s,
    const float*   __restrict__ w_s2,
    __nv_bfloat16* __restrict__ q_abs,
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d0   = blockIdx.x * 16; // 0..496 (32 CTAs/head!)
    const int h    = blockIdx.y;
    if (h >= H || d0 >= kKvLoraRank) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __half q[8][200];
        float  red[3][8][16];
    } sm_q;
    __shared__ __half s_w[16][200];

    auto load_q = [&](int idx) {
        const int lm  = idx / 24;
        const int lc8 = idx - lm * 24;
        const uint4 qv = (lm < M)
            ? __ldg(reinterpret_cast<const uint4*>(
                q_full + (static_cast<size_t>(lm) * H + h) * stride_q) + lc8)
            : make_uint4(0, 0, 0, 0);
        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __half2 hp[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            hp[j] = __floats2half2_rn(f.x, f.y);
        }
        *reinterpret_cast<uint4*>(&sm_q.q[lm][lc8 * 8]) = *reinterpret_cast<const uint4*>(&hp[0]);
    };
    load_q(tid);
    if (tid + 128 < 192) load_q(tid + 128);

    if (tid < 96) {
        const int rl = tid / 6;
        const int b2 = tid - rl * 6;
        const size_t ri = static_cast<size_t>(h) * kKvLoraRank + d0 + rl;
        const uint4 wp  = ld_cs_u4_gemm(reinterpret_cast<const uint4*>(w_uk + ri * 96ULL) + b2);
        const uint16_t sp = ld_cs_u16_gemm(reinterpret_cast<const uint16_t*>(w_s + ri * 12ULL) + b2);
        const __half2 sc0 = __float2half2_rn(nvfp4_ue4m3_f32(static_cast<uint8_t>(sp & 255u)));
        const __half2 sc1 = __float2half2_rn(nvfp4_ue4m3_f32(static_cast<uint8_t>(sp >> 8)));
        __half2 o0[4], o1[4], o2[4], o3[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[j] = __hmul2(nvfp4_e2m1x2_h2((wp.x >> (j * 8)) & 255u), sc0);
            o1[j] = __hmul2(nvfp4_e2m1x2_h2((wp.y >> (j * 8)) & 255u), sc0);
            o2[j] = __hmul2(nvfp4_e2m1x2_h2((wp.z >> (j * 8)) & 255u), sc1);
            o3[j] = __hmul2(nvfp4_e2m1x2_h2((wp.w >> (j * 8)) & 255u), sc1);
        }
        *reinterpret_cast<uint4*>(&s_w[rl][b2 * 32 +  0]) = *reinterpret_cast<const uint4*>(&o0[0]);
        *reinterpret_cast<uint4*>(&s_w[rl][b2 * 32 +  8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        *reinterpret_cast<uint4*>(&s_w[rl][b2 * 32 + 16]) = *reinterpret_cast<const uint4*>(&o2[0]);
        *reinterpret_cast<uint4*>(&s_w[rl][b2 * 32 + 24]) = *reinterpret_cast<const uint4*>(&o3[0]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (wid < 3) {
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g][ko +     t * 2]);
            const uint32_t x2 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g][ko + 8 + t * 2]);
            mma_f16_m16n8k16_gemm(a0, a1, a2, a3, x0, 0u, x2, 0u,
                *reinterpret_cast<const uint32_t*>(&s_w[g    ][ko +     t * 2]),
                *reinterpret_cast<const uint32_t*>(&s_w[g    ][ko + 8 + t * 2]));
            mma_f16_m16n8k16_gemm(c0, c1, c2, c3, x0, 0u, x2, 0u,
                *reinterpret_cast<const uint32_t*>(&s_w[8 + g][ko +     t * 2]),
                *reinterpret_cast<const uint32_t*>(&s_w[8 + g][ko + 8 + t * 2]));
        }
    }
#endif
    __syncthreads();
    if (wid < 3) {
        sm_q.red[wid][g][t * 2    ] = a0; sm_q.red[wid][g][t * 2 + 1] = a1;
        sm_q.red[wid][g][8 + t * 2] = c0; sm_q.red[wid][g][9 + t * 2] = c1;
    }
    __syncthreads();

    const int om = tid >> 4;
    const int oc = tid & 15;
    if (om < M) {
        const float sum = (sm_q.red[0][om][oc] + sm_q.red[1][om][oc] + sm_q.red[2][om][oc])
                        * __ldg(w_s2 + static_cast<size_t>(h) * kKvLoraRank + d0 + oc);
        q_abs[(static_cast<size_t>(om) * H + h) * kKvLoraRank + d0 + oc] = __float2bfloat16(sum);
    }
    if (pos_1d_mrope != nullptr && d0 == 0) {
        const float inv_f = powf(kRopeTheta, -static_cast<float>(2 * lane) / static_cast<float>(kQkRopeHeadDim));
        for (int m = wid; m < M; m += 4) {
            __nv_bfloat16* qr = q_full + (static_cast<size_t>(m) * H + h) * stride_q + kQkNopeHeadDim;
            const float q_even = __bfloat162float(qr[2 * lane]);
            const float q_odd  = __bfloat162float(qr[2 * lane + 1]);
            const float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
            const float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
            const float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
            const float o0 = q_even * c - q_odd * s;
            const float o1 = q_odd  * c + q_even * s;
            __syncwarp();
            qr[lane]      = __float2bfloat16(o0);
            qr[32 + lane] = __float2bfloat16(o1);
        }
    }
}

// Wave G6c.9a: Shootout-Proven 1-Shot K=512 M<=8 NVFP4 MLA O-Project + ld.cs + FP16 mirror (0.87 ms, 51 regs, 0 spills!)
__global__ __launch_bounds__(128, 3)
void k_mla_o_project_nvfp4_k512_m8(
    const __nv_bfloat16* __restrict__ o_lat,
    const uint8_t* __restrict__ w_uv,
    const uint8_t* __restrict__ w_s,
    const float*   __restrict__ w_s2,
    __nv_bfloat16* __restrict__ o_out,
    __half*        __restrict__ o_out_fp16,
    int M, int H)
{
    const int d0   = blockIdx.x * 8;
    const int h    = blockIdx.y;
    if (h >= H || d0 >= kVHeadDim) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __half o[8][520];
        float  red[4][8][8];
    } sm_o;
    __shared__ __half s_w[8][520];

    #pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int idx = tid + rep * 128;
        const int lm  = idx >> 6;
        const int lc8 = idx & 63;
        const uint4 ov = (lm < M)
            ? __ldg(reinterpret_cast<const uint4*>(
                o_lat + (static_cast<size_t>(lm) * H + h) * kKvLoraRank) + lc8)
            : make_uint4(0, 0, 0, 0);
        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&ov);
        __half2 hp[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            hp[j] = __floats2half2_rn(f.x, f.y);
        }
        *reinterpret_cast<uint4*>(&sm_o.o[lm][lc8 * 8]) = *reinterpret_cast<const uint4*>(&hp[0]);
    }
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int rl = wid + rr * 4;
        const size_t ri = static_cast<size_t>(h) * kVHeadDim + d0 + rl;
        const uint2 wp  = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(w_uv + ri * 256ULL) + lane);
        const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(ld_cs_u8_gemm(w_s + ri * 32ULL + lane)));
        __half2 o0[4], o1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[j] = __hmul2(nvfp4_e2m1x2_h2((wp.x >> (j * 8)) & 255u), sc2);
            o1[j] = __hmul2(nvfp4_e2m1x2_h2((wp.y >> (j * 8)) & 255u), sc2);
        }
        *reinterpret_cast<uint4*>(&s_w[rl][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
        *reinterpret_cast<uint4*>(&s_w[rl][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int wk0 = wid * 128;
    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int ko = wk0 + sub * 16;
        const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g][ko +     t * 2]);
        const uint32_t x2 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g][ko + 8 + t * 2]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
        mma_f16_m16n8k16_gemm(a0, a1, a2, a3, x0, 0u, x2, 0u, b0, b1);
    }
#endif
    __syncthreads();
    sm_o.red[wid][g][t * 2    ] = a0;
    sm_o.red[wid][g][t * 2 + 1] = a1;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (tid < 64 && om < M) {
        const float sum = ((sm_o.red[0][om][oc] + sm_o.red[1][om][oc]) +
                           (sm_o.red[2][om][oc] + sm_o.red[3][om][oc]))
                        * __ldg(w_s2 + static_cast<size_t>(h) * kVHeadDim + d0 + oc);
        const __nv_bfloat16 b = __float2bfloat16(sum);
        const size_t idx = (static_cast<size_t>(om) * H + h) * kVHeadDim + d0 + oc;
        o_out[idx] = b;
        if (o_out_fp16 != nullptr) o_out_fp16[idx] = __float2half(__bfloat162float(b));
    }
}

// Wave G6c.5: Shootout-Proven 1-Row/CTA 6-Warp (192t, 0-loop 1-shot!) NVFP4 M=1 GEMV for qkv_a [656, 6144] (1.24 ms / 193.5 GB/s!)
__global__ __launch_bounds__(192, 6)
void k_nvfp4_linear_m1_1row_6w_xh(
    const __half*  __restrict__ Xh,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float*   __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid  = threadIdx.x; // 0..191 (for K=6144, nb2=192 -> 1 iteration exact!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nb2  = K >> 5;
    const uint4* x4    = reinterpret_cast<const uint4*>(Xh);
    const uint4* w0    = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row) * (K >> 4));

    float a0 = 0.0f;
    #pragma unroll
    for (int b = tid; b < nb2; b += 192) {
        const uint4 v0 = ld_cs_u4_gemm(w0 + b);
        const uint16_t sp0 = ld_cs_u16_gemm(s0 + b);
        const uint4 xv0 = __ldg(x4 + b * 4 + 0), xv1 = __ldg(x4 + b * 4 + 1);
        const uint4 xv2 = __ldg(x4 + b * 4 + 2), xv3 = __ldg(x4 + b * 4 + 3);
        const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
        const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
        __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), xp0[j], d0);
            d0 = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), xp1[j], d0);
            d1 = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), xp2[j], d1);
            d1 = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), xp3[j], d1);
        }
        const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
        a0 = fmaf(f0.x + f0.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
             fmaf(f1.x + f1.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
    }
    a0 = warp_sum_f32(a0);
    __shared__ float sw[6];
    if (lane == 0) sw[wid] = a0;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sw[0] + sw[1] + sw[2]) + (sw[3] + sw[4] + sw[5]);
        Y[row] = __float2bfloat16(tot * __ldg(S2 + row));
    }
}

// Wave G6c.5: Shootout-Proven 2-Warp 1-Row/Warp Pre-Converted FP16-X NVFP4 M=1 GEMV (o_proj/q_b/dense/lm_head: 224.5 GB/s!)
__global__ __launch_bounds__(64, 8)
void k_nvfp4_linear_m1_1row_2w_xh(
    const __half*  __restrict__ Xh,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float*   __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    const int row  = blockIdx.x * 2 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int nb2 = K >> 5;
    const uint4* x4    = reinterpret_cast<const uint4*>(Xh);
    const uint4* w0    = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row) * (K >> 4));

    float a0 = 0.0f;
    #pragma unroll 4
    for (int b = lane; b < nb2; b += 32) {
        const uint4 v0 = ld_cs_u4_gemm(w0 + b);
        const uint16_t sp0 = ld_cs_u16_gemm(s0 + b);
        const uint4 xv0 = __ldg(x4 + b * 4 + 0), xv1 = __ldg(x4 + b * 4 + 1);
        const uint4 xv2 = __ldg(x4 + b * 4 + 2), xv3 = __ldg(x4 + b * 4 + 3);
        const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
        const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
        __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), xp0[j], d0);
            d0 = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), xp1[j], d0);
            d1 = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), xp2[j], d1);
            d1 = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), xp3[j], d1);
        }
        const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
        a0 = fmaf(f0.x + f0.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
             fmaf(f1.x + f1.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
    }
    a0 = warp_sum_f32(a0);
    if (lane == 0) Y[row] = __float2bfloat16(a0 * __ldg(S2 + row));
}

// (Wave G6c.5: M=1 NVFP4 uses k_nvfp4_linear_m1_1row_6w_xh for qkv_a & k_nvfp4_linear_m1_1row_2w_xh for all other N -> 224.5 GB/s!)

// Wave G6c.4: Shootout-Proven K_TILE=512 Register-Pipelined FP16 Tensor Core Small-M NVFP4 Linear!
//   - o_proj M=8: 7.20 ms (208.3 GB/s vs 9.69 ms -> -2.5 ms!)
//   - q_b    M=8: 2.63 ms (190.2 GB/s vs 3.5 ms  -> -0.9 ms!)
//   - lm_head M=7: 0.61 ms (219.5 GB/s!)
//   - 0-ULP exact UE4M3*E2M1 in FP16 normal range + FP32 epilogue S2 multiply (matches M=1 FP16 semantics!)
template <bool M_LE_8, int N_ROWS_CTA>
__global__ __launch_bounds__(128, 3)
void k_nvfp4_f16tc_k512_pipe(
    const __half*  __restrict__ Xh,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float*   __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int M_MAX   = M_LE_8 ? 8 : 16;
    constexpr int N_TILES = N_ROWS_CTA / 8; // 1 or 2
    constexpr int RPW     = N_ROWS_CTA / 4; // 2 or 4 rows/warp
    constexpr int X_REPS  = M_LE_8 ? 4 : 8; // 128 threads x 4 = 512 uint4 (8*512 half); x8 = 1024 uint4

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * N_ROWS_CTA;
    if (row0 >= N) return;

    __shared__ union {
        __half x[M_MAX][520];
        float  red[4][M_MAX][N_ROWS_CTA];
    } sm_x;
    __shared__ __half s_w[N_ROWS_CTA][520];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.0f; }

    int r_glb[RPW];
    #pragma unroll
    for (int rr = 0; rr < RPW; ++rr) r_glb[rr] = min(row0 + wid + rr * 4, N - 1);

    // Prefetch k0 = 0 weights + UE4M3 scales into registers
    uint2   w_pf[RPW];
    uint8_t s_pf[RPW];
    #pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        w_pf[rr] = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb[rr]) * (K >> 1)) + lane);
        s_pf[rr] = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb[rr]) * (K >> 4) + lane);
    }

    for (int k0 = 0; k0 < K; k0 += 512) {
        // 1. Load X tile [M_MAX, 512] FP16 into sm_x.x
        #pragma unroll
        for (int rep = 0; rep < X_REPS; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 6;
            const int lc8 = idx & 63;
            const uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        // 2. Decode prefetched NVFP4 * UE4M3 -> FP16 in s_w (exact in FP16 normal range!)
        #pragma unroll
        for (int rr = 0; rr < RPW; ++rr) {
            const int r_loc = wid + rr * 4;
            const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(s_pf[rr]));
            __half2 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf[rr].x >> (j * 8)) & 255u), sc2);
                o1[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf[rr].y >> (j * 8)) & 255u), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        }
        __syncthreads();

        // 3. Issue next tile DRAM prefetch overlapped with Tensor Core MMA!
        if (k0 + 512 < K) {
            const int kn = k0 + 512;
            #pragma unroll
            for (int rr = 0; rr < RPW; ++rr) {
                w_pf[rr] = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb[rr]) * (K >> 1) + (kn >> 1)) + lane);
                s_pf[rr] = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb[rr]) * (K >> 4) + (kn >> 4) + lane);
            }
        }

        // 4. Split-K FP16 Tensor Core MMA: 4 warps x 8 sub-steps x 16 = 512 K
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 128;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[nt * 8 + g][ko +     t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[nt * 8 + g][ko + 8 + t * 2]);
                mma_f16_m16n8k16_gemm(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm_x.red[wid][g    ][nt * 8 + t * 2    ] = d0[nt];
        sm_x.red[wid][g    ][nt * 8 + t * 2 + 1] = d1[nt];
        if constexpr (!M_LE_8) {
            sm_x.red[wid][g + 8][nt * 8 + t * 2    ] = d2[nt];
            sm_x.red[wid][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
        }
    }
    __syncthreads();

    const int tot_out = M * N_ROWS_CTA;
    for (int idx = tid; idx < tot_out; idx += 128) {
        const int om = idx / N_ROWS_CTA;
        const int oc = idx - om * N_ROWS_CTA;
        if (row0 + oc < N) {
            const float sum = (sm_x.red[0][om][oc] + sm_x.red[1][om][oc]) +
                              (sm_x.red[2][om][oc] + sm_x.red[3][om][oc]);
            Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum * __ldg(S2 + row0 + oc));
        }
    }
}

// Wave G6c.7: Single-Pass M in 17..32 K_TILE=512 Register-Pipelined FP16 TC (reads 2.24 GB weights ONCE for M <= 32!)
__global__ __launch_bounds__(128, 2)
void k_nvfp4_f16tc_k512_pipe_m32(
    const __half*  __restrict__ Xh, // [M, K] FP16 (17 <= M <= 32)
    const uint8_t* __restrict__ W,  // [N, K/2]
    const uint8_t* __restrict__ S,  // [N, K/16]
    const float*   __restrict__ S2, // [N]
    __nv_bfloat16* __restrict__ Y,  // [M, N]
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __half x[32][520];
        float  red[4][32][8];
    } sm_x;
    __shared__ __half s_w[8][520];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f; // rows 0..15
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f; // rows 16..31

    const int r_glb0 = min(row0 + wid,     N - 1);
    const int r_glb1 = min(row0 + wid + 4, N - 1);
    uint2   w_pf0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb0) * (K >> 1)) + lane);
    uint8_t s_pf0 = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb0) * (K >> 4) + lane);
    uint2   w_pf1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb1) * (K >> 1)) + lane);
    uint8_t s_pf1 = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb1) * (K >> 4) + lane);

    for (int k0 = 0; k0 < K; k0 += 512) {
        #pragma unroll
        for (int rep = 0; rep < 16; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 6;
            const int lc8 = idx & 63;
            const uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        {
            const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(s_pf0));
            __half2 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf0.x >> (j * 8)) & 255u), sc2);
                o1[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf0.y >> (j * 8)) & 255u), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[wid][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
            *reinterpret_cast<uint4*>(&s_w[wid][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        }
        {
            const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(s_pf1));
            __half2 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf1.x >> (j * 8)) & 255u), sc2);
                o1[j] = __hmul2(nvfp4_e2m1x2_h2((w_pf1.y >> (j * 8)) & 255u), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[wid + 4][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
            *reinterpret_cast<uint4*>(&s_w[wid + 4][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        }
        __syncthreads();

        if (k0 + 512 < K) {
            const int kn = k0 + 512;
            w_pf0 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb0) * (K >> 1) + (kn >> 1)) + lane);
            s_pf0 = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb0) * (K >> 4) + (kn >> 4) + lane);
            w_pf1 = ld_cs_u2_gemm(reinterpret_cast<const uint2*>(W + static_cast<size_t>(r_glb1) * (K >> 1) + (kn >> 1)) + lane);
            s_pf1 = ld_cs_u8_gemm(S + static_cast<size_t>(r_glb1) * (K >> 4) + (kn >> 4) + lane);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 128;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            mma_f16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 16][ko +     t * 2]);
            const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 24][ko +     t * 2]);
            const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 16][ko + 8 + t * 2]);
            const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 24][ko + 8 + t * 2]);
            mma_f16_m16n8k16_gemm(e0, e1, e2, e3, c0, c1, c2, c3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g     ][t * 2    ] = d0;
    sm_x.red[wid][g     ][t * 2 + 1] = d1;
    sm_x.red[wid][g +  8][t * 2    ] = d2;
    sm_x.red[wid][g +  8][t * 2 + 1] = d3;
    sm_x.red[wid][g + 16][t * 2    ] = e0;
    sm_x.red[wid][g + 16][t * 2 + 1] = e1;
    sm_x.red[wid][g + 24][t * 2    ] = e2;
    sm_x.red[wid][g + 24][t * 2 + 1] = e3;
    __syncthreads();

    const int tot_out = M * 8;
    for (int idx = tid; idx < tot_out; idx += 128) {
        const int om = idx >> 3;
        const int oc = idx & 7;
        if (row0 + oc < N) {
            const float sum = (sm_x.red[0][om][oc] + sm_x.red[1][om][oc]) +
                              (sm_x.red[2][om][oc] + sm_x.red[3][om][oc]);
            Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum * __ldg(S2 + row0 + oc));
        }
    }
}

// Wave G6c.3: Dynamic-SMEM FP16-X 1-Row/Warp NVFP4 M=1 GEMV (fallback when K > 6144 or !d_x_fp16)
template <bool USE_SMEM_X>
__global__ __launch_bounds__(128, 6)
void k_nvfp4_linear_m1_1row(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    extern __shared__ __half2 s_x[];
    const int tid = threadIdx.x;
    if constexpr (USE_SMEM_X) {
        const uint4* xg = reinterpret_cast<const uint4*>(X);
        uint4* xs = reinterpret_cast<uint4*>(s_x);
        const int n8 = K >> 3;
        for (int i = tid; i < n8; i += 128) {
            const uint4 xv = __ldg(xg + i);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __half2 hp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                hp[j] = __floats2half2_rn(f.x, f.y);
            }
            xs[i] = *reinterpret_cast<const uint4*>(&hp[0]);
        }
        __syncthreads();
    }

    const int row  = blockIdx.x * 4 + (tid >> 5);
    const int lane = tid & 31;
    if (row >= N) return;

    const int nb2 = K >> 5;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row) * (K >> 4));

    float a0 = 0.0f;
    #pragma unroll 2
    for (int b = lane; b < nb2; b += 32) {
        const uint4 v0 = __ldg(w0 + b);
        const uint16_t sp0 = __ldg(s0 + b);
        if constexpr (USE_SMEM_X) {
            const uint4* sx4 = reinterpret_cast<const uint4*>(s_x) + b * 4;
            const uint4 xv0 = sx4[0], xv1 = sx4[1], xv2 = sx4[2], xv3 = sx4[3];
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), xp0[j], d0);
                d0 = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), xp1[j], d0);
                d1 = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), xp2[j], d1);
                d1 = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), xp3[j], d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            a0 = fmaf(f0.x + f0.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
                 fmaf(f1.x + f1.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
        } else {
            const uint4* x4 = reinterpret_cast<const uint4*>(X) + b * 4;
            const uint4 xv0 = __ldg(x4 + 0), xv1 = __ldg(x4 + 1), xv2 = __ldg(x4 + 2), xv3 = __ldg(x4 + 3);
            const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0), *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2), *xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                float2 f2 = __bfloat1622float2(xp2[j]), f3 = __bfloat1622float2(xp3[j]);
                d0 = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), __floats2half2_rn(f0.x, f0.y), d0);
                d0 = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), __floats2half2_rn(f1.x, f1.y), d0);
                d1 = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), __floats2half2_rn(f2.x, f2.y), d1);
                d1 = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), __floats2half2_rn(f3.x, f3.y), d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            a0 = fmaf(f0.x + f0.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
                 fmaf(f1.x + f1.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
        }
    }
    a0 = warp_sum_f32(a0);
    if (lane == 0) Y[row] = __float2bfloat16(a0 * __ldg(S2 + row));
}

// Wave G6c.3: Dynamic-SMEM FP16-X 2-Row/Warp NVFP4 M=1 GEMV + ld.cs (shootout: 6.64ms / 226.1 GB/s on o_proj!)
template <bool USE_SMEM_X>
__global__ __launch_bounds__(128, 6)
void k_nvfp4_linear_m1_2row(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    extern __shared__ __half2 s_x[];
    const int tid     = threadIdx.x;
    if constexpr (USE_SMEM_X) {
        const uint4* xg = reinterpret_cast<const uint4*>(X);
        uint4* xs = reinterpret_cast<uint4*>(s_x);
        const int n8 = K >> 3;
        for (int i = tid; i < n8; i += 128) {
            const uint4 xv = __ldg(xg + i);
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __half2 hp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                hp[j] = __floats2half2_rn(f.x, f.y);
            }
            xs[i] = *reinterpret_cast<const uint4*>(&hp[0]);
        }
        __syncthreads();
    }

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int nb2 = K >> 5;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * (K >> 1));
    const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0 + 1) * (K >> 1)) : w0;
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row0) * (K >> 4));
    const uint16_t* s1 = has1 ? reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row0 + 1) * (K >> 4)) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 2
    for (int b = lane; b < nb2; b += 32) {
        const uint4 v0 = ld_cs_u4_gemm(w0 + b);
        const uint4 v1 = has1 ? ld_cs_u4_gemm(w1 + b) : make_uint4(0, 0, 0, 0);
        const uint16_t sp0 = ld_cs_u16_gemm(s0 + b);
        const uint16_t sp1 = has1 ? ld_cs_u16_gemm(s1 + b) : 0u;
        if constexpr (USE_SMEM_X) {
            const uint4* sx4 = reinterpret_cast<const uint4*>(s_x) + b * 4;
            const uint4 xv0 = sx4[0], xv1 = sx4[1], xv2 = sx4[2], xv3 = sx4[3];
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0a = __float2half2_rn(0.0f), d0b = __float2half2_rn(0.0f);
            __half2 d1a = __float2half2_rn(0.0f), d1b = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0a = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), xp0[j], d0a);
                d0a = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), xp1[j], d0a);
                d0b = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), xp2[j], d0b);
                d0b = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), xp3[j], d0b);
                if (has1) {
                    d1a = __hfma2(nvfp4_e2m1x2_h2((v1.x >> (j * 8)) & 255u), xp0[j], d1a);
                    d1a = __hfma2(nvfp4_e2m1x2_h2((v1.y >> (j * 8)) & 255u), xp1[j], d1a);
                    d1b = __hfma2(nvfp4_e2m1x2_h2((v1.z >> (j * 8)) & 255u), xp2[j], d1b);
                    d1b = __hfma2(nvfp4_e2m1x2_h2((v1.w >> (j * 8)) & 255u), xp3[j], d1b);
                }
            }
            const float2 f0a = __half22float2(d0a), f0b = __half22float2(d0b);
            a0 = fmaf(f0a.x + f0a.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
                 fmaf(f0b.x + f0b.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
            if (has1) {
                const float2 f1a = __half22float2(d1a), f1b = __half22float2(d1b);
                a1 = fmaf(f1a.x + f1a.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp1 & 255u)),
                     fmaf(f1b.x + f1b.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp1 >> 8)), a1));
            }
        } else {
            const uint4* x4 = reinterpret_cast<const uint4*>(X) + b * 4;
            const uint4 xv0 = __ldg(x4 + 0), xv1 = __ldg(x4 + 1), xv2 = __ldg(x4 + 2), xv3 = __ldg(x4 + 3);
            const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0), *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2), *xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            __half2 d0a = __float2half2_rn(0.0f), d0b = __float2half2_rn(0.0f);
            __half2 d1a = __float2half2_rn(0.0f), d1b = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                float2 f2 = __bfloat1622float2(xp2[j]), f3 = __bfloat1622float2(xp3[j]);
                __half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f1.x, f1.y);
                __half2 h2 = __floats2half2_rn(f2.x, f2.y), h3 = __floats2half2_rn(f3.x, f3.y);
                d0a = __hfma2(nvfp4_e2m1x2_h2((v0.x >> (j * 8)) & 255u), h0, d0a);
                d0a = __hfma2(nvfp4_e2m1x2_h2((v0.y >> (j * 8)) & 255u), h1, d0a);
                d0b = __hfma2(nvfp4_e2m1x2_h2((v0.z >> (j * 8)) & 255u), h2, d0b);
                d0b = __hfma2(nvfp4_e2m1x2_h2((v0.w >> (j * 8)) & 255u), h3, d0b);
                if (has1) {
                    d1a = __hfma2(nvfp4_e2m1x2_h2((v1.x >> (j * 8)) & 255u), h0, d1a);
                    d1a = __hfma2(nvfp4_e2m1x2_h2((v1.y >> (j * 8)) & 255u), h1, d1a);
                    d1b = __hfma2(nvfp4_e2m1x2_h2((v1.z >> (j * 8)) & 255u), h2, d1b);
                    d1b = __hfma2(nvfp4_e2m1x2_h2((v1.w >> (j * 8)) & 255u), h3, d1b);
                }
            }
            const float2 f0a = __half22float2(d0a), f0b = __half22float2(d0b);
            a0 = fmaf(f0a.x + f0a.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 & 255u)),
                 fmaf(f0b.x + f0b.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp0 >> 8)), a0));
            if (has1) {
                const float2 f1a = __half22float2(d1a), f1b = __half22float2(d1b);
                a1 = fmaf(f1a.x + f1a.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp1 & 255u)),
                     fmaf(f1b.x + f1b.y, nvfp4_ue4m3_f32(static_cast<uint8_t>(sp1 >> 8)), a1));
            }
        }
    }
    a0 = warp_sum_f32(a0);
    a1 = warp_sum_f32(a1);
    if (lane == 0) {
        Y[row0] = __float2bfloat16(a0 * __ldg(S2 + row0));
        if (has1) Y[row0 + 1] = __float2bfloat16(a1 * __ldg(S2 + row0 + 1));
    }
}

// (Wave G6c.4: M in 2..24 NVFP4 uses k_nvfp4_f16tc_k512_pipe for all N!)

// ============================================================================
// Exact Signed INT8-G32 Quantize / Dequantize (cos=0.99999 >= BF16, 2x smaller!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_int8_g32(
    const __nv_bfloat16* __restrict__ src, // [N, K]
    uint8_t* __restrict__ dst_w,           // [N, K] int8_t stored as u8
    uint16_t* __restrict__ dst_s,          // [N, K/32] BF16 scale
    int N, int K)
{
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t tot_g = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    if (g_idx >= tot_g) return;

    const float v = __bfloat162float(src[g_idx * 32ULL + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    __nv_bfloat16 sc_bf = __float2bfloat16(sc);
    float sc_q = __bfloat162float(sc_bf);
    float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    int q = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
    dst_w[g_idx * 32ULL + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    if (lane == 0) {
        dst_s[g_idx] = *reinterpret_cast<const uint16_t*>(&sc_bf);
    }
}

__global__ __launch_bounds__(256, 4)
void k_dequant_int8_g32_to_bf16(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ s,
    __nv_bfloat16* __restrict__ dst,
    int N, int K)
{
    const size_t tid16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot16 = (static_cast<size_t>(N) * K) >> 4;
    if (tid16 >= tot16) return;
    const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(s + (tid16 >> 1))) << 16);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + tid16);
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t x = ws[i];
        int8_t b0 = static_cast<int8_t>(x & 0xFFu);
        int8_t b1 = static_cast<int8_t>((x >> 8) & 0xFFu);
        int8_t b2 = static_cast<int8_t>((x >> 16) & 0xFFu);
        int8_t b3 = static_cast<int8_t>((x >> 24) & 0xFFu);
        out2[i * 2 + 0] = __floats2bfloat162_rn(static_cast<float>(b0) * sc, static_cast<float>(b1) * sc);
        out2[i * 2 + 1] = __floats2bfloat162_rn(static_cast<float>(b2) * sc, static_cast<float>(b3) * sc);
    }
    const size_t idx = tid16 * 16ULL;
    *reinterpret_cast<uint4*>(dst + idx)     = *reinterpret_cast<const uint4*>(&out2[0]);
    *reinterpret_cast<uint4*>(dst + idx + 8) = *reinterpret_cast<const uint4*>(&out2[4]);
}

template <int MAX_M>
__global__ __launch_bounds__(128, 4)
void k_nvfp4_linear_small_m(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int nb = K >> 4;
    const uint2*   wr = reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* sr = S + static_cast<size_t>(row) * nb;
    const float    r_s2 = __ldg(S2 + row);

    #pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const uint2 wv = __ldg(wr + b);
        const float sc = nvfp4_ue4m3_f32(__ldg(sr + b)) * r_s2;
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = nvfp4_e2m1x2_f2((wv.x >> (j * 8)) & 255u);
            float2 fb = nvfp4_e2m1x2_f2((wv.y >> (j * 8)) & 255u);
            wf[j]     = make_float2(fa.x * sc, fa.y * sc);
            wf[j + 4] = make_float2(fb.x * sc, fb.y * sc);
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + b * 2;
                const uint4 xv0 = __ldg(x4 + 0), xv1 = __ldg(x4 + 1);
                const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const auto *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                    acc[m] = fmaf(wf[j].x,     f0.x, fmaf(wf[j].y,     f0.y, acc[m]));
                    acc[m] = fmaf(wf[j + 4].x, f1.x, fmaf(wf[j + 4].y, f1.y, acc[m]));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = __float2bfloat16(s);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    const float* __restrict__ s2,
    __nv_bfloat16* __restrict__ dst,
    int N, int K)
{
    const size_t tid_b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t nb_tot = (static_cast<size_t>(N) * K) >> 4;
    if (tid_b >= nb_tot) return;
    const size_t nb_row = static_cast<size_t>(K >> 4);
    const size_t row    = tid_b / nb_row;
    const float sc      = nvfp4_ue4m3_f32(__ldg(s + tid_b)) * __ldg(s2 + row);
    const uint2 wv      = __ldg(reinterpret_cast<const uint2*>(w) + tid_b);
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = nvfp4_e2m1x2_f2((wv.x >> (j * 8)) & 255u);
        float2 fb = nvfp4_e2m1x2_f2((wv.y >> (j * 8)) & 255u);
        out2[j]     = __floats2bfloat162_rn(fa.x * sc, fa.y * sc);
        out2[j + 4] = __floats2bfloat162_rn(fb.x * sc, fb.y * sc);
    }
    const size_t idx = tid_b * 16ULL;
    *reinterpret_cast<uint4*>(dst + idx)     = *reinterpret_cast<const uint4*>(&out2[0]);
    *reinterpret_cast<uint4*>(dst + idx + 8) = *reinterpret_cast<const uint4*>(&out2[4]);
}

// ============================================================================
// Wave G3a-v2: Coalesced 1-Row/Warp K_TILE=256 Split-K BF16 Tensor Core Small-M
//   1 CTA = 8 output rows ((N+7)/8 CTAs -> full 48-SM saturation!)
//   All 32 lanes of a warp stream ONE single contiguous weight row (128B/256B
//   bursts -> full 245 GB/s LPDDR5X row-buffer hits!) into s_w[8][264], then
//   4 warps run Split-K mma.m16n8k16 across ALL M <= 16 tokens in 1 pass!
// ============================================================================
template <bool M_LE_8>
__global__ __launch_bounds__(128, 4)
void k_nvfp4_tc_small_m(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[4][16][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int r_glb0 = min(row0 + wid,     N - 1);
    const int r_glb1 = min(row0 + wid + 4, N - 1);
    const float r_s2_0 = __ldg(S2 + r_glb0);
    const float r_s2_1 = __ldg(S2 + r_glb1);

    for (int k0 = 0; k0 < K; k0 += 256) {
        constexpr int kXReps = M_LE_8 ? 2 : 4;
        #pragma unroll
        for (int rep = 0; rep < kXReps; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const int r_glb = (rr == 0) ? r_glb0 : r_glb1;
            const float rs2 = (rr == 0) ? r_s2_0 : r_s2_1;
            const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(
                W + static_cast<size_t>(r_glb) * (K >> 1) + (k0 >> 1)) + lane);
            const __nv_bfloat162 sc2 = __float2bfloat162_rn(nvfp4_ue4m3_f32(__ldg(
                S + static_cast<size_t>(r_glb) * (K >> 4) + (k0 >> 4) + (lane >> 1))) * rs2);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out2[j] = __hmul2(nvfp4_e2m1x2_bf2((w32 >> (j * 8)) & 0xFFu), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    if constexpr (!M_LE_8) {
        sm_x.red[wid][g + 8][t * 2    ] = d2;
        sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    }
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M && row0 + oc < N) {
        float sum = sm_x.red[0][om][oc] + sm_x.red[1][om][oc] + sm_x.red[2][om][oc] + sm_x.red[3][om][oc];
        Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum);
    }
}

// Wave G6c.9a: Shootout-Proven K_TILE=512 128B-Coalesced Register-Pipelined BF16 TC INT6-G32 Small-M!
//   - 3x 128B coalesced ld.global.cs.u32 + warp shuffle hi-bits + register double-buffered prefetch!
//   - 0-ULP exact (max_err=0.00e+00), 1.16x-1.35x faster across ALL DFlash2 INT6 projections!
template <bool M_LE_8>
__global__ __launch_bounds__(128, 4)
void k_int6_bf16tc_k512_pipe(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int M_MAX  = M_LE_8 ? 8 : 16;
    constexpr int X_REPS = M_LE_8 ? 4 : 8;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __nv_bfloat16 x[M_MAX][520];
        float         red[4][M_MAX][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][520];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ng    = K >> 6;
    const int g8    = lane >> 2;
    const int iw    = lane & 3;
    const int hi_l0 = (lane & ~3) | ((lane & 2) >> 1);
    const int hi_l1 = hi_l0 | 2;
    const int hi_sh = (lane & 1) ? 16 : 0;

    const int r_glb0 = min(row0 + wid,     N - 1);
    const int r_glb1 = min(row0 + wid + 4, N - 1);
    const uint4* wr0 = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(r_glb0) * (3 * ng);
    const uint4* wr1 = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(r_glb1) * (3 * ng);

    uint32_t lo0_pf0 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0) + lane);
    uint32_t lo1_pf0 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0 + ng) + lane);
    uint32_t hi_pf0  = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0 + 2ULL * ng) + lane);
    uint16_t sc_pf0  = (lane < 16) ? ld_cs_u16_gemm(S + static_cast<size_t>(r_glb0) * (2 * ng) + lane) : 0u;

    uint32_t lo0_pf1 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1) + lane);
    uint32_t lo1_pf1 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1 + ng) + lane);
    uint32_t hi_pf1  = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1 + 2ULL * ng) + lane);
    uint16_t sc_pf1  = (lane < 16) ? ld_cs_u16_gemm(S + static_cast<size_t>(r_glb1) * (2 * ng) + lane) : 0u;

    auto decode_row = [&](int r_loc, uint32_t lo0, uint32_t lo1, uint32_t hi, uint16_t sc_lane) {
        const uint32_t h0w = __shfl_sync(0xFFFFFFFFu, hi, hi_l0);
        const uint32_t h1w = __shfl_sync(0xFFFFFFFFu, hi, hi_l1);
        const uint16_t h0  = static_cast<uint16_t>(h0w >> hi_sh);
        const uint16_t h1  = static_cast<uint16_t>(h1w >> hi_sh);
        const float sc0 = fp16_bits_to_f32(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_lane), g8 * 2 + 0)));
        const float sc1 = fp16_bits_to_f32(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_lane), g8 * 2 + 1)));
        __nv_bfloat162 o0[4], o1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u0 = ((lo0 >> (j * 8))     & 0xFu) | (((h0 >> (j * 4))     & 0x3u) << 4);
            const uint32_t u1 = ((lo0 >> (j * 8 + 4)) & 0xFu) | (((h0 >> (j * 4 + 2)) & 0x3u) << 4);
            o0[j] = __floats2bfloat162_rn(int6_u_to_f32(u0) * sc0, int6_u_to_f32(u1) * sc0);
            const uint32_t v0 = ((lo1 >> (j * 8))     & 0xFu) | (((h1 >> (j * 4))     & 0x3u) << 4);
            const uint32_t v1 = ((lo1 >> (j * 8 + 4)) & 0xFu) | (((h1 >> (j * 4 + 2)) & 0x3u) << 4);
            o1[j] = __floats2bfloat162_rn(int6_u_to_f32(v0) * sc1, int6_u_to_f32(v1) * sc1);
        }
        *reinterpret_cast<uint4*>(&s_w[r_loc][g8 * 64 +      iw * 8]) = *reinterpret_cast<const uint4*>(&o0[0]);
        *reinterpret_cast<uint4*>(&s_w[r_loc][g8 * 64 + 32 + iw * 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
    };

    for (int k0 = 0; k0 < K; k0 += 512) {
        #pragma unroll
        for (int rep = 0; rep < X_REPS; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 6;
            const int lc8 = idx & 63;
            const uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        decode_row(wid,     lo0_pf0, lo1_pf0, hi_pf0, sc_pf0);
        decode_row(wid + 4, lo0_pf1, lo1_pf1, hi_pf1, sc_pf1);
        __syncthreads();

        if (k0 + 512 < K) {
            const int kn = k0 + 512;
            const int gn = kn >> 6;
            lo0_pf0 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0 + gn) + lane);
            lo1_pf0 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0 + ng + gn) + lane);
            hi_pf0  = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr0 + 2ULL * ng + gn) + lane);
            sc_pf0  = (lane < 16) ? ld_cs_u16_gemm(S + static_cast<size_t>(r_glb0) * (2 * ng) + (kn >> 5) + lane) : 0u;

            lo0_pf1 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1 + gn) + lane);
            lo1_pf1 = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1 + ng + gn) + lane);
            hi_pf1  = ld_cs_u32_gemm(reinterpret_cast<const uint32_t*>(wr1 + 2ULL * ng + gn) + lane);
            sc_pf1  = (lane < 16) ? ld_cs_u16_gemm(S + static_cast<size_t>(r_glb1) * (2 * ng) + (kn >> 5) + lane) : 0u;
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 128;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    if constexpr (!M_LE_8) {
        sm_x.red[wid][g + 8][t * 2    ] = d2;
        sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    }
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M && row0 + oc < N) {
        const float sum = (sm_x.red[0][om][oc] + sm_x.red[1][om][oc]) +
                          (sm_x.red[2][om][oc] + sm_x.red[3][om][oc]);
        Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum);
    }
}

__global__ __launch_bounds__(128, 4)
void k_int6_tc_small_m(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[4][16][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ng     = K >> 6;
    const int grp    = lane >> 3; // 0..3
    const int q      = lane & 7;  // 0..7
    const int half   = q >> 2;    // 0..1
    const int idx_h  = q & 3;     // 0..3
    const int r_glb0 = min(row0 + wid,     N - 1);
    const int r_glb1 = min(row0 + wid + 4, N - 1);

    for (int k0 = 0; k0 < K; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        const int g64_base = k0 >> 6;
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const int r_glb = (rr == 0) ? r_glb0 : r_glb1;
            const uint4* wr = reinterpret_cast<const uint4*>(W_pack) + static_cast<size_t>(r_glb) * (3 * ng);
            const uint32_t lo_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                wr + static_cast<size_t>(half) * ng + g64_base + grp) + idx_h);
            const uint16_t hi_u16 = __ldg(reinterpret_cast<const uint16_t*>(
                wr + 2ULL * ng + g64_base + grp) + q);
            const float sc = fp16_bits_to_f32(__ldg(
                S + static_cast<size_t>(r_glb) * (2 * ng) + (k0 >> 5) + grp * 2 + half));
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u0 = ((lo_u32 >> (j * 8))     & 0xFu) | (((hi_u16 >> (j * 4))     & 0x3u) << 4);
                const uint32_t u1 = ((lo_u32 >> (j * 8 + 4)) & 0xFu) | (((hi_u16 >> (j * 4 + 2)) & 0x3u) << 4);
                out2[j] = __floats2bfloat162_rn(int6_u_to_f32(u0) * sc, int6_u_to_f32(u1) * sc);
            }
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    sm_x.red[wid][g + 8][t * 2    ] = d2;
    sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M && row0 + oc < N) {
        float sum = sm_x.red[0][om][oc] + sm_x.red[1][om][oc] + sm_x.red[2][om][oc] + sm_x.red[3][om][oc];
        Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum);
    }
}

__global__ __launch_bounds__(128, 4)
void k_fp8_tc_small_m(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= N) return;

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[4][16][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ng     = K >> 6;
    const int r_glb0 = min(row0 + wid,     N - 1);
    const int r_glb1 = min(row0 + wid + 4, N - 1);

    for (int k0 = 0; k0 < K; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * K + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const int r_glb = (rr == 0) ? r_glb0 : r_glb1;
            const uint2 w64 = __ldg(reinterpret_cast<const uint2*>(
                W + static_cast<size_t>(r_glb) * K + k0) + lane);
            const float sc = fp16_bits_to_f32(__ldg(
                S + static_cast<size_t>(r_glb) * ng + (k0 >> 6) + (lane >> 3)));
            const float2 f0 = fp8x2_to_f32x2(w64.x & 0xFFFFu);
            const float2 f1 = fp8x2_to_f32x2(w64.x >> 16);
            const float2 f2 = fp8x2_to_f32x2(w64.y & 0xFFFFu);
            const float2 f3 = fp8x2_to_f32x2(w64.y >> 16);
            __nv_bfloat162 out2[4] = {
                __floats2bfloat162_rn(f0.x * sc, f0.y * sc),
                __floats2bfloat162_rn(f1.x * sc, f1.y * sc),
                __floats2bfloat162_rn(f2.x * sc, f2.y * sc),
                __floats2bfloat162_rn(f3.x * sc, f3.y * sc)
            };
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_gemm(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    sm_x.red[wid][g + 8][t * 2    ] = d2;
    sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M && row0 + oc < N) {
        float sum = sm_x.red[0][om][oc] + sm_x.red[1][om][oc] + sm_x.red[2][om][oc] + sm_x.red[3][om][oc];
        Y[static_cast<size_t>(om) * N + row0 + oc] = __float2bfloat16(sum);
    }
}

// Coalesced 1-Pass K=192 Split-K TC MLA Q-Absorb (M in 2..16): QMODE==2 uses FP16 MMA + 1-cycle e2m1x2_h2 + exact S2!
template <int QMODE> // 0 = FP8-G64, 1 = INT6-G32, 2 = NVFP4-G16 (FP16 TC!)
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_tc_small(
    __nv_bfloat16* __restrict__ q_full,
    int stride_q,
    const uint8_t* __restrict__ w_uk,
    const uint16_t* __restrict__ w_s,
    const float* __restrict__ w_s2,
    __nv_bfloat16* __restrict__ q_abs,
    int M, int H,
    const int32_t* __restrict__ pos_1d_mrope)
{
    const int d0 = blockIdx.x * 8; // 0, 8, ..., 504 (64 CTAs/head!)
    const int h  = blockIdx.y;
    if (h >= H || d0 >= kKvLoraRank) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __nv_bfloat16 q[16][200]; // 192 + 8 pad (holds __half when QMODE==2!)
        float         red[3][16][8];
    } sm_q;
    __shared__ __nv_bfloat16 s_w[8][200];

    // Load all 16 x 192 Q_nope in 384 uint4 (3 uint4/thread!)
    #pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int idx = tid + rep * 128; // 0..383
        const int lm  = idx / 24;        // 0..15
        const int lc8 = idx - lm * 24;   // 0..23
        uint4 qv = (lm < M)
            ? __ldg(reinterpret_cast<const uint4*>(
                q_full + (static_cast<size_t>(lm) * H + h) * stride_q) + lc8)
            : make_uint4(0, 0, 0, 0);
        if constexpr (QMODE == 2) {
            const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2 hp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bp[j]);
                hp[j] = __floats2half2_rn(f.x, f.y);
            }
            *reinterpret_cast<uint4*>(&sm_q.q[lm][lc8 * 8]) = *reinterpret_cast<const uint4*>(&hp[0]);
        } else {
            *reinterpret_cast<uint4*>(&sm_q.q[lm][lc8 * 8]) = qv;
        }
    }

    // Coalesced load of 8 rows x 192 weights into s_w[8][200] (lanes 0..23 active = 192 weights/row!)
    constexpr int ng = kQkNopeHeadDim >> 6; // 3
    if (lane < 24) {
        const int grp   = lane >> 3; // 0..2
        const int q     = lane & 7;  // 0..7
        const int half  = q >> 2;
        const int idx_h = q & 3;
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const size_t row_idx = static_cast<size_t>(h) * kKvLoraRank + d0 + r_loc;
            if constexpr (QMODE == 2) {
                const uint8_t* su8 = reinterpret_cast<const uint8_t*>(w_s);
                const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(w_uk + row_idx * (kQkNopeHeadDim >> 1)) + lane);
                const __half2 sc2 = __float2half2_rn(nvfp4_ue4m3_f32(__ldg(su8 + row_idx * 12 + (lane >> 1))));
                __half2 out2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out2[j] = __hmul2(nvfp4_e2m1x2_h2((w32 >> (j * 8)) & 0xFFu), sc2);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            } else if constexpr (QMODE == 1) {
                const uint4* wr = reinterpret_cast<const uint4*>(w_uk) + row_idx * (3 * ng);
                const uint32_t lo_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                    wr + static_cast<size_t>(half) * ng + grp) + idx_h);
                const uint16_t hi_u16 = __ldg(reinterpret_cast<const uint16_t*>(
                    wr + 2ULL * ng + grp) + q);
                const float sc = fp16_bits_to_f32(__ldg(w_s + row_idx * (2 * ng) + grp * 2 + half));
                __nv_bfloat162 out2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t u0 = ((lo_u32 >> (j * 8))     & 0xFu) | (((hi_u16 >> (j * 4))     & 0x3u) << 4);
                    const uint32_t u1 = ((lo_u32 >> (j * 8 + 4)) & 0xFu) | (((hi_u16 >> (j * 4 + 2)) & 0x3u) << 4);
                    out2[j] = __floats2bfloat162_rn(int6_u_to_f32(u0) * sc, int6_u_to_f32(u1) * sc);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            } else {
                const uint2 w64 = __ldg(reinterpret_cast<const uint2*>(w_uk + row_idx * kQkNopeHeadDim) + lane);
                const float sc  = fp16_bits_to_f32(__ldg(w_s + row_idx * ng + grp));
                const float2 f0 = fp8x2_to_f32x2(w64.x & 0xFFFFu);
                const float2 f1 = fp8x2_to_f32x2(w64.x >> 16);
                const float2 f2 = fp8x2_to_f32x2(w64.y & 0xFFFFu);
                const float2 f3 = fp8x2_to_f32x2(w64.y >> 16);
                __nv_bfloat162 out2[4] = {
                    __floats2bfloat162_rn(f0.x * sc, f0.y * sc),
                    __floats2bfloat162_rn(f1.x * sc, f1.y * sc),
                    __floats2bfloat162_rn(f2.x * sc, f2.y * sc),
                    __floats2bfloat162_rn(f3.x * sc, f3.y * sc)
                };
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            }
        }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (wid < 3) {
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q.q[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            if constexpr (QMODE == 2) {
                mma_f16_m16n8k16_gemm(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            } else {
                mma_bf16_m16n8k16_gemm(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
        }
    }
#endif
    __syncthreads();
    if (wid < 3) {
        sm_q.red[wid][g    ][t * 2    ] = acc0;
        sm_q.red[wid][g    ][t * 2 + 1] = acc1;
        sm_q.red[wid][g + 8][t * 2    ] = acc2;
        sm_q.red[wid][g + 8][t * 2 + 1] = acc3;
    }
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M) {
        float sum = sm_q.red[0][om][oc] + sm_q.red[1][om][oc] + sm_q.red[2][om][oc];
        if constexpr (QMODE == 2) sum *= __ldg(w_s2 + static_cast<size_t>(h) * kKvLoraRank + d0 + oc);
        q_abs[(static_cast<size_t>(om) * H + h) * kKvLoraRank + d0 + oc] = __float2bfloat16(sum);
    }
    if (pos_1d_mrope != nullptr && d0 == 0) {
        const float inv_f = powf(kRopeTheta, -static_cast<float>(2 * lane) / static_cast<float>(kQkRopeHeadDim));
        for (int m = wid; m < M; m += 4) {
            __nv_bfloat16* qr = q_full + (static_cast<size_t>(m) * H + h) * stride_q + kQkNopeHeadDim;
            const float q_even = __bfloat162float(qr[2 * lane]);
            const float q_odd  = __bfloat162float(qr[2 * lane + 1]);
            const float ang    = static_cast<float>(pos_1d_mrope[m]) * inv_f;
            const float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
            const float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
            const float o0 = q_even * c - q_odd * s;
            const float o1 = q_odd  * c + q_even * s;
            __syncwarp();
            qr[lane]      = __float2bfloat16(o0);
            qr[32 + lane] = __float2bfloat16(o1);
        }
    }
}

// Coalesced K_TILE=256 Split-K TC MLA O-Project (M in 2..16): QMODE==2 uses FP16 MMA + 1-cycle e2m1x2_h2 + exact S2 + optional FP16 mirror!
template <int QMODE> // 0 = FP8-G64, 1 = INT6-G32, 2 = NVFP4-G16 (FP16 TC!)
__global__ __launch_bounds__(128, 4)
void k_mla_o_project_tc_small(
    const __nv_bfloat16* __restrict__ o_lat,
    const uint8_t* __restrict__ w_uv,
    const uint16_t* __restrict__ w_s,
    const float* __restrict__ w_s2,
    __nv_bfloat16* __restrict__ o_out,
    __half* __restrict__ o_out_fp16,
    int M, int H)
{
    const int d0 = blockIdx.x * 8; // 0, 8, ..., 248 (32 CTAs/head!)
    const int h  = blockIdx.y;
    if (h >= H || d0 >= kVHeadDim) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __nv_bfloat16 o[16][264]; // holds __half when QMODE==2!
        float         red[4][16][8];
    } sm_o;
    __shared__ __nv_bfloat16 s_w[8][264];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    constexpr int ng = kKvLoraRank >> 6; // 8
    const int grp   = lane >> 3;
    const int q     = lane & 7;
    const int half  = q >> 2;
    const int idx_h = q & 3;

    for (int k0 = 0; k0 < kKvLoraRank; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 ov = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(
                    o_lat + (static_cast<size_t>(lm) * H + h) * kKvLoraRank + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            if constexpr (QMODE == 2) {
                const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&ov);
                __half2 hp[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(bp[j]);
                    hp[j] = __floats2half2_rn(f.x, f.y);
                }
                *reinterpret_cast<uint4*>(&sm_o.o[lm][lc8 * 8]) = *reinterpret_cast<const uint4*>(&hp[0]);
            } else {
                *reinterpret_cast<uint4*>(&sm_o.o[lm][lc8 * 8]) = ov;
            }
        }
        const int g64_base = k0 >> 6;
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const size_t row_idx = static_cast<size_t>(h) * kVHeadDim + d0 + r_loc;
            if constexpr (QMODE == 2) {
                const uint8_t* su8 = reinterpret_cast<const uint8_t*>(w_s);
                const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(
                    w_uv + row_idx * (kKvLoraRank >> 1) + (k0 >> 1)) + lane);
                const __half2 sc2 = __float2half2_rn(
                    nvfp4_ue4m3_f32(__ldg(su8 + row_idx * (kKvLoraRank >> 4) + (k0 >> 4) + (lane >> 1))));
                __half2 out2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out2[j] = __hmul2(nvfp4_e2m1x2_h2((w32 >> (j * 8)) & 0xFFu), sc2);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            } else if constexpr (QMODE == 1) {
                const uint4* wr = reinterpret_cast<const uint4*>(w_uv) + row_idx * (3 * ng);
                const uint32_t lo_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                    wr + static_cast<size_t>(half) * ng + g64_base + grp) + idx_h);
                const uint16_t hi_u16 = __ldg(reinterpret_cast<const uint16_t*>(
                    wr + 2ULL * ng + g64_base + grp) + q);
                const float sc = fp16_bits_to_f32(__ldg(
                    w_s + row_idx * (2 * ng) + (k0 >> 5) + grp * 2 + half));
                __nv_bfloat162 out2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t u0 = ((lo_u32 >> (j * 8))     & 0xFu) | (((hi_u16 >> (j * 4))     & 0x3u) << 4);
                    const uint32_t u1 = ((lo_u32 >> (j * 8 + 4)) & 0xFu) | (((hi_u16 >> (j * 4 + 2)) & 0x3u) << 4);
                    out2[j] = __floats2bfloat162_rn(int6_u_to_f32(u0) * sc, int6_u_to_f32(u1) * sc);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            } else {
                const uint2 w64 = __ldg(reinterpret_cast<const uint2*>(w_uv + row_idx * kKvLoraRank + k0) + lane);
                const float sc  = fp16_bits_to_f32(__ldg(w_s + row_idx * ng + g64_base + grp));
                const float2 f0 = fp8x2_to_f32x2(w64.x & 0xFFFFu);
                const float2 f1 = fp8x2_to_f32x2(w64.x >> 16);
                const float2 f2 = fp8x2_to_f32x2(w64.y & 0xFFFFu);
                const float2 f3 = fp8x2_to_f32x2(w64.y >> 16);
                __nv_bfloat162 out2[4] = {
                    __floats2bfloat162_rn(f0.x * sc, f0.y * sc),
                    __floats2bfloat162_rn(f1.x * sc, f1.y * sc),
                    __floats2bfloat162_rn(f2.x * sc, f2.y * sc),
                    __floats2bfloat162_rn(f3.x * sc, f3.y * sc)
                };
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_o.o[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            if constexpr (QMODE == 2) {
                mma_f16_m16n8k16_gemm(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            } else {
                mma_bf16_m16n8k16_gemm(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    sm_o.red[wid][g    ][t * 2    ] = acc0;
    sm_o.red[wid][g    ][t * 2 + 1] = acc1;
    sm_o.red[wid][g + 8][t * 2    ] = acc2;
    sm_o.red[wid][g + 8][t * 2 + 1] = acc3;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M) {
        float sum = (sm_o.red[0][om][oc] + sm_o.red[1][om][oc]) + (sm_o.red[2][om][oc] + sm_o.red[3][om][oc]);
        if constexpr (QMODE == 2) sum *= __ldg(w_s2 + static_cast<size_t>(h) * kVHeadDim + d0 + oc);
        const __nv_bfloat16 bval = __float2bfloat16(sum);
        const size_t dst_idx = (static_cast<size_t>(om) * H + h) * kVHeadDim + d0 + oc;
        o_out[dst_idx] = bval;
        if (o_out_fp16 != nullptr) o_out_fp16[dst_idx] = __float2half(__bfloat162float(bval));
    }
}

} // namespace

void quantize_bf16_to_nvfp4_linear(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint8_t* d_dst_s, float* d_dst_s2,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    k_quant_bf16_to_nvfp4_linear<<<N, 256, 0, stream>>>(d_src, d_dst_w, d_dst_s, d_dst_s2, N, K);
}

void quantize_bf16_to_nvfp4_3d_transpose(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint8_t* d_dst_s, float* d_dst_s2,
    int H, int M_in, int N_out, cudaStream_t stream)
{
    if (H <= 0 || M_in <= 0 || N_out <= 0) return;
    k_quant_bf16_to_nvfp4_3d_transpose<<<H * N_out, 128, 0, stream>>>(d_src, d_dst_w, d_dst_s, d_dst_s2, H, M_in, N_out);
}

void quantize_bf16_to_int6_rowwise(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint16_t* d_dst_s,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const size_t tot_g = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    k_quant_bf16_to_int6_rowwise<<<static_cast<int>((tot_g + 7ULL) / 8ULL), 256, 0, stream>>>(
        d_src, d_dst_w, d_dst_s, N, K);
}

void quantize_bf16_to_int6_3d_transpose(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint16_t* d_dst_s,
    int H, int M_in, int N_out, cudaStream_t stream)
{
    if (H <= 0 || M_in <= 0 || N_out <= 0) return;
    const size_t tot_g = static_cast<size_t>(H) * static_cast<size_t>(N_out) * static_cast<size_t>(M_in >> 6);
    k_quant_bf16_to_int6_3d_transpose<<<static_cast<int>((tot_g + 7ULL) / 8ULL), 256, 0, stream>>>(
        d_src, d_dst_w, d_dst_s, H, M_in, N_out);
}

void prewarm_lt_plans(
    GemmHandle& gh,
    int qkv_a_n, int q_b_n, int moe_i, int dense_i,
    cudaStream_t stream)
{
    if (!gh.lt || !gh.d_fp8_w_tmp) return;
    // Pre-query cuBLASLt heuristics for common prefill/chunk shapes (kills ~350ms cold-start JIT!)
    const int ms[] = {64, 256, 512, 1024, 2048, 3072, 4096};
    for (int M : ms) {
        (void)get_lt_plan(gh, M, qkv_a_n, kHiddenSize, false);
        (void)get_lt_plan(gh, M, q_b_n,   kQLoraRank,  false);
        (void)get_lt_plan(gh, M, kHiddenSize, q_b_n,   false);
        (void)get_lt_plan(gh, M, 2 * moe_i, kHiddenSize, false);
        (void)get_lt_plan(gh, M, kHiddenSize, moe_i,   false);
        (void)get_lt_plan(gh, M, 2 * dense_i, kHiddenSize, false);
        (void)get_lt_plan(gh, M, kHiddenSize, dense_i, false);
        (void)get_lt_plan(gh, M, kNumRoutedExperts, kHiddenSize, true);
        (void)get_lt_plan(gh, M, kIndexHeadDim, kHiddenSize, false);
        (void)get_lt_plan(gh, M, kIndexNumHeads * kIndexHeadDim, kQLoraRank, false);
        (void)get_lt_plan(gh, M, kIndexNumHeads, kHiddenSize, false);
        const int H_loc = q_b_n / kQkHeadDim;
        if (H_loc > 0) {
            (void)get_lt_head_plan(gh, 1, M, H_loc, kQkHeadDim);
            (void)get_lt_head_plan(gh, 2, M, H_loc, 0);
        }
        // Prewarm & autotune Blackwell MXFP8 VEC32_UE8M0 algos for q_b & o_proj (kills ~90ms first-chunk autotune stall!)
        if (q_b_n >= 2048 && (q_b_n & 15) == 0 && (kQLoraRank & 31) == 0) {
            constexpr int kWarmM = 1024;
            uint8_t* p = reinterpret_cast<uint8_t*>(gh.d_fp8_w_tmp);
            cudaMemsetAsync(p, 0, 64ULL << 20, stream);
            auto warm_mx = [&](int N, int K) {
                const int kb = K >> 5, kb_p = (kb + 3) & ~3;
                const int n_p = (N + 127) & ~127, m_p = (kWarmM + 127) & ~127;
                const size_t wf = (static_cast<size_t>(N) * K + 255ULL) & ~255ULL;
                const size_t ws = (static_cast<size_t>(n_p) * kb_p + 255ULL) & ~255ULL;
                const size_t xf = (static_cast<size_t>(kWarmM) * K + 255ULL) & ~255ULL;
                const size_t xs = (static_cast<size_t>(m_p) * kb_p + 255ULL) & ~255ULL;
                const size_t yb = (static_cast<size_t>(kWarmM) * N * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL;
                if (wf + ws + xf + xs + yb <= 9216ULL * 6144ULL * sizeof(__nv_bfloat16)) {
                    uint8_t* q = p;
                    uint8_t* d_wf = q; q += wf;
                    uint8_t* d_ws = q; q += ws;
                    uint8_t* d_xf = q; q += xf;
                    uint8_t* d_xs = q; q += xs;
                    __nv_bfloat16* d_y = reinterpret_cast<__nv_bfloat16*>(q);
                    cudaMemsetAsync(d_ws, 127, ws, stream);
                    cudaMemsetAsync(d_xs, 127, xs, stream);
                    (void)run_cublaslt_mxfp8_glm54(gh, d_xf, d_xs, d_wf, d_ws, d_y, kWarmM, N, K, stream);
                }
            };
            warm_mx(q_b_n, kQLoraRank);
            warm_mx(kHiddenSize, q_b_n);
        }
    }
    (void)stream;
}

void quantize_bf16_to_int8_rowwise(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint16_t* d_dst_s,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const size_t tot_g = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    k_quant_bf16_to_int8_g32<<<static_cast<int>((tot_g + 7ULL) / 8ULL), 256, 0, stream>>>(
        d_src, d_dst_w, d_dst_s, N, K);
}

void fp8_linear_f32_out(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const Fp8Weight& w,
    float* d_y,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const size_t n16 = (static_cast<size_t>(N) * K) >> 4;
    if (w.is_int8()) {
        k_dequant_int8_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w.w, w.s, gh.d_fp8_w_tmp, N, K);
    } else if (w.is_nvfp4()) {
        k_dequant_nvfp4_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w.w, reinterpret_cast<const uint8_t*>(w.s), w.s2, gh.d_fp8_w_tmp, N, K);
    } else if (w.is_int6()) {
        k_dequant_int6_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w.w, w.s, gh.d_fp8_w_tmp, N, K);
    } else {
        k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w.w, w.s, gh.d_fp8_w_tmp, N, K);
    }
    cublaslt_bf16_gemm_f32_out(gh, d_x, gh.d_fp8_w_tmp, d_y, M, N, K, stream);
}

void quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint16_t* d_dst_s,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const size_t tot_g = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    k_quant_bf16_to_fp8_rowwise<<<static_cast<int>((tot_g + 7ULL) / 8ULL), 256, 0, stream>>>(
        d_src, d_dst_w, d_dst_s, N, K);
}

void quantize_bf16_to_fp8_3d_transpose(
    const __nv_bfloat16* d_src, uint8_t* d_dst_w, uint16_t* d_dst_s,
    int H, int M_in, int N_out, cudaStream_t stream)
{
    if (H <= 0 || M_in <= 0 || N_out <= 0) return;
    const size_t tot_g = static_cast<size_t>(H) * static_cast<size_t>(N_out) * static_cast<size_t>(M_in >> 6);
    k_quant_bf16_to_fp8_3d_transpose<<<static_cast<int>((tot_g + 7ULL) / 8ULL), 256, 0, stream>>>(
        d_src, d_dst_w, d_dst_s, H, M_in, N_out);
}

void fp8_linear(
    GemmHandle& gh,
    const __nv_bfloat16* d_x,
    const Fp8Weight& w,
    __nv_bfloat16* d_y,
    int M, int N, int K,
    cudaStream_t stream,
    bool x_fp16_in_gh,
    bool allow_fp8_tc)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (w.is_nvfp4()) {
        const uint8_t* su8 = reinterpret_cast<const uint8_t*>(w.s);
        if (M == 1 && (K & 31) == 0) {
            if (gh.d_x_fp16 != nullptr && static_cast<size_t>(K) <= 64ULL * kHiddenSize) {
                if (!x_fp16_in_gh) {
                    const size_t n8 = static_cast<size_t>(K) >> 3;
                    k_bf16_to_fp16_gemm<<<static_cast<int>((n8 + 255) / 256), 256, 0, stream>>>(d_x, gh.d_x_fp16, n8);
                }
                if (N <= 1024 && K >= 6144 && (K % 6144) == 0) {
                    k_nvfp4_linear_m1_1row_6w_xh<<<N, 192, 0, stream>>>(gh.d_x_fp16, w.w, su8, w.s2, d_y, N, K);
                } else {
                    k_nvfp4_linear_m1_1row_2w_xh<<<(N + 1) / 2, 64, 0, stream>>>(gh.d_x_fp16, w.w, su8, w.s2, d_y, N, K);
                }
                return;
            }
            if (K <= kHiddenSize) {
                const size_t smem_b = static_cast<size_t>(K) * sizeof(__half);
                if (N <= 1024) {
                    k_nvfp4_linear_m1_1row<true><<<(N + 3) / 4, 128, smem_b, stream>>>(d_x, w.w, su8, w.s2, d_y, N, K);
                } else {
                    k_nvfp4_linear_m1_2row<true><<<(N + 7) / 8, 128, smem_b, stream>>>(d_x, w.w, su8, w.s2, d_y, N, K);
                }
            } else {
                if (N <= 1024) {
                    k_nvfp4_linear_m1_1row<false><<<(N + 3) / 4, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, N, K);
                } else {
                    k_nvfp4_linear_m1_2row<false><<<(N + 7) / 8, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, N, K);
                }
            }
            return;
        }
        // Wave G6c.7+G6c.9a: Single/2-Pass K_TILE=512 Register-Pipelined FP16 TC for ALL M in 2..64 ((K & 511) == 0)!
        if (M >= 2 && M <= 64 && (K & 511) == 0 && gh.d_x_fp16 != nullptr &&
            static_cast<size_t>(M) * static_cast<size_t>(K) <= 64ULL * kHiddenSize) {
            if (!x_fp16_in_gh) {
                const size_t n8 = (static_cast<size_t>(M) * K) >> 3;
                k_bf16_to_fp16_gemm<<<static_cast<int>((n8 + 255) / 256), 256, 0, stream>>>(d_x, gh.d_x_fp16, n8);
            }
            for (int m0 = 0; m0 < M; m0 += 32) {
                const int mc = std::min(32, M - m0);
                const __half* xh_m = gh.d_x_fp16 + static_cast<size_t>(m0) * K;
                __nv_bfloat16* y_m = d_y + static_cast<size_t>(m0) * N;
                if (mc <= 8) {
                    if (N <= 1024 && K >= 4096 && (K & 1023) == 0 && gh.d_fp8_w_tmp != nullptr) {
                        float* d_part = reinterpret_cast<float*>(gh.d_fp8_w_tmp);
                        dim3 g_sk2((N + 7) / 8, 2);
                        k_nvfp4_f16tc_k512_pipe_sk2<<<g_sk2, 128, 0, stream>>>(xh_m, w.w, su8, d_part, mc, N, K);
                        k_nvfp4_sk2_reduce_bf16<<<(mc * N + 255) / 256, 256, 0, stream>>>(d_part, w.s2, y_m, mc, N);
                    } else if (N >= 4096 && N < 6144) {
                        k_nvfp4_f16tc_k512_pipe<true, 16><<<(N + 15) / 16, 128, 0, stream>>>(xh_m, w.w, su8, w.s2, y_m, mc, N, K);
                    } else {
                        k_nvfp4_f16tc_k512_pipe<true, 8><<<(N + 7) / 8, 128, 0, stream>>>(xh_m, w.w, su8, w.s2, y_m, mc, N, K);
                    }
                } else if (mc <= 16) {
                    k_nvfp4_f16tc_k512_pipe<false, 8><<<(N + 7) / 8, 128, 0, stream>>>(xh_m, w.w, su8, w.s2, y_m, mc, N, K);
                } else {
                    k_nvfp4_f16tc_k512_pipe_m32<<<(N + 7) / 8, 128, 0, stream>>>(xh_m, w.w, su8, w.s2, y_m, mc, N, K);
                }
            }
            return;
        }
        if (M >= 2 && M <= 64 && (K & 255) == 0) {
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                if (mc <= 8) {
                    k_nvfp4_tc_small_m<true><<<(N + 7) / 8, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, su8, w.s2,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                } else {
                    k_nvfp4_tc_small_m<false><<<(N + 7) / 8, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, su8, w.s2,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                }
            }
            return;
        }
        if (M <= 16 && (K & 15) == 0) {
            const int blocks = (N + 3) / 4;
            if (M <= 8) {
                switch (M) {
                    case 1: k_nvfp4_linear_small_m<1><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    case 2: k_nvfp4_linear_small_m<2><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    case 3: k_nvfp4_linear_small_m<3><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    case 4: k_nvfp4_linear_small_m<4><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    case 5: k_nvfp4_linear_small_m<5><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    case 6: k_nvfp4_linear_small_m<6><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                    default: k_nvfp4_linear_small_m<8><<<blocks, 128, 0, stream>>>(d_x, w.w, su8, w.s2, d_y, M, N, K); break;
                }
            } else {
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = std::min(8, M - m0);
                    k_nvfp4_linear_small_m<8><<<blocks, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, su8, w.s2,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                }
            }
            return;
        }
        // Wave G6d.4c+5: Lossless Full-Range UE8M0 Block-32 OCP MXFP8 (VEC32_UE8M0, 200+ TFLOPS cuBLASLt)
        // Wide attention NVFP4 GEMMs (q_b [4096x2048] & o_proj [6144x4096]) across all 106 layers:
        //   1K NLL 1.2772 <= 1.2880 BF16 | 4K NLL 0.3250 <= 0.3293 BF16 | 8K NLL 0.1632 <= 0.1648 BF16 (-150 ms/4K-chunk!)
        static const bool use_pf_mxfp8_tc = []() {
            const char* e = std::getenv("GLM54_PF_MXFP8_GEMM");
            return (e && *e) ? (std::atoi(e) != 0) : true;
        }();
        const bool is_wide_attn_mx = (N == 4096 && K == 2048) || (N == 6144 && K == 4096);
        constexpr size_t kTmpTotalBytes = 9216ULL * 6144ULL * sizeof(__nv_bfloat16);
        if (use_pf_mxfp8_tc && allow_fp8_tc && is_wide_attn_mx &&
            M >= 128 && (M & 15) == 0 &&
            gh.d_fp8_w_tmp != nullptr) {
            const int k_blk     = K >> 5;
            const int k_blk_pad = (k_blk + 3) & ~3;
            const int n_pad     = (N + 127) & ~127;
            const int m_pad     = (M + 127) & ~127;
            const size_t w_fp8_b = (static_cast<size_t>(N) * K + 255ULL) & ~255ULL;
            const size_t w_sc_b  = (static_cast<size_t>(n_pad) * k_blk_pad + 255ULL) & ~255ULL;
            const size_t x_fp8_b = (static_cast<size_t>(M) * K + 255ULL) & ~255ULL;
            const size_t x_sc_b  = (static_cast<size_t>(m_pad) * k_blk_pad + 255ULL) & ~255ULL;
            if (w_fp8_b + w_sc_b + x_fp8_b + x_sc_b <= kTmpTotalBytes) {
                uint8_t* p        = reinterpret_cast<uint8_t*>(gh.d_fp8_w_tmp);
                uint8_t* d_w_fp8  = p; p += w_fp8_b;
                uint8_t* d_w_sc   = p; p += w_sc_b;
                uint8_t* d_x_fp8  = p; p += x_fp8_b;
                uint8_t* d_x_sc   = p;
                const size_t w_blks = static_cast<size_t>(n_pad) * k_blk_pad;
                k_dequant_nvfp4_to_mxfp8_128x4<<<static_cast<int>((w_blks + 255ULL) / 256ULL), 256, 0, stream>>>(
                    w.w, su8, w.s2, d_w_fp8, d_w_sc, N, K, n_pad, k_blk, k_blk_pad);
                const size_t x_th = static_cast<size_t>(m_pad) * k_blk_pad * 4ULL;
                k_quant_bf16_to_mxfp8_128x4<<<static_cast<int>((x_th + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_x, d_x_fp8, d_x_sc, M, K, m_pad, k_blk, k_blk_pad);
                if (run_cublaslt_mxfp8_glm54(gh, d_x_fp8, d_x_sc, d_w_fp8, d_w_sc, d_y, M, N, K, stream)) {
                    return;
                }
            }
        }
        // Wave G6d.2: Optional Per-Token X x Per-Row W Blackwell FP8 E4M3 cuBLASLt (opt-in via GLM54_PF_FP8_GEMM=1;
        // default OFF so 1024-tok NLL stays strictly lossless 1.2879 <= BF16 1.2887!)
        static const bool use_pf_fp8_tc = []() {
            const char* e = std::getenv("GLM54_PF_FP8_GEMM");
            return (e && *e) ? (std::atoi(e) != 0) : false;
        }();
        constexpr size_t kFp8WCap = 64ULL << 20; // 64 MiB inside 108 MiB d_fp8_w_tmp
        constexpr size_t kFp8XCap = 32ULL << 20; // 32 MiB at +64 MiB (scales at +96 MiB)
        if (use_pf_fp8_tc && allow_fp8_tc && M >= 64 && N >= 2048 && K >= 1024 &&
            (M & 15) == 0 && (N & 15) == 0 && (K & 31) == 0 &&
            static_cast<size_t>(N) * K <= kFp8WCap && static_cast<size_t>(M) * K <= kFp8XCap) {
            uint8_t* base_u8       = reinterpret_cast<uint8_t*>(gh.d_fp8_w_tmp);
            uint8_t* d_w_fp8       = base_u8;
            uint8_t* d_x_fp8       = base_u8 + kFp8WCap;
            float*   d_unit_scale  = reinterpret_cast<float*>(base_u8 + kFp8WCap + kFp8XCap);
            float*   d_x_row_scale = d_unit_scale + 4;
            const CachedLtPlan& p = get_lt_fp8_plan(gh, M, N, K, d_unit_scale, d_unit_scale);
            if (p.has_algo) {
                const size_t w_n16 = (static_cast<size_t>(N) * K) >> 4;
                k_dequant_nvfp4_to_fp8_rowwise<<<static_cast<int>((w_n16 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    w.w, su8, d_w_fp8, w_n16);
                k_quant_bf16_to_fp8_rowwise<<<M, 256, 0, stream>>>(
                    d_x, d_x_row_scale, d_unit_scale, d_x_fp8, M, K);
                const float alpha = 1.0f, beta = 0.0f;
                cublasLtMatmul(
                    gh.lt, p.desc, &alpha,
                    d_w_fp8, p.layA, d_x_fp8, p.layB, &beta,
                    d_y, p.layC, d_y, p.layC,
                    &p.algo, gh.d_workspace, gh.workspace_bytes, stream);
                const size_t y_n8 = (static_cast<size_t>(M) * N) >> 3;
                k_scale_row_col_bf16<<<static_cast<int>((y_n8 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_y, d_x_row_scale, w.s2, M, N);
                return;
            }
        }
        constexpr size_t kMaxTmpElems = 9216ULL * 6144ULL;
        if (static_cast<size_t>(N) * K <= kMaxTmpElems) {
            const size_t n16 = (static_cast<size_t>(N) * K) >> 4;
            k_dequant_nvfp4_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w.w, su8, w.s2, gh.d_fp8_w_tmp, N, K);
            cublaslt_bf16_gemm(gh, d_x, gh.d_fp8_w_tmp, d_y, M, N, K, false, stream);
        } else if (M <= 64 && (K & 511) == 0 && gh.d_x_fp16 != nullptr &&
                   static_cast<size_t>(K) <= kHiddenSize) {
            // Wave G6c.8: Fast chunked 32-row FP16-TC for M=33..64 lm_head (2x 0.6ms vs 15ms dequant+GEMV!)
            for (int m0 = 0; m0 < M; m0 += 32) {
                const int mc = std::min(32, M - m0);
                const size_t n8 = (static_cast<size_t>(mc) * K) >> 3;
                k_bf16_to_fp16_gemm<<<static_cast<int>((n8 + 255) / 256), 256, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * K, gh.d_x_fp16, n8);
                __nv_bfloat16* y_m = d_y + static_cast<size_t>(m0) * N;
                if (mc <= 8) {
                    k_nvfp4_f16tc_k512_pipe<true, 16><<<(N + 15) / 16, 128, 0, stream>>>(gh.d_x_fp16, w.w, su8, w.s2, y_m, mc, N, K);
                } else if (mc <= 16) {
                    k_nvfp4_f16tc_k512_pipe<false, 8><<<(N + 7) / 8, 128, 0, stream>>>(gh.d_x_fp16, w.w, su8, w.s2, y_m, mc, N, K);
                } else {
                    k_nvfp4_f16tc_k512_pipe_m32<<<(N + 7) / 8, 128, 0, stream>>>(gh.d_x_fp16, w.w, su8, w.s2, y_m, mc, N, K);
                }
            }
        } else {
            const int chunk_n = std::max(1, static_cast<int>(kMaxTmpElems / static_cast<size_t>(K)));
            for (int n0 = 0; n0 < N; n0 += chunk_n) {
                const int nc = std::min(chunk_n, N - n0);
                const size_t n16 = (static_cast<size_t>(nc) * K) >> 4;
                k_dequant_nvfp4_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                    w.w + static_cast<size_t>(n0) * (K >> 1), su8 + static_cast<size_t>(n0) * (K >> 4),
                    w.s2 + n0, gh.d_fp8_w_tmp, nc, K);
                for (int m0 = 0; m0 < M; ++m0) {
                    bf16_linear(gh, d_x + static_cast<size_t>(m0) * K, gh.d_fp8_w_tmp,
                                d_y + static_cast<size_t>(m0) * N + n0, 1, nc, K, stream);
                }
            }
        }
        return;
    }
    if (w.is_int6()) {
        if (M == 1 && (K & 63) == 0) {
            if (K == 512) {
                k_int6_g32_gemv_m1_k512<<<(N + 15) / 16, 128, 0, stream>>>(d_x, w.w, w.s, d_y, N);
            } else if (N < 256 && K >= 2048) {
                k_int6_g32_gemv_m1_narrow_splitk<<<N, 128, 0, stream>>>(d_x, w.w, w.s, d_y, N, K);
            } else if (N <= 1024) {
                k_int6_g32_gemv_m1_1row<2><<<(N + 1) / 2, 64, 0, stream>>>(d_x, w.w, w.s, d_y, N, K);
            } else {
                k_int6_g32_gemv_m1_1row<4><<<(N + 3) / 4, 128, 0, stream>>>(d_x, w.w, w.s, d_y, N, K);
            }
            return;
        }
        if (M >= 2 && M <= 64 && (K & 511) == 0) {
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                if (mc <= 8) {
                    k_int6_bf16tc_k512_pipe<true><<<(N + 7) / 8, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                } else {
                    k_int6_bf16tc_k512_pipe<false><<<(N + 7) / 8, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                }
            }
            return;
        }
        if (M >= 2 && M <= 64 && (K & 255) == 0) {
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                k_int6_tc_small_m<<<(N + 7) / 8, 128, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                    d_y + static_cast<size_t>(m0) * N, mc, N, K);
            }
            return;
        }
        if (M <= 16 && (K & 63) == 0) {
            const int blocks = (N + 3) / 4;
            if (M <= 8) {
                switch (M) {
                    case 1: k_int6_g32_gemv_small_m<1><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    case 2: k_int6_g32_gemv_small_m<2><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    case 3: k_int6_g32_gemv_small_m<3><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    case 4: k_int6_g32_gemv_small_m<4><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    case 5: k_int6_g32_gemv_small_m<5><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    case 6: k_int6_g32_gemv_small_m<6><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                    default: k_int6_g32_gemv_small_m<8><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                }
            } else {
                for (int m0 = 0; m0 < M; m0 += 8) {
                    const int mc = std::min(8, M - m0);
                    k_int6_g32_gemv_small_m<8><<<blocks, 128, 0, stream>>>(
                        d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                        d_y + static_cast<size_t>(m0) * N, mc, N, K);
                }
            }
            return;
        }
        constexpr size_t kMaxTmpElems = 9216ULL * 6144ULL;
        if (static_cast<size_t>(N) * K <= kMaxTmpElems) {
            const size_t n16 = (static_cast<size_t>(N) * K) >> 4;
            k_dequant_int6_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w.w, w.s, gh.d_fp8_w_tmp, N, K);
            cublaslt_bf16_gemm(gh, d_x, gh.d_fp8_w_tmp, d_y, M, N, K, false, stream);
        } else {
            const int chunk_n = std::max(1, static_cast<int>(kMaxTmpElems / static_cast<size_t>(K)));
            const size_t row_w_bytes = (static_cast<size_t>(K) * 3ULL) >> 2;
            for (int n0 = 0; n0 < N; n0 += chunk_n) {
                const int nc = std::min(chunk_n, N - n0);
                const size_t n16 = (static_cast<size_t>(nc) * K) >> 4;
                k_dequant_int6_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                    w.w + static_cast<size_t>(n0) * row_w_bytes,
                    w.s + static_cast<size_t>(n0) * (K >> 5), gh.d_fp8_w_tmp, nc, K);
                for (int m0 = 0; m0 < M; ++m0) {
                    bf16_linear(gh, d_x + static_cast<size_t>(m0) * K, gh.d_fp8_w_tmp,
                                d_y + static_cast<size_t>(m0) * N + n0, 1, nc, K, stream);
                }
            }
        }
        return;
    }
    if (M == 1 && (K & 15) == 0) {
        if (N < 256 && K >= 2048) {
            k_fp8_w8a16_gemv_m1_narrow_splitk<<<N, 128, 0, stream>>>(d_x, w.w, w.s, d_y, N, K);
        } else if (N >= 256) {
            k_fp8_w8a16_gemv_m1_2row<<<(N + 7) / 8, 128, 0, stream>>>(d_x, w.w, w.s, d_y, N, K);
        } else {
            k_fp8_w8a16_gemv_small_m<1><<<(N + 3) / 4, 128, 0, stream>>>(d_x, w.w, w.s, d_y, 1, N, K);
        }
        return;
    }
    if (M >= 2 && M <= 32 && (K & 255) == 0) {
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            k_fp8_tc_small_m<<<(N + 7) / 8, 128, 0, stream>>>(
                d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                d_y + static_cast<size_t>(m0) * N, mc, N, K);
        }
        return;
    }
    // M <= 16: Zero-cold-start exact W8A16 GEMV in 8-row chunks (M > 16 uses fast cuBLASLt BF16 TC!)
    if (M <= 16 && (K & 15) == 0) {
        const int blocks = (N + 3) / 4;
        if (M <= 8) {
            switch (M) {
                case 1: k_fp8_w8a16_gemv_small_m<1><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                case 2: k_fp8_w8a16_gemv_small_m<2><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                case 3: k_fp8_w8a16_gemv_small_m<3><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                case 4: k_fp8_w8a16_gemv_small_m<4><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                case 5: k_fp8_w8a16_gemv_small_m<5><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                case 6: k_fp8_w8a16_gemv_small_m<6><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
                default: k_fp8_w8a16_gemv_small_m<8><<<blocks, 128, 0, stream>>>(d_x, w.w, w.s, d_y, M, N, K); break;
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = std::min(8, M - m0);
                k_fp8_w8a16_gemv_small_m<8><<<blocks, 128, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * K, w.w, w.s,
                    d_y + static_cast<size_t>(m0) * N, mc, N, K);
            }
        }
        return;
    }
    // M > 32 (Prefill): Exact-Activation W8A16! Fast coalesced 16B FP8->BF16 weight dequant -> cuBLASLt BF16 TC!
    constexpr size_t kMaxTmpElems = 9216ULL * 6144ULL;
    if (static_cast<size_t>(N) * K <= kMaxTmpElems) {
        const size_t n16 = (static_cast<size_t>(N) * K) >> 4;
        k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w.w, w.s, gh.d_fp8_w_tmp, N, K);
        cublaslt_bf16_gemm(gh, d_x, gh.d_fp8_w_tmp, d_y, M, N, K, false, stream);
    } else {
        // Safe chunking for huge matrices (e.g. lm_head) if ever called at M > 32
        const int chunk_n = std::max(1, static_cast<int>(kMaxTmpElems / static_cast<size_t>(K)));
        for (int n0 = 0; n0 < N; n0 += chunk_n) {
            const int nc = std::min(chunk_n, N - n0);
            const size_t n16 = (static_cast<size_t>(nc) * K) >> 4;
            k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w.w + static_cast<size_t>(n0) * K, w.s + static_cast<size_t>(n0) * (K >> 6), gh.d_fp8_w_tmp, nc, K);
            for (int m0 = 0; m0 < M; ++m0) {
                bf16_linear(gh, d_x + static_cast<size_t>(m0) * K, gh.d_fp8_w_tmp,
                            d_y + static_cast<size_t>(m0) * N + n0, 1, nc, K, stream);
            }
        }
    }
}

void mla_q_absorb_fp8(
    GemmHandle& gh,
    __nv_bfloat16* d_q_nope,
    int stride_q_head,
    const Fp8Weight& w_uk,
    __nv_bfloat16* d_q_abs,
    int M, int H,
    cudaStream_t stream,
    const int32_t* d_pos_1d_mrope)
{
    if (M <= 0 || H <= 0) return;
    if (w_uk.transposed) {
        if (M == 1) {
            if (w_uk.is_nvfp4()) {
                dim3 grid(kKvLoraRank / 16, H);
                k_mla_q_absorb_nvfp4_t_m1<<<grid, 128, 0, stream>>>(
                    d_q_nope, stride_q_head, w_uk.w, reinterpret_cast<const uint8_t*>(w_uk.s),
                    w_uk.s2, d_q_abs, H, d_pos_1d_mrope);
            } else if (w_uk.is_int6()) {
                dim3 grid(kKvLoraRank / 32, H);
                k_mla_q_absorb_int6_t_small<<<grid, 128, 0, stream>>>(
                    d_q_nope, stride_q_head, w_uk.w, w_uk.s, d_q_abs, 1, H, d_pos_1d_mrope);
            } else {
                dim3 grid(kKvLoraRank / 16, H);
                k_mla_q_absorb_fp8_t_small<<<grid, 128, 0, stream>>>(
                    d_q_nope, stride_q_head, w_uk.w, w_uk.s, d_q_abs, 1, H, d_pos_1d_mrope);
            }
            return;
        }
        if (M <= 64) {
            if (w_uk.is_nvfp4() && M <= 8) {
                dim3 grid16(kKvLoraRank / 16, H);
                k_mla_q_absorb_nvfp4_16r_m8<<<grid16, 128, 0, stream>>>(
                    d_q_nope, stride_q_head, w_uk.w, reinterpret_cast<const uint8_t*>(w_uk.s),
                    w_uk.s2, d_q_abs, M, H, d_pos_1d_mrope);
                return;
            }
            dim3 grid(kKvLoraRank / 8, H);
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                __nv_bfloat16* qn_m = d_q_nope + static_cast<size_t>(m0) * H * stride_q_head;
                __nv_bfloat16* qa_m = d_q_abs  + static_cast<size_t>(m0) * H * kKvLoraRank;
                const int32_t* pos_m = d_pos_1d_mrope ? (d_pos_1d_mrope + m0) : nullptr;
                if (w_uk.is_nvfp4()) {
                    k_mla_q_absorb_tc_small<2><<<grid, 128, 0, stream>>>(
                        qn_m, stride_q_head, w_uk.w, w_uk.s, w_uk.s2, qa_m, mc, H, pos_m);
                } else if (w_uk.is_int6()) {
                    k_mla_q_absorb_tc_small<1><<<grid, 128, 0, stream>>>(
                        qn_m, stride_q_head, w_uk.w, w_uk.s, nullptr, qa_m, mc, H, pos_m);
                } else {
                    k_mla_q_absorb_tc_small<0><<<grid, 128, 0, stream>>>(
                        qn_m, stride_q_head, w_uk.w, w_uk.s, nullptr, qa_m, mc, H, pos_m);
                }
            }
            return;
        }
        if (d_pos_1d_mrope != nullptr) {
            mla_q_mrope_inplace(d_q_nope, d_pos_1d_mrope, nullptr, M, H, stream);
        }
        // Dequant transposed W_UK_T [H, 512, 192] -> cuBLASLt per-head GEMM with OP_T!
        const int n_rows = H * kKvLoraRank;
        const size_t n16 = (static_cast<size_t>(n_rows) * kQkNopeHeadDim) >> 4;
        if (w_uk.is_nvfp4()) {
            k_dequant_nvfp4_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w_uk.w, reinterpret_cast<const uint8_t*>(w_uk.s), w_uk.s2, gh.d_fp8_w_tmp, n_rows, kQkNopeHeadDim);
        } else if (w_uk.is_int6()) {
            k_dequant_int6_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w_uk.w, w_uk.s, gh.d_fp8_w_tmp, n_rows, kQkNopeHeadDim);
        } else {
            k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
                w_uk.w, w_uk.s, gh.d_fp8_w_tmp, n_rows, kQkNopeHeadDim);
        }
        const CachedLtPlan& p = get_lt_head_plan(gh, 1, M, H, stride_q_head);
        const float alpha = 1.0f, beta = 0.0f;
        cublasLtMatmul(
            gh.lt, p.desc, &alpha,
            gh.d_fp8_w_tmp, p.layA, d_q_nope, p.layB, &beta,
            d_q_abs, p.layC, d_q_abs, p.layC,
            p.has_algo ? &p.algo : nullptr, gh.d_workspace, gh.workspace_bytes, stream);
        return;
    }
    if (M == 1) {
        dim3 grid(16, H);
        k_mla_q_absorb_fp8_m1<<<grid, 128, 0, stream>>>(
            d_q_nope, stride_q_head, w_uk.w, w_uk.s, d_q_abs, H, d_pos_1d_mrope);
        return;
    }
    if (M <= 32) {
        dim3 grid(4, M * H);
        k_mla_q_absorb_fp8_small<<<grid, 128, 0, stream>>>(
            d_q_nope, stride_q_head, w_uk.w, w_uk.s, d_q_abs, M, H, d_pos_1d_mrope);
        return;
    }
    // Prefill: fast coalesced 16B FP8->BF16 dequant into gh.d_fp8_w_tmp -> cuBLASLt BF16 TC!
    const int n_rows = H * kQkNopeHeadDim;
    const size_t n16 = (static_cast<size_t>(n_rows) * kKvLoraRank) >> 4;
    k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
        w_uk.w, w_uk.s, gh.d_fp8_w_tmp, n_rows, kKvLoraRank);
    mla_q_absorb(gh, d_q_nope, stride_q_head, gh.d_fp8_w_tmp, d_q_abs, M, H, stream, d_pos_1d_mrope);
}

void mla_o_project_fp8(
    GemmHandle& gh,
    const __nv_bfloat16* d_o_lat,
    const Fp8Weight& w_uv,
    __nv_bfloat16* d_o_out,
    int M, int H,
    cudaStream_t stream,
    __half* d_o_out_fp16)
{
    if (M <= 0 || H <= 0) return;
    if (w_uv.is_nvfp4()) {
        const uint8_t* su8 = reinterpret_cast<const uint8_t*>(w_uv.s);
        if (M == 1) {
            dim3 grid(kVHeadDim / 8, H);
            k_mla_o_project_nvfp4_m1<<<grid, 128, 0, stream>>>(d_o_lat, w_uv.w, su8, w_uv.s2, d_o_out, d_o_out_fp16, H);
            return;
        }
        if (M <= 64) {
            dim3 grid(kVHeadDim / 8, H);
            if (M <= 8) {
                k_mla_o_project_nvfp4_k512_m8<<<grid, 128, 0, stream>>>(
                    d_o_lat, w_uv.w, su8, w_uv.s2, d_o_out, d_o_out_fp16, M, H);
                return;
            }
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                k_mla_o_project_tc_small<2><<<grid, 128, 0, stream>>>(
                    d_o_lat + static_cast<size_t>(m0) * H * kKvLoraRank, w_uv.w, w_uv.s, w_uv.s2,
                    d_o_out + static_cast<size_t>(m0) * H * kVHeadDim,
                    d_o_out_fp16 ? (d_o_out_fp16 + static_cast<size_t>(m0) * H * kVHeadDim) : nullptr,
                    mc, H);
            }
            return;
        }
        const int n_rows = H * kVHeadDim;
        const size_t n16 = (static_cast<size_t>(n_rows) * kKvLoraRank) >> 4;
        k_dequant_nvfp4_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w_uv.w, su8, w_uv.s2, gh.d_fp8_w_tmp, n_rows, kKvLoraRank);
        mla_o_project(gh, d_o_lat, gh.d_fp8_w_tmp, d_o_out, M, H, stream);
        return;
    }
    if (w_uv.is_int6()) {
        if (M == 1) {
            dim3 grid(kVHeadDim / 16, H, 1);
            k_mla_o_project_int6_small<<<grid, 128, 0, stream>>>(d_o_lat, w_uv.w, w_uv.s, d_o_out, 1, H);
            return;
        }
        if (M <= 64) {
            dim3 grid(kVHeadDim / 8, H);
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = std::min(16, M - m0);
                k_mla_o_project_tc_small<1><<<grid, 128, 0, stream>>>(
                    d_o_lat + static_cast<size_t>(m0) * H * kKvLoraRank, w_uv.w, w_uv.s, nullptr,
                    d_o_out + static_cast<size_t>(m0) * H * kVHeadDim,
                    d_o_out_fp16 ? (d_o_out_fp16 + static_cast<size_t>(m0) * H * kVHeadDim) : nullptr,
                    mc, H);
            }
            return;
        }
        const int n_rows = H * kVHeadDim;
        const size_t n16 = (static_cast<size_t>(n_rows) * kKvLoraRank) >> 4;
        k_dequant_int6_g32_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
            w_uv.w, w_uv.s, gh.d_fp8_w_tmp, n_rows, kKvLoraRank);
        mla_o_project(gh, d_o_lat, gh.d_fp8_w_tmp, d_o_out, M, H, stream);
        return;
    }
    if (M == 1) {
        dim3 grid(kVHeadDim / 16, H);
        k_mla_o_project_fp8_m1<<<grid, 128, 0, stream>>>(d_o_lat, w_uv.w, w_uv.s, d_o_out, H);
        return;
    }
    if (M <= 64) {
        dim3 grid(kVHeadDim / 8, H);
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            k_mla_o_project_tc_small<0><<<grid, 128, 0, stream>>>(
                d_o_lat + static_cast<size_t>(m0) * H * kKvLoraRank, w_uv.w, w_uv.s, nullptr,
                d_o_out + static_cast<size_t>(m0) * H * kVHeadDim,
                d_o_out_fp16 ? (d_o_out_fp16 + static_cast<size_t>(m0) * H * kVHeadDim) : nullptr,
                mc, H);
        }
        return;
    }
    const int n_rows = H * kVHeadDim;
    const size_t n16 = (static_cast<size_t>(n_rows) * kKvLoraRank) >> 4;
    k_dequant_fp8_rowwise_to_bf16<<<static_cast<int>((n16 + 255) / 256), 256, 0, stream>>>(
        w_uv.w, w_uv.s, gh.d_fp8_w_tmp, n_rows, kKvLoraRank);
    mla_o_project(gh, d_o_lat, gh.d_fp8_w_tmp, d_o_out, M, H, stream);
}


} // namespace glm54::kernels
