// ============================================================================
// glm54_bf16_gemm.cu — Fast Blackwell BF16 GEMV/GEMM, Batched Absorbed MLA
//                      Projections, RMSNorm, SwiGLU, Embedding & Argmax
//
// Zero register spills on sm_121a; 100% CUDA-Graph safe!
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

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
    return true;
}

void GemmHandle::destroy() {
    if (d_workspace) { cudaFree(d_workspace); d_workspace = nullptr; workspace_bytes = 0; }
    if (lt)          { cublasLtDestroy(lt);   lt = nullptr; }
}

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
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
    const __nv_bfloat16* __restrict__ q_full, // [M, H, stride_q]
    int stride_q,
    const __nv_bfloat16* __restrict__ w_uk,   // [H, 192, 512]
    __nv_bfloat16* __restrict__ q_abs,        // [M, H, 512]
    int M, int H)
{
    const int d_tile = blockIdx.x; // 0..3 (each tile = 128 dims!)
    const int mh     = blockIdx.y;
    const int m      = mh / H;
    const int h      = mh % H;
    if (m >= M) return;

    __shared__ float s_q[kQkNopeHeadDim]; // 192 floats = 768 B
    const __nv_bfloat16* qptr = q_full + (static_cast<size_t>(m) * H + h) * stride_q;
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
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(W);
    for (int i = threadIdx.x; i < D2; i += 256) {
        float2 sf = __bfloat1622float2(h2[i]);
        float2 wf = __bfloat1622float2(__ldg(w2 + i));
        float rx = __bfloat162float(__float2bfloat16(sf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(sf.y * inv));
        y2[i] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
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

static void cublaslt_bf16_gemm(
    GemmHandle& gh,
    const __nv_bfloat16* d_x, // [M, K] row-major
    const __nv_bfloat16* d_w, // [N, K] row-major
    __nv_bfloat16* d_y,       // [M, N] row-major
    int M, int N, int K,
    bool accumulate,
    cudaStream_t stream)
{
    // Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <==>  Col-major Y^T[N,M] = W^T[N,K]^T @ X^T[K,M]
    // Specifically in col-major: A = W (stored col-major as [K, N], OP_T -> [N, K]), B = X (col-major [K, M], OP_N -> [K, M]), C = Y (col-major [N, M]).
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, desc, layA, layB, layC, layC, pref, 1, &heur, &returned);

    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        gh.lt, desc, &alpha,
        d_w, layA, d_x, layB, &beta,
        d_y, layC, d_y, layC,
        returned > 0 ? &heur.algo : nullptr,
        gh.d_workspace, gh.workspace_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm54: cublasLtMatmul failed (st=%d, M=%d, N=%d, K=%d)\n", (int)st, M, N, K);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
}

} // namespace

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
    if (M <= 7 && (K & 7) == 0) {
        const int blocks = (N + 3) / 4;
        switch (M) {
            case 1: k_bf16_gemv_small_m<1><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            case 2: k_bf16_gemv_small_m<2><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            case 3: k_bf16_gemv_small_m<3><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            case 4: k_bf16_gemv_small_m<4><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            case 5: k_bf16_gemv_small_m<5><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            case 6: k_bf16_gemv_small_m<6><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
            default: k_bf16_gemv_small_m<8><<<blocks, 128, 0, stream>>>(d_x, d_w, d_bias, d_y, M, N, K, accumulate); break;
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
    const __nv_bfloat16* d_q_nope,
    int stride_q_head,
    const __nv_bfloat16* d_w_uk,
    __nv_bfloat16* d_q_abs,
    int M, int H,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    if (M <= 32) {
        dim3 grid(4, M * H);
        k_mla_q_absorb_small<<<grid, 64, 0, stream>>>(d_q_nope, stride_q_head, d_w_uk, d_q_abs, M, H);
        return;
    }
    // Prefill per-head GEMM via cuBLASLt (16 heads on TP=4 -> zero overlapping batch-stride bugs, full BF16 TC!)
    // Row-major: C_h[M, 512] = A_h[M, 192] @ W_UK_h[192, 512]
    // Col-major: C_h^T[512, M] (ld = H*512) = W_UK_h^T[512, 192] (OP_N, ld=512) @ A_h^T[192, M] (OP_N, ld=H*stride_q_head)
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, kKvLoraRank, kQkNopeHeadDim, kKvLoraRank);
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, kQkNopeHeadDim, M, static_cast<int64_t>(H) * stride_q_head);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, kKvLoraRank, M, static_cast<int64_t>(H) * kKvLoraRank);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, desc, layB, layA, layC, layC, pref, 1, &heur, &returned);
    const float alpha = 1.0f, beta = 0.0f;
    for (int h = 0; h < H; ++h) {
        cublasStatus_t st = cublasLtMatmul(
            gh.lt, desc, &alpha,
            d_w_uk + static_cast<size_t>(h) * kQkNopeHeadDim * kKvLoraRank, layB,
            d_q_nope + static_cast<size_t>(h) * stride_q_head, layA,
            &beta,
            d_q_abs + static_cast<size_t>(h) * kKvLoraRank, layC,
            d_q_abs + static_cast<size_t>(h) * kKvLoraRank, layC,
            returned > 0 ? &heur.algo : nullptr, gh.d_workspace, gh.workspace_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "glm54: mla_q_absorb cublasLtMatmul failed (st=%d, M=%d, h=%d)\n", (int)st, M, h);
            break;
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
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
    // Per-head BF16 Tensor Core GEMM via cuBLASLt (avoids cuBLASLt overlapping batch-stride bug!):
    // Row-major: C_h[M, 256] = A_h[M, 512] @ B_h[256, 512]^T
    // Col-major: C_h^T[256, M] (ld=H*256) = B_cm[512, 256]^T (OP_T, ld=512) @ A_cm[512, M] (OP_N, ld=H*512)
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, kKvLoraRank, kVHeadDim, kKvLoraRank);
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, kKvLoraRank, M, static_cast<int64_t>(H) * kKvLoraRank);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, kVHeadDim, M, static_cast<int64_t>(H) * kVHeadDim);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &gh.workspace_bytes, sizeof(gh.workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(gh.lt, desc, layB, layA, layC, layC, pref, 1, &heur, &returned);
    const float alpha = 1.0f, beta = 0.0f;
    for (int h = 0; h < H; ++h) {
        cublasStatus_t st = cublasLtMatmul(
            gh.lt, desc, &alpha,
            d_w_uv + static_cast<size_t>(h) * kVHeadDim * kKvLoraRank, layB,
            d_o_lat + static_cast<size_t>(h) * kKvLoraRank, layA,
            &beta,
            d_o_out + static_cast<size_t>(h) * kVHeadDim, layC,
            d_o_out + static_cast<size_t>(h) * kVHeadDim, layC,
            returned > 0 ? &heur.algo : nullptr, gh.d_workspace, gh.workspace_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "glm54: mla_o_project cublasLtMatmul failed (st=%d, M=%d, h=%d)\n", (int)st, M, h);
            break;
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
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

} // namespace glm54::kernels
