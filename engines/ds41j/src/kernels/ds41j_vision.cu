// ============================================================================
// ds41j_vision.cu — Native DeepSeek-V4.1-Flash-1214 Vision Encoder (VL)
//
// Exact 32-layer 2D-RoPE ViT + 3x3 channel-first unfold Aligner + delimiters:
//  - Works seamlessly on affine6-quantized ViT/Aligner weights (dequantizes
//    each layer into a small reusable scratch buffer ONLY when an image arrives,
//    consuming ZERO persistent VRAM during text-only serving!).
//  - Integrates cleanly with `row_image_mask` (Engram gated off + router bias_vl
//    selected on image tokens) -> ZERO clash with DSpark or Prefix Caching!
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ds41j::vision {
namespace {

__global__ void __launch_bounds__(256, 4) k_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Split QKV [N, 3*1024] -> Q, K, V [N, 16, 64] + apply exact 2D axial RoPE on Q and K!
// Pairs are (d, d + 32) in each 64-dim head: pairs 0..15 rotate by row (r = p / n_w), pairs 16..31 by
// col (c = p % n_w), matching apply_rotary in DeepSeek-V4.1 vision.py.
__global__ void __launch_bounds__(256, 4) k_vit_split_qkv_rope2d(
    const __nv_bfloat16* __restrict__ qkv,       // [N, 3072]
    __nv_bfloat16* __restrict__ q_out,           // [N, 16, 64]
    __nv_bfloat16* __restrict__ k_out,           // [N, 16, 64]
    __nv_bfloat16* __restrict__ v_out,           // [N, 16, 64]
    int N, int n_w
) {
    const int p = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x; // 0..1023
    if (p >= N || idx >= 1024) return;
    const int h = idx >> 6;                      // 0..15
    const int d = idx & 63;                      // 0..63
    const __nv_bfloat16* row = qkv + static_cast<size_t>(p) * 3072;
    v_out[static_cast<size_t>(p) * 1024 + idx] = row[2048 + idx];

    const int r_pos = p / n_w;
    const int c_pos = p - r_pos * n_w;
    const bool is_col = (d & 16) != 0;
    const int pair_i = d & 15;                   // 0..15
    const bool is_hi = (d >= 32);
    const float pos = static_cast<float>(is_col ? c_pos : r_pos);
    const float inv_freq = 1.0f / powf(kVisionRopeTheta, static_cast<float>(pair_i * 2) / 32.0f);
    const float ang = pos * inv_freq;
    const float cs = cosf(ang), sn = sinf(ang);

    const int d_lo = d & 31;
    const int d_hi = d_lo + 32;
    auto rot = [&](const __nv_bfloat16* base, __nv_bfloat16* dst) {
        float x0 = __bfloat162float(base[h * 64 + d_lo]);
        float x1 = __bfloat162float(base[h * 64 + d_hi]);
        float outv = is_hi ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
        dst[static_cast<size_t>(p) * 1024 + idx] = __float2bfloat16(outv);
    };
    rot(row + 0,    q_out);
    rot(row + 1024, k_out);
}

// Bidirectional full SDPA for ViT: Q, K, V [N, 16, 64] -> O [N, 16, 64]
// 1 warp (32 lanes x 2 dims/lane = 64) per (query p, head h)
__global__ void __launch_bounds__(256, 4) k_vit_bidir_sdpa(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    int N
) {
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wg >= N * 16) return;
    const int p = wg >> 4;
    const int h = wg & 15;
    const float scale = 1.0f / sqrtf(64.0f);

    const __nv_bfloat16* qp = q + (static_cast<size_t>(p) * 16 + h) * 64 + lane * 2;
    const float q0 = __bfloat162float(qp[0]);
    const float q1 = __bfloat162float(qp[1]);
    float max_l = -1e30f, sum_e = 0.0f, a0 = 0.0f, a1 = 0.0f;

    for (int kp = 0; kp < N; ++kp) {
        const __nv_bfloat16* kptr = k + (static_cast<size_t>(kp) * 16 + h) * 64 + lane * 2;
        const __nv_bfloat16* vptr = v + (static_cast<size_t>(kp) * 16 + h) * 64 + lane * 2;
        float dot = q0 * __bfloat162float(kptr[0]) + q1 * __bfloat162float(kptr[1]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float sc = dot * scale;
        float nm = fmaxf(max_l, sc);
        float al = expf(max_l - nm);
        float w  = expf(sc - nm);
        sum_e = sum_e * al + w;
        a0 = fmaf(w, __bfloat162float(vptr[0]), a0 * al);
        a1 = fmaf(w, __bfloat162float(vptr[1]), a1 * al);
        max_l = nm;
    }
    const float inv = 1.0f / sum_e;
    __nv_bfloat16* op = o + (static_cast<size_t>(p) * 16 + h) * 64 + lane * 2;
    op[0] = __float2bfloat16(a0 * inv);
    op[1] = __float2bfloat16(a1 * inv);
}

__global__ void __launch_bounds__(256, 4) k_vit_swiglu_chunked(
    const __nv_bfloat16* __restrict__ w1_out,    // [N, 2*2816] (chunked [gate, up])
    __nv_bfloat16* __restrict__ act_out,         // [N, 2816]
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * kVisionInter) return;
    const int p = idx / kVisionInter;
    const int c = idx - p * kVisionInter;
    const float g = __bfloat162float(w1_out[static_cast<size_t>(p) * (2 * kVisionInter) + c]);
    const float u = __bfloat162float(w1_out[static_cast<size_t>(p) * (2 * kVisionInter) + kVisionInter + c]);
    act_out[idx] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void __launch_bounds__(256, 4) k_add_inplace_bf16(__nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void __launch_bounds__(256, 4) k_gelu_erf_inplace(__nv_bfloat16* x, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// Channel-first 3x3 unfold: [n_h, n_w, 1024] -> [n_llm_h * n_llm_w, 1024 * 3 * 3] (inner order (c, dr, dc))
__global__ void __launch_bounds__(256, 4) k_aligner_unfold_3x3(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int n_h, int n_w, int n_llm_h, int n_llm_w
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(n_llm_h * n_llm_w) * kVisionAlignerIn;
    if (idx >= tot) return;
    const int tok = static_cast<int>(idx / kVisionAlignerIn);
    const int feat = static_cast<int>(idx - static_cast<size_t>(tok) * kVisionAlignerIn);
    const int lr = tok / n_llm_w;
    const int lc = tok - lr * n_llm_w;
    const int c  = feat / 9;
    const int rem = feat - c * 9;
    const int dr = rem / 3;
    const int dc = rem - dr * 3;
    const int rr = lr * 3 + dr;
    const int cc = lc * 3 + dc;
    out[idx] = (rr < n_h && cc < n_w)
        ? x[(static_cast<size_t>(rr) * n_w + cc) * kVisionHidden + c]
        : __float2bfloat16(0.0f);
}

// Assemble final span [image_start] + ([img]*w + [image_newline])*h + [image_end]
__global__ void __launch_bounds__(256, 4) k_assemble_vision_span(
    const __nv_bfloat16* __restrict__ aligned,   // [n_llm_h * n_llm_w, 5120]
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_newline,
    const __nv_bfloat16* __restrict__ img_end,
    __nv_bfloat16* __restrict__ out_span,        // [span_len, 5120]
    int n_llm_h, int n_llm_w, int span_len
) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= span_len || d >= kHiddenSize) return;
    __nv_bfloat16 v;
    if (r == 0) {
        v = img_start[d];
    } else if (r == span_len - 1) {
        v = img_end[d];
    } else {
        int inner = r - 1;
        int stride = n_llm_w + 1;
        int row = inner / stride;
        int col = inner - row * stride;
        if (col == n_llm_w) v = img_newline[d];
        else v = aligned[(static_cast<size_t>(row) * n_llm_w + col) * kHiddenSize + d];
    }
    out_span[static_cast<size_t>(r) * kHiddenSize + d] = v;
}

} // namespace

// Encode one image from normalized [-1,1] patches_f32 [n_vit_h * n_vit_w * 588] into
// `d_out_span [span_len, 5120]` BF16 on GPU. Allocates & frees temporary scratch cleanly.
bool encode_image_1214(
    const VisionWeights& vw,
    cublasLtHandle_t lt,
    const float* h_patches_f32,
    int n_vit_h, int n_vit_w,
    __nv_bfloat16* d_out_span,
    cudaStream_t s
) {
    if (!vw.valid || n_vit_h <= 0 || n_vit_w <= 0) return false;
    const int N = n_vit_h * n_vit_w;
    const int n_llm_h = (n_vit_h + 2) / 3;
    const int n_llm_w = (n_vit_w + 2) / 3;
    const int n_llm = n_llm_h * n_llm_w;
    const int span_len = n_llm_h * (n_llm_w + 1) + 2;

    // Temporary scratch (freed right after encoding -> 0 B persistent overhead!)
    float* d_p_f32 = nullptr;
    __nv_bfloat16 *d_p_bf = nullptr, *d_x = nullptr, *d_nx = nullptr;
    __nv_bfloat16 *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr;
    __nv_bfloat16 *d_mlp = nullptr, *d_act = nullptr, *d_unfold = nullptr, *d_al1 = nullptr, *d_al2 = nullptr;
    // Reusable dequantized weight scratch (largest weight is aligner.w1 [5120, 9216] = 94 MB)
    __nv_bfloat16* d_wtmp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_p_f32, static_cast<size_t>(N) * kVisionPatchDim * 4));
    CUDA_CHECK(cudaMalloc(&d_p_bf,  static_cast<size_t>(N) * kVisionPatchDim * 2));
    CUDA_CHECK(cudaMalloc(&d_x,     static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_nx,    static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv,   static_cast<size_t>(N) * 3 * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_q,     static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_k,     static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_v,     static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_ao,    static_cast<size_t>(N) * kVisionHidden * 2));
    CUDA_CHECK(cudaMalloc(&d_mlp,   static_cast<size_t>(N) * 2 * kVisionInter * 2));
    CUDA_CHECK(cudaMalloc(&d_act,   static_cast<size_t>(N) * kVisionInter * 2));
    CUDA_CHECK(cudaMalloc(&d_unfold, static_cast<size_t>(n_llm) * kVisionAlignerIn * 2));
    CUDA_CHECK(cudaMalloc(&d_al1,    static_cast<size_t>(n_llm) * kHiddenSize * 2));
    CUDA_CHECK(cudaMalloc(&d_al2,    static_cast<size_t>(n_llm) * kHiddenSize * 2));
    CUDA_CHECK(cudaMalloc(&d_wtmp,   static_cast<size_t>(kHiddenSize) * kVisionAlignerIn * 2));

    CUDA_CHECK(cudaMemcpyAsync(d_p_f32, h_patches_f32, static_cast<size_t>(N) * kVisionPatchDim * 4, cudaMemcpyHostToDevice, s));
    {
        size_t tot = static_cast<size_t>(N) * kVisionPatchDim;
        k_f32_to_bf16<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(d_p_f32, d_p_bf, tot);
    }

    // 1. Patch embed
    kernels::bf16_linear(lt, d_p_bf, static_cast<const __nv_bfloat16*>(vw.patch_w), d_x,
                         N, kVisionHidden, kVisionPatchDim, s,
                         static_cast<const __nv_bfloat16*>(vw.patch_bias));

    auto run_aff_linear = [&](const __nv_bfloat16* x_in, const AffineLinear& w, __nv_bfloat16* y_out, int rows) {
        if (w.bits == 16 && w.bf16_weight != nullptr) {
            kernels::bf16_linear(lt, x_in, static_cast<const __nv_bfloat16*>(w.bf16_weight), y_out, rows, w.N, w.K, s,
                                 static_cast<const __nv_bfloat16*>(w.add_bias));
            return;
        }
        kernels::affine_dequant_to_bf16(w, d_wtmp, s);
        kernels::bf16_linear(lt, x_in, d_wtmp, y_out, rows, w.N, w.K, s,
                             static_cast<const __nv_bfloat16*>(w.add_bias));
    };

    // 2. 32 ViT blocks
    const size_t x_elems = static_cast<size_t>(N) * kVisionHidden;
    for (int b = 0; b < kVisionLayers; ++b) {
        const auto& blk = vw.blocks[b];
        kernels::rms_norm_bf16(d_x, static_cast<const __nv_bfloat16*>(blk.norm1), d_nx, N, kVisionHidden, kVisionEps, s);
        run_aff_linear(d_nx, blk.wqkv, d_qkv, N);
        dim3 rg((1024 + 255) / 256, N, 1);
        k_vit_split_qkv_rope2d<<<rg, 256, 0, s>>>(d_qkv, d_q, d_k, d_v, N, n_vit_w);
        k_vit_bidir_sdpa<<<(N * 16 + 7) / 8, 256, 0, s>>>(d_q, d_k, d_v, d_ao, N);
        run_aff_linear(d_ao, blk.wo, d_nx, N);
        k_add_inplace_bf16<<<static_cast<int>((x_elems + 255) / 256), 256, 0, s>>>(d_x, d_nx, x_elems);

        kernels::rms_norm_bf16(d_x, static_cast<const __nv_bfloat16*>(blk.norm2), d_nx, N, kVisionHidden, kVisionEps, s);
        run_aff_linear(d_nx, blk.w1, d_mlp, N);
        k_vit_swiglu_chunked<<<static_cast<int>((static_cast<size_t>(N) * kVisionInter + 255) / 256), 256, 0, s>>>(d_mlp, d_act, N);
        run_aff_linear(d_act, blk.w2, d_nx, N);
        k_add_inplace_bf16<<<static_cast<int>((x_elems + 255) / 256), 256, 0, s>>>(d_x, d_nx, x_elems);
    }

    // 3. Vision final norm + 3x3 channel-first unfold + Aligner (w1 -> erf GELU -> w2)
    kernels::rms_norm_bf16(d_x, static_cast<const __nv_bfloat16*>(vw.norm), d_nx, N, kVisionHidden, kVisionEps, s);
    {
        size_t tot = static_cast<size_t>(n_llm) * kVisionAlignerIn;
        k_aligner_unfold_3x3<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(d_nx, d_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w);
    }
    run_aff_linear(d_unfold, vw.aligner_w1, d_al1, n_llm);
    {
        size_t tot = static_cast<size_t>(n_llm) * kHiddenSize;
        k_gelu_erf_inplace<<<static_cast<int>((tot + 255) / 256), 256, 0, s>>>(d_al1, tot);
    }
    run_aff_linear(d_al1, vw.aligner_w2, d_al2, n_llm);

    // 4. Assemble span with image_start / image_newline / image_end delimiters
    dim3 ag((kHiddenSize + 255) / 256, span_len, 1);
    k_assemble_vision_span<<<ag, 256, 0, s>>>(
        d_al2,
        static_cast<const __nv_bfloat16*>(vw.image_start),
        static_cast<const __nv_bfloat16*>(vw.image_newline),
        static_cast<const __nv_bfloat16*>(vw.image_end),
        d_out_span, n_llm_h, n_llm_w, span_len);

    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(d_wtmp); cudaFree(d_al2); cudaFree(d_al1); cudaFree(d_unfold);
    cudaFree(d_act); cudaFree(d_mlp); cudaFree(d_ao); cudaFree(d_v); cudaFree(d_k); cudaFree(d_q);
    cudaFree(d_qkv); cudaFree(d_nx); cudaFree(d_x); cudaFree(d_p_bf); cudaFree(d_p_f32);
    return true;
}

} // namespace ds41j::vision
