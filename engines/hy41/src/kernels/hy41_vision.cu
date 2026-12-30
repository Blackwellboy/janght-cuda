// ============================================================================
// hy41_vision.cu — Clean-Room Blackwell Vision Tower for Hy4.1-flash (Rank 0)
//
// Exact architecture (vision_config of Hy4.1-Flash-Cyber-NVFP4):
//   - PatchEmbed: Conv2d(3, 1152, k=16, s=16) + bias + bilinear-interp pos_emb[1..16384]
//   - 27x ViT Blocks (hidden=1152, 16 heads x dim=72, inter=4304, eps=1e-5):
//       LayerNorm -> Q/K/V + bias -> Full Bidirectional SDPA -> O + bias + res
//       LayerNorm -> FC1(4304) + bias -> exact GELU -> FC2(1152) + bias + res
//   - PatchMerger (perceive, projector_type="rmsnorm_mlp_adapter"):
//       RMSNorm(1152, 1e-5) -> 2x2 stride-2 Conv2d(1152->4608) + bias -> exact GELU ->
//       1x1 Conv2d(4608->3072) + bias -> append learned image_newline[3072] per row!
//
// All kernels are 0-spill, 0 odd-UR LDGSTS on Blackwell sm_121a & sm_120a.
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_vision.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace hy41::vision {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        p += r; off += static_cast<uint64_t>(r); n -= static_cast<size_t>(r);
    }
    return true;
}

// Add patch_emb bias + PyTorch-exact bilinearly interpolated position_embedding[1..16384]
// Grid: (grid_h * grid_w), 256 threads
__global__ __launch_bounds__(256)
void k_vis_pos_interp_add(
    __nv_bfloat16*       __restrict__ hidden,  // [gh * gw, 1152] (in/out)
    const __nv_bfloat16* __restrict__ patch_b, // [1152]
    const __nv_bfloat16* __restrict__ pos_emb, // [16385, 1152] (skip row 0!)
    int gh, int gw)
{
    const int p = blockIdx.x;
    const int total = gh * gw;
    if (p >= total) return;
    const int r = p / gw;
    const int c = p - r * gw;

    // Exact PyTorch F.interpolate(scale_factor=((gh+0.1)/128, (gw+0.1)/128), mode='bilinear', align_corners=False)
    const float sy = static_cast<float>(kVisPosEdge) / (static_cast<float>(gh) + 0.1f);
    const float sx = static_cast<float>(kVisPosEdge) / (static_cast<float>(gw) + 0.1f);
    float fy = (static_cast<float>(r) + 0.5f) * sy - 0.5f;
    float fx = (static_cast<float>(c) + 0.5f) * sx - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(kVisPosEdge - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(kVisPosEdge - 1));

    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = min(y0 + 1, kVisPosEdge - 1);
    const int x1 = min(x0 + 1, kVisPosEdge - 1);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const __nv_bfloat16* p00 = pos_emb + static_cast<size_t>(1 + y0 * kVisPosEdge + x0) * kVisHidden;
    const __nv_bfloat16* p01 = pos_emb + static_cast<size_t>(1 + y0 * kVisPosEdge + x1) * kVisHidden;
    const __nv_bfloat16* p10 = pos_emb + static_cast<size_t>(1 + y1 * kVisPosEdge + x0) * kVisHidden;
    const __nv_bfloat16* p11 = pos_emb + static_cast<size_t>(1 + y1 * kVisPosEdge + x1) * kVisHidden;
    __nv_bfloat16* dst = hidden + static_cast<size_t>(p) * kVisHidden;

    for (int d = threadIdx.x; d < kVisHidden; d += 256) {
        const float interp =
            w00 * __bfloat162float(__ldg(&p00[d])) +
            w01 * __bfloat162float(__ldg(&p01[d])) +
            w10 * __bfloat162float(__ldg(&p10[d])) +
            w11 * __bfloat162float(__ldg(&p11[d]));
        const float h = __bfloat162float(dst[d]) + __bfloat162float(__ldg(&patch_b[d]));
        // Match PyTorch: patches.dtype addition after pos_embeds.to(bf16)
        dst[d] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(h)) +
                                     __bfloat162float(__float2bfloat16_rn(interp)));
    }
}

// Exact FP32 LayerNorm on [N, 1152] with affine weight + bias
__global__ __launch_bounds__(256)
void k_vis_layernorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ out,
    int N)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_mean[8];
    __shared__ float sm_var[8];
    __shared__ float sh_mean;
    __shared__ float sh_inv;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * kVisHidden;
    __nv_bfloat16*       yr = out + static_cast<size_t>(row) * kVisHidden;

    float s = 0.0f;
    for (int d = tid; d < kVisHidden; d += 256) s += __bfloat162float(xr[d]);
    s = warp_sum(s);
    if (lane == 0) sm_mean[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_mean[i];
        sh_mean = tot * (1.0f / static_cast<float>(kVisHidden));
    }
    __syncthreads();

    const float mean = sh_mean;
    float vs = 0.0f;
    for (int d = tid; d < kVisHidden; d += 256) {
        const float df = __bfloat162float(xr[d]) - mean;
        vs = fmaf(df, df, vs);
    }
    vs = warp_sum(vs);
    if (lane == 0) sm_var[warp] = vs;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_var[i];
        sh_inv = rsqrtf(tot * (1.0f / static_cast<float>(kVisHidden)) + kVisEps);
    }
    __syncthreads();

    const float inv = sh_inv;
    for (int d = tid; d < kVisHidden; d += 256) {
        const float xn = (__bfloat162float(xr[d]) - mean) * inv;
        const float y  = fmaf(xn, __bfloat162float(__ldg(&w[d])), __bfloat162float(__ldg(&b[d])));
        yr[d] = __float2bfloat16_rn(y);
    }
}

__global__ __launch_bounds__(256)
void k_vis_add_bias_inplace(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int M, int N)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * N) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(__ldg(&b[col])));
}

__global__ __launch_bounds__(256)
void k_vis_bias_gelu_inplace(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int M, int N)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * N) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    const float v = __bfloat162float(y[idx]) + __bfloat162float(__ldg(&b[col]));
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    y[idx] = __float2bfloat16_rn(g);
}

__global__ __launch_bounds__(256)
void k_vis_bias_res_add(
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * N) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    const float b_out = __bfloat162float(branch[idx]) + __bfloat162float(__ldg(&bias[col]));
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + b_out);
}

// Bidirectional Multi-Head SDPA for head_dim=72, 16 heads (0 spills, ~9.5 KiB SMEM!)
// Grid: ((seg_len + 3) / 4, kVisHeads), 128 threads (4 warps = 4 query tokens/CTA)
__global__ __launch_bounds__(128, 4)
void k_vis_sdpa_h72(
    const __nv_bfloat16* __restrict__ Q, // [seg_len, 16 * 72]
    const __nv_bfloat16* __restrict__ K, // [seg_len, 16 * 72]
    const __nv_bfloat16* __restrict__ V, // [seg_len, 16 * 72]
    __nv_bfloat16*       __restrict__ O, // [seg_len, 16 * 72]
    int seg_len)
{
    constexpr int kTileN = 32;
    constexpr int kPadD  = 76; // 72 + 4 bank padding
    constexpr float kScale = 0.11785113019775793f; // 1 / sqrt(72)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q    = blockIdx.x * 4 + warp;
    const int h    = blockIdx.y;
    const int h_off = h * kVisHeadDim;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q < seg_len) {
        const __nv_bfloat16* qp = Q + static_cast<size_t>(q) * kVisHidden + h_off;
        q0 = __bfloat162float(qp[lane]);
        q1 = __bfloat162float(qp[lane + 32]);
        if (lane < 8) q2 = __bfloat162float(qp[lane + 64]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ __nv_bfloat16 sm_k[kTileN][kPadD];
    __shared__ __nv_bfloat16 sm_v[kTileN][kPadD];

    for (int k0 = 0; k0 < seg_len; k0 += kTileN) {
        const int bn = min(kTileN, seg_len - k0);
        // Cooperative load [bn, 72] of K and V into SMEM
        for (int idx = tid; idx < bn * kVisHeadDim; idx += 128) {
            const int ki = idx / kVisHeadDim;
            const int di = idx - ki * kVisHeadDim;
            const size_t g_off = static_cast<size_t>(k0 + ki) * kVisHidden + h_off + di;
            sm_k[ki][di] = __ldg(&K[g_off]);
            sm_v[ki][di] = __ldg(&V[g_off]);
        }
        __syncthreads();

        if (q < seg_len) {
            for (int ki = 0; ki < bn; ++ki) {
                float dot = q0 * __bfloat162float(sm_k[ki][lane]) +
                            q1 * __bfloat162float(sm_k[ki][lane + 32]);
                if (lane < 8) dot = fmaf(q2, __bfloat162float(sm_k[ki][lane + 64]), dot);
                dot = warp_sum(dot) * kScale;

                const float m_new = fmaxf(m_max, dot);
                const float alpha = expf(m_max - m_new);
                const float p     = expf(dot - m_new);
                l_sum = fmaf(l_sum, alpha, p);
                o0 = fmaf(o0, alpha, p * __bfloat162float(sm_v[ki][lane]));
                o1 = fmaf(o1, alpha, p * __bfloat162float(sm_v[ki][lane + 32]));
                if (lane < 8) o2 = fmaf(o2, alpha, p * __bfloat162float(sm_v[ki][lane + 64]));
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (q < seg_len) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op = O + static_cast<size_t>(q) * kVisHidden + h_off;
        op[lane]      = __float2bfloat16_rn(o0 * inv_l);
        op[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        if (lane < 8) op[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
    }
}

// Perceive stage 1: RMSNorm(1152, 1e-5) on [gh * gw, 1152]
__global__ __launch_bounds__(256)
void k_vis_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int N)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    __shared__ float sh_inv;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * kVisHidden;
    __nv_bfloat16*       yr = out + static_cast<size_t>(row) * kVisHidden;
    float sq = 0.0f;
    for (int d = tid; d < kVisHidden; d += 256) {
        const float v = __bfloat162float(xr[d]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sh_inv = rsqrtf(tot * (1.0f / static_cast<float>(kVisHidden)) + kVisEps);
    }
    __syncthreads();
    const float inv = sh_inv;
    for (int d = tid; d < kVisHidden; d += 256) {
        yr[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv * __bfloat162float(__ldg(&w[d])));
    }
}

// Perceive stage 2: Pack 2x2 patch blocks into PyTorch Conv2d(in_ch=1152, k=2, s=2) im2col layout:
// dst[mr * cw + mc, c * 4 + kh * 2 + kw] = src[(2*mr + kh) * gw + (2*mc + kw), c]
__global__ __launch_bounds__(256)
void k_vis_im2col_2x2(
    const __nv_bfloat16* __restrict__ src, // [gh * gw, 1152]
    __nv_bfloat16*       __restrict__ dst, // [(gh/2) * (gw/2), 4608]
    int gh, int gw)
{
    const int mr_mc = blockIdx.x;
    const int rows = gh >> 1;
    const int cw   = gw >> 1;
    if (mr_mc >= rows * cw) return;
    const int mr = mr_mc / cw;
    const int mc = mr_mc - mr * cw;

    const __nv_bfloat16* s00 = src + static_cast<size_t>((2 * mr + 0) * gw + (2 * mc + 0)) * kVisHidden;
    const __nv_bfloat16* s01 = src + static_cast<size_t>((2 * mr + 0) * gw + (2 * mc + 1)) * kVisHidden;
    const __nv_bfloat16* s10 = src + static_cast<size_t>((2 * mr + 1) * gw + (2 * mc + 0)) * kVisHidden;
    const __nv_bfloat16* s11 = src + static_cast<size_t>((2 * mr + 1) * gw + (2 * mc + 1)) * kVisHidden;
    __nv_bfloat16* dr = dst + static_cast<size_t>(mr_mc) * kVisPerceiveInter;

    for (int c = threadIdx.x; c < kVisHidden; c += 256) {
        dr[c * 4 + 0] = s00[c];
        dr[c * 4 + 1] = s01[c];
        dr[c * 4 + 2] = s10[c];
        dr[c * 4 + 3] = s11[c];
    }
}

// Perceive stage 3: Copy [rows, cw, 3072] + bias -> [rows, cw + 1, 3072], appending image_newline at col == cw!
__global__ __launch_bounds__(256)
void k_vis_append_newline(
    const __nv_bfloat16* __restrict__ proj2_out, // [rows * cw, 3072]
    const __nv_bfloat16* __restrict__ proj2_b,   // [3072]
    const __nv_bfloat16* __restrict__ newline_v, // [3072]
    __nv_bfloat16*       __restrict__ out,       // [rows * (cw + 1), 3072]
    int rows, int cw)
{
    const int cols = cw + 1;
    const int tok  = blockIdx.x;
    if (tok >= rows * cols) return;
    const int r = tok / cols;
    const int c = tok - r * cols;
    __nv_bfloat16* dst = out + static_cast<size_t>(tok) * kVisOutHidden;
    if (c == cw) {
        for (int d = threadIdx.x; d < kVisOutHidden; d += 256) dst[d] = __ldg(&newline_v[d]);
    } else {
        const __nv_bfloat16* src = proj2_out + static_cast<size_t>(r * cw + c) * kVisOutHidden;
        for (int d = threadIdx.x; d < kVisOutHidden; d += 256) {
            dst[d] = __float2bfloat16_rn(__bfloat162float(src[d]) + __bfloat162float(__ldg(&proj2_b[d])));
        }
    }
}

static void gemm_bf16_tn(
    cublasHandle_t cublas, cudaStream_t stream,
    const __nv_bfloat16* A, // [M, K] row-major
    const __nv_bfloat16* W, // [N, K] row-major
    __nv_bfloat16*       Y, // [M, N] row-major
    int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(cublas, stream);
    // Row-major Y[M,N] = A[M,K] @ W[N,K]^T <=> Col-major Y^T[N,M] = W^T[K,N]^T @ A^T[K,M]
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // namespace

void VisionEncoder::destroy() {
    if (d_arena_) { cudaFree(d_arena_); d_arena_ = nullptr; }
    valid_ = false;
    gpu_bytes_ = 0;
}

bool VisionEncoder::load(const std::string& path, std::string* err) {
    destroy();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Cannot open vision pack: " + path;
        return false;
    }
    PackHeader hdr{};
    if (!pread_exact(fd, &hdr, sizeof(hdr), 0) || hdr.magic != kPackMagic || hdr.num_tensors == 0 || hdr.num_tensors > kPackMaxTensors) {
        ::close(fd);
        if (err) *err = "Invalid vision.hy41 header: " + path;
        return false;
    }
    std::vector<PackTensorDesc> descs(hdr.num_tensors);
    if (!pread_exact(fd, descs.data(), descs.size() * sizeof(PackTensorDesc), sizeof(PackHeader))) {
        ::close(fd);
        if (err) *err = "Failed reading vision.hy41 tensor table";
        return false;
    }

    if (cudaMalloc(&d_arena_, hdr.payload_bytes) != cudaSuccess) {
        ::close(fd);
        if (err) *err = "cudaMalloc failed for vision.hy41";
        return false;
    }
    gpu_bytes_ = hdr.payload_bytes;

    // Stream file payload into GPU slab in 32 MiB chunks
    constexpr size_t kChunk = 32ULL << 20;
    std::vector<uint8_t> buf(std::min<size_t>(kChunk, hdr.payload_bytes));
    size_t done = 0;
    while (done < hdr.payload_bytes) {
        const size_t cur = std::min<size_t>(buf.size(), hdr.payload_bytes - done);
        if (!pread_exact(fd, buf.data(), cur, hdr.payload_offset + done)) {
            ::close(fd);
            destroy();
            if (err) *err = "Failed reading vision.hy41 payload";
            return false;
        }
        if (cudaMemcpy(static_cast<uint8_t*>(d_arena_) + done, buf.data(), cur, cudaMemcpyHostToDevice) != cudaSuccess) {
            ::close(fd);
            destroy();
            if (err) *err = "cudaMemcpy H2D failed for vision.hy41";
            return false;
        }
        done += cur;
    }
    ::close(fd);

    std::unordered_map<std::string, const __nv_bfloat16*> tmap;
    tmap.reserve(descs.size() * 2);
    for (const auto& d : descs) {
        const size_t rel = static_cast<size_t>(d.offset - hdr.payload_offset);
        tmap[d.name] = reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(d_arena_) + rel);
    }
    auto req = [&](const std::string& k) -> const __nv_bfloat16* {
        auto it = tmap.find(k);
        if (it == tmap.end()) {
            if (err) *err = "Missing tensor in vision.hy41: " + k;
            return nullptr;
        }
        return it->second;
    };

    patch_w_       = req("vit.embeddings.patch_embedding.weight");
    patch_b_       = req("vit.embeddings.patch_embedding.bias");
    pos_emb_       = req("vit.embeddings.position_embedding.weight");
    perc_norm_w_   = req("vit.perceive.norm.weight");
    perc_proj0_w_  = req("vit.perceive.proj.0.weight");
    perc_proj0_b_  = req("vit.perceive.proj.0.bias");
    perc_proj2_w_  = req("vit.perceive.proj.2.weight");
    perc_proj2_b_  = req("vit.perceive.proj.2.bias");
    image_newline_ = req("vit.perceive.image_newline");
    if (!patch_w_ || !patch_b_ || !pos_emb_ || !perc_norm_w_ || !perc_proj0_w_ || !perc_proj0_b_ ||
        !perc_proj2_w_ || !perc_proj2_b_ || !image_newline_) {
        destroy();
        return false;
    }
    for (int l = 0; l < kVisLayers; ++l) {
        const std::string p = "vit.layers." + std::to_string(l) + ".";
        auto& b = blocks_[l];
        b.ln1_w = req(p + "input_layernorm.weight");
        b.ln1_b = req(p + "input_layernorm.bias");
        b.q_w   = req(p + "self_attn.q_proj.weight");
        b.q_b   = req(p + "self_attn.q_proj.bias");
        b.k_w   = req(p + "self_attn.k_proj.weight");
        b.k_b   = req(p + "self_attn.k_proj.bias");
        b.v_w   = req(p + "self_attn.v_proj.weight");
        b.v_b   = req(p + "self_attn.v_proj.bias");
        b.o_w   = req(p + "self_attn.o_proj.weight");
        b.o_b   = req(p + "self_attn.o_proj.bias");
        b.ln2_w = req(p + "post_attention_layernorm.weight");
        b.ln2_b = req(p + "post_attention_layernorm.bias");
        b.fc1_w = req(p + "mlp.dense_h_to_4h.weight");
        b.fc1_b = req(p + "mlp.dense_h_to_4h.bias");
        b.fc2_w = req(p + "mlp.dense_4h_to_h.weight");
        b.fc2_b = req(p + "mlp.dense_4h_to_h.bias");
        if (!b.ln1_w || !b.ln1_b || !b.q_w || !b.q_b || !b.k_w || !b.k_b || !b.v_w || !b.v_b ||
            !b.o_w || !b.o_b || !b.ln2_w || !b.ln2_b || !b.fc1_w || !b.fc1_b || !b.fc2_w || !b.fc2_b) {
            destroy();
            return false;
        }
    }

    valid_ = true;
    std::fprintf(stderr, "[hy41_vision] Loaded vision.hy41 (%.2f MiB BF16, 27L ViT + rmsnorm_mlp_adapter)\n",
                 static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool VisionEncoder::encode_images(
    const std::vector<PreprocessedImage>& images,
    __nv_bfloat16* d_out_embeds,
    int max_out_toks,
    int& out_num_toks,
    cublasHandle_t cublas,
    cudaStream_t stream,
    std::string* err) const
{
    out_num_toks = 0;
    if (!valid_) {
        if (err) *err = "VisionEncoder not loaded";
        return false;
    }
    if (images.empty()) return true;

    int max_np = 0, total_toks = 0;
    for (const auto& im : images) {
        if (im.grid_h <= 0 || im.grid_w <= 0 || (im.grid_h & 1) || (im.grid_w & 1)) {
            if (err) *err = "Invalid preprocessed image grid";
            return false;
        }
        max_np = std::max(max_np, im.num_patches());
        total_toks += im.num_tokens();
    }
    if (total_toks > max_out_toks) {
        if (err) *err = "Visual tokens exceed workspace capacity";
        return false;
    }

    const int max_merged = max_np / 4;
    // Temporary activation buffers freed immediately after encoding (0 idle VRAM!)
    __nv_bfloat16 *d_patches = nullptr, *d_x = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr, *d_mlp = nullptr;
    __nv_bfloat16 *d_im2col = nullptr, *d_p0 = nullptr, *d_p2 = nullptr;

    auto cleanup = [&]() {
        auto cf = [](__nv_bfloat16*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patches); cf(d_x); cf(d_norm); cf(d_q); cf(d_k); cf(d_v); cf(d_o); cf(d_mlp);
        cf(d_im2col); cf(d_p0); cf(d_p2);
    };
    auto alloc = [&](__nv_bfloat16*& p, size_t elems) -> bool {
        if (cudaMalloc(&p, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (err) *err = "cudaMalloc failed in VisionEncoder::encode_images";
            return false;
        }
        return true;
    };
    if (!alloc(d_patches, static_cast<size_t>(max_np) * kVisPatchDim) ||
        !alloc(d_x,       static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_norm,    static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_q,       static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_k,       static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_v,       static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_o,       static_cast<size_t>(max_np) * kVisHidden) ||
        !alloc(d_mlp,     static_cast<size_t>(max_np) * kVisInter) ||
        !alloc(d_im2col,  static_cast<size_t>(max_merged) * kVisPerceiveInter) ||
        !alloc(d_p0,      static_cast<size_t>(max_merged) * kVisPerceiveInter) ||
        !alloc(d_p2,      static_cast<size_t>(max_merged) * kVisOutHidden)) {
        cleanup();
        return false;
    }

    int out_cursor = 0;
    for (const auto& im : images) {
        const int np = im.num_patches();
        const int rows = im.rows;
        const int cw   = im.grid_w / kVisMergeSize;
        const int nm   = rows * cw;

        cudaMemcpyAsync(d_patches, im.patches_bf16.data(),
                        static_cast<size_t>(np) * kVisPatchDim * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream);

        // 1. Patch embedding + bias + bilinear interpolated 2D position embeddings
        gemm_bf16_tn(cublas, stream, d_patches, patch_w_, d_x, np, kVisHidden, kVisPatchDim);
        k_vis_pos_interp_add<<<np, 256, 0, stream>>>(d_x, patch_b_, pos_emb_, im.grid_h, im.grid_w);

        // 2. 27x ViT Transformer blocks
        for (int l = 0; l < kVisLayers; ++l) {
            const auto& b = blocks_[l];
            k_vis_layernorm<<<np, 256, 0, stream>>>(d_x, b.ln1_w, b.ln1_b, d_norm, np);

            gemm_bf16_tn(cublas, stream, d_norm, b.q_w, d_q, np, kVisHidden, kVisHidden);
            gemm_bf16_tn(cublas, stream, d_norm, b.k_w, d_k, np, kVisHidden, kVisHidden);
            gemm_bf16_tn(cublas, stream, d_norm, b.v_w, d_v, np, kVisHidden, kVisHidden);
            const size_t nh_elems = static_cast<size_t>(np) * kVisHidden;
            const int blk_h = static_cast<int>((nh_elems + 255) / 256);
            k_vis_add_bias_inplace<<<blk_h, 256, 0, stream>>>(d_q, b.q_b, np, kVisHidden);
            k_vis_add_bias_inplace<<<blk_h, 256, 0, stream>>>(d_k, b.k_b, np, kVisHidden);
            k_vis_add_bias_inplace<<<blk_h, 256, 0, stream>>>(d_v, b.v_b, np, kVisHidden);

            k_vis_sdpa_h72<<<dim3((np + 3) / 4, kVisHeads), 128, 0, stream>>>(d_q, d_k, d_v, d_o, np);

            gemm_bf16_tn(cublas, stream, d_o, b.o_w, d_norm, np, kVisHidden, kVisHidden);
            k_vis_bias_res_add<<<blk_h, 256, 0, stream>>>(d_x, d_norm, b.o_b, np, kVisHidden);

            k_vis_layernorm<<<np, 256, 0, stream>>>(d_x, b.ln2_w, b.ln2_b, d_norm, np);
            gemm_bf16_tn(cublas, stream, d_norm, b.fc1_w, d_mlp, np, kVisInter, kVisHidden);
            const int blk_m = static_cast<int>((static_cast<size_t>(np) * kVisInter + 255) / 256);
            k_vis_bias_gelu_inplace<<<blk_m, 256, 0, stream>>>(d_mlp, b.fc1_b, np, kVisInter);
            gemm_bf16_tn(cublas, stream, d_mlp, b.fc2_w, d_norm, np, kVisHidden, kVisInter);
            k_vis_bias_res_add<<<blk_h, 256, 0, stream>>>(d_x, d_norm, b.fc2_b, np, kVisHidden);
        }

        // 3. PatchMerger (perceive): RMSNorm -> 2x2 Conv2d -> GELU -> 1x1 Conv2d -> append image_newline!
        k_vis_rmsnorm<<<np, 256, 0, stream>>>(d_x, perc_norm_w_, d_norm, np);
        k_vis_im2col_2x2<<<nm, 256, 0, stream>>>(d_norm, d_im2col, im.grid_h, im.grid_w);
        gemm_bf16_tn(cublas, stream, d_im2col, perc_proj0_w_, d_p0, nm, kVisPerceiveInter, kVisPerceiveInter);
        const int blk_p0 = static_cast<int>((static_cast<size_t>(nm) * kVisPerceiveInter + 255) / 256);
        k_vis_bias_gelu_inplace<<<blk_p0, 256, 0, stream>>>(d_p0, perc_proj0_b_, nm, kVisPerceiveInter);
        gemm_bf16_tn(cublas, stream, d_p0, perc_proj2_w_, d_p2, nm, kVisOutHidden, kVisPerceiveInter);

        k_vis_append_newline<<<im.num_tokens(), 256, 0, stream>>>(
            d_p2, perc_proj2_b_, image_newline_,
            d_out_embeds + static_cast<size_t>(out_cursor) * kVisOutHidden,
            rows, cw);
        out_cursor += im.num_tokens();
    }

    cudaStreamSynchronize(stream);
    cleanup();
    out_num_toks = out_cursor;
    return true;
}

} // namespace hy41::vision
