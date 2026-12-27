// ============================================================================
// ling33_comm_kernels.cu — GPU-Direct ConnectX-7 Dual-Rail RoCEv2 Kernels (TP=2)
//   - 1-Launch Cooperative-Barrier Fused [d_local + optional d_extra]
//     -> RoCEv2 AllReduce -> d_residual += reduced -> RMSNorm -> d_norm_out
//     (M = 1..16 decode/verify, 0-ULP rank-ordered, 0 extra DRAM roundtrips!)
//   - 4-Chunk Pipelined Prefill AllReduce + Residual + RMSNorm (M > 16)
//   - 1-Launch Cooperative-Barrier In-Place AllReduce & Raw AllGather
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_comm.h"
#include "ling33_config.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ling33::comm {
namespace {

#define LING33_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ void st_wt_u4(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_rel_sys_u64(volatile uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acq_sys_u64(volatile uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(volatile uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void ring_signal_and_wait(
    CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes)
{
    const uint64_t seq = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = seq;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    ctrl->gpu_op     = 0u;
    ctrl->gpu_arg    = 0u;
    st_rel_sys_u64(&ctrl->gpu_ready_seq, seq);
    uint32_t spins = 0u;
    while (ld_acq_sys_u64(&ctrl->cpu_done_seq) < seq) {
        if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctrl->fault) != 0u) break;
        if (++spins > 8192u) __nanosleep(32u);
    }
}

__device__ __forceinline__ void coop_barrier_and_ring(
    int num_ctas, uint32_t* d_bar, CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes)
{
    if (num_ctas <= 1) {
        if (threadIdx.x == 0) ring_signal_and_wait(ctrl, slot, nbytes);
        __syncthreads();
        return;
    }
    if (threadIdx.x == 0) {
        uint32_t cur_gen = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == static_cast<uint32_t>(num_ctas - 1)) {
            d_bar[0] = 0u;
            ring_signal_and_wait(ctrl, slot, nbytes);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
        } else {
            uint32_t spins = 0u;
            for (;;) {
                uint32_t g = 0u;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
                if (static_cast<int32_t>(g - target_gen) >= 0) break;
                if (++spins > 8192u) __nanosleep(32u);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t add2_bf16_u32(uint32_t a, uint32_t b) {
    float x = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    float y = __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u);
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add_u4(uint4 a, uint4 b) {
    return make_uint4(
        add2_bf16_u32(a.x, b.x), add2_bf16_u32(a.y, b.y),
        add2_bf16_u32(a.z, b.z), add2_bf16_u32(a.w, b.w));
}

__device__ __forceinline__ uint4 reduce2_ordered_u4(uint4 loc, uint4 peer, int rank) {
    return (rank == 0) ? add_u4(loc, peer) : add_u4(peer, loc);
}

__device__ __forceinline__ void unpack8(uint4 v, float (&o)[8]) {
    o[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    o[1] = __uint_as_float(v.x & 0xFFFF0000u);
    o[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    o[3] = __uint_as_float(v.y & 0xFFFF0000u);
    o[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    o[5] = __uint_as_float(v.z & 0xFFFF0000u);
    o[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    o[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack8(const float (&o)[8]) {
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

__global__ __launch_bounds__(256)
void k_copy_wt_bytes(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t nbytes) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0;
    if (aligned16) {
        const size_t n_u4 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_u4; i += stride) st_wt_u4(d4 + i, s4[i]);
        for (size_t b = (n_u4 << 4) + tid; b < nbytes; b += stride) {
            uint32_t v = src[b];
            asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(dst + b), "r"(v));
        }
    } else {
        for (size_t b = tid; b < nbytes; b += stride) {
            uint32_t v = src[b];
            asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(dst + b), "r"(v));
        }
    }
}

__global__ __launch_bounds__(256)
void k_copy_cv_bytes(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t nbytes) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0;
    if (aligned16) {
        const size_t n_u4 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_u4; i += stride) d4[i] = ld_cv_u4(s4 + i);
        for (size_t b = (n_u4 << 4) + tid; b < nbytes; b += stride) {
            uint32_t v;
            asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(src + b));
            dst[b] = static_cast<uint8_t>(v);
        }
    } else {
        for (size_t b = tid; b < nbytes; b += stride) {
            uint32_t v;
            asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(src + b));
            dst[b] = static_cast<uint8_t>(v);
        }
    }
}

__global__ __launch_bounds__(256)
void k_add_copy_u4(void* __restrict__ dst, const void* __restrict__ a, const void* __restrict__ b, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_u4) {
        st_wt_u4(reinterpret_cast<uint4*>(dst) + i,
                 add_u4(reinterpret_cast<const uint4*>(a)[i], reinterpret_cast<const uint4*>(b)[i]));
    }
}

__global__ __launch_bounds__(32)
void k_comm_ring_xchg(CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        ring_signal_and_wait(ctrl, slot, nbytes);
    }
}

__global__ __launch_bounds__(256)
void k_ring_ar_inplace_mcta(
    void* __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_buf,
    const void* __restrict__ d_recv_peer,
    size_t total_u4, int num_ctas, int rank,
    CommRingCtrl* __restrict__ ctrl, uint32_t* __restrict__ d_bar,
    uint32_t slot, uint32_t nbytes)
{
    const size_t stride = static_cast<size_t>(num_ctas) * 256;
    const size_t base   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    uint4* b4 = reinterpret_cast<uint4*>(d_buf);
    uint4* s4 = reinterpret_cast<uint4*>(d_send_dst);
    for (size_t i = base; i < total_u4; i += stride) st_wt_u4(s4 + i, b4[i]);
    __syncthreads();

    coop_barrier_and_ring(num_ctas, d_bar, ctrl, slot, nbytes);

    const uint4* p4 = reinterpret_cast<const uint4*>(d_recv_peer);
    for (size_t i = base; i < total_u4; i += stride) {
        b4[i] = reduce2_ordered_u4(b4[i], ld_cv_u4(p4 + i), rank);
    }
}

__global__ __launch_bounds__(256)
void k_reduce_bf16_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const void* __restrict__ d_peer,
    size_t count, int rank)
{
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= (count >> 3)) return;
    uint4* b4 = reinterpret_cast<uint4*>(d_buf);
    const uint4* p4 = reinterpret_cast<const uint4*>(d_peer);
    b4[i] = reduce2_ordered_u4(b4[i], ld_cv_u4(p4 + i), rank);
}

// 1-Launch Fused [d_local + optional d_extra] -> RoCEv2 AR -> d_residual += sum -> RMSNorm -> d_norm_out
// Dynamically selects ring slot = ctrl->dev_seq & 3 on GPU so ONE CUDA Graph works across ALL 4 slots!
// Supports D = 4096 (d8 = 512 uint4s = 8 KiB SMEM!) for M = 1..16!
__global__ __launch_bounds__(256, 3)
void k_coop_ar_res_norm_tp2(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    __nv_bfloat16*       __restrict__ d_residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16*       __restrict__ d_norm_out,
    int M, int D, float eps, int rank,
    CommRingCtrl*        __restrict__ ctrl,
    uint32_t*            __restrict__ d_bar)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    // Read dynamic ring slot BEFORE coop_barrier_and_ring (which increments dev_seq only on the last arriving CTA!)
    const uint32_t slot = static_cast<uint32_t>(ctrl->dev_seq & 3ULL);
    void*       d_send_dst  = ctrl->d_send_ptrs[slot];
    const void* d_recv_peer = ctrl->d_recv_ptrs[slot];

    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    __shared__ __align__(16) uint4 s_loc[512]; // 8 KiB for D = 4096

    const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
    const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
    uint4* sp = reinterpret_cast<uint4*>(d_send_dst) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 v = ep ? add_u4(lp[i], ep[i]) : lp[i];
        st_wt_u4(sp + i, v);
        s_loc[i] = v;
    }
    __syncthreads();

    coop_barrier_and_ring(M, d_bar, ctrl, slot, static_cast<uint32_t>(static_cast<size_t>(M) * D * 2));

    const uint4* p4  = reinterpret_cast<const uint4*>(d_recv_peer) + roff;
    uint4*       rp  = reinterpret_cast<uint4*>(d_residual) + roff;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 sum_v = reduce2_ordered_u4(s_loc[i], ld_cv_u4(p4 + i), rank);
        uint4 res_v = add_u4(rp[i], sum_v);
        rp[i] = res_v;
        s_loc[i] = res_v;
        if (d_norm_out) {
            float fv[8];
            unpack8(res_v, fv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
        }
    }
    if (!d_norm_out) return;

    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4*       op = reinterpret_cast<uint4*>(d_norm_out) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_loc[i], fv);
        unpack8(__ldg(&wp[i]), wv);
#pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = (fv[k] * inv) * wv[k];
        op[i] = pack8(ov);
    }
}

__global__ __launch_bounds__(256, 3)
void k_prefill_ar_res_norm_tp2(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    const void*          __restrict__ d_recv_peer,
    __nv_bfloat16*       __restrict__ d_residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16*       __restrict__ d_norm_out,
    int cur_m, int D, float eps, int rank)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    __shared__ __align__(16) uint4 s_buf[512];

    const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
    const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
    const uint4* p4 = reinterpret_cast<const uint4*>(d_recv_peer) + roff;
    uint4*       rp = reinterpret_cast<uint4*>(d_residual) + roff;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 lv    = ep ? add_u4(lp[i], ep[i]) : lp[i];
        uint4 sum_v = reduce2_ordered_u4(lv, ld_cv_u4(p4 + i), rank);
        uint4 res_v = add_u4(rp[i], sum_v);
        rp[i]    = res_v;
        s_buf[i] = res_v;
        if (d_norm_out) {
            float fv[8];
            unpack8(res_v, fv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
        }
    }
    if (!d_norm_out) return;

    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4*       op = reinterpret_cast<uint4*>(d_norm_out) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_buf[i], fv);
        unpack8(__ldg(&wp[i]), wv);
#pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = (fv[k] * inv) * wv[k];
        op[i] = pack8(ov);
    }
}

__global__ __launch_bounds__(256, 3)
void k_local_res_norm_tp1(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    __nv_bfloat16*       __restrict__ d_residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16*       __restrict__ d_norm_out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    __shared__ __align__(16) uint4 s_buf[512];

    const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
    const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
    uint4*       rp = reinterpret_cast<uint4*>(d_residual) + roff;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 lv    = ep ? add_u4(lp[i], ep[i]) : lp[i];
        uint4 res_v = add_u4(rp[i], lv);
        rp[i]    = res_v;
        s_buf[i] = res_v;
        if (d_norm_out) {
            float fv[8];
            unpack8(res_v, fv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
        }
    }
    if (!d_norm_out) return;

    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4*       op = reinterpret_cast<uint4*>(d_norm_out) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_buf[i], fv);
        unpack8(__ldg(&wp[i]), wv);
#pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = (fv[k] * inv) * wv[k];
        op[i] = pack8(ov);
    }
}

static inline void launch_copy_wt(void* dst, const void* src, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    const size_t units = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0
                       ? ((nbytes + 15ULL) >> 4) : nbytes;
    const int grid = static_cast<int>(std::min<size_t>(256ULL, std::max<size_t>(1ULL, (units + 255ULL) >> 8)));
    k_copy_wt_bytes<<<grid, 256, 0, stream>>>(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), nbytes);
}

static inline void launch_copy_cv(void* dst, const void* src, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    const size_t units = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0
                       ? ((nbytes + 15ULL) >> 4) : nbytes;
    const int grid = static_cast<int>(std::min<size_t>(256ULL, std::max<size_t>(1ULL, (units + 255ULL) >> 8)));
    k_copy_cv_bytes<<<grid, 256, 0, stream>>>(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), nbytes);
}

} // namespace

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    if (ring_active_ && nbytes <= buf_bytes_) {
        const uint32_t slot = static_cast<uint32_t>(next_slot_ & 3);
        next_slot_ = (next_slot_ + 1) & 3;
        auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);
        const size_t total_u4 = count >> 3;
        if (total_u4 <= 65536ULL) {
            const int n_ctas = static_cast<int>(std::min<size_t>(16ULL, std::max<size_t>(1ULL, (total_u4 + 255ULL) >> 8)));
            k_ring_ar_inplace_mcta<<<n_ctas, 256, 0, stream>>>(
                d_send_[slot], d_buf, d_recv_[slot], total_u4, n_ctas, rank_,
                ctrl, d_ring_bar_, slot, static_cast<uint32_t>(nbytes));
        } else {
            launch_copy_wt(d_send_[slot], d_buf, nbytes, stream);
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(ctrl, slot, static_cast<uint32_t>(nbytes));
            k_reduce_bf16_ordered<<<static_cast<unsigned>((total_u4 + 255) / 256), 256, 0, stream>>>(
                d_buf, d_recv_[slot], count, rank_);
        }
        if (capturing) ++capture_ring_ops_;
        else ++ring_expected_seq_;
        ++stats_.allreduce_calls;
        stats_.allreduce_bytes += nbytes;
        return;
    }

    // Fallback host-mediated exchange for oversized chunks
    size_t off = 0;
    while (off < count) {
        const size_t chunk = std::min(count - off, buf_bytes_ / sizeof(__nv_bfloat16));
        const size_t nb = chunk * sizeof(__nv_bfloat16);
        const int s = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        launch_copy_wt(d_send_[s], d_buf + off, nb, stream);
        if (ring_active_) {
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), s, static_cast<uint32_t>(nb));
            if (capturing) ++capture_ring_ops_;
            else ++ring_expected_seq_;
        } else {
            LING33_CUDA_CHECK(cudaStreamSynchronize(stream));
            exchange_small(h_send_[s], h_recv_[s], nb);
        }
        k_reduce_bf16_ordered<<<static_cast<unsigned>(((chunk >> 3) + 255) / 256), 256, 0, stream>>>(
            d_buf + off, d_recv_[s], chunk, rank_);
        off += chunk;
    }
    ++stats_.allreduce_calls;
    stats_.allreduce_bytes += nbytes;
}

void DirectComm::allreduce_residual_norm_bf16(
    const __nv_bfloat16* d_local,
    const __nv_bfloat16* d_extra_local,
    __nv_bfloat16*       d_residual,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16*       d_norm_out,
    int                  M,
    int                  hidden,
    float                eps,
    cudaStream_t         stream)
{
    if (M <= 0) return;
    if (world_size_ <= 1) {
        k_local_res_norm_tp1<<<M, 256, 0, stream>>>(
            d_local, d_extra_local, d_residual, d_norm_w, d_norm_out, M, hidden, eps);
        return;
    }

    const size_t total_bytes = static_cast<size_t>(M) * hidden * sizeof(__nv_bfloat16);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    // Fast 1-launch cooperative path for decode/verify M = 1..16 (zero extra launches, slot-agnostic CUDA Graph!)
    if (ring_active_ && M <= 16 && hidden <= 4096 && total_bytes <= buf_bytes_) {
        next_slot_ = (next_slot_ + 1) & 3;
        k_coop_ar_res_norm_tp2<<<M, 256, 0, stream>>>(
            d_local, d_extra_local,
            d_residual, d_norm_w, d_norm_out, M, hidden, eps, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_);
        if (capturing) ++capture_ring_ops_;
        else ++ring_expected_seq_;
        ++stats_.allreduce_calls;
        stats_.allreduce_bytes += total_bytes;
        return;
    }

    // Overlapped 2-stream pipelined prefill AllReduce + Residual + RMSNorm (M > 16)
    // Hides GPU copy/reduce_norm behind dual-rail 400GbE wire transfers with 4-slot race-free ring!
    const int max_rows = std::max(1, static_cast<int>(buf_bytes_ / (static_cast<size_t>(hidden) * 2)));
    if (ring_active_ && !capturing && comm_stream_ != nullptr && M > 256) {
        const int chunk_m  = std::min(max_rows, std::max(256, (M + 7) / 8));
        const int n_chunks = (M + chunk_m - 1) / chunk_m;
        struct ChunkDesc { int m0, cur_m; uint32_t slot; };
        auto prep_and_xchg = [&](int c, ChunkDesc& cd) {
            cd.m0    = c * chunk_m;
            cd.cur_m = std::min(chunk_m, M - cd.m0);
            cd.slot  = static_cast<uint32_t>(next_slot_ & 3);
            next_slot_ = (next_slot_ + 1) & 3;
            const size_t off_e = static_cast<size_t>(cd.m0) * hidden;
            const size_t nb    = static_cast<size_t>(cd.cur_m) * hidden * 2;
            if (d_extra_local) {
                const size_t n_u4 = (static_cast<size_t>(cd.cur_m) * hidden) >> 3;
                k_add_copy_u4<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(
                    d_send_[cd.slot], d_local + off_e, d_extra_local + off_e, n_u4);
            } else {
                launch_copy_wt(d_send_[cd.slot], d_local + off_e, nb, stream);
            }
            cudaEventRecord(static_cast<cudaEvent_t>(ev_send_ready_[cd.slot]), stream);
            cudaStreamWaitEvent(comm_stream_, static_cast<cudaEvent_t>(ev_send_ready_[cd.slot]), 0);
            k_comm_ring_xchg<<<1, 32, 0, comm_stream_>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), cd.slot, static_cast<uint32_t>(nb));
            cudaEventRecord(static_cast<cudaEvent_t>(ev_recv_done_[cd.slot]), comm_stream_);
            ++ring_expected_seq_;
        };
        auto finish_chunk = [&](const ChunkDesc& cd) {
            const size_t off_e = static_cast<size_t>(cd.m0) * hidden;
            cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(ev_recv_done_[cd.slot]), 0);
            const __nv_bfloat16* loc_ptr = d_extra_local
                ? static_cast<const __nv_bfloat16*>(d_send_[cd.slot])
                : (d_local + off_e);
            k_prefill_ar_res_norm_tp2<<<cd.cur_m, 256, 0, stream>>>(
                loc_ptr, nullptr,
                d_recv_[cd.slot], d_residual + off_e, d_norm_w,
                d_norm_out ? (d_norm_out + off_e) : nullptr, cd.cur_m, hidden, eps, rank_);
        };
        ChunkDesc prev{};
        prep_and_xchg(0, prev);
        for (int c = 1; c < n_chunks; ++c) {
            ChunkDesc cur{};
            prep_and_xchg(c, cur);
            finish_chunk(prev);
            prev = cur;
        }
        finish_chunk(prev);
        ++stats_.allreduce_calls;
        stats_.allreduce_bytes += total_bytes;
        return;
    }

    const int chunk_m  = std::min(max_rows, std::max(256, (M + 3) / 4));
    for (int m0 = 0; m0 < M; m0 += chunk_m) {
        const int cur_m = std::min(chunk_m, M - m0);
        const size_t off_e = static_cast<size_t>(m0) * hidden;
        const size_t nb = static_cast<size_t>(cur_m) * hidden * 2;
        const uint32_t slot = static_cast<uint32_t>(next_slot_ & 3);
        next_slot_ = (next_slot_ + 1) & 3;

        if (d_extra_local) {
            const size_t n_u4 = (static_cast<size_t>(cur_m) * hidden) >> 3;
            k_add_copy_u4<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(
                d_send_[slot], d_local + off_e, d_extra_local + off_e, n_u4);
        } else {
            launch_copy_wt(d_send_[slot], d_local + off_e, nb, stream);
        }

        if (ring_active_) {
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), slot, static_cast<uint32_t>(nb));
            if (capturing) ++capture_ring_ops_;
            else ++ring_expected_seq_;
        } else {
            LING33_CUDA_CHECK(cudaStreamSynchronize(stream));
            exchange_small(h_send_[slot], h_recv_[slot], nb);
        }

        const __nv_bfloat16* loc_ptr = d_extra_local
            ? static_cast<const __nv_bfloat16*>(d_send_[slot])
            : (d_local + off_e);
        k_prefill_ar_res_norm_tp2<<<cur_m, 256, 0, stream>>>(
            loc_ptr, nullptr,
            d_recv_[slot], d_residual + off_e, d_norm_w,
            d_norm_out ? (d_norm_out + off_e) : nullptr, cur_m, hidden, eps, rank_);
    }
    ++stats_.allreduce_calls;
    stats_.allreduce_bytes += total_bytes;
}

void DirectComm::ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    uint8_t* out = static_cast<uint8_t*>(d_out_all);
    if (world_size_ <= 1) {
        LING33_CUDA_CHECK(cudaMemcpyAsync(out, d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const uint32_t slot = static_cast<uint32_t>(next_slot_ & 3);
    next_slot_ = (next_slot_ + 1) & 3;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    launch_copy_wt(d_send_[slot], d_local, nbytes, stream);
    LING33_CUDA_CHECK(cudaMemcpyAsync(out + static_cast<size_t>(rank_) * nbytes, d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
    if (ring_active_) {
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), slot, static_cast<uint32_t>(nbytes));
        if (capturing) ++capture_ring_ops_;
        else ++ring_expected_seq_;
    } else {
        LING33_CUDA_CHECK(cudaStreamSynchronize(stream));
        exchange_small(h_send_[slot], h_recv_[slot], nbytes);
    }
    launch_copy_cv(out + static_cast<size_t>(1 - rank_) * nbytes, d_recv_[slot], nbytes, stream);
}

namespace {
struct alignas(8) ArgmaxPair { float v; int32_t i; };

__global__ __launch_bounds__(32)
void k_ring_argmax_pair_tp2(
    void*             __restrict__ d_send_dst,
    const void*       __restrict__ d_recv_peer,
    const ArgmaxPair* __restrict__ d_local_pair,
    int32_t*          __restrict__ d_out_tok,
    CommRingCtrl*     __restrict__ ctrl,
    uint32_t slot)
{
    if (threadIdx.x == 0) {
        const uint64_t loc_bits = *reinterpret_cast<const uint64_t*>(d_local_pair);
        asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(d_send_dst), "l"(loc_bits) : "memory");
        __threadfence_system();
        ring_signal_and_wait(ctrl, slot, 8u);
        uint64_t peer_bits = 0ULL;
        asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(peer_bits) : "l"(d_recv_peer) : "memory");
        ArgmaxPair loc{}, peer{};
        *reinterpret_cast<uint64_t*>(&loc)  = loc_bits;
        *reinterpret_cast<uint64_t*>(&peer) = peer_bits;
        d_out_tok[0] = (peer.v > loc.v || (peer.v == loc.v && peer.i < loc.i)) ? peer.i : loc.i;
    }
}
} // namespace

void DirectComm::ring_argmax_reduce_pair_gpu(const void* d_local_pair, int32_t* d_out_tok, cudaStream_t stream) {
    if (world_size_ <= 1) {
        LING33_CUDA_CHECK(cudaMemcpyAsync(
            d_out_tok, static_cast<const char*>(d_local_pair) + sizeof(float), sizeof(int32_t),
            cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const uint32_t slot = static_cast<uint32_t>(next_slot_ & 3);
    next_slot_ = (next_slot_ + 1) & 3;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    if (ring_active_) {
        k_ring_argmax_pair_tp2<<<1, 32, 0, stream>>>(
            d_send_[slot], d_recv_[slot], static_cast<const ArgmaxPair*>(d_local_pair),
            d_out_tok, static_cast<CommRingCtrl*>(d_ring_ctrl_), slot);
        if (capturing) ++capture_ring_ops_;
        else ++ring_expected_seq_;
        return;
    }
    // Non-RoCE fallback
    ArgmaxPair loc{}, peer{};
    LING33_CUDA_CHECK(cudaMemcpyAsync(&loc, d_local_pair, sizeof(loc), cudaMemcpyDeviceToHost, stream));
    LING33_CUDA_CHECK(cudaStreamSynchronize(stream));
    exchange_small(&loc, &peer, sizeof(loc));
    const int32_t win = (peer.v > loc.v || (peer.v == loc.v && peer.i < loc.i)) ? peer.i : loc.i;
    LING33_CUDA_CHECK(cudaMemcpyAsync(d_out_tok, &win, sizeof(win), cudaMemcpyHostToDevice, stream));
}

} // namespace ling33::comm
