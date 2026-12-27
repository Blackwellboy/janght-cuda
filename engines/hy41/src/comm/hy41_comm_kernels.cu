// ============================================================================
// hy41_comm_kernels.cu — GPU-Direct ConnectX-7 RoCEv2 Ring Kernels (TP=2 & TP=4)
//   - 1-Launch Cooperative-Barrier Fused [Optional Extra Add] + AllReduce + RMSNorm
//     (M = 1..16 decode/verify, 0-ULP rank-ordered!)
//   - 4-Chunk Pipelined Prefill AllReduce + RMSNorm (Block-32 MXFP8 RS4+AG4 / Exact BF16)
//   - 1-Launch Cooperative-Barrier In-Place AllReduce (DFly2.1 M=1..8)
//   - 1-Launch GPU-Direct AllGather & Arbitrary-Root Broadcast (Engram!)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_comm.h"
#include "hy41_config.h"
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace hy41::comm {
namespace {

#define HY41_CUDA_CHECK(call) do { \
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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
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
    CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    const uint64_t seq = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = seq;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    ctrl->gpu_op     = op;
    ctrl->gpu_arg    = 0u;
    st_rel_sys_u64(&ctrl->gpu_ready_seq, seq);
    uint32_t spins = 0u;
    while (ld_acq_sys_u64(&ctrl->cpu_done_seq) < seq) {
        if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctrl->fault) != 0u) break;
        if (++spins > 8192u) __nanosleep(32u);
    }
}

__device__ __forceinline__ void coop_barrier_and_ring(
    int num_ctas, uint32_t* d_bar, CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    if (num_ctas <= 1) {
        if (threadIdx.x == 0) ring_signal_and_wait(ctrl, slot, nbytes, op);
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
            ring_signal_and_wait(ctrl, slot, nbytes, op);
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

__device__ __forceinline__ uint32_t add4_bf16_u32(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
    float x = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
              (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
    float y = (__uint_as_float(u0 & 0xFFFF0000u) + __uint_as_float(u1 & 0xFFFF0000u)) +
              (__uint_as_float(u2 & 0xFFFF0000u) + __uint_as_float(u3 & 0xFFFF0000u));
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add_u4(uint4 a, uint4 b) {
    return make_uint4(
        add2_bf16_u32(a.x, b.x), add2_bf16_u32(a.y, b.y),
        add2_bf16_u32(a.z, b.z), add2_bf16_u32(a.w, b.w));
}

__device__ __forceinline__ uint4 reduce2_ordered_u4(uint4 loc, uint4 peer, int rank) {
    const uint4 a = (rank == 0) ? loc  : peer;
    const uint4 b = (rank == 0) ? peer : loc;
    return add_u4(a, b);
}

__device__ __forceinline__ uint4 reduce4_ordered_u4(
    uint4 loc, uint4 cw, uint4 ccw, uint4 opp, int rank)
{
    uint4 r0, r1, r2, r3;
    if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
    else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
    else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
    else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
    return make_uint4(
        add4_bf16_u32(r0.x, r1.x, r2.x, r3.x),
        add4_bf16_u32(r0.y, r1.y, r2.y, r3.y),
        add4_bf16_u32(r0.z, r1.z, r2.z, r3.z),
        add4_bf16_u32(r0.w, r1.w, r2.w, r3.w));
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

__device__ __forceinline__ uint32_t pack2_fp8(float lo, float hi) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ float2 unpack2_fp8(uint32_t u16) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ void calc_ue8m0(float amax, uint8_t& sc_u8, float& inv_sc) {
    if (amax == 0.0f) { sc_u8 = 0u; inv_sc = 0.0f; return; }
    float sv = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(sv);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    int mant = static_cast<int>(bits & 0x7FFFFFu);
    int biased = max(1, min(254, exp + (mant != 0 ? 1 : 0)));
    sc_u8 = static_cast<uint8_t>(biased);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
}

__device__ __forceinline__ float ue8m0_f(uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__host__ __device__ static inline size_t mxfp8_row_bytes(int D) {
    return (static_cast<size_t>(D) + static_cast<size_t>(D >> 5) + 15ULL) & ~15ULL;
}

__global__ __launch_bounds__(256)
void k_copy_u4(void* __restrict__ dst, const void* __restrict__ src, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_u4) st_wt_u4(reinterpret_cast<uint4*>(dst) + i, reinterpret_cast<const uint4*>(src)[i]);
}

// 100% RDMA-coherent write-through copy (GPU -> pinned RDMA send buffer): handles any alignment & size!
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

// 100% RDMA-coherent L2-bypassing copy (pinned RDMA recv buffer -> GPU): eliminates stale L2 reads on GB10!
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

__global__ __launch_bounds__(256)
void k_add_copy_u4(void* __restrict__ dst, const void* __restrict__ a, const void* __restrict__ b, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_u4) {
        uint4 v = add_u4(reinterpret_cast<const uint4*>(a)[i], reinterpret_cast<const uint4*>(b)[i]);
        st_wt_u4(reinterpret_cast<uint4*>(dst) + i, v);
    }
}

__global__ __launch_bounds__(32)
void k_comm_ring_xchg(CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes, uint32_t op) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        ring_signal_and_wait(ctrl, slot, nbytes, op);
    }
}

// 1-Launch Cooperative-Barrier In-Place BF16 AllReduce (TP=2 & TP=4)
template <int WS>
__global__ __launch_bounds__(256)
void k_ring_ar_inplace_mcta(
    void* __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_buf,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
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

    coop_barrier_and_ring(num_ctas, d_bar, ctrl, slot, nbytes, kRingOpXchg);

    const uint4* cw4  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* ccw4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_recv_ccw) : nullptr;
    const uint4* opp4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_recv_opp) : nullptr;
    for (size_t i = base; i < total_u4; i += stride) {
        if constexpr (WS == 4) b4[i] = reduce4_ordered_u4(b4[i], ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
        else                   b4[i] = reduce2_ordered_u4(b4[i], ld_cv_u4(cw4 + i), rank);
    }
}

template <int WS>
__global__ __launch_bounds__(256)
void k_reduce_bf16_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const void* __restrict__ d_cw, const void* __restrict__ d_ccw, const void* __restrict__ d_opp,
    size_t count, int rank)
{
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= (count >> 3)) return;
    uint4* b4 = reinterpret_cast<uint4*>(d_buf);
    const uint4* cw4  = reinterpret_cast<const uint4*>(d_cw);
    const uint4* ccw4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_ccw) : nullptr;
    const uint4* opp4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_opp) : nullptr;
    if constexpr (WS == 4) b4[i] = reduce4_ordered_u4(b4[i], ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
    else                   b4[i] = reduce2_ordered_u4(b4[i], ld_cv_u4(cw4 + i), rank);
}

// 1-Launch Cooperative-Barrier Fused [d_local + optional d_extra] + RoCEv2 AR + RMSNorm (M=1..16!)
template <int WS>
__global__ __launch_bounds__(256, 3)
void k_coop_ar_post_norm(
    void*                __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    const void*          __restrict__ d_recv_cw,
    const void*          __restrict__ d_recv_ccw,
    const void*          __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16*       __restrict__ d_out,
    int M, int D, float eps, int rank,
    CommRingCtrl*        __restrict__ ctrl,
    uint32_t*            __restrict__ d_bar,
    uint32_t slot)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    __shared__ __align__(16) uint4 s_loc[512]; // D=3072 -> d8=384 uint4s = 6 KB SMEM!

    const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
    const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
    uint4* sp = reinterpret_cast<uint4*>(d_send_dst) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 v = ep ? add_u4(lp[i], ep[i]) : lp[i];
        st_wt_u4(sp + i, v);
        s_loc[i] = v;
    }
    __syncthreads();

    coop_barrier_and_ring(M, d_bar, ctrl, slot, static_cast<uint32_t>(static_cast<size_t>(M) * D * 2), kRingOpXchg);

    const uint4* cw4  = reinterpret_cast<const uint4*>(d_recv_cw) + roff;
    const uint4* ccw4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_recv_ccw) + roff) : nullptr;
    const uint4* opp4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_recv_opp) + roff) : nullptr;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 sum_v;
        if constexpr (WS == 4) sum_v = reduce4_ordered_u4(s_loc[i], ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
        else                   sum_v = reduce2_ordered_u4(s_loc[i], ld_cv_u4(cw4 + i), rank);
        s_loc[i] = sum_v;
        float fv[8];
        unpack8(sum_v, fv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
    }
    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);

    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* op = reinterpret_cast<uint4*>(d_out) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_loc[i], fv);
        unpack8(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(fv[k] * inv)) * wv[k];
        op[i] = pack8(ov);
    }
}

// Prefill exact BF16 reduce + RMSNorm (supports TP=2 & TP=4, pipelined across chunks!)
template <int WS>
__global__ __launch_bounds__(256, 3)
void k_prefill_reduce_bf16_post_norm(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    const void* __restrict__ d_cw,
    const void* __restrict__ d_ccw,
    const void* __restrict__ d_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_out,
    int cur_m, int D, float eps, int rank)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    __shared__ __align__(16) uint4 s_buf[512];

    const uint4* lp   = reinterpret_cast<const uint4*>(d_local) + roff;
    const uint4* ep   = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
    const uint4* cw4  = reinterpret_cast<const uint4*>(d_cw) + roff;
    const uint4* ccw4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_ccw) + roff) : nullptr;
    const uint4* opp4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_opp) + roff) : nullptr;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 lv = ep ? add_u4(lp[i], ep[i]) : lp[i];
        uint4 sum_v;
        if constexpr (WS == 4) sum_v = reduce4_ordered_u4(lv, ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
        else                   sum_v = reduce2_ordered_u4(lv, ld_cv_u4(cw4 + i), rank);
        s_buf[i] = sum_v;
        float fv[8];
        unpack8(sum_v, fv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
    }
    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);

    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* op = reinterpret_cast<uint4*>(d_out) + roff;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_buf[i], fv);
        unpack8(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(fv[k] * inv)) * wv[k];
        op[i] = pack8(ov);
    }
}

// Block-32 UE8M0 MXFP8 pack (1.93x wire compression on prefill!)
__global__ __launch_bounds__(256)
void k_pack_mxfp8(
    const __nv_bfloat16* __restrict__ d_a,
    const __nv_bfloat16* __restrict__ d_b,
    uint8_t* __restrict__ dst_wire,
    int cur_m, int D)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    const size_t rb = mxfp8_row_bytes(D);
    const __nv_bfloat16* a = d_a + static_cast<size_t>(row) * D;
    const __nv_bfloat16* b = d_b ? (d_b + static_cast<size_t>(row) * D) : nullptr;
    uint8_t* dst = dst_wire + static_cast<size_t>(row) * rb;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;

    for (int blk = wid; blk < n_blk; blk += 8) {
        int d = (blk << 5) + lane;
        float v = __bfloat162float(a[d]);
        if (b) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(b[d])));
        float amax = warp_max(fabsf(v));
        uint8_t sc_u8; float inv_sc;
        calc_ue8m0(amax, sc_u8, inv_sc);
        float q = v * inv_sc;
        float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
        if ((lane & 1) == 0) {
            uint32_t p2 = pack2_fp8(q, q_hi);
            *reinterpret_cast<uint16_t*>(dst + d) = static_cast<uint16_t>(p2);
        }
        if (lane == 0) dst[D + blk] = sc_u8;
    }
}

__global__ __launch_bounds__(256)
void k_reduce_rs4_mxfp8_repack(
    const uint8_t* __restrict__ s_self,
    const uint8_t* __restrict__ s_cw,
    const uint8_t* __restrict__ s_ccw,
    const uint8_t* __restrict__ s_opp,
    uint8_t* __restrict__ dst_ag,
    int sub_m, int D, int rank)
{
    const int row = blockIdx.x;
    if (row >= sub_m) return;
    const size_t rb = mxfp8_row_bytes(D);
    const size_t off = static_cast<size_t>(row) * rb;
    const uint8_t* p0 = (rank == 0) ? (s_self + off) : ((rank == 1) ? (s_ccw + off) : ((rank == 2) ? (s_opp + off) : (s_cw + off)));
    const uint8_t* p1 = (rank == 0) ? (s_cw   + off) : ((rank == 1) ? (s_self + off): ((rank == 2) ? (s_ccw + off) : (s_opp + off)));
    const uint8_t* p2 = (rank == 0) ? (s_opp  + off) : ((rank == 1) ? (s_cw  + off) : ((rank == 2) ? (s_self + off): (s_ccw + off)));
    const uint8_t* p3 = (rank == 0) ? (s_ccw  + off) : ((rank == 1) ? (s_opp + off) : ((rank == 2) ? (s_cw  + off) : (s_self + off)));
    uint8_t* dst = dst_ag + off;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int d = (blk << 5) + lane;
        auto rd = [&](const uint8_t* p) -> float {
            float sc = ue8m0_f(p[D + blk]);
            uint16_t u16 = *reinterpret_cast<const uint16_t*>(p + (d & ~1));
            float2 fp = unpack2_fp8(u16);
            return ((lane & 1) ? fp.y : fp.x) * sc;
        };
        float sum = (rd(p0) + rd(p1)) + (rd(p2) + rd(p3));
        float amax = warp_max(fabsf(sum));
        uint8_t sc_u8; float inv_sc;
        calc_ue8m0(amax, sc_u8, inv_sc);
        float q = sum * inv_sc;
        float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
        if ((lane & 1) == 0) {
            *reinterpret_cast<uint16_t*>(dst + d) = static_cast<uint16_t>(pack2_fp8(q, q_hi));
        }
        if (lane == 0) dst[D + blk] = sc_u8;
    }
}

__global__ __launch_bounds__(256)
void k_unpack_ag4_mxfp8_post_norm(
    const uint8_t* __restrict__ ag_loc,
    const uint8_t* __restrict__ ag_cw,
    const uint8_t* __restrict__ ag_ccw,
    const uint8_t* __restrict__ ag_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_out,
    int sub_m, int D, float eps, int rank)
{
    const int row = blockIdx.x;
    if (row >= 4 * sub_m) return;
    const int src_rank = row / sub_m;
    const int r_loc = row - src_rank * sub_m;
    const int d_rk = (src_rank - rank + 4) & 3;
    const uint8_t* bp = (d_rk == 0) ? ag_loc : ((d_rk == 1) ? ag_cw : ((d_rk == 3) ? ag_ccw : ag_opp));
    const size_t rb = mxfp8_row_bytes(D);
    const uint8_t* rp = bp + static_cast<size_t>(r_loc) * rb;

    __shared__ __align__(16) __nv_bfloat16 s_buf[4096];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;
    float sq = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int d = (blk << 5) + lane;
        float sc = ue8m0_f(rp[D + blk]);
        uint16_t u16 = *reinterpret_cast<const uint16_t*>(rp + (d & ~1));
        float2 fp = unpack2_fp8(u16);
        __nv_bfloat16 bf = __float2bfloat16_rn(((lane & 1) ? fp.y : fp.x) * sc);
        s_buf[d] = bf;
        float fv = __bfloat162float(bf);
        sq = fmaf(fv, fv, sq);
    }
    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    const int d8 = D >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* op = reinterpret_cast<uint4*>(d_out) + static_cast<size_t>(row) * d8;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(reinterpret_cast<const uint4*>(s_buf)[i], fv);
        unpack8(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(fv[k] * inv)) * wv[k];
        op[i] = pack8(ov);
    }
}

__global__ __launch_bounds__(256)
void k_unpack_mxfp8_reduce2_post_norm(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    const uint8_t* __restrict__ d_peer_wire,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_out,
    int cur_m, int D, float eps, int rank)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    const size_t rb = mxfp8_row_bytes(D);
    const __nv_bfloat16* lp = d_local + static_cast<size_t>(row) * D;
    const __nv_bfloat16* ep = d_extra ? (d_extra + static_cast<size_t>(row) * D) : nullptr;
    const uint8_t* rp = d_peer_wire + static_cast<size_t>(row) * rb;

    __shared__ __align__(16) __nv_bfloat16 s_buf[4096];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;
    float sq = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int d = (blk << 5) + lane;
        float lv = __bfloat162float(lp[d]);
        if (ep) lv = __bfloat162float(__float2bfloat16_rn(lv + __bfloat162float(ep[d])));
        float sc = ue8m0_f(rp[D + blk]);
        uint16_t u16 = *reinterpret_cast<const uint16_t*>(rp + (d & ~1));
        float2 fp = unpack2_fp8(u16);
        float pv = ((lane & 1) ? fp.y : fp.x) * sc;
        float a = (rank == 0) ? lv : pv;
        float b = (rank == 0) ? pv : lv;
        __nv_bfloat16 bf = __float2bfloat16_rn(a + b);
        s_buf[d] = bf;
        float fv = __bfloat162float(bf);
        sq = fmaf(fv, fv, sq);
    }
    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    const int d8 = D >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* op = reinterpret_cast<uint4*>(d_out) + static_cast<size_t>(row) * d8;
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(reinterpret_cast<const uint4*>(s_buf)[i], fv);
        unpack8(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(fv[k] * inv)) * wv[k];
        op[i] = pack8(ov);
    }
}

template <int WS>
__global__ __launch_bounds__(256)
void k_ring_allgather_small(
    void* __restrict__ d_send_dst, const void* __restrict__ d_local,
    const void* __restrict__ d_cw, const void* __restrict__ d_ccw, const void* __restrict__ d_opp,
    void* __restrict__ d_out_all, size_t n_u4, int rank,
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes)
{
    const uint4* lp = reinterpret_cast<const uint4*>(d_local);
    uint4* sp = reinterpret_cast<uint4*>(d_send_dst);
    for (size_t i = threadIdx.x; i < n_u4; i += 256) st_wt_u4(sp + i, lp[i]);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        ring_signal_and_wait(ctrl, slot, nbytes, kRingOpXchg);
    }
    __syncthreads();
    uint4* out = reinterpret_cast<uint4*>(d_out_all);
    for (size_t i = threadIdx.x; i < n_u4; i += 256) {
        out[static_cast<size_t>(rank) * n_u4 + i] = lp[i];
        if constexpr (WS == 4) {
            out[static_cast<size_t>((rank + 1) & 3) * n_u4 + i] = ld_cv_u4(reinterpret_cast<const uint4*>(d_cw) + i);
            out[static_cast<size_t>((rank + 3) & 3) * n_u4 + i] = ld_cv_u4(reinterpret_cast<const uint4*>(d_ccw) + i);
            out[static_cast<size_t>((rank + 2) & 3) * n_u4 + i] = ld_cv_u4(reinterpret_cast<const uint4*>(d_opp) + i);
        } else {
            out[static_cast<size_t>(rank ^ 1) * n_u4 + i] = ld_cv_u4(reinterpret_cast<const uint4*>(d_cw) + i);
        }
    }
}

// Lossless Exact BF16 RS4 Scatter: packs slices for CW, CCW, and OPP into SendCw & SendCcw!
__global__ __launch_bounds__(256)
void k_bf16_rs4_scatter(
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    uint8_t* __restrict__ d_send_cw,
    uint8_t* __restrict__ d_send_ccw,
    size_t S_bytes, size_t s0_bytes, int rank)
{
    const size_t S_u4  = S_bytes >> 4;
    const size_t s0_u4 = s0_bytes >> 4;
    const size_t s1_u4 = S_u4 - s0_u4;
    const int r_cw  = (rank + 1) & 3;
    const int r_ccw = (rank + 3) & 3;
    const int r_opp = (rank + 2) & 3;

    const uint4* lp = reinterpret_cast<const uint4*>(d_local);
    const uint4* ep = d_extra ? reinterpret_cast<const uint4*>(d_extra) : nullptr;
    uint4* scw  = reinterpret_cast<uint4*>(d_send_cw);
    uint4* sccw = reinterpret_cast<uint4*>(d_send_ccw);

    auto load_v = [&](size_t idx) -> uint4 {
        uint4 v = lp[idx];
        if (ep) v = add_u4(v, ep[idx]);
        return v;
    };

    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < S_u4; i += static_cast<size_t>(gridDim.x) * 256) {
        st_wt_u4(scw + i, load_v(static_cast<size_t>(r_cw) * S_u4 + i));
        st_wt_u4(sccw + i, load_v(static_cast<size_t>(r_ccw) * S_u4 + i));
        if (i < s0_u4) {
            st_wt_u4(scw + S_u4 + i, load_v(static_cast<size_t>(r_opp) * S_u4 + i));
        } else if (i - s0_u4 < s1_u4) {
            st_wt_u4(sccw + S_u4 + (i - s0_u4), load_v(static_cast<size_t>(r_opp) * S_u4 + i));
        }
    }
}

// Lossless Exact BF16 RS4 Local Reduce (exact rank-ordered [0,1,2,3] -> SendCw[s_ag]!)
__global__ __launch_bounds__(256)
void k_bf16_rs4_reduce_to_ag(
    const __nv_bfloat16* __restrict__ d_local_self,
    const __nv_bfloat16* __restrict__ d_extra_self,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    void* __restrict__ d_ag_send,
    size_t S_u4, int rank)
{
    const uint4* lp = reinterpret_cast<const uint4*>(d_local_self);
    const uint4* ep = d_extra_self ? reinterpret_cast<const uint4*>(d_extra_self) : nullptr;
    const uint4* cw = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* ccw = reinterpret_cast<const uint4*>(d_recv_ccw);
    const uint4* opp = reinterpret_cast<const uint4*>(d_recv_opp);
    uint4* dst = reinterpret_cast<uint4*>(d_ag_send);

    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < S_u4; i += static_cast<size_t>(gridDim.x) * 256) {
        uint4 loc = lp[i];
        if (ep) loc = add_u4(loc, ep[i]);
        uint4 sum = reduce4_ordered_u4(loc, ld_cv_u4(cw + i), ld_cv_u4(ccw + i), ld_cv_u4(opp + i), rank);
        st_wt_u4(dst + i, sum);
    }
}

// Lossless Exact BF16 AG4 Unpack + RMSNorm -> d_out[M, D]
__global__ __launch_bounds__(256)
void k_bf16_ag4_post_norm(
    const void* __restrict__ ag_loc,
    const void* __restrict__ ag_cw,
    const void* __restrict__ ag_ccw,
    const void* __restrict__ ag_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_out,
    int sub_m, int D, float eps, int rank)
{
    const int row = blockIdx.x;
    if (row >= 4 * sub_m) return;
    const int src_rank = row / sub_m;
    const int r_loc = row - src_rank * sub_m;
    const int d_rk = (src_rank - rank + 4) & 3;
    const void* bp = (d_rk == 0) ? ag_loc : ((d_rk == 1) ? ag_cw : ((d_rk == 3) ? ag_ccw : ag_opp));

    const int d8 = D >> 3;
    const uint4* rp = reinterpret_cast<const uint4*>(bp) + static_cast<size_t>(r_loc) * d8;
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* op = reinterpret_cast<uint4*>(d_out) + static_cast<size_t>(row) * d8;

    __shared__ __align__(16) uint4 s_u4[512]; // 3072 BF16 = 384 uint4 = 6 KiB
    float sq = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 v = (d_rk == 0) ? rp[i] : ld_cv_u4(rp + i);
        s_u4[i] = v;
        float fv[8]; unpack8(v, fv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sq = fmaf(fv[k], fv[k], sq);
    }
    const float tot = block_sum_256(sq);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < d8; i += 256) {
        float fv[8], wv[8], ov[8];
        unpack8(s_u4[i], fv);
        unpack8(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = __bfloat162float(__float2bfloat16_rn(fv[k] * inv)) * wv[k];
        op[i] = pack8(ov);
    }
}

static inline bool stream_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}

static inline bool use_prefill_ar_mxfp8() {
    static const bool en = []() {
        const char* e = std::getenv("HY41_PREFILL_AR_MXFP8");
        return (e && std::atoi(e) != 0);
    }();
    return en;
}

static inline bool use_dp_rs_bf16(int world_size) {
    const char* e = std::getenv("HY41_DP_RS_BF16");
    if (e && *e) return std::atoi(e) != 0;
    // Default exact 16-bit BF16 DP ReduceScatter on TP=2 (overlapped behind sh_dn_full_mx on comm_stream_!
    // Eliminates TP=2 MXFP8 RS quantization drift at negligible wall-time cost; HY41_DP_RS_BF16=0 opts in).
    return world_size == 2;
}

// DP-Prefill TP=4 MXFP8 ReduceScatter: scatter rank-destined MXFP8 slices into SendCw & SendCcw for kRingOpRS4!
__global__ __launch_bounds__(256)
void k_dp_rs4_pack_mxfp8_scatter(
    const __nv_bfloat16* __restrict__ d_full_in, // [4 * sub_m, D]
    uint8_t*             __restrict__ d_send_cw,
    uint8_t*             __restrict__ d_send_ccw,
    int sub_m, int D, size_t S, size_t s0, int rank)
{
    const int row_idx = blockIdx.x; // 0 .. 3*sub_m - 1 (skip self slice!)
    if (row_idx >= 3 * sub_m) return;
    const int dst_kind = row_idx / sub_m; // 0=CW, 1=CCW, 2=OPP
    const int r_loc    = row_idx - dst_kind * sub_m;
    const int r_cw     = (rank + 1) & 3;
    const int r_ccw    = (rank + 3) & 3;
    const int r_opp    = (rank + 2) & 3;
    const int src_rk   = (dst_kind == 0) ? r_cw : ((dst_kind == 1) ? r_ccw : r_opp);
    const int src_row  = src_rk * sub_m + r_loc;

    const int n_blk = D >> 5; // D / 32 (48 for D=1536)
    const size_t rb = mxfp8_row_bytes(D);
    const size_t row_byte_off = static_cast<size_t>(r_loc) * rb;

    __shared__ __align__(16) uint8_t s_row[2048]; // D=1536 -> rb=1584 B <= 2048 B!
    const uint4* rp = reinterpret_cast<const uint4*>(d_full_in) + static_cast<size_t>(src_row) * (D >> 3);

    for (int b = threadIdx.x >> 2; b < n_blk; b += 64) {
        const int sub = threadIdx.x & 3;
        float fv[8];
        unpack8(rp[b * 4 + sub], fv);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3]))),
                           fmaxf(fmaxf(fabsf(fv[4]), fabsf(fv[5])), fmaxf(fabsf(fv[6]), fabsf(fv[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        uint8_t sc_u8; float inv_sc;
        calc_ue8m0(amax, sc_u8, inv_sc);
        uint2 p2;
        p2.x = pack2_fp8(fv[0] * inv_sc, fv[1] * inv_sc) | (pack2_fp8(fv[2] * inv_sc, fv[3] * inv_sc) << 16);
        p2.y = pack2_fp8(fv[4] * inv_sc, fv[5] * inv_sc) | (pack2_fp8(fv[6] * inv_sc, fv[7] * inv_sc) << 16);
        *reinterpret_cast<uint2*>(s_row + b * 32 + sub * 8) = p2;
        if (sub == 0) s_row[D + b] = sc_u8;
    }
    for (int i = D + n_blk + threadIdx.x; i < static_cast<int>(rb); i += 256) s_row[i] = 0u;
    __syncthreads();

    const size_t rb_u4 = rb >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    if (dst_kind == 0) {
        uint4* dst = reinterpret_cast<uint4*>(d_send_cw + row_byte_off);
        for (size_t i = threadIdx.x; i < rb_u4; i += 256) st_wt_u4(dst + i, s4[i]);
    } else if (dst_kind == 1) {
        uint4* dst = reinterpret_cast<uint4*>(d_send_ccw + row_byte_off);
        for (size_t i = threadIdx.x; i < rb_u4; i += 256) st_wt_u4(dst + i, s4[i]);
    } else {
        for (size_t i = threadIdx.x; i < rb_u4; i += 256) {
            const size_t boff = row_byte_off + (i << 4);
            if (boff < s0) {
                st_wt_u4(reinterpret_cast<uint4*>(d_send_cw + S + boff), s4[i]);
            } else {
                st_wt_u4(reinterpret_cast<uint4*>(d_send_ccw + S + (boff - s0)), s4[i]);
            }
        }
    }
}

// DP-Prefill TP=4 MXFP8 ReduceScatter Local Reduce: coalesced 16B ld_cv_u4 -> SMEM (ZERO 1-byte DRAM reads!)
__global__ __launch_bounds__(256)
void k_dp_rs4_reduce_mxfp8_local(
    const __nv_bfloat16* __restrict__ d_self_bf16, // [sub_m, D]
    const uint8_t*       __restrict__ d_cw,
    const uint8_t*       __restrict__ d_ccw,
    const uint8_t*       __restrict__ d_opp,
    __nv_bfloat16*       __restrict__ d_loc_out,   // [sub_m, D]
    int sub_m, int D, int rank)
{
    const int r = blockIdx.x;
    if (r >= sub_m) return;
    const int tid   = threadIdx.x;
    const int n_blk = D >> 5;
    const size_t rb    = mxfp8_row_bytes(D);
    const size_t rb_u4 = rb >> 4;
    const size_t roff  = static_cast<size_t>(r) * rb;

    __shared__ __align__(16) uint8_t s_peers[3][2048];
    const uint4* gcw  = reinterpret_cast<const uint4*>(d_cw  + roff);
    const uint4* gccw = reinterpret_cast<const uint4*>(d_ccw + roff);
    const uint4* gopp = reinterpret_cast<const uint4*>(d_opp + roff);
    uint4* scw  = reinterpret_cast<uint4*>(s_peers[0]);
    uint4* sccw = reinterpret_cast<uint4*>(s_peers[1]);
    uint4* sopp = reinterpret_cast<uint4*>(s_peers[2]);
    for (size_t i = tid; i < rb_u4; i += 256) {
        scw[i]  = ld_cv_u4(gcw  + i);
        sccw[i] = ld_cv_u4(gccw + i);
        sopp[i] = ld_cv_u4(gopp + i);
    }
    __syncthreads();

    const uint4* self4 = reinterpret_cast<const uint4*>(d_self_bf16) + static_cast<size_t>(r) * (D >> 3);
    uint4*       out4  = reinterpret_cast<uint4*>(d_loc_out)         + static_cast<size_t>(r) * (D >> 3);

    for (int b = tid >> 2; b < n_blk; b += 64) {
        const int sub = tid & 3;
        float sl[8];
        unpack8(self4[b * 4 + sub], sl);

        auto load_peer = [&](const uint8_t* prow, float (&dst)[8]) {
            const float sc = ue8m0_f(prow[D + b]);
            const uint2 p2 = *reinterpret_cast<const uint2*>(prow + b * 32 + sub * 8);
            float2 a0 = unpack2_fp8(p2.x & 0xFFFFu), a1 = unpack2_fp8(p2.x >> 16);
            float2 a2 = unpack2_fp8(p2.y & 0xFFFFu), a3 = unpack2_fp8(p2.y >> 16);
            dst[0] = a0.x * sc; dst[1] = a0.y * sc; dst[2] = a1.x * sc; dst[3] = a1.y * sc;
            dst[4] = a2.x * sc; dst[5] = a2.y * sc; dst[6] = a3.x * sc; dst[7] = a3.y * sc;
        };
        float fcw[8], fccw[8], fopp[8], ov[8];
        load_peer(s_peers[0], fcw);
        load_peer(s_peers[1], fccw);
        load_peer(s_peers[2], fopp);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float r0, r1, r2, r3;
            if (rank == 0)      { r0 = sl[k];   r1 = fcw[k];  r2 = fopp[k]; r3 = fccw[k]; }
            else if (rank == 1) { r0 = fccw[k]; r1 = sl[k];   r2 = fcw[k];  r3 = fopp[k]; }
            else if (rank == 2) { r0 = fopp[k]; r1 = fccw[k]; r2 = sl[k];   r3 = fcw[k];  }
            else                { r0 = fcw[k];  r1 = fopp[k]; r2 = fccw[k]; r3 = sl[k];   }
            ov[k] = (r0 + r1) + (r2 + r3);
        }
        out4[b * 4 + sub] = pack8(ov);
    }
}

// DP-Prefill TP=2 MXFP8 ReduceScatter Local Reduce: coalesced 16B ld_cv_u4 -> SMEM!
__global__ __launch_bounds__(256)
void k_dp_rs2_reduce_mxfp8_local(
    const __nv_bfloat16* __restrict__ d_self_bf16,
    const uint8_t*       __restrict__ d_peer_mx,
    __nv_bfloat16*       __restrict__ d_loc_out,
    int sub_m, int D)
{
    const int r = blockIdx.x;
    if (r >= sub_m) return;
    const int tid   = threadIdx.x;
    const int n_blk = D >> 5;
    const size_t rb    = mxfp8_row_bytes(D);
    const size_t rb_u4 = rb >> 4;

    __shared__ __align__(16) uint8_t s_peer[2048];
    const uint4* gp = reinterpret_cast<const uint4*>(d_peer_mx + static_cast<size_t>(r) * rb);
    uint4*       sp = reinterpret_cast<uint4*>(s_peer);
    for (size_t i = tid; i < rb_u4; i += 256) sp[i] = ld_cv_u4(gp + i);
    __syncthreads();

    const uint4* self4 = reinterpret_cast<const uint4*>(d_self_bf16) + static_cast<size_t>(r) * (D >> 3);
    uint4*       out4  = reinterpret_cast<uint4*>(d_loc_out)         + static_cast<size_t>(r) * (D >> 3);

    for (int b = tid >> 2; b < n_blk; b += 64) {
        const int sub = tid & 3;
        float sl[8], ov[8];
        unpack8(self4[b * 4 + sub], sl);
        const float sc = ue8m0_f(s_peer[D + b]);
        const uint2 p2 = *reinterpret_cast<const uint2*>(s_peer + b * 32 + sub * 8);
        float2 a0 = unpack2_fp8(p2.x & 0xFFFFu), a1 = unpack2_fp8(p2.x >> 16);
        float2 a2 = unpack2_fp8(p2.y & 0xFFFFu), a3 = unpack2_fp8(p2.y >> 16);
        ov[0] = sl[0] + a0.x * sc; ov[1] = sl[1] + a0.y * sc;
        ov[2] = sl[2] + a1.x * sc; ov[3] = sl[3] + a1.y * sc;
        ov[4] = sl[4] + a2.x * sc; ov[5] = sl[5] + a2.y * sc;
        ov[6] = sl[6] + a3.x * sc; ov[7] = sl[7] + a3.y * sc;
        out4[b * 4 + sub] = pack8(ov);
    }
}

// DP-Prefill Exact BF16 ReduceScatter Local Reduce (TP=2 & TP=4, optional HY41_DP_RS_BF16=1!)
template <int WS>
__global__ __launch_bounds__(256)
void k_dp_rs_reduce_bf16_local(
    const __nv_bfloat16* __restrict__ d_self,
    const void* __restrict__ d_cw, const void* __restrict__ d_ccw, const void* __restrict__ d_opp,
    __nv_bfloat16* __restrict__ d_loc_out,
    size_t n_u4, int rank)
{
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n_u4) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(d_self);
    uint4* o4 = reinterpret_cast<uint4*>(d_loc_out);
    const uint4* cw4  = reinterpret_cast<const uint4*>(d_cw);
    const uint4* ccw4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_ccw) : nullptr;
    const uint4* opp4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_opp) : nullptr;
    if constexpr (WS == 4) o4[i] = reduce4_ordered_u4(s4[i], ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
    else                   o4[i] = reduce2_ordered_u4(s4[i], ld_cv_u4(cw4 + i), rank);
}

} // namespace

bool DirectComm::ring_bulk_ok() const noexcept {
    return (world_size_ == 2 || world_size_ == 4) && ring_active_ && d_ring_ctrl_ && d_send_[0] && d_recv_[0];
}

void DirectComm::ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) {
        if (d_local != d_out_all && nbytes > 0)
            HY41_CUDA_CHECK(cudaMemcpyAsync(d_out_all, d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const int slot = next_slot_ & 3;
    next_slot_ = (next_slot_ + 1) & 3;
    if (stream_capturing(stream)) ++capture_ring_ops_;
    else                          ++ring_expected_seq_;

    if ((nbytes & 15ULL) == 0 && nbytes <= buf_bytes_ &&
        (reinterpret_cast<uintptr_t>(d_local) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(d_out_all) & 15ULL) == 0) {
        size_t n_u4 = nbytes >> 4;
        if (is_roce_tp4()) {
            k_ring_allgather_small<4><<<1, 256, 0, stream>>>(
                d_send_[slot], d_local, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_out_all, n_u4, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        } else {
            k_ring_allgather_small<2><<<1, 256, 0, stream>>>(
                d_send_[slot], d_local, d_recv_[slot], nullptr, nullptr,
                d_out_all, n_u4, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        }
        return;
    }

    launch_copy_wt(d_send_[slot], d_local, nbytes, stream);
    k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
                                           static_cast<uint32_t>((nbytes + 15ULL) & ~15ULL), kRingOpXchg);
    uint8_t* dst = static_cast<uint8_t*>(d_out_all);
    HY41_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(rank_) * nbytes, d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
    if (is_roce_tp4()) {
        launch_copy_cv(dst + static_cast<size_t>((rank_ + 1) & 3) * nbytes, d_tp4_recv_[slot][0], nbytes, stream);
        launch_copy_cv(dst + static_cast<size_t>((rank_ + 3) & 3) * nbytes, d_tp4_recv_[slot][1], nbytes, stream);
        launch_copy_cv(dst + static_cast<size_t>((rank_ + 2) & 3) * nbytes, d_tp4_recv_[slot][2], nbytes, stream);
    } else {
        launch_copy_cv(dst + static_cast<size_t>(rank_ ^ 1) * nbytes, d_recv_[slot], nbytes, stream);
    }
}

void DirectComm::ring_allgather_bulk(const void* d_local, void* d_out_all, size_t slice_bytes, cudaStream_t stream) {
    if (world_size_ <= 1 || slice_bytes == 0) {
        if (d_local != d_out_all && slice_bytes > 0)
            HY41_CUDA_CHECK(cudaMemcpyAsync(d_out_all, d_local, slice_bytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    const uint8_t* src = static_cast<const uint8_t*>(d_local);
    uint8_t*       dst = static_cast<uint8_t*>(d_out_all);
    for (size_t off = 0; off < slice_bytes; off += cap) {
        const size_t cur = std::min(cap, slice_bytes - off);
        const uint32_t cur_pad = static_cast<uint32_t>((cur + 15ULL) & ~15ULL);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;

        launch_copy_wt(d_send_[slot], src + off, cur, stream);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), cur_pad, kRingOpXchg);
        HY41_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(rank_) * slice_bytes + off, src + off, cur, cudaMemcpyDeviceToDevice, stream));
        if (is_roce_tp4()) {
            launch_copy_cv(dst + static_cast<size_t>((rank_ + 1) & 3) * slice_bytes + off, d_tp4_recv_[slot][0], cur, stream);
            launch_copy_cv(dst + static_cast<size_t>((rank_ + 3) & 3) * slice_bytes + off, d_tp4_recv_[slot][1], cur, stream);
            launch_copy_cv(dst + static_cast<size_t>((rank_ + 2) & 3) * slice_bytes + off, d_tp4_recv_[slot][2], cur, stream);
        } else {
            launch_copy_cv(dst + static_cast<size_t>(rank_ ^ 1) * slice_bytes + off, d_recv_[slot], cur, stream);
        }
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += slice_bytes;
}

void DirectComm::ring_shift_right_raw(const void* d_send_src, void* d_recv_dst, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    const uint8_t* src = static_cast<const uint8_t*>(d_send_src);
    uint8_t*       dst = static_cast<uint8_t*>(d_recv_dst);
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const uint32_t cur_pad = static_cast<uint32_t>((cur + 15ULL) & ~15ULL);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;

        launch_copy_wt(d_send_[slot], src + off, cur, stream);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), cur_pad, kRingOpXchg);
        // Rank (rank_ - 1 + TP) % TP is CCW on TP=4 (d_tp4_recv_[slot][1]) and peer on TP=2 (d_recv_[slot])!
        const void* peer_src = is_roce_tp4() ? d_tp4_recv_[slot][1] : d_recv_[slot];
        launch_copy_cv(dst + off, peer_src, cur, stream);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

void DirectComm::ring_reduce_scatter_bf16(
    const __nv_bfloat16* d_full_in,
    __nv_bfloat16*       d_loc_out,
    int M_loc, int D, cudaStream_t stream)
{
    if (world_size_ <= 1 || M_loc <= 0) {
        if (d_full_in != d_loc_out && M_loc > 0)
            HY41_CUDA_CHECK(cudaMemcpyAsync(d_loc_out, d_full_in, static_cast<size_t>(M_loc) * D * 2, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const bool capturing = stream_capturing(stream);
    const bool use_bf16  = use_dp_rs_bf16(world_size_) || (D > 1920) || ((D & 31) != 0);
    const size_t rb_mx   = mxfp8_row_bytes(D);

    if (is_roce_tp4()) {
        if (!use_bf16) {
            const size_t S  = static_cast<size_t>(M_loc) * rb_mx;
            const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
            if (S + s0 <= buf_bytes_) {
                const int slot  = next_slot_ & 3;
                next_slot_      = (next_slot_ + 1) & 3;
                if (capturing) ++capture_ring_ops_;
                else           ++ring_expected_seq_;

                k_dp_rs4_pack_mxfp8_scatter<<<3 * M_loc, 256, 0, stream>>>(
                    d_full_in, static_cast<uint8_t*>(d_send_[slot]), static_cast<uint8_t*>(d_tp4_send_ccw_[slot]),
                    M_loc, D, S, s0, rank_);
                k_comm_ring_xchg<<<1, 32, 0, stream>>>(
                    static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
                    static_cast<uint32_t>(S), kRingOpRS4);
                k_dp_rs4_reduce_mxfp8_local<<<M_loc, 256, 0, stream>>>(
                    d_full_in + static_cast<size_t>(rank_) * M_loc * D,
                    static_cast<const uint8_t*>(d_tp4_recv_[slot][0]),
                    static_cast<const uint8_t*>(d_tp4_recv_[slot][1]),
                    static_cast<const uint8_t*>(d_tp4_recv_[slot][2]),
                    d_loc_out, M_loc, D, rank_);
                stats_.allreduce_calls++;
                stats_.allreduce_bytes += S;
                return;
            }
        }
        // Exact BF16 RS4 path (also fallback for huge M_loc)
        const size_t S = static_cast<size_t>(M_loc) * D * sizeof(__nv_bfloat16);
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        if (S + s0 <= buf_bytes_) {
            const int slot = next_slot_ & 3;
            next_slot_ = (next_slot_ + 1) & 3;
            if (capturing) ++capture_ring_ops_;
            else           ++ring_expected_seq_;
            const size_t S_u4 = S >> 4;
            const int grid = static_cast<int>(std::min<size_t>(192ULL, (S_u4 + 255ULL) / 256ULL));
            k_bf16_rs4_scatter<<<grid, 256, 0, stream>>>(
                d_full_in, nullptr, static_cast<uint8_t*>(d_send_[slot]), static_cast<uint8_t*>(d_tp4_send_ccw_[slot]),
                S, s0, rank_);
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
                static_cast<uint32_t>(S), kRingOpRS4);
            k_dp_rs_reduce_bf16_local<4><<<static_cast<int>((S_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_full_in + static_cast<size_t>(rank_) * M_loc * D,
                d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_loc_out, S_u4, rank_);
            stats_.allreduce_calls++;
            stats_.allreduce_bytes += S;
            return;
        }
    }

    // TP=2 ReduceScatter (1 single kRingOpXchg exchanging peer's slice!)
    const int peer_rk = rank_ ^ 1;
    const __nv_bfloat16* peer_in = d_full_in + static_cast<size_t>(peer_rk) * M_loc * D;
    const __nv_bfloat16* self_in = d_full_in + static_cast<size_t>(rank_) * M_loc * D;
    if (!use_bf16 && static_cast<size_t>(M_loc) * rb_mx <= buf_bytes_) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        k_pack_mxfp8<<<M_loc, 256, 0, stream>>>(peer_in, nullptr, static_cast<uint8_t*>(d_send_[slot]), M_loc, D);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
            static_cast<uint32_t>(static_cast<size_t>(M_loc) * rb_mx), kRingOpXchg);
        k_dp_rs2_reduce_mxfp8_local<<<M_loc, 256, 0, stream>>>(
            self_in, static_cast<const uint8_t*>(d_recv_[slot]), d_loc_out, M_loc, D);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M_loc) * rb_mx;
        return;
    }

    // Exact BF16 chunked TP=2 ReduceScatter fallback
    const int max_m = static_cast<int>(buf_bytes_ / (static_cast<size_t>(D) * 2));
    for (int r0 = 0; r0 < M_loc; r0 += max_m) {
        const int cur_m = std::min(max_m, M_loc - r0);
        const size_t cbytes = static_cast<size_t>(cur_m) * D * 2;
        const size_t n_u4 = cbytes >> 4;
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], peer_in + static_cast<size_t>(r0) * D, n_u4);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(cbytes), kRingOpXchg);
        k_dp_rs_reduce_bf16_local<2><<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
            self_in + static_cast<size_t>(r0) * D, d_recv_[slot], nullptr, nullptr,
            d_loc_out + static_cast<size_t>(r0) * D, n_u4, rank_);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += static_cast<size_t>(M_loc) * D * 2;
}

void DirectComm::ring_broadcast_raw(int root, void* d_buf, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const uint32_t cur_pad = static_cast<uint32_t>((cur + 15ULL) & ~15ULL);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;

        if (rank_ == root) {
            launch_copy_wt(d_send_[slot], static_cast<const uint8_t*>(d_buf) + off, cur, stream);
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), cur_pad, kRingOpXchg);
        if (rank_ != root) {
            const void* src = nullptr;
            if (is_roce_tp4()) {
                int rel = (root - rank_ + 4) & 3;
                src = (rel == 1) ? d_tp4_recv_[slot][0] : ((rel == 3) ? d_tp4_recv_[slot][1] : d_tp4_recv_[slot][2]);
            } else {
                src = d_recv_[slot];
            }
            launch_copy_cv(static_cast<uint8_t*>(d_buf) + off, src, cur, stream);
        }
    }
}

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    const bool capturing = stream_capturing(stream);

    if (d_ring_bar_ && nbytes <= 524288ULL && nbytes <= buf_bytes_ &&
        (nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t total_u4 = nbytes >> 4;
        const int num_ctas = static_cast<int>(std::min<size_t>(24ULL, std::max<size_t>(1ULL, (total_u4 + 255ULL) / 256ULL)));
        if (is_roce_tp4()) {
            k_ring_ar_inplace_mcta<4><<<num_ctas, 256, 0, stream>>>(
                d_send_[slot], d_buf, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                total_u4, num_ctas, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_,
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        } else {
            k_ring_ar_inplace_mcta<2><<<num_ctas, 256, 0, stream>>>(
                d_send_[slot], d_buf, d_recv_[slot], nullptr, nullptr,
                total_u4, num_ctas, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_,
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return;
    }

    const size_t cap = buf_bytes_ & ~size_t{255};
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const size_t cnt = cur / sizeof(__nv_bfloat16);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t n_u4 = cur >> 4;
        k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], reinterpret_cast<const uint8_t*>(d_buf) + off, n_u4);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>((cur + 15ULL) & ~15ULL), kRingOpXchg);
        const int grid = static_cast<int>(((cnt >> 3) + 255) / 256);
        if (is_roce_tp4()) {
            k_reduce_bf16_ordered<4><<<grid, 256, 0, stream>>>(
                d_buf + off / 2, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2], cnt, rank_);
        } else {
            k_reduce_bf16_ordered<2><<<grid, 256, 0, stream>>>(
                d_buf + off / 2, d_recv_[slot], nullptr, nullptr, cnt, rank_);
        }
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

void DirectComm::allreduce_post_norm_bf16(
    const __nv_bfloat16* d_local,
    const __nv_bfloat16* d_extra_local,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16*       d_out,
    int M, int hidden, float eps, cudaStream_t stream)
{
    if (world_size_ <= 1) {
        if (d_extra_local) kernels::launch_add_rms_norm(d_local, d_extra_local, d_norm_w, d_out, M, hidden, eps, stream);
        else               kernels::launch_rms_norm(d_local, d_norm_w, d_out, M, hidden, eps, stream);
        return;
    }

    const size_t nbytes = static_cast<size_t>(M) * hidden * sizeof(__nv_bfloat16);
    const bool capturing = stream_capturing(stream);

    // 1-Launch Cooperative-Barrier fast path for Decode & DFly2.1 Verify (M = 1..16)!
    if (M <= 16 && d_ring_bar_ && nbytes <= buf_bytes_) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        if (is_roce_tp4()) {
            k_coop_ar_post_norm<4><<<M, 256, 0, stream>>>(
                d_send_[slot], d_local, d_extra_local,
                d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_norm_w, d_out, M, hidden, eps, rank_,
                static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        } else {
            k_coop_ar_post_norm<2><<<M, 256, 0, stream>>>(
                d_send_[slot], d_local, d_extra_local,
                d_recv_[slot], nullptr, nullptr,
                d_norm_w, d_out, M, hidden, eps, rank_,
                static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return;
    }

    // Prefill path (M > 16): Lossless Exact BF16 RS4+AG4 on TP=4 (3.4x less wire traffic, 100% lossless!)
    if (!use_prefill_ar_mxfp8() && is_roce_tp4() && (M % 4 == 0)) {
        const int sub_m = M / 4;
        const size_t S = static_cast<size_t>(sub_m) * hidden * sizeof(__nv_bfloat16);
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        if (S + s0 <= buf_bytes_) {
            const int s_rs = next_slot_ & 3;
            const int s_ag = (next_slot_ + 1) & 3;
            next_slot_ = (next_slot_ + 2) & 3;
            if (capturing) capture_ring_ops_ += 2;
            else           ring_expected_seq_ += 2;

            const size_t S_u4 = S >> 4;
            const int grid = static_cast<int>(std::min<size_t>(192ULL, (S_u4 + 255ULL) / 256ULL));
            k_bf16_rs4_scatter<<<grid, 256, 0, stream>>>(
                d_local, d_extra_local,
                static_cast<uint8_t*>(d_send_[s_rs]),
                static_cast<uint8_t*>(d_tp4_send_ccw_[s_rs]),
                S, s0, rank_);
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs),
                static_cast<uint32_t>(S), kRingOpRS4);

            const __nv_bfloat16* self_loc = d_local + static_cast<size_t>(rank_) * sub_m * hidden;
            const __nv_bfloat16* self_ext = d_extra_local ? (d_extra_local + static_cast<size_t>(rank_) * sub_m * hidden) : nullptr;
            k_bf16_rs4_reduce_to_ag<<<grid, 256, 0, stream>>>(
                self_loc, self_ext,
                d_tp4_recv_[s_rs][0], d_tp4_recv_[s_rs][1], d_tp4_recv_[s_rs][2],
                d_send_[s_ag], S_u4, rank_);
            k_comm_ring_xchg<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag),
                static_cast<uint32_t>(S), kRingOpXchg);
            k_bf16_ag4_post_norm<<<M, 256, 0, stream>>>(
                d_send_[s_ag],
                d_tp4_recv_[s_ag][0], d_tp4_recv_[s_ag][1], d_tp4_recv_[s_ag][2],
                d_norm_w, d_out, sub_m, hidden, eps, rank_);
            stats_.allreduce_calls++;
            stats_.allreduce_bytes += S * 2;
            return;
        }
    }

    // Optional MXFP8 path (when HY41_PREFILL_AR_MXFP8=1)
    const size_t rb_mx = mxfp8_row_bytes(hidden);
    if (use_prefill_ar_mxfp8() && is_roce_tp4() && (M % 4 == 0) && static_cast<size_t>(M) * rb_mx <= buf_bytes_) {
        const int sub_m = M / 4;
        const uint32_t slice_bytes = static_cast<uint32_t>(static_cast<size_t>(sub_m) * rb_mx);
        const int s_rs = next_slot_ & 3;
        const int s_ag = (next_slot_ + 1) & 3;
        next_slot_ = (next_slot_ + 2) & 3;
        if (capturing) capture_ring_ops_ += 2;
        else           ring_expected_seq_ += 2;

        k_pack_mxfp8<<<M, 256, 0, stream>>>(d_local, d_extra_local, static_cast<uint8_t*>(d_send_[s_rs]), M, hidden);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs), slice_bytes, kRingOpRS4);

        const uint8_t* self_slice = static_cast<const uint8_t*>(d_send_[s_rs]) + static_cast<size_t>(rank_) * slice_bytes;
        k_reduce_rs4_mxfp8_repack<<<sub_m, 256, 0, stream>>>(
            self_slice,
            static_cast<const uint8_t*>(d_tp4_recv_[s_rs][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[s_rs][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[s_rs][2]),
            static_cast<uint8_t*>(d_send_[s_ag]), sub_m, hidden, rank_);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag), slice_bytes, kRingOpXchg);
        k_unpack_ag4_mxfp8_post_norm<<<M, 256, 0, stream>>>(
            static_cast<const uint8_t*>(d_send_[s_ag]),
            static_cast<const uint8_t*>(d_tp4_recv_[s_ag][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[s_ag][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[s_ag][2]),
            d_norm_w, d_out, sub_m, hidden, eps, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M) * rb_mx;
        return;
    }

    if (use_prefill_ar_mxfp8() && !is_roce_tp4() && static_cast<size_t>(M) * rb_mx <= buf_bytes_) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        k_pack_mxfp8<<<M, 256, 0, stream>>>(d_local, d_extra_local, static_cast<uint8_t*>(d_send_[slot]), M, hidden);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
                                               static_cast<uint32_t>(static_cast<size_t>(M) * rb_mx), kRingOpXchg);
        k_unpack_mxfp8_reduce2_post_norm<<<M, 256, 0, stream>>>(
            d_local, d_extra_local, static_cast<const uint8_t*>(d_recv_[slot]),
            d_norm_w, d_out, M, hidden, eps, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M) * rb_mx;
        return;
    }

    // Exact BF16 chunked fallback (handles arbitrary M and HY41_PREFILL_AR_BF16=1)
    const int max_m = static_cast<int>(buf_bytes_ / (static_cast<size_t>(hidden) * 2));
    for (int m0 = 0; m0 < M; m0 += max_m) {
        const int cur_m = std::min(max_m, M - m0);
        const size_t cbytes = static_cast<size_t>(cur_m) * hidden * 2;
        const size_t n_u4 = cbytes >> 4;
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const __nv_bfloat16* loc_p = d_local + static_cast<size_t>(m0) * hidden;
        const __nv_bfloat16* ext_p = d_extra_local ? (d_extra_local + static_cast<size_t>(m0) * hidden) : nullptr;
        if (ext_p) k_add_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], loc_p, ext_p, n_u4);
        else       k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], loc_p, n_u4);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
                                               static_cast<uint32_t>(cbytes), kRingOpXchg);
        if (is_roce_tp4()) {
            k_prefill_reduce_bf16_post_norm<4><<<cur_m, 256, 0, stream>>>(
                loc_p, ext_p, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_norm_w, d_out + static_cast<size_t>(m0) * hidden, cur_m, hidden, eps, rank_);
        } else {
            k_prefill_reduce_bf16_post_norm<2><<<cur_m, 256, 0, stream>>>(
                loc_p, ext_p, d_recv_[slot], nullptr, nullptr,
                d_norm_w, d_out + static_cast<size_t>(m0) * hidden, cur_m, hidden, eps, rank_);
        }
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

} // namespace hy41::comm
