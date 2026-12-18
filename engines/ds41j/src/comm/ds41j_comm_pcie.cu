// ============================================================================
// ds41j_comm_pcie.cu — Blackwell sm_120a Root-Complex-Staged PCIe P2P Engine
//
// Designed specifically for switchless PCIe Gen5 multi-GPU workstations
// (2x / 4x RTX PRO 6000 Blackwell Max-Q / Workstation, AMD Threadripper RC):
//  1. Small path (<= 256 KiB; decode M=1..25, DSpark, Engram 12 KiB/tok,
//     DCP=TP Indexer top-K merge):
//     - Fixed 32-CTA GPU-only staged P2P push (strictly 1 outbound + 1 inbound
//       peer per stage -> zero switchless PCIe root-complex collapse!).
//     - 128B sector-strided P2P flags (`kP2pFlagStrideU32 = 32`),
//       `st.release.sys.global.u32` / `ld.acquire.sys.global.u32`,
//       per-CTA device-resident monotonic sequence -> 100% CUDA-Graph safe!
//     - Exact fixed FP32 rank order `r0 + r1 (+ r2 + r3)` -> 0-ULP identical!
//  2. Bulk path (> 256 KiB; prefill M=32..2048):
//     - Staged 1-to-1 DMA Copy Engine (`cudaMemcpyPeerAsync` @ ~57 GB/s)
//       Reduce-Scatter + AllGather -> 2x less PCIe traffic on TP=4 prefill,
//       zero CPU `cudaStreamSynchronize`, exact fixed FP32 rank order!
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace ds41j::comm::pcie_detail {
namespace {

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_global_wt_u4(uint4* dst, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ uint4 ld_global_cv_u4(const uint4* src) {
    uint4 r;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(src) : "memory");
    return r;
}

__device__ __forceinline__ uint32_t add2_bf16_w2(uint32_t u0, uint32_t u1) {
    float f0a = __uint_as_float(u0 << 16);
    float f0b = __uint_as_float(u0 & 0xffff0000u);
    float f1a = __uint_as_float(u1 << 16);
    float f1b = __uint_as_float(u1 & 0xffff0000u);
    __nv_bfloat162 out = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ uint32_t add2_bf16_w4(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
    float a = ((__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
               __uint_as_float(u2 << 16)) + __uint_as_float(u3 << 16);
    float b = ((__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
               __uint_as_float(u2 & 0xffff0000u)) + __uint_as_float(u3 & 0xffff0000u);
    __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ uint4 reduce_u4_bf16_w2(uint4 a, uint4 b) {
    return make_uint4(
        add2_bf16_w2(a.x, b.x), add2_bf16_w2(a.y, b.y),
        add2_bf16_w2(a.z, b.z), add2_bf16_w2(a.w, b.w));
}

__device__ __forceinline__ uint4 reduce_u4_bf16_w4(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
    return make_uint4(
        add2_bf16_w4(r0.x, r1.x, r2.x, r3.x), add2_bf16_w4(r0.y, r1.y, r2.y, r3.y),
        add2_bf16_w4(r0.z, r1.z, r2.z, r3.z), add2_bf16_w4(r0.w, r1.w, r2.w, r3.w));
}

__device__ __forceinline__ uint4 reduce_u4_f32_w2(uint4 a, uint4 b) {
    float4 fa = *reinterpret_cast<const float4*>(&a);
    float4 fb = *reinterpret_cast<const float4*>(&b);
    float4 o = make_float4(fa.x + fb.x, fa.y + fb.y, fa.z + fb.z, fa.w + fb.w);
    return *reinterpret_cast<const uint4*>(&o);
}

__device__ __forceinline__ uint4 reduce_u4_f32_w4(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
    float4 f0 = *reinterpret_cast<const float4*>(&r0);
    float4 f1 = *reinterpret_cast<const float4*>(&r1);
    float4 f2 = *reinterpret_cast<const float4*>(&r2);
    float4 f3 = *reinterpret_cast<const float4*>(&r3);
    float4 o = make_float4(
        ((f0.x + f1.x) + f2.x) + f3.x,
        ((f0.y + f1.y) + f2.y) + f3.y,
        ((f0.z + f1.z) + f2.z) + f3.z,
        ((f0.w + f1.w) + f2.w) + f3.w);
    return *reinterpret_cast<const uint4*>(&o);
}

// Flag offset inside d_small_flags[dst_rank]:
//   [slot][src_rank][cta_id][kP2pFlagStrideU32]
__device__ __forceinline__ size_t small_flag_off(int slot, int src_rank, int cta_id) {
    return (static_cast<size_t>((slot * kMaxWorld + src_rank) * kMaxP2pCtas + cta_id)) * kP2pFlagStrideU32;
}

// Kernel argument bundle passed by value (zero host allocations, CUDA-Graph safe!)
struct P2pSmallArgs {
    void*     peer_recv_dst[kCommSlots][kMaxWorld]; // [slot][dst] = g.d_small_recv[dst][slot][rank]
    void*     my_recv_src[kCommSlots][kMaxWorld];   // [slot][src] = g.d_small_recv[rank][slot][src]
    uint32_t* peer_flags[kMaxWorld];                // [dst]       = g.d_small_flags[dst]
    uint32_t* my_flags;                             // g.d_small_flags[rank]
    uint32_t* my_cta_seq;                           // g.d_cta_seq[rank]
    int       rank;
};

static P2pSmallArgs make_small_args(const PcieCommGroup& g, int rank) {
    P2pSmallArgs a{};
    a.rank = rank;
    a.my_flags = g.d_small_flags[rank];
    a.my_cta_seq = g.d_cta_seq[rank];
    for (int p = 0; p < g.world_size; ++p) {
        a.peer_flags[p] = g.d_small_flags[p];
        for (int s = 0; s < kCommSlots; ++s) {
            a.peer_recv_dst[s][p] = g.d_small_recv[p][s][rank];
            a.my_recv_src[s][p]   = g.d_small_recv[rank][s][p];
        }
    }
    return a;
}

// ============================================================================
// 1. Small GPU-Only Staged PCIe P2P AllReduce (BF16 & FP32, W=2 & W=4)
//    Fixed kMaxP2pCtas=32 CTAs -> all CTAs advance d_cta_seq in lockstep,
//    100% CUDA-Graph replay safe, 0-ULP fixed r0+r1(+r2+r3) FP32 order!
// ============================================================================
template <int W, bool IsF32>
__global__ void __launch_bounds__(128, 4) k_p2p_small_allreduce(
    void* __restrict__ d_buf_v,
    size_t count,
    P2pSmallArgs a
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int r = a.rank;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = a.my_cta_seq[b * kP2pFlagStrideU32] + 1u;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & 1u);

    const size_t elem_bytes = IsF32 ? 4ULL : 2ULL;
    const size_t nbytes = count * elem_bytes;
    const size_t total_u4 = nbytes >> 4;
    const size_t tail_bytes = nbytes & 15ULL;

    const size_t lo = (total_u4 * static_cast<size_t>(b)) / kMaxP2pCtas;
    const size_t hi = (total_u4 * static_cast<size_t>(b + 1)) / kMaxP2pCtas;

    uint4* local_u4 = static_cast<uint4*>(d_buf_v);

    // Staged 1-outbound + 1-inbound push per stage (eliminates root-complex contention!)
#pragma unroll
    for (int stage = 1; stage < W; ++stage) {
        const int dst = (r + stage) & (W - 1);
        const int src = (r - stage + W) & (W - 1);

        uint4* dst_u4 = static_cast<uint4*>(a.peer_recv_dst[slot][dst]);
        for (size_t i = lo + tid; i < hi; i += blockDim.x) {
            st_global_wt_u4(dst_u4 + i, local_u4[i]);
        }
        if (b == 0 && tid == 0 && tail_bytes > 0) {
            const uint8_t* s_tail = static_cast<const uint8_t*>(d_buf_v) + (total_u4 << 4);
            uint8_t* d_tail = static_cast<uint8_t*>(a.peer_recv_dst[slot][dst]) + (total_u4 << 4);
            for (size_t k = 0; k < tail_bytes; ++k) d_tail[k] = s_tail[k];
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(a.peer_flags[dst] + small_flag_off(slot, r, b), seq);
            const uint32_t* wait_p = a.my_flags + small_flag_off(slot, src, b);
            while (static_cast<int32_t>(ld_acquire_sys_u32(wait_p) - seq) < 0) {}
        }
        __syncthreads();
    }

    // Exact fixed rank-order reduction: r0 + r1 (+ r2 + r3) in FP32!
    const uint4* recv0 = (r == 0) ? local_u4 : static_cast<const uint4*>(a.my_recv_src[slot][0]);
    const uint4* recv1 = (r == 1) ? local_u4 : static_cast<const uint4*>(a.my_recv_src[slot][1]);
    const uint4* recv2 = (W == 4) ? ((r == 2) ? local_u4 : static_cast<const uint4*>(a.my_recv_src[slot][2])) : nullptr;
    const uint4* recv3 = (W == 4) ? ((r == 3) ? local_u4 : static_cast<const uint4*>(a.my_recv_src[slot][3])) : nullptr;

    for (size_t i = lo + tid; i < hi; i += blockDim.x) {
        if constexpr (W == 2) {
            uint4 v0 = (r == 0) ? recv0[i] : ld_global_cv_u4(recv0 + i);
            uint4 v1 = (r == 1) ? recv1[i] : ld_global_cv_u4(recv1 + i);
            local_u4[i] = IsF32 ? reduce_u4_f32_w2(v0, v1) : reduce_u4_bf16_w2(v0, v1);
        } else {
            uint4 v0 = (r == 0) ? recv0[i] : ld_global_cv_u4(recv0 + i);
            uint4 v1 = (r == 1) ? recv1[i] : ld_global_cv_u4(recv1 + i);
            uint4 v2 = (r == 2) ? recv2[i] : ld_global_cv_u4(recv2 + i);
            uint4 v3 = (r == 3) ? recv3[i] : ld_global_cv_u4(recv3 + i);
            local_u4[i] = IsF32 ? reduce_u4_f32_w4(v0, v1, v2, v3) : reduce_u4_bf16_w4(v0, v1, v2, v3);
        }
    }

    if (b == 0 && tid == 0 && tail_bytes > 0) {
        const size_t base_el = (total_u4 << 4) / elem_bytes;
        if constexpr (IsF32) {
            float* out = static_cast<float*>(d_buf_v);
            const float* p0 = (r == 0) ? out : static_cast<const float*>(a.my_recv_src[slot][0]);
            const float* p1 = (r == 1) ? out : static_cast<const float*>(a.my_recv_src[slot][1]);
            const float* p2 = (W == 4) ? ((r == 2) ? out : static_cast<const float*>(a.my_recv_src[slot][2])) : nullptr;
            const float* p3 = (W == 4) ? ((r == 3) ? out : static_cast<const float*>(a.my_recv_src[slot][3])) : nullptr;
            for (size_t i = base_el; i < count; ++i) {
                if constexpr (W == 2) out[i] = p0[i] + p1[i];
                else out[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
            }
        } else {
            __nv_bfloat16* out = static_cast<__nv_bfloat16*>(d_buf_v);
            const __nv_bfloat16* p0 = (r == 0) ? out : static_cast<const __nv_bfloat16*>(a.my_recv_src[slot][0]);
            const __nv_bfloat16* p1 = (r == 1) ? out : static_cast<const __nv_bfloat16*>(a.my_recv_src[slot][1]);
            const __nv_bfloat16* p2 = (W == 4) ? ((r == 2) ? out : static_cast<const __nv_bfloat16*>(a.my_recv_src[slot][2])) : nullptr;
            const __nv_bfloat16* p3 = (W == 4) ? ((r == 3) ? out : static_cast<const __nv_bfloat16*>(a.my_recv_src[slot][3])) : nullptr;
            for (size_t i = base_el; i < count; ++i) {
                if constexpr (W == 2) {
                    out[i] = __float2bfloat16(__bfloat162float(p0[i]) + __bfloat162float(p1[i]));
                } else {
                    float s = ((__bfloat162float(p0[i]) + __bfloat162float(p1[i])) +
                               __bfloat162float(p2[i])) + __bfloat162float(p3[i]);
                    out[i] = __float2bfloat16(s);
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        a.my_cta_seq[b * kP2pFlagStrideU32] = seq;
    }
}

// ============================================================================
// 2. Small GPU-Only Staged PCIe P2P AllGather (bytes <= 256 KiB, CUDA-Graph safe!)
//    Each rank provides `d_in [nbytes]` -> writes `d_out_all [W * nbytes]`.
// ============================================================================
template <int W>
__global__ void __launch_bounds__(128, 4) k_p2p_small_allgather(
    const void* __restrict__ d_in_v,
    void* __restrict__ d_out_v,
    size_t nbytes,
    P2pSmallArgs a
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int r = a.rank;

    __shared__ uint32_t s_seq;
    if (tid == 0) s_seq = a.my_cta_seq[b * kP2pFlagStrideU32] + 1u;
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & 1u);

    const size_t total_u4 = nbytes >> 4;
    const size_t tail_bytes = nbytes & 15ULL;
    const size_t lo = (total_u4 * static_cast<size_t>(b)) / kMaxP2pCtas;
    const size_t hi = (total_u4 * static_cast<size_t>(b + 1)) / kMaxP2pCtas;

    const uint4* in_u4 = static_cast<const uint4*>(d_in_v);
    uint8_t* out_b = static_cast<uint8_t*>(d_out_v);

    // Copy own slice into d_out_all[r * nbytes]
    {
        uint4* own_dst = reinterpret_cast<uint4*>(out_b + static_cast<size_t>(r) * nbytes);
        if ((nbytes & 15ULL) == 0) {
            for (size_t i = lo + tid; i < hi; i += blockDim.x) own_dst[i] = in_u4[i];
        } else {
            const uint8_t* in_b = static_cast<const uint8_t*>(d_in_v);
            uint8_t* dst_b = out_b + static_cast<size_t>(r) * nbytes;
            const size_t blo = (nbytes * static_cast<size_t>(b)) / kMaxP2pCtas;
            const size_t bhi = (nbytes * static_cast<size_t>(b + 1)) / kMaxP2pCtas;
            for (size_t i = blo + tid; i < bhi; i += blockDim.x) dst_b[i] = in_b[i];
        }
    }

    // Staged 1-to-1 P2P push of own slice to all peers
#pragma unroll
    for (int stage = 1; stage < W; ++stage) {
        const int dst = (r + stage) & (W - 1);
        const int src = (r - stage + W) & (W - 1);

        uint4* dst_u4 = static_cast<uint4*>(a.peer_recv_dst[slot][dst]);
        for (size_t i = lo + tid; i < hi; i += blockDim.x) {
            st_global_wt_u4(dst_u4 + i, in_u4[i]);
        }
        if (b == 0 && tid == 0 && tail_bytes > 0) {
            const uint8_t* s_tail = static_cast<const uint8_t*>(d_in_v) + (total_u4 << 4);
            uint8_t* d_tail = static_cast<uint8_t*>(a.peer_recv_dst[slot][dst]) + (total_u4 << 4);
            for (size_t k = 0; k < tail_bytes; ++k) d_tail[k] = s_tail[k];
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(a.peer_flags[dst] + small_flag_off(slot, r, b), seq);
            const uint32_t* wait_p = a.my_flags + small_flag_off(slot, src, b);
            while (static_cast<int32_t>(ld_acquire_sys_u32(wait_p) - seq) < 0) {}
        }
        __syncthreads();

        // Copy received slice from src into d_out_all[src * nbytes]
        if ((nbytes & 15ULL) == 0) {
            const uint4* src_u4 = static_cast<const uint4*>(a.my_recv_src[slot][src]);
            uint4* dst_out = reinterpret_cast<uint4*>(out_b + static_cast<size_t>(src) * nbytes);
            for (size_t i = lo + tid; i < hi; i += blockDim.x) dst_out[i] = ld_global_cv_u4(src_u4 + i);
        } else {
            const uint8_t* src_b = static_cast<const uint8_t*>(a.my_recv_src[slot][src]);
            uint8_t* dst_out = out_b + static_cast<size_t>(src) * nbytes;
            const size_t blo = (nbytes * static_cast<size_t>(b)) / kMaxP2pCtas;
            const size_t bhi = (nbytes * static_cast<size_t>(b + 1)) / kMaxP2pCtas;
            for (size_t i = blo + tid; i < bhi; i += blockDim.x) dst_out[i] = src_b[i];
        }
    }

    __syncthreads();
    if (tid == 0) a.my_cta_seq[b * kP2pFlagStrideU32] = seq;
}

// ============================================================================
// 3. Small GPU-Only P2P Broadcast from Rank 0 (<= 256 KiB, CUDA-Graph safe!)
// ============================================================================
template <int W>
__global__ void __launch_bounds__(128, 4) k_p2p_small_bcast_r0(
    void* __restrict__ d_buf_v,
    size_t nbytes,
    P2pSmallArgs a
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int r = a.rank;

    __shared__ uint32_t s_seq;
    if (tid == 0) s_seq = a.my_cta_seq[b * kP2pFlagStrideU32] + 1u;
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & 1u);

    const size_t total_u4 = nbytes >> 4;
    const size_t tail_bytes = nbytes & 15ULL;
    const size_t lo = (total_u4 * static_cast<size_t>(b)) / kMaxP2pCtas;
    const size_t hi = (total_u4 * static_cast<size_t>(b + 1)) / kMaxP2pCtas;

    uint4* local_u4 = static_cast<uint4*>(d_buf_v);

    if (r == 0) {
        // Push sequentially to each peer (1 outbound stream at a time!) and collect acks
#pragma unroll
        for (int dst = 1; dst < W; ++dst) {
            uint4* dst_u4 = static_cast<uint4*>(a.peer_recv_dst[slot][dst]);
            for (size_t i = lo + tid; i < hi; i += blockDim.x) {
                st_global_wt_u4(dst_u4 + i, local_u4[i]);
            }
            if (b == 0 && tid == 0 && tail_bytes > 0) {
                const uint8_t* s_tail = static_cast<const uint8_t*>(d_buf_v) + (total_u4 << 4);
                uint8_t* d_tail = static_cast<uint8_t*>(a.peer_recv_dst[slot][dst]) + (total_u4 << 4);
                for (size_t k = 0; k < tail_bytes; ++k) d_tail[k] = s_tail[k];
            }
            __syncthreads();
            if (tid == 0) st_release_sys_u32(a.peer_flags[dst] + small_flag_off(slot, 0, b), seq);
            __syncthreads();
        }
        // Wait for all peers' acks so double-buffer slot is guaranteed safe for seq + 2!
        if (tid == 0) {
#pragma unroll
            for (int p = 1; p < W; ++p) {
                const uint32_t* ack_p = a.my_flags + small_flag_off(slot, p, b);
                while (static_cast<int32_t>(ld_acquire_sys_u32(ack_p) - seq) < 0) {}
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            const uint32_t* wait_p = a.my_flags + small_flag_off(slot, 0, b);
            while (static_cast<int32_t>(ld_acquire_sys_u32(wait_p) - seq) < 0) {}
        }
        __syncthreads();
        const uint4* src_u4 = static_cast<const uint4*>(a.my_recv_src[slot][0]);
        for (size_t i = lo + tid; i < hi; i += blockDim.x) local_u4[i] = ld_global_cv_u4(src_u4 + i);
        if (b == 0 && tid == 0 && tail_bytes > 0) {
            const uint8_t* s_tail = static_cast<const uint8_t*>(a.my_recv_src[slot][0]) + (total_u4 << 4);
            uint8_t* d_tail = static_cast<uint8_t*>(d_buf_v) + (total_u4 << 4);
            for (size_t k = 0; k < tail_bytes; ++k) d_tail[k] = s_tail[k];
        }
        __syncthreads();
        if (tid == 0) st_release_sys_u32(a.peer_flags[0] + small_flag_off(slot, r, b), seq);
        __syncthreads();
    }

    if (tid == 0) a.my_cta_seq[b * kP2pFlagStrideU32] = seq;
}

// ============================================================================
// 4. GPU-Only P2P Visibility Barrier (1 CTA, ~1.5 us, 100% CUDA-Graph safe!)
// ============================================================================
struct P2pBarArgs {
    uint32_t* peer_bar_flags[kMaxWorld];
    uint32_t* my_bar_flags;
    uint32_t* my_bar_seq;
    int       rank;
};

template <int W>
__global__ void k_p2p_gpu_barrier(P2pBarArgs a) {
    if (threadIdx.x != 0) return;
    const uint32_t seq = a.my_bar_seq[0] + 1u;
    const int r = a.rank;
    // Publish arrival to all peers with system-scope release (flushes prior KV stores!)
#pragma unroll
    for (int stage = 1; stage < W; ++stage) {
        const int dst = (r + stage) & (W - 1);
        st_release_sys_u32(a.peer_bar_flags[dst] + r * kP2pFlagStrideU32, seq);
    }
    // Wait for all peers with system-scope acquire (invalidates L1 for peer reads!)
#pragma unroll
    for (int stage = 1; stage < W; ++stage) {
        const int src = (r - stage + W) & (W - 1);
        const uint32_t* p = a.my_bar_flags + src * kP2pFlagStrideU32;
        while (static_cast<int32_t>(ld_acquire_sys_u32(p) - seq) < 0) {}
    }
    a.my_bar_seq[0] = seq;
}

// ============================================================================
// 5. Bulk Local Rank-Ordered Reduction Kernels (after Staged DMA Reduce-Scatter)
// ============================================================================
template <int W, bool IsF32>
__global__ void __launch_bounds__(256, 4) k_bulk_reduce_ordered(
    void* __restrict__ d_local_slice,
    const void* __restrict__ p0_v,
    const void* __restrict__ p1_v,
    const void* __restrict__ p2_v,
    const void* __restrict__ p3_v,
    size_t count
) {
    const size_t elem_bytes = IsF32 ? 4ULL : 2ULL;
    const size_t vec_elems = 16ULL / elem_bytes; // 8 for BF16, 4 for F32
    const size_t n_u4 = count / vec_elems;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        uint4* dst = static_cast<uint4*>(d_local_slice);
        const uint4* r0 = static_cast<const uint4*>(p0_v);
        const uint4* r1 = static_cast<const uint4*>(p1_v);
        if constexpr (W == 2) {
            dst[idx] = IsF32 ? reduce_u4_f32_w2(r0[idx], r1[idx])
                             : reduce_u4_bf16_w2(r0[idx], r1[idx]);
        } else {
            const uint4* r2 = static_cast<const uint4*>(p2_v);
            const uint4* r3 = static_cast<const uint4*>(p3_v);
            dst[idx] = IsF32 ? reduce_u4_f32_w4(r0[idx], r1[idx], r2[idx], r3[idx])
                             : reduce_u4_bf16_w4(r0[idx], r1[idx], r2[idx], r3[idx]);
        }
    }
    if (idx == 0 && (n_u4 * vec_elems) < count) {
        for (size_t i = n_u4 * vec_elems; i < count; ++i) {
            if constexpr (IsF32) {
                float* dst = static_cast<float*>(d_local_slice);
                const float* r0 = static_cast<const float*>(p0_v);
                const float* r1 = static_cast<const float*>(p1_v);
                if constexpr (W == 2) dst[i] = r0[i] + r1[i];
                else {
                    const float* r2 = static_cast<const float*>(p2_v);
                    const float* r3 = static_cast<const float*>(p3_v);
                    dst[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i];
                }
            } else {
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(d_local_slice);
                const __nv_bfloat16* r0 = static_cast<const __nv_bfloat16*>(p0_v);
                const __nv_bfloat16* r1 = static_cast<const __nv_bfloat16*>(p1_v);
                if constexpr (W == 2) {
                    dst[i] = __float2bfloat16(__bfloat162float(r0[i]) + __bfloat162float(r1[i]));
                } else {
                    const __nv_bfloat16* r2 = static_cast<const __nv_bfloat16*>(p2_v);
                    const __nv_bfloat16* r3 = static_cast<const __nv_bfloat16*>(p3_v);
                    dst[i] = __float2bfloat16(((__bfloat162float(r0[i]) + __bfloat162float(r1[i])) +
                                               __bfloat162float(r2[i])) + __bfloat162float(r3[i]));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_cast_f32_to_bf16(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16(in[i]);
}

// ============================================================================
// Bulk Staged DMA Reduce-Scatter + AllGather (> 256 KiB, ~57 GB/s Copy Engine)
// ============================================================================
template <typename T, bool IsF32>
static void bulk_allreduce_staged_dma(
    PcieCommGroup& g, int rank, T* d_buf, size_t count, cudaStream_t stream
) {
    const int W = g.world_size;
    const size_t max_slice_elems = kP2pBulkSliceBytes / sizeof(T);
    const size_t strip_cap = max_slice_elems * static_cast<size_t>(W);

    for (size_t base = 0; base < count; base += strip_cap) {
        const size_t cur = std::min(strip_cap, count - base);
        T* strip_buf = d_buf + base;

        // Partition `cur` into W slices aligned to 8 elements (16B for BF16, 32B for F32)
        size_t s_off[kMaxWorld]{};
        size_t s_len[kMaxWorld]{};
        const size_t aligned_chunk = ((cur + static_cast<size_t>(W) - 1) / static_cast<size_t>(W) + 7ULL) & ~7ULL;
        for (int p = 0; p < W; ++p) {
            s_off[p] = std::min(cur, static_cast<size_t>(p) * aligned_chunk);
            size_t end_p = std::min(cur, s_off[p] + aligned_chunk);
            s_len[p] = end_p - s_off[p];
        }

        // Acquire double-buffered bulk slot `bs` and ensure ALL peers finished previous GPU use of `bs`!
        const int bs = static_cast<int>(g.bulk_slot_seq[rank]++ & 1u);
        if (g.bulk_slot_used[bs][rank]) {
            CUDA_CHECK(cudaEventSynchronize(g.bulk_done_ev[bs][rank]));
            g.bulk_slot_used[bs][rank] = false;
        }
        g.host_barrier();

        // Publish strip pointer & record start event on our stream
        g.bulk_user_ptrs[bs][rank] = strip_buf;
        CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][rank][0], stream));
        g.host_barrier();

        // Phase 1: Staged 1-to-1 Reduce-Scatter (each rank gathers all partials for slice `rank`)
        for (int stage = 1; stage < W; ++stage) {
            const int dst = (rank + stage) & (W - 1);
            const int src = (rank - stage + W) & (W - 1);
            if (s_len[dst] > 0) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][dst][0], 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    g.d_bulk_recv[bs][dst][rank], g.device_ids[dst],
                    strip_buf + s_off[dst],       g.device_ids[rank],
                    s_len[dst] * sizeof(T), stream));
            }
            CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][rank][stage], stream));
            g.host_barrier();
            CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][src][stage], 0));
        }

        // Local exact rank-ordered FP32 reduction on own slice `rank`
        if (s_len[rank] > 0) {
            T* local_sl = strip_buf + s_off[rank];
            const void* p0 = (rank == 0) ? static_cast<const void*>(local_sl) : g.d_bulk_recv[bs][rank][0];
            const void* p1 = (rank == 1) ? static_cast<const void*>(local_sl) : g.d_bulk_recv[bs][rank][1];
            const void* p2 = (W == 4) ? ((rank == 2) ? static_cast<const void*>(local_sl) : g.d_bulk_recv[bs][rank][2]) : nullptr;
            const void* p3 = (W == 4) ? ((rank == 3) ? static_cast<const void*>(local_sl) : g.d_bulk_recv[bs][rank][3]) : nullptr;
            const size_t vec_elems = 16ULL / sizeof(T);
            const size_t n_u4 = (s_len[rank] + vec_elems - 1) / vec_elems;
            const int grid = static_cast<int>(std::max<size_t>(1, (n_u4 + 255ULL) / 256ULL));
            if (W == 2) {
                k_bulk_reduce_ordered<2, IsF32><<<grid, 256, 0, stream>>>(local_sl, p0, p1, nullptr, nullptr, s_len[rank]);
            } else {
                k_bulk_reduce_ordered<4, IsF32><<<grid, 256, 0, stream>>>(local_sl, p0, p1, p2, p3, s_len[rank]);
            }
        }
        CUDA_CHECK(cudaEventRecord(g.bulk_ev2[bs][rank][0], stream));
        g.host_barrier();

        // Phase 2: Staged 1-to-1 AllGather of reduced slices directly into peers' `strip_buf`
        for (int stage = 1; stage < W; ++stage) {
            const int dst = (rank + stage) & (W - 1);
            const int src = (rank - stage + W) & (W - 1);
            if (s_len[rank] > 0) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev2[bs][dst][0], 0));
                T* peer_dst = static_cast<T*>(g.bulk_user_ptrs[bs][dst]) + s_off[rank];
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    peer_dst, g.device_ids[dst],
                    strip_buf + s_off[rank], g.device_ids[rank],
                    s_len[rank] * sizeof(T), stream));
            }
            CUDA_CHECK(cudaEventRecord(g.bulk_ev2[bs][rank][stage], stream));
            g.host_barrier();
            CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev2[bs][src][stage], 0));
        }
        CUDA_CHECK(cudaEventRecord(g.bulk_done_ev[bs][rank], stream));
        g.bulk_slot_used[bs][rank] = true;
    }
}

} // namespace

// ============================================================================
// Public Entry Points (`ds41j::comm::pcie_detail`)
// ============================================================================

void allreduce_bf16_inplace(PcieCommGroup& g, int rank, __nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (g.world_size <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    if (nbytes <= kP2pSmallMaxBytes) {
        P2pSmallArgs a = make_small_args(g, rank);
        if (g.world_size == 2) {
            k_p2p_small_allreduce<2, false><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, count, a);
        } else {
            k_p2p_small_allreduce<4, false><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, count, a);
        }
    } else {
        bulk_allreduce_staged_dma<__nv_bfloat16, false>(g, rank, d_buf, count, stream);
    }
}

void allreduce_f32_inplace(PcieCommGroup& g, int rank, float* d_buf, size_t count, cudaStream_t stream) {
    if (g.world_size <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(float);
    if (nbytes <= kP2pSmallMaxBytes) {
        P2pSmallArgs a = make_small_args(g, rank);
        if (g.world_size == 2) {
            k_p2p_small_allreduce<2, true><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, count, a);
        } else {
            k_p2p_small_allreduce<4, true><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, count, a);
        }
    } else {
        bulk_allreduce_staged_dma<float, true>(g, rank, d_buf, count, stream);
    }
}

void allreduce_f32_to_bf16(PcieCommGroup& g, int rank, const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    if (g.world_size <= 1) {
        const int grid = static_cast<int>((count + 255ULL) / 256ULL);
        k_cast_f32_to_bf16<<<grid, 256, 0, stream>>>(d_in, d_out, count);
        return;
    }
    // Use temporary cast into d_out or reduce in-place on scratch; copy d_in -> d_bulk_recv[rank] scratch if needed
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(tmp, d_in, count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    allreduce_f32_inplace(g, rank, tmp, count, stream);
    const int grid = static_cast<int>((count + 255ULL) / 256ULL);
    k_cast_f32_to_bf16<<<grid, 256, 0, stream>>>(tmp, d_out, count);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(tmp);
}

void allgather_bytes_gpu(PcieCommGroup& g, int rank, const void* d_in, void* d_out_all, size_t nbytes_per_rank, cudaStream_t stream) {
    if (nbytes_per_rank == 0) return;
    if (g.world_size <= 1) {
        if (d_in != d_out_all) CUDA_CHECK(cudaMemcpyAsync(d_out_all, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (nbytes_per_rank <= kP2pSmallMaxBytes) {
        P2pSmallArgs a = make_small_args(g, rank);
        if (g.world_size == 2) {
            k_p2p_small_allgather<2><<<kMaxP2pCtas, 128, 0, stream>>>(d_in, d_out_all, nbytes_per_rank, a);
        } else {
            k_p2p_small_allgather<4><<<kMaxP2pCtas, 128, 0, stream>>>(d_in, d_out_all, nbytes_per_rank, a);
        }
        return;
    }

    // Bulk DMA staged AllGather (> 256 KiB, double-buffered slot-guarded!)
    const int W = g.world_size;
    const int bs = static_cast<int>(g.bulk_slot_seq[rank]++ & 1u);
    if (g.bulk_slot_used[bs][rank]) {
        CUDA_CHECK(cudaEventSynchronize(g.bulk_done_ev[bs][rank]));
        g.bulk_slot_used[bs][rank] = false;
    }
    g.host_barrier();

    uint8_t* out_b = static_cast<uint8_t*>(d_out_all);
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(rank) * nbytes_per_rank,
                               d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
    g.bulk_user_ptrs[bs][rank] = out_b;
    CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][rank][0], stream));
    g.host_barrier();

    for (int stage = 1; stage < W; ++stage) {
        const int dst = (rank + stage) & (W - 1);
        const int src = (rank - stage + W) & (W - 1);
        CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][dst][0], 0));
        uint8_t* peer_dst = static_cast<uint8_t*>(g.bulk_user_ptrs[bs][dst]) + static_cast<size_t>(rank) * nbytes_per_rank;
        CUDA_CHECK(cudaMemcpyPeerAsync(peer_dst, g.device_ids[dst], d_in, g.device_ids[rank], nbytes_per_rank, stream));
        CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][rank][stage], stream));
        g.host_barrier();
        CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][src][stage], 0));
    }
    CUDA_CHECK(cudaEventRecord(g.bulk_done_ev[bs][rank], stream));
    g.bulk_slot_used[bs][rank] = true;
}

void allgather_bf16(PcieCommGroup& g, int rank, const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream) {
    allgather_bytes_gpu(g, rank, d_in, d_out, count_per_rank * sizeof(__nv_bfloat16), stream);
}

static P2pSmallArgs make_bcast_args(const PcieCommGroup& g, int rank) {
    P2pSmallArgs a{};
    a.rank = rank;
    a.my_flags = g.d_bcast_flags[rank];
    a.my_cta_seq = g.d_bcast_seq[rank];
    for (int p = 0; p < g.world_size; ++p) {
        a.peer_flags[p] = g.d_bcast_flags[p];
        for (int s = 0; s < kCommSlots; ++s) {
            a.peer_recv_dst[s][p] = g.d_bcast_recv[p][s];
            a.my_recv_src[s][p]   = g.d_bcast_recv[rank][s];
        }
    }
    return a;
}

void bcast_bf16_from_r0(PcieCommGroup& g, int rank, __nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (g.world_size <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    if (nbytes <= kP2pSmallMaxBytes) {
        P2pSmallArgs a = make_bcast_args(g, rank);
        if (g.world_size == 2) {
            k_p2p_small_bcast_r0<2><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, nbytes, a);
        } else {
            k_p2p_small_bcast_r0<4><<<kMaxP2pCtas, 128, 0, stream>>>(d_buf, nbytes, a);
        }
        return;
    }

    // Bulk DMA broadcast from Rank 0 -> Ranks 1..W-1 (> 256 KiB, double-buffered slot-guarded!)
    const int W = g.world_size;
    const int bs = static_cast<int>(g.bulk_slot_seq[rank]++ & 1u);
    if (g.bulk_slot_used[bs][rank]) {
        CUDA_CHECK(cudaEventSynchronize(g.bulk_done_ev[bs][rank]));
        g.bulk_slot_used[bs][rank] = false;
    }
    g.host_barrier();

    g.bulk_user_ptrs[bs][rank] = d_buf;
    CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][rank][0], stream));
    g.host_barrier();

    if (rank == 0) {
        for (int dst = 1; dst < W; ++dst) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][dst][0], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(g.bulk_user_ptrs[bs][dst], g.device_ids[dst],
                                           d_buf, g.device_ids[0], nbytes, stream));
            CUDA_CHECK(cudaEventRecord(g.bulk_ev[bs][0][dst], stream));
        }
        g.host_barrier();
    } else {
        g.host_barrier();
        CUDA_CHECK(cudaStreamWaitEvent(stream, g.bulk_ev[bs][0][rank], 0));
    }
    CUDA_CHECK(cudaEventRecord(g.bulk_done_ev[bs][rank], stream));
    g.bulk_slot_used[bs][rank] = true;
}

void gpu_barrier(PcieCommGroup& g, int rank, cudaStream_t stream) {
    if (g.world_size <= 1) return;
    P2pBarArgs a{};
    a.rank = rank;
    a.my_bar_flags = g.d_bar_flags[rank];
    a.my_bar_seq   = g.d_bar_seq[rank];
    for (int p = 0; p < g.world_size; ++p) a.peer_bar_flags[p] = g.d_bar_flags[p];
    if (g.world_size == 2) {
        k_p2p_gpu_barrier<2><<<1, 32, 0, stream>>>(a);
    } else {
        k_p2p_gpu_barrier<4><<<1, 32, 0, stream>>>(a);
    }
}

} // namespace ds41j::comm::pcie_detail
