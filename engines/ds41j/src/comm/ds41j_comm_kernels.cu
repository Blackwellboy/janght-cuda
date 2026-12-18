#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace ds41j::comm {
namespace {

// Exact rank-ordered BF16 AllReduce: rank0 + rank1 in FP32 -> 0-ULP rank-identical!
__global__ void __launch_bounds__(256, 4) k_reduce_bf16_pair_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const __nv_bfloat16* __restrict__ h_peer,
    size_t count,
    int rank
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
    if (idx >= count) return;
    if (idx + 4ULL <= count) {
        uint2 a = *reinterpret_cast<const uint2*>(d_buf + idx);
        uint2 b = *reinterpret_cast<const uint2*>(h_peer + idx);
        const uint2 r0 = (rank == 0) ? a : b;
        const uint2 r1 = (rank == 0) ? b : a;
        auto add2 = [](uint32_t u0, uint32_t u1) -> uint32_t {
            float f0a = __uint_as_float(u0 << 16);
            float f0b = __uint_as_float(u0 & 0xffff0000u);
            float f1a = __uint_as_float(u1 << 16);
            float f1b = __uint_as_float(u1 & 0xffff0000u);
            __nv_bfloat162 out = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        uint2 res = make_uint2(add2(r0.x, r1.x), add2(r0.y, r1.y));
        *reinterpret_cast<uint2*>(d_buf + idx) = res;
    } else {
        for (size_t i = idx; i < count; ++i) {
            float a = __bfloat162float(d_buf[i]);
            float b = __bfloat162float(h_peer[i]);
            d_buf[i] = __float2bfloat16((rank == 0) ? (a + b) : (b + a));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_pair_ordered(
    float* __restrict__ d_buf,
    const float* __restrict__ h_peer,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float a = d_buf[idx];
    float b = h_peer[idx];
    d_buf[idx] = (rank == 0) ? (a + b) : (b + a);
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_to_bf16_ordered(
    const float* __restrict__ d_in,
    const float* __restrict__ h_peer,
    __nv_bfloat16* __restrict__ d_out,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float a = d_in[idx];
    float b = h_peer[idx];
    d_out[idx] = __float2bfloat16((rank == 0) ? (a + b) : (b + a));
}

__global__ void __launch_bounds__(256, 4) k_cast_f32_bf16(
    const float* __restrict__ d_in, __nv_bfloat16* __restrict__ d_out, size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) d_out[idx] = __float2bfloat16(d_in[idx]);
}

} // namespace

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_bf16_inplace(*pcie_group_, rank_, d_buf, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(__nv_bfloat16);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(__nv_bfloat16);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(__nv_bfloat16);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_bf16_inplace RDMA exchange failed");
        }
        const int grid = static_cast<int>(((cur + 3ULL) / 4ULL + 255ULL) / 256ULL);
        k_reduce_bf16_pair_ordered<<<grid, 256, 0, stream>>>(
            d_buf + off, static_cast<const __nv_bfloat16*>(h_recv_[slot]), cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

void DirectComm::allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_f32_inplace(*pcie_group_, rank_, d_buf, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(float);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(float);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_f32_inplace RDMA exchange failed");
        }
        const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
        k_reduce_f32_pair_ordered<<<grid, 256, 0, stream>>>(
            d_buf + off, static_cast<const float*>(h_recv_[slot]), cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

void DirectComm::allreduce_f32_to_bf16(const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    if (world_size_ <= 1) {
        const int grid = static_cast<int>((count + 255ULL) / 256ULL);
        k_cast_f32_bf16<<<grid, 256, 0, stream>>>(d_in, d_out, count);
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_f32_to_bf16(*pcie_group_, rank_, d_in, d_out, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(float);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(float);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in + off, nbytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_f32_to_bf16 RDMA exchange failed");
        }
        const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
        k_reduce_f32_to_bf16_ordered<<<grid, 256, 0, stream>>>(
            d_in + off, static_cast<const float*>(h_recv_[slot]), d_out + off, cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

void DirectComm::allgather_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream) {
    if (count_per_rank == 0) return;
    const size_t nbytes = count_per_rank * sizeof(__nv_bfloat16);
    if (world_size_ <= 1) {
        if (d_in != d_out) CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, nbytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allgather_bf16(*pcie_group_, rank_, d_in, d_out, count_per_rank, stream);
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes;
        return;
    }
    const int slot = next_slot_;
    next_slot_ ^= 1;
    CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(rank_) * count_per_rank, d_in, nbytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!rdma_exchange_pinned(slot, nbytes)) {
        die("DirectComm::allgather_bf16 RDMA exchange failed");
    }
    const int peer = rank_ ^ 1;
    CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(peer) * count_per_rank, h_recv_[slot], nbytes,
                               cudaMemcpyHostToDevice, stream));
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes;
}

void DirectComm::allgather_bytes_gpu(const void* d_in, void* d_out_all, size_t nbytes_per_rank, cudaStream_t stream, bool force_dma) {
    if (nbytes_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_in != d_out_all) CUDA_CHECK(cudaMemcpyAsync(d_out_all, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allgather_bytes_gpu(*pcie_group_, rank_, d_in, d_out_all, nbytes_per_rank, stream, force_dma);
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes_per_rank;
        return;
    }
    const int slot = next_slot_;
    next_slot_ ^= 1;
    uint8_t* out_b = static_cast<uint8_t*>(d_out_all);
    CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in, nbytes_per_rank, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(rank_) * nbytes_per_rank, d_in, nbytes_per_rank,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!rdma_exchange_pinned(slot, nbytes_per_rank)) {
        die("DirectComm::allgather_bytes_gpu RDMA exchange failed");
    }
    const int peer = rank_ ^ 1;
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(peer) * nbytes_per_rank, h_recv_[slot], nbytes_per_rank,
                               cudaMemcpyHostToDevice, stream));
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes_per_rank;
}

void DirectComm::bcast_bf16_from_r0(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::bcast_bf16_from_r0(*pcie_group_, rank_, d_buf, count, stream);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(__nv_bfloat16);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(__nv_bfloat16);
        const int slot = next_slot_;
        next_slot_ ^= 1;
        if (rank_ == 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::bcast_bf16_from_r0 RDMA exchange failed");
        }
        if (rank_ == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_buf + off, h_recv_[slot], nbytes, cudaMemcpyHostToDevice, stream));
        }
    }
}

void DirectComm::reduce_scatter_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream) {
    if (elems_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_in != d_out_shard) {
            CUDA_CHECK(cudaMemcpyAsync(d_out_shard, d_in, elems_per_rank * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::reduce_scatter_bf16(*pcie_group_, rank_, d_in, d_out_shard, elems_per_rank, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += elems_per_rank * sizeof(__nv_bfloat16);
        return;
    }
    die("DirectComm::reduce_scatter_bf16 is PCIe P2P only");
}

void DirectComm::scatter_bytes_from_r0(const void* d_src_all_r0, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream) {
    if (nbytes_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_src_all_r0 != d_dst_local) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst_local, d_src_all_r0, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::scatter_bytes_from_r0(*pcie_group_, rank_, d_src_all_r0, d_dst_local, nbytes_per_rank, stream);
        return;
    }
    die("DirectComm::scatter_bytes_from_r0 is PCIe P2P only");
}

void DirectComm::gpu_barrier(cudaStream_t stream) {
    if (world_size_ <= 1) return;
    if (is_pcie_p2p()) {
        pcie_detail::gpu_barrier(*pcie_group_, rank_, stream);
    }
}

void DirectComm::allreduce_bf16_mhc_post_collapse(
    const __nv_bfloat16* d_branch,
    const __nv_bfloat16* d_h4_in,
    const float* d_post,
    const float* d_comb,
    __nv_bfloat16* d_h4_out,
    const float* d_next_pre,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_out_x,
    float* d_out_rsqrt_h,
    uint8_t* d_out_x_fp8,
    uint8_t* d_out_x_sc_lin,
    int M,
    cudaStream_t stream
) {
    if (!is_pcie_p2p() || M <= 0) return;
    pcie_detail::allreduce_bf16_mhc_post_collapse(
        *pcie_group_, rank_, d_branch, d_h4_in, d_post, d_comb, d_h4_out,
        d_next_pre, d_norm_w, d_out_x, d_out_rsqrt_h, d_out_x_fp8, d_out_x_sc_lin, M, stream);
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16);
}

} // namespace ds41j::comm
