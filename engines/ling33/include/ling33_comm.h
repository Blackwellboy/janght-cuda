#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ling33::comm {

// ============================================================================
// Direct 1x / 2x DGX Spark Dual-Rail 400GbE ConnectX-7 RoCEv2 Transport
// (Zero NCCL, GPU-driven ring AllReduce & AllGather, CUDA-Graph safe!)
// ============================================================================

inline constexpr int    kMaxWorld        = 2;
inline constexpr int    kMaxRails        = 2;
inline constexpr int    kRoceSlots       = 4;
inline constexpr int    kSmallSlots      = 2;
inline constexpr size_t kDefaultBufBytes = 64ULL * 1024ULL * 1024ULL;

struct alignas(128) CommRingCtrl {
    uint64_t          dev_seq;
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    volatile uint32_t gpu_arg;
    void*             d_send_ptrs[kRoceSlots];
    void*             d_recv_ptrs[kRoceSlots];
    uint8_t           pad0[32];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint8_t           pad1[116];
};
static_assert(sizeof(CommRingCtrl) == 256, "CommRingCtrl must occupy 2 disjoint 128B cache lines");

struct CommConfig {
    int rank = 0;
    int world_size = 1;                       // 1 or 2
    std::string peer_ip;                      // Rank 0 / peer IP for TCP bootstrap
    int tcp_port = 29833;
    std::vector<std::string> ib_devs;
    int gid_index = -1;
    size_t max_buf_bytes = kDefaultBufBytes;
};

struct CommStats {
    uint64_t allreduce_calls = 0;
    uint64_t allreduce_bytes = 0;
    int      active_rails    = 0;
    bool     roce_active     = false;
    bool     ctrl_rdma       = false;
};

class DirectComm {
public:
    DirectComm() = default;
    ~DirectComm();
    DirectComm(const DirectComm&) = delete;
    DirectComm& operator=(const DirectComm&) = delete;

    bool init(const CommConfig& cfg, std::string* err = nullptr);
    void destroy();

    int  rank() const noexcept { return rank_; }
    int  world_size() const noexcept { return world_size_; }
    bool is_distributed() const noexcept { return world_size_ > 1; }
    bool ring_active() const noexcept { return ring_active_; }
    void expect_close();

    // Control plane
    bool tcp_barrier();
    bool bcast_ctrl(void* buf, size_t nbytes);
    bool bcast_from(int root, void* buf, size_t nbytes);
    bool send_step(uint32_t op);
    bool recv_op(uint32_t* op);
    bool bcast_step(void* buf, size_t nbytes);
    bool exchange_small(const void* send_buf, void* recv_buf, size_t nbytes);

    bool ring_wait_idle();
    int  next_slot() const noexcept { return next_slot_ & 3; }
    void set_next_slot(int s) noexcept { next_slot_ = s & 3; }
    void advance_slot(uint64_t n_ops) noexcept { next_slot_ = (next_slot_ + static_cast<int>(n_ops & 3ULL)) & 3; }
    void reset_capture_ring_ops() noexcept { capture_ring_ops_ = 0; }
    uint64_t take_capture_ring_ops() noexcept { uint64_t v = capture_ring_ops_; capture_ring_ops_ = 0; return v; }
    void ring_note_submitted(uint64_t n_ops) noexcept { ring_expected_seq_ += n_ops; }

    CommStats stats() const noexcept { return stats_; }

#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)
    // Exact rank-ordered FP32 BF16 AllReduce in-place (TP=2, CUDA-Graph safe!)
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // Fused [d_local + optional d_extra_local] -> RoCEv2 AllReduce -> residual += reduced
    // -> RMSNorm(d_norm_w, eps) -> d_norm_out [M, hidden]!
    // 1-launch fused kernel for M=1..16 (zero extra DRAM roundtrips!), pipelined for M>16!
    void allreduce_residual_norm_bf16(
        const __nv_bfloat16* d_local,
        const __nv_bfloat16* d_extra_local,
        __nv_bfloat16*       d_residual,
        const __nv_bfloat16* d_norm_w,
        __nv_bfloat16*       d_norm_out,
        int                  M,
        int                  hidden,
        float                eps,
        cudaStream_t         stream);

    // CUDA-Graph-safe raw AllGather across both ranks -> d_out_all [2, nbytes]
    void ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream);

    // Zero-sync GPU-direct 8-byte {float val, int32_t id} argmax reduction across TP=2 ranks!
    void ring_argmax_reduce_pair_gpu(const void* d_local_pair, int32_t* d_out_tok, cudaStream_t stream);
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int num_rails_ = 0;
    int next_slot_ = 0;
    int small_slot_ = 0;

    bool mbox_on() const;
    bool mbox_send(const void* buf, size_t nbytes);
    bool exch_rdma(const void* send_buf, void* recv_buf, size_t nbytes);
    bool mbox_take(void* buf, size_t nbytes);
    uint64_t mbox_seq_  = 1;
    uint64_t exch_seq_  = 1;
    uint64_t ctrl_tcp_  = 0;
    bool     ctrl_rdma_ = false;
    bool     wm_pending_= false;
    uint64_t wm_        = 0;

    size_t buf_bytes_ = 0;
    void*  h_send_[kRoceSlots]{};
    void*  h_recv_[kRoceSlots]{};
    void*  d_send_[kRoceSlots]{};
    void*  d_recv_[kRoceSlots]{};
    void*  h_small_send_[kSmallSlots]{};
    void*  h_small_recv_[kSmallSlots]{};
    void*  h_ring_ctrl_ = nullptr;
    void*  d_ring_ctrl_ = nullptr;
    uint32_t* d_ring_bar_ = nullptr;
    bool   ring_active_ = false;
    uint64_t ring_expected_seq_ = 0;
    uint64_t capture_ring_ops_  = 0;
#if defined(__CUDACC__) || defined(LING33_WITH_CUDA)
    cudaStream_t comm_stream_ = nullptr;
    void*        ev_send_ready_[kRoceSlots]{};
    void*        ev_recv_done_[kRoceSlots]{};
#endif
    CommStats stats_{};
};

std::vector<std::string> detect_local_roce_devs();

} // namespace ling33::comm
