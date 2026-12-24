#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace glm54::comm {

// ============================================================================
// Unified Blackwell Multi-GPU Transport (TP in {1, 2, 4})
//
// Automatically supports all three deployment modes in one cohesive runtime:
//  1. TP=1 (1x RTX PRO 6000 / 1x DGX Spark): zero overhead, zero threads/copies.
//  2. Single-Process Multi-GPU PCIe P2P (2x / 4x RTX PRO 6000 Blackwell sm_120a):
//     - Root-complex-staged GPU-only P2P AllReduce / AllGather / Bcast (1 outbound
//       + 1 inbound peer per stage -> zero Threadripper PCIe switchless collapse!)
//     - 128B sector-strided P2P flags + st.release.sys / ld.acquire.sys + Blackwell
//       PDL + per-CTA device-resident monotonic sequence -> 100% CUDA-Graph safe!
//     - Fixed FP32 rank order (r0 + r1 [+ r2 + r3]) -> 0-ULP bit-identical!
//     - Bulk (>256 KiB) staged Reduce-Scatter + AllGather over DMA Copy Engines
//       (cudaMemcpyPeerAsync @ ~57 GB/s -> 2x less PCIe traffic on TP=4 prefill!).
//     - Zero-duplication DCP=TP peer KV pool pointer registry (~900 MiB @ 1M total).
//  3. Multi-Process ConnectX-7 RoCEv2 (2x DGX Spark GB10 sm_121a):
//     - Preserved 100% intact for Spark 200GbE/400GbE dual-rail RDMA!
// ============================================================================

inline constexpr int    kMaxWorld          = 4;
inline constexpr int    kMaxRails          = 2;
inline constexpr int    kCommSlots         = 2;    // double-buffered ping-pong slots (GPU-only small P2P)
inline constexpr int    kRoceSlots         = 4;    // 4-slot RoCEv2 staging ring (pipelined prefill + zero-race ping-pong)
inline constexpr int    kMaxBulkSlots      = 8;    // up to 8-deep ring for bulk DMA Reduce-Scatter / AllReduce (4 on TP=2, 8 on TP=4)
inline constexpr int    kBulkDirectSlots   = 32;   // 32-deep event-only ring for bulk DMA AllGather / Bcast / Scatter (0 B VRAM!)
inline constexpr int    kMaxP2pCtas        = 32;   // fixed CTA count for lockstep GPU-only P2P
inline constexpr int    kP2pFlagStrideU32  = 32;   // 128 bytes per flag (full GPU L2/PCIe sector)
inline constexpr size_t kP2pSmallMaxBytes  = 1024ULL * 1024ULL;         // 1 MiB GPU-only staged path (covers M<=96 CUDA Graphs!)
inline constexpr size_t kP2pBulkSliceBytes = 11ULL * 1024ULL * 1024ULL; // 11 MiB per peer slice (fits 10 MiB 1024x5120 half in 1 strip!)
inline constexpr size_t kDefaultBufBytes   = 16ULL * 1024ULL * 1024ULL; // 44 MiB/slot RoCE staging (fits M=4096x5120 BF16 = 41.94 MiB!)
inline constexpr size_t kTp4BufBytes       = 16ULL * 1024ULL * 1024ULL; // 42 MiB/slot RoCE TP=4 staging (cap=21 MiB -> zero-split 16K RS4!)
inline constexpr int    kTp4Slots          = 4;                         // 4-slot zero-race pipelined slots for 4-node 2-hop RoCEv2
inline constexpr int    kTp4Peers          = 3;                         // [0]=CW ((r+1)&3), [1]=CCW ((r+3)&3), [2]=OPP ((r+2)&3)

enum RingOp : uint32_t {
    kRingOpXchg      = 0u, // TP=2 exchange, or TP=4 2-hop symmetric AllGather/AR (1.5x S/link)
    kRingOpRS4       = 1u, // TP=4 2-hop symmetric Reduce-Scatter (2.0x S/link; gpu_nbytes = slice S)
    kRingOpBcastR0   = 2u, // TP=4 2-hop tree Broadcast Rank 0 -> Ranks 1,2,3 (1.5x S/link)
    kRingOpScatterR0 = 3u, // TP=4 2-hop Scatter Rank 0 -> Ranks 1,2,3 (1.5x S/link; gpu_nbytes = slice S)
};

// Shared coherent control block for GPU-Direct Host-Proxy RoCE Ring (DGX Spark TP=2 & TP=4; 2 disjoint 128B cache lines!)
struct alignas(128) CommRingCtrl {
    uint64_t dev_seq;             // GPU-only monotonic counter (makes CUDA Graph replay 100% exact!)
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;     // RingOp (0 = Xchg, 1 = RS4, 2 = BcastR0, 3 = ScatterR0)
    volatile uint32_t gpu_arg;    // Reserved auxiliary op argument
    uint8_t  pad0[96];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint8_t  pad1[116];
};
static_assert(sizeof(CommRingCtrl) == 256, "CommRingCtrl must occupy 2 disjoint 128B cache lines");

enum class TransportKind : uint8_t {
    None    = 0,  // TP=1
    RoceTp2 = 1,  // 2x DGX Spark ConnectX-7 RoCEv2 (multi-process)
    PcieP2p = 2,  // 2x / 4x RTX PRO 6000 single-process PCIe P2P
    RoceTp4 = 3,  // 4x DGX Spark switchless 2-hop bidirectional ConnectX-7 RoCEv2 ring (multi-process)
};

// Shared coordinator owned by single-process multi-GPU host (`TP in {2, 4}`)
struct PcieCommGroup {
    int world_size = 1;
    int device_ids[kMaxWorld] = {0, 1, 2, 3};
    bool initialized = false;

    // Small GPU-only P2P staging buffers (100% CUDA-Graph safe, double-buffered):
    //   d_small_recv[dst_rank][slot][src_rank] -> kP2pSmallMaxBytes on dst_rank's GPU
    void* d_small_recv[kMaxWorld][kCommSlots][kMaxWorld]{};

    // 128B-sector-strided GPU P2P synchronization flags on each rank's GPU:
    //   layout: [kCommSlots][kMaxWorld peer][kMaxP2pCtas][kP2pFlagStrideU32]
    uint32_t* d_small_flags[kMaxWorld]{};
    // Device-resident per-CTA monotonic seq counter on each rank: [kMaxP2pCtas][kP2pFlagStrideU32]
    uint32_t* d_cta_seq[kMaxWorld]{};

    // Dedicated GPU-only P2P broadcast buffers/flags/seq (Rank 0 -> Ranks 1..W-1, <= 256 KiB)
    void*     d_bcast_recv[kMaxWorld][kCommSlots]{};
    uint32_t* d_bcast_flags[kMaxWorld]{};
    uint32_t* d_bcast_seq[kMaxWorld]{};

    // Dedicated GPU-only barrier flags & monotonic seq (for DCP=TP KV store visibility):
    //   d_bar_flags[dst_rank][src_rank * kP2pFlagStrideU32], d_bar_seq[rank][0]
    uint32_t* d_bar_flags[kMaxWorld]{};
    uint32_t* d_bar_seq[kMaxWorld]{};

    // Per-rank GPU-local L2 scratch for fused P2P AllReduce + mHC Post-Combine + Collapse + Norm + MXFP8 Quant (M <= 16):
    //   d_mhc_part[rank]:    [kCommSlots][16][kMaxP2pCtas] float2 (sq_h, sq_x)
    //   d_mhc_rsqrt_x[rank]: [kCommSlots][16] float
    //   d_mhc_arr[rank]:     [kCommSlots][kMaxP2pCtas][kP2pFlagStrideU32] uint32_t
    //   d_mhc_done[rank]:    [kCommSlots][kP2pFlagStrideU32] uint32_t
    void*     d_mhc_part[kMaxWorld]{};
    float*    d_mhc_rsqrt_x[kMaxWorld]{};
    uint32_t* d_mhc_arr[kMaxWorld]{};
    uint32_t* d_mhc_done[kMaxWorld]{};

    // Multi-deep Bulk DMA P2P buffers (Reduce-Scatter / AllReduce: 4 slots on TP=2, 8 on TP=4):
    //   d_bulk_recv[slot][dst_rank][src_rank] -> kP2pBulkSliceBytes on dst_rank's GPU
    //   bulk_done_ev[slot][rank] guards reuse of slot `slot` so consecutive async bulk calls never race!
    int      bulk_slots = 4;
    void*    d_bulk_recv[kMaxBulkSlots][kMaxWorld][kMaxWorld]{};
    void*    bulk_user_ptrs[kMaxBulkSlots][kMaxWorld]{};
    bool     bulk_slot_used[kMaxBulkSlots][kMaxWorld]{};
    uint32_t bulk_slot_seq[kMaxWorld]{};
    // 32-deep event-only ring for Direct DMA AllGather / Bcast / Scatter (0 B VRAM, zero contention with RS!)
    void*    direct_user_ptrs[kBulkDirectSlots][kMaxWorld]{};
    bool     direct_slot_used[kBulkDirectSlots][kMaxWorld]{};
    uint32_t direct_slot_seq[kMaxWorld]{};
#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
    cudaEvent_t bulk_ev[kMaxBulkSlots][kMaxWorld][kMaxWorld]{};
    cudaEvent_t bulk_ev2[kMaxBulkSlots][kMaxWorld][kMaxWorld]{};
    cudaEvent_t bulk_done_ev[kMaxBulkSlots][kMaxWorld]{};
    cudaEvent_t direct_ev[kBulkDirectSlots][kMaxWorld][kMaxWorld]{};
    cudaEvent_t direct_done_ev[kBulkDirectSlots][kMaxWorld]{};
#else
    void* bulk_ev[kMaxBulkSlots][kMaxWorld][kMaxWorld]{};
    void* bulk_ev2[kMaxBulkSlots][kMaxWorld][kMaxWorld]{};
    void* bulk_done_ev[kMaxBulkSlots][kMaxWorld]{};
    void* direct_ev[kBulkDirectSlots][kMaxWorld][kMaxWorld]{};
    void* direct_done_ev[kBulkDirectSlots][kMaxWorld]{};
#endif

    // Zero-duplication DCP=TP peer KV pool pointers registered during Engine::init()
    uint8_t* kv_comp_ptrs[kMaxWorld]{};
    uint8_t* kv_idx_ptrs[kMaxWorld]{};
    int      kv_world_size = 1;

    // Peer DSpark markov_embed pointers for zero-round-trip GPU P2P lookup in draft_block()!
    const void* dspark_me_ptrs[kMaxWorld]{};
    bool        dspark_me_ready = false;

    // Ultra-fast host-side lock-free sense-reversing barrier & control-plane exchange
    std::atomic<uint64_t> bar_arrival{0};
    std::atomic<uint64_t> bar_epoch{0};

    // Control-plane bcast (Dekker-safe adaptive spin-then-sleep so idle server burns 0% CPU!)
    std::mutex ctrl_mu;
    std::condition_variable ctrl_cv;
    std::atomic<uint64_t> ctrl_pub_gen{0};
    std::atomic<int>      ctrl_sleepers{0};
    std::atomic<int>      ctrl_done_cnt{0};
    std::atomic<bool>     ctrl_aborted{false};
    uint64_t              worker_gen[kMaxWorld]{};
    const void*           ctrl_src_ptr = nullptr;
    size_t                ctrl_nbytes = 0;

    // Host small allgather staging pointers
    const void* ag_send_ptrs[kMaxWorld]{};

    bool init(int ws, const int* dev_ids, std::string* err = nullptr);
    void destroy();

    // Fast spin barrier across all `world_size` rank threads (~150 ns); returns false if aborted
    bool host_barrier();
    void abort();

    // Register local KV pool pointers for zero-duplication DCP=TP
    void register_kv_pool(int rank, uint8_t* d_comp_kv, uint8_t* d_idx_k);

    // Register local DSpark markov_embed pointer for zero-round-trip GPU P2P Markov lookup!
    void register_dspark_me(int rank, const void* d_me);

    // Control broadcast Rank 0 -> Ranks 1..W-1 (adaptive spin + idle sleep)
    bool host_bcast_ctrl(int rank, void* buf, size_t nbytes);

    // Host small allgather across all W ranks (~200 ns)
    bool host_allgather_small(int rank, const void* send_buf, void* recv_all_buf, size_t nbytes);
};

struct CommConfig {
    int rank = 0;
    int world_size = 1;                  // 1, 2, or 4
    TransportKind transport = TransportKind::None;
    PcieCommGroup* pcie_group = nullptr; // Required when transport == PcieP2p
    std::string peer_ip;                 // Peer IP for RoCEv2 TCP bootstrap (Spark TP=2)
    std::vector<std::string> all_peer_ips; // Rank-ordered IPs for RoCEv2 TCP bootstrap (Spark TP=4)
    int tcp_port = 29620;
    std::vector<std::string> ib_devs;    // Up to 2 RoCE HCAs (Spark TP=2)
    int gid_index = -1;                  // -1 = auto-select RoCEv2 IPv4 GID
    int traffic_class = 0;
    size_t max_buf_bytes = kDefaultBufBytes;
};

struct CommStats {
    uint64_t allreduce_calls = 0;
    uint64_t allreduce_bytes = 0;
    uint64_t allgather_calls = 0;
    uint64_t allgather_bytes = 0;
    int      active_rails    = 0;
    bool     roce_active     = false;
    bool     pcie_p2p_active = false;
};

// Wave 2K: Pre-reserved NIC staging slot for zero-copy fused MoE Combine -> MXFP8 RS2/RS4!
struct RsFp8DirectSlot {
    bool     active   = false;
    int      world    = 0;
    int      rank     = 0;
    int      slot     = 0;
    uint8_t* send_cw  = nullptr;
    uint8_t* send_ccw = nullptr;
    size_t   cur_e    = 0;
    size_t   s_pack   = 0;
    size_t   s0_bytes = 0;
};

class DirectComm {
public:
    DirectComm() = default;
    ~DirectComm();
    DirectComm(const DirectComm&) = delete;
    DirectComm& operator=(const DirectComm&) = delete;

    bool init(const CommConfig& cfg, std::string* err = nullptr);
    void destroy();

    int rank() const noexcept { return rank_; }
    int world_size() const noexcept { return world_size_; }
    int active_rails() const noexcept { return num_rails_; }
    bool is_distributed() const noexcept { return world_size_ > 1; }
    bool is_pcie_p2p() const noexcept { return transport_ == TransportKind::PcieP2p && pcie_group_ != nullptr; }
    bool is_roce_tp4() const noexcept { return transport_ == TransportKind::RoceTp4; }
    TransportKind transport() const noexcept { return transport_; }
    PcieCommGroup* pcie_group() const noexcept { return pcie_group_; }

    // Control-plane primitives (works identically on RoCEv2 TP=2 and PCIe P2P TP=2/4!)
    bool tcp_send_all(const void* buf, size_t nbytes);
    bool tcp_recv_all(void* buf, size_t nbytes);
    bool tcp_barrier();
    bool bcast_ctrl(void* buf, size_t nbytes);
    // Decode-step control over RDMA (GLM54_CTRL_RDMA=0: TCP). Rank 0 announces a step with send_step, rank 1 takes the next operation,
    // from either link and in the order it was sent, with recv_op. bcast_step is bcast_ctrl for messages inside a step.
    bool send_step(uint32_t op);
    // PR #46 (credit @Blackwellboy): bounded TP=4 startup, transfers, fault propagation & orderly shutdown.
    void loading_tp4(bool loading);
    void check_tp4_fault();
    void orderly_shutdown(uint32_t opcode);
    void expect_close();   // a normal shutdown has begun: the other engine closing is no longer a fault
    bool recv_op(uint32_t* op);
    bool bcast_step(void* buf, size_t nbytes);
    // TP=2 peer exchange (legacy Spark helper; prefer allgather_small for TP=1/2/4!)
    bool exchange_small(const void* send_buf, void* recv_buf, size_t nbytes);
    // Generalized small host AllGather across all `world_size` ranks -> `recv_all_buf[r * nbytes]`
    bool allgather_small(const void* send_buf, void* recv_all_buf, size_t nbytes);

    // Raw RDMA P2P exchange (RoCEv2 mode only)
    bool rdma_exchange_pinned(int slot, size_t nbytes);
    bool rdma_post_pinned(int slot, size_t nbytes);
    bool rdma_wait_pinned(int slot, size_t nbytes);

    // GPU-Direct Host-Proxy RoCE Ring (DGX Spark TP=2 & TP=4 -> unlocks full 106-layer CUDA Graphs!)
    bool ring_active() const noexcept { return ring_active_; }
    int  next_slot() const noexcept { return next_slot_ & 1; }
    void set_next_slot(int s) noexcept { next_slot_ = s & 1; }
    void advance_slot(uint64_t n_ops) noexcept { next_slot_ = (next_slot_ + static_cast<int>(n_ops & 1ULL)) & 1; }
    void ring_note_submitted(uint64_t n_ops) noexcept { ring_expected_seq_ += n_ops; }
    void reset_capture_ring_ops() noexcept { capture_ring_ops_ = 0; }
    uint64_t take_capture_ring_ops() noexcept { uint64_t v = capture_ring_ops_; capture_ring_ops_ = 0; return v; }
    bool ring_wait_idle();
    // Two Sparks: can bulk exchanges be queued on a stream (nothing waits on the host)? Needed to read prompts with each Spark
    // holding half the rows. GLM54_SPARK_SHARD=0: off.
    bool ring_bulk_ok() const;

    void* send_buf(int slot) const noexcept { return h_send_[slot]; }
    void* recv_buf(int slot) const noexcept { return h_recv_[slot]; }
    // PR #45 (credit @Blackwellboy): per-rank received view after rdma_exchange_pinned (TP=2 & TP=4).
    const void* peer_recv_buf(int slot, int peer_rank) const noexcept {
        if (is_roce_tp4()) {
            const int d = (peer_rank - rank_ + 4) & 3;
            const int s = slot & 3;
            if (d == 1) return h_tp4_recv_[s][0];
            if (d == 3) return h_tp4_recv_[s][1];
            if (d == 2) return h_tp4_recv_[s][2];
            return h_send_[s];
        }
        return (peer_rank == rank_) ? h_send_[slot] : h_recv_[slot];
    }
    size_t slot_capacity() const noexcept { return buf_bytes_; }

    CommStats stats() const noexcept { return stats_; }

#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
    __nv_bfloat16* d_send_bf16(int slot) const noexcept { return static_cast<__nv_bfloat16*>(d_send_[slot]); }
    __nv_bfloat16* d_recv_bf16(int slot) const noexcept { return static_cast<__nv_bfloat16*>(d_recv_[slot]); }
    cudaEvent_t pipe_event(int idx) const noexcept { return static_cast<cudaEvent_t>(pipe_ev_[idx]); }
    void ring_signal_gpu(int slot, size_t nbytes, cudaStream_t stream);
    void ring_wait_gpu(cudaStream_t stream);
    // CUDA-Graph-safe raw byte exchange via GPU-Direct Host-Proxy RoCE Ring (nbytes % 16 == 0, <= 256 KiB).
    // Copies `d_local` -> `d_send[slot]`, exchanges over RoCEv2, and copies `d_recv[slot]` -> `d_peer` with 0 host sync!
    void ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream);
    // Exact rank-ordered (r0 + r1 [+ r2 + r3] in FP32) BF16 AllReduce in-place on GPU buffer.
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // Wave G2.8+G6c.4 Extreme M=1 Fusion: 1-kernel TP=4 AllReduce(d_branch) + Residual(d_h += branch) + RMSNorm(d_h, d_norm_w) -> d_norm_out (+ optional d_norm_fp16)!
    bool allreduce_add_rmsnorm_bf16_m1(
        __nv_bfloat16* d_h,
        const __nv_bfloat16* d_branch,
        const __nv_bfloat16* d_norm_w,
        __nv_bfloat16* d_norm_out,
        float eps,
        cudaStream_t stream,
        __half* d_norm_fp16 = nullptr);

    // Wave G4.2+G6c.4: TP=4 AllReduce(d_branch) + Residual(d_h += branch) + RMSNorm for M in 2..24 (exact BF16 default + optional d_norm_fp16!)
    bool allreduce_add_rmsnorm_bf16_small_m(
        __nv_bfloat16* d_h,
        const __nv_bfloat16* d_branch,
        const __nv_bfloat16* d_norm_w,
        __nv_bfloat16* d_norm_out,
        int M,
        float eps,
        cudaStream_t stream,
        __half* d_norm_fp16 = nullptr);

    // Wave G6b+G6c.4+G6c.5: Fast TP=4 AllReduce in-place for [M, 6144] (exact BF16 default; force_mxfp8 for DFlash2 drafter!)
    bool allreduce_bf16_mxfp8_small(__nv_bfloat16* d_buf, int M, cudaStream_t stream, bool force_mxfp8 = false);

    // Wave G2.8+G6c.4 Extreme M=1 Fusion: 1-kernel TP=4 AllGather(qkv_a_shard[656]) + q_a_norm + kv_a_norm + k_rot MRoPE + KV store (+ optional d_q_resid_fp16)!
    bool allgather_qkv_norm_rope_cache_m1(
        const __nv_bfloat16* d_qkv_shard,
        const __nv_bfloat16* d_q_norm,
        const __nv_bfloat16* d_kv_norm,
        __nv_bfloat16* d_q_resid,
        __nv_bfloat16* d_kv_cache_bank,
        const int32_t* d_pos_1d,
        bool is_ring_swa,
        cudaStream_t stream,
        int dcp_rank = 0,
        int dcp_world = 1,
        __half* d_q_resid_fp16 = nullptr);

    // Wave G5.2b+G6c.4: Multi-CTA TP=4 AllGather(qkv_a_shard[M, 656]) + q_a_norm + kv_a_norm + k_rot MRoPE + KV store (+ optional d_q_resid_fp16) for M in 2..64!
    bool allgather_qkv_norm_rope_cache_small_m(
        const __nv_bfloat16* d_qkv_shard,
        const __nv_bfloat16* d_q_norm,
        const __nv_bfloat16* d_kv_norm,
        __nv_bfloat16* d_q_resid,
        __nv_bfloat16* d_kv_cache_bank,
        const int32_t* d_pos_1d,
        int M,
        bool is_ring_swa,
        cudaStream_t stream,
        int dcp_rank = 0,
        int dcp_world = 1,
        const int32_t* d_kv_slot = nullptr,
        __half* d_q_resid_fp16 = nullptr);

    // Wave G6d.4: 2-Chunk GPU/NIC Pipelined Fused TP=4 AllGather(qkv_a_shard[M, 656]) + q_a_norm + kv_a_norm + k_rot MRoPE + KV/SWA store for M >= 64!
    bool allgather_qkv_norm_rope_cache_bulk(
        const __nv_bfloat16* d_qkv_shard,
        const __nv_bfloat16* d_q_norm,
        const __nv_bfloat16* d_kv_norm,
        __nv_bfloat16* d_q_resid,
        __nv_bfloat16* d_kv_cache_bank,
        const int32_t* d_pos_1d,
        int M,
        bool is_ring_swa,
        cudaStream_t stream,
        int dcp_rank = 0,
        int dcp_world = 1,
        __nv_bfloat16* d_swa_linear = nullptr,
        int swa_linear_base = -1);

    // Exact 4-rank uint32_t AllReduce in-place (for DCP=4 Distributed Indexer batched radix histograms; CUDA-Graph safe!)
    void allreduce_u32_inplace(uint32_t* d_buf, size_t count, cudaStream_t stream);

    // Wave G2.9d Zero-Dup DCP=4 Exact FP32 Attention Combine:
    //   `d_o_lse_all` has layout [4 dest_ranks, M * H_loc, 516] FP32 (512 normalized O + FP32 lse at [512]).
    //   Exchanges via 2-hop RS4 AllToAll and combines 4 ranks in exact FP32 rank order (r0, r1, r2, r3) -> `d_o_lat_out [M * H_loc, 512]`!
    void dcp_rs4_lse_combine(
        const float* d_o_lse_all,
        __nv_bfloat16* d_o_lat_out,
        int M, int H_loc,
        cudaStream_t stream);

    // Exact rank-ordered FP32 AllReduce in-place on GPU buffer.
    void allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream);

    // Exact BF16 AllGather: each rank supplies `count_per_rank` BF16 elems -> `d_out [world_size * count_per_rank]`.
    void allgather_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream);
    // 2x-smaller block-32 MXFP8 wire-compressed AllGather for 2x Spark RoCEv2 prefill (falls back cleanly to BF16!)
    void allgather_bf16_fp8(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream);

    // Exact GPU-only small byte AllGather (<= kP2pSmallMaxBytes, 100% CUDA-Graph safe!).
    // Set `force_dma=true` when executing on async Copy-Engine `stream_comm_` to avoid SM spin contention!
    void allgather_bytes_gpu(const void* d_in, void* d_out_all, size_t nbytes_per_rank, cudaStream_t stream, bool force_dma = false);

    // Fused AllReduce (FP32 partial) -> BF16
    void allreduce_f32_to_bf16(const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream);

    // Fast P2P broadcast of GPU BF16 buffer from rank 0 -> all ranks (Engram or Vision embeddings)
    void bcast_bf16_from_r0(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);
    // Generalized GPU byte broadcast from arbitrary `root` rank -> all ranks (16B aligned; e.g. L20 tail h4/x_norm!)
    void bcast_bytes_from_rank(int root, void* d_buf, size_t nbytes, cudaStream_t stream);

    // Exact rank-ordered BF16 Reduce-Scatter (PCIe P2P Row-Shard Prefill -> 2x less DMA than AllReduce!)
    // Input `d_in` has `world_size * elems_per_rank` BF16 elems; rank `r` receives reduced slice `r` in `d_out_shard`
    // (`d_out_shard` may safely alias `d_in + rank * elems_per_rank`!).
    template <typename F> void ring_bulk(const void* d_src, size_t nbytes, cudaStream_t stream, F consume);
    void reduce_scatter_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream);
    // 2x-smaller block-32 MXFP8 wire-compressed Reduce-Scatter for 2x & 4x Spark RoCEv2 prefill (optional fused + d_add_opt!)
    void reduce_scatter_bf16_fp8(const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream,
                                 const __nv_bfloat16* d_add_opt = nullptr);
    // Wave G3c: Fused TP=4 MXFP8 AllReduce in-place (RS4 -> fused quad-reduce + MXFP8 stage -> AG4 1-kernel unpack; 0 temp buf!)
    // Wave G5.2c+G6d: Optional `d_h_res` fuses `d_h_res += reduced`, and optional `d_norm_w/d_norm_out` fuses row-wise RMSNorm
    //                 directly into RS4/AG4 unpack (eliminates 212 rms_norm launches & 10.7 GB DRAM reads at 4K!).
    bool allreduce_bf16_fp8_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream,
                                    __nv_bfloat16* d_h_res = nullptr,
                                    const __nv_bfloat16* d_norm_w = nullptr,
                                    __nv_bfloat16* d_norm_out = nullptr,
                                    float eps = 1e-6f,
                                    const int32_t* d_add_i32 = nullptr,
                                    float i32_scale = 0.0f);
    // Wave 2K: Direct-staged MXFP8 Reduce-Scatter (caller already wrote MXFP8 peer shards into send_cw/send_ccw!)
    bool prepare_rs_bf16_fp8_direct(size_t elems_per_rank, cudaStream_t stream, RsFp8DirectSlot& out);
    void finish_rs_bf16_fp8_direct(const RsFp8DirectSlot& info, __nv_bfloat16* d_out_shard, cudaStream_t stream,
                                   const __nv_bfloat16* d_add_opt = nullptr);

    // Fast P2P/RoCE Scatter from Rank 0 or arbitrary `root` (`d_src_all [W * nbytes_per_rank]`) -> rank `r`'s `d_dst_local [nbytes_per_rank]`
    // (4x less PCIe/RoCE traffic than bcast for row-sharded Engram & L20 decoder super-blocks!).
    void scatter_bytes_from_r0(const void* d_src_all_r0, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream);
    void scatter_bytes_from_rank(int root, const void* d_src_all_root, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream);

    // Wave G6d.4c+5: 4-Chunk 4-Slot GPU/NIC Pipelined TP=4 AllToAll via 2-hop RS4 (for Ulysses-4 64-Head Sparse FP8 FlashMLA!)
    //   - `alltoall_bytes_tp4`:         raw 16B-aligned bytes [4 dest, nbytes] -> [4 src, nbytes]
    //   - `alltoall_q_ulysses_tp4`:     FUSED Q_abs+Q_rope E4M3 quantize + write-through RS4 AllToAll (0 temp Q_snd, overlaps quant behind RDMA!)
    //   - `alltoall_bf16_mxfp8_tp4`:    BF16 [4 dest, elems] -> [4 src, elems] over Block-32 MXFP8 wire (2x less wire BW!)
    //   - `alltoall_mxfp8_to_bf16_tp4`: Pre-packed Block-32 MXFP8 [4 dest, elems+elems/32] -> BF16 [4 src, elems] (0 BF16 quantize!)
    bool alltoall_bytes_tp4(const void* d_in_4r, void* d_out_4r, size_t nbytes_per_peer, cudaStream_t stream);
    bool alltoall_q_ulysses_tp4(const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_full, void* d_q_recv_4r, int M, cudaStream_t stream);
    bool alltoall_bf16_mxfp8_tp4(const __nv_bfloat16* d_in_4r, __nv_bfloat16* d_out_4r, size_t elems_per_peer, cudaStream_t stream, bool skip_local_copy = false);
    bool alltoall_mxfp8_to_bf16_tp4(const uint8_t* d_in_mxfp8_4r, __nv_bfloat16* d_out_4r, size_t elems_per_peer, cudaStream_t stream, bool skip_local_copy = false);

    // GPU-only P2P visibility barrier (100% CUDA-Graph safe; ensures peer writes are visible across GPUs)
    void gpu_barrier(cudaStream_t stream);

    
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    TransportKind transport_ = TransportKind::None;
    PcieCommGroup* pcie_group_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int num_rails_ = 0;
    int next_slot_ = 0;
    int small_slot_ = 0;
    bool mbox_on() const;
    bool mbox_send(const void* buf, size_t nbytes);
    bool mbox_take(void* buf, size_t nbytes);   // false: nothing there yet
    uint64_t mbox_seq_  = 1;                    // next message to send (rank 0) or to take (rank 1)
    uint64_t ctrl_tcp_  = 0;                    // control messages sent or received over TCP so far
    bool     ctrl_rdma_ = false;                // both ranks agreed at startup to send step control over RDMA
    bool     wm_pending_ = false;               // rank 1: the next TCP message's header has been read already
    uint64_t wm_        = 0;                    // ...and says how many mailbox messages were sent before it
    size_t buf_bytes_ = 0;
    void* h_send_[kRoceSlots]{};
    void* h_recv_[kRoceSlots]{};
    void* d_send_[kRoceSlots]{};
    void* d_recv_[kRoceSlots]{};
    // RoCEv2 TP=4 switchless 2-hop staging buffers (2 slots x [CW, CCW, OPP] recv + CCW separate send for RS4/Scatter)
    void* h_tp4_send_ccw_[kTp4Slots]{};
    void* d_tp4_send_ccw_[kTp4Slots]{};
    void* h_tp4_recv_[kTp4Slots][kTp4Peers]{};
    void* d_tp4_recv_[kTp4Slots][kTp4Peers]{};
    void* h_tp4_small_recv_[kCommSlots][kTp4Peers]{};
    void* pipe_ev_[kRoceSlots]{};
    void* h_small_send_[kCommSlots]{};
    void* h_small_recv_[kCommSlots]{};
    void* h_ring_ctrl_ = nullptr;
    void* d_ring_ctrl_ = nullptr;
    uint32_t* d_ring_bar_ = nullptr;
    bool  ring_active_ = false;
    uint64_t ring_expected_seq_ = 0;
    uint64_t capture_ring_ops_  = 0;
    CommStats stats_{};
};

// Auto-detect active ConnectX-7 RoCE devices on this machine (returns empty if none / no ibverbs)
std::vector<std::string> detect_local_roce_devs();

// PCIe P2P CUDA kernel entry points (implemented in ds41j_comm_pcie.cu)
#if defined(__CUDACC__) || defined(GLM54_WITH_CUDA)
namespace pcie_detail {
void allreduce_bf16_inplace(PcieCommGroup& g, int rank, __nv_bfloat16* d_buf, size_t count, cudaStream_t stream);
void allreduce_f32_inplace(PcieCommGroup& g, int rank, float* d_buf, size_t count, cudaStream_t stream);
void allreduce_f32_to_bf16(PcieCommGroup& g, int rank, const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream);
void allgather_bf16(PcieCommGroup& g, int rank, const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream);
void allgather_bytes_gpu(PcieCommGroup& g, int rank, const void* d_in, void* d_out_all, size_t nbytes_per_rank, cudaStream_t stream, bool force_dma = false);
void bcast_bf16_from_r0(PcieCommGroup& g, int rank, __nv_bfloat16* d_buf, size_t count, cudaStream_t stream);
void reduce_scatter_bf16(PcieCommGroup& g, int rank, const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream);
void scatter_bytes_from_r0(PcieCommGroup& g, int rank, const void* d_src_all_r0, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream);
void gpu_barrier(PcieCommGroup& g, int rank, cudaStream_t stream);

} // namespace pcie_detail
#endif

} // namespace glm54::comm
