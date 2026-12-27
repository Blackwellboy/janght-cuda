#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_kernels.h"
#include "ds41j_comm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace ds41j::attn {

// ============================================================================
// Exact 890 B/tok (~905 MiB @ 1M tokens!) Zero-Duplication DCP=TP Paged FP4 KV Pool
//
// Layout per token across the 4 shared KV sources (L2:r2, L8:r2, L14:r2, L20:r1):
//   - Compressed KV entry: 256 B FP4 E2M1 + 32 B FP8 E4M3 (block=16) = 288 B
//   - Index key entry:      64 B FP4 E2M1 +  4 B UE8M0    (block=32) =  68 B
//   - Total per compressed entry = 356 B; entries per token = 0.5+0.5+0.5+1 = 2.5
//   - 2.5 * 356 B = 890 B/token -> 890.0 MiB CLUSTER-WIDE at 1,048,576 tokens!
//
// Zero-Duplication DCP=TP (RTX PRO 6000 2x & 4x PCIe P2P):
//   - Global page `pid` lives ONLY on GPU `owner = pid & (kv_world_size - 1)`
//     at local index `lpid = pid >> kv_shift`:
//       * TP=1 (1x RTX PRO): 890.0 MiB on GPU 0 (890 MiB total)
//       * TP=2 (2x RTX PRO): 445.0 MiB/GPU x 2  (890 MiB total, 0 duplication!)
//       * TP=4 (4x RTX PRO): 222.5 MiB/GPU x 4  (890 MiB total, 0 duplication!)
//   - Indexer scores ONLY local pages (TPx faster at 1M!) + 4 KiB GPU P2P merge!
//   - Attention reads top-512 compressed FP4 entries directly via peer pointers!
//   - Single-slot speculative snapshot ring saves 75-315 MiB/GPU!
// ============================================================================

inline constexpr int kPageEntries = 64;     // 64 compressed entries per page
inline constexpr int kPageKvBytes = kPageEntries * kKvEntryBytes;     // 18,432 B
inline constexpr int kPageIkBytes = kPageEntries * kIndexKeyBytes;    //  4,352 B

// Passed by value to CUDA kernels for zero-overhead local or P2P page lookup
struct PeerKvPtrs {
    uint8_t* comp_kv[comm::kMaxWorld]{};
    uint8_t* idx_k[comm::kMaxWorld]{};
    int      kv_world_size = 1;             // 1, 2, or 4
    int      kv_shift      = 0;             // 0, 1, or 2
    int      kv_rank       = 0;
};

struct ScoreIdx {
    float   score;
    int32_t idx;
};

// Fixed-address device metadata for CUDA-Graph-safe decode/verify & multi-slot batching (M <= kMaxVerifyRows)
inline constexpr int kMaxYTreeForks = 8;

struct BatchRowMeta {
    int32_t slot_id[kMaxVerifyRows];         // slot index for row m in [0..M-1]
    int32_t pos[kMaxVerifyRows];             // absolute sequence pos for row m in [0..M-1]
    int32_t win_base_m[kMaxVerifyRows];      // starting row of this slot's segment in kv_win_cur
    int32_t win_len[kMaxVerifyRows];         // number of rows in this slot's segment in kv_win_cur
    int32_t num_forks;                       // 0..kMaxYTreeForks active Zero-Duplicate Y-Tree forks
    int32_t fork_p0[kMaxYTreeForks];         // parent start_pos for branch f in [0..num_forks-1]
    int32_t fork_src_row[kMaxYTreeForks];    // parent row_off in kv_win_cur for branch f in [0..num_forks-1]
    int32_t fork_slot[kMaxYTreeForks];       // fork slot id for branch f in [0..num_forks-1]
    int32_t fork_plen[kMaxYTreeForks];       // shared prefix rows [0..fork_plen[f]-1] from parent segment in kv_win_cur
    float   trim_cap[kMaxVerifyRows];        // share of a row's expert weight that may be left out (0 = use all its experts)
};

struct SlotKvState {
    int seq_len = 0;                        // Committed token count
    int comp_len[4] = {0, 0, 0, 0};         // Committed compressed entries per source [L2, L8, L14, L20]
    int carry_valid[3] = {0, 0, 0};         // 1 if odd pending token is buffered for ratio=2 source [0..2]
    int carry_pos[3] = {-1, -1, -1};
    std::vector<int32_t> pages[4];          // Global Page IDs per KV source (identical across all ranks!)
    // Speculative rollback snapshot
    int snap_seq_len = -1;
    int snap_comp_len[4] = {0, 0, 0, 0};
    int snap_carry_valid[3] = {0, 0, 0};
    int snap_carry_pos[3] = {-1, -1, -1};
};

struct KvCheckpoint {
    int seq_len = 0;
    int read_by = 0;            // 0: prompt read by the long routine, 1: by the short one, 2: holds written words too
    bool cut = false;           // taken while a prompt was still being read when its request was cancelled
    int comp_len[4] = {0, 0, 0, 0};
    int carry_valid[3] = {0, 0, 0};
    int carry_pos[3] = {-1, -1, -1};
    std::vector<uint16_t> win_ring_host;    // 40 * 128 * 512 BF16 = 5 MiB
    std::vector<float>    carry_ckv_host;   // 3 * 512 F32 = 6 KiB
    std::vector<float>    carry_cscore_host;// 3 * 512 F32 = 6 KiB
    std::vector<uint16_t> final_norm_h_host;// optional [5120] BF16 (10 KiB) for 0-ULP exact 100% prompt replay!
    int32_t               greedy_first_tok = -1; // optional 0-ULP cached greedy argmax for 0.00ms exact replay!
    std::vector<uint16_t> dspark_win_host;  // optional [3 * 128 * 512] BF16 (384 KiB) DSpark SWA snapshot on prompt end
    int                   dspark_win_last_pos = -1;
    int                   dspark_win_valid = 0;
};

inline constexpr size_t kPageSpillBytes =
    static_cast<size_t>(kPageKvBytes) + static_cast<size_t>(kPageIkBytes) +
    static_cast<size_t>(kIndexHeadDim) * sizeof(__half) + sizeof(float); // 23,044 B / page (~903 B/tok cluster!)

// Zero-duplication Host RAM L2 spilled KV pages: each rank stores ONLY its locally owned pages!
struct HostSpilledPages {
    int total_pages = 0;
    int owner_counts[comm::kMaxWorld] = {0, 0, 0, 0};
    std::vector<uint8_t> page_owners[4];    // [src][p] -> original owner rank (identical across ranks!)
    std::vector<uint8_t> local_blob;        // tightly packed kPageSpillBytes for this rank's pages only
    size_t cluster_bytes() const noexcept { return static_cast<size_t>(total_pages) * kPageSpillBytes; }
    void clear() {
        total_pages = 0;
        for (int r = 0; r < comm::kMaxWorld; ++r) owner_counts[r] = 0;
        for (int s = 0; s < 4; ++s) page_owners[s].clear();
        local_blob.clear();
        local_blob.shrink_to_fit();
    }
};

class KvPool {
public:
    KvPool() = default;
    ~KvPool();
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    // Allocates paged compressed FP4 KV pool for `kv_pool_tokens` CLUSTER-WIDE tokens.
    // When `kv_world_size > 1` (DCP=TP), allocates ONLY `ceil(total_pages / kv_world_size)`
    // pages on this GPU (zero KV duplication across GPUs!).
    bool init(int max_slots, int kv_pool_tokens, int max_model_len,
              int kv_rank = 0, int kv_world_size = 1);
    void destroy();

    // Bind peer KV pool pointers after all ranks have called `init()` (DCP=TP PCIe P2P)
    void bind_peer_ptrs(uint8_t* const comp_ptrs[comm::kMaxWorld],
                        uint8_t* const idx_ptrs[comm::kMaxWorld],
                        int kv_world_size, int kv_rank);

    int max_slots() const noexcept { return max_slots_; }
    int total_pages() const noexcept { return total_pages_; }
    int local_pages() const noexcept { return local_pages_; }
    int kv_world_size() const noexcept { return peer_ptrs_.kv_world_size; }
    int kv_rank() const noexcept { return peer_ptrs_.kv_rank; }
    int free_page_count() const noexcept { return total_free_pages_; }
    int free_page_count_for_owner(int owner) const noexcept {
        return (owner >= 0 && owner < comm::kMaxWorld) ? static_cast<int>(free_pages_by_owner_[owner].size()) : 0;
    }
    int used_tokens_approx() const noexcept;
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }
    size_t paged_kv_bytes_local() const noexcept { return paged_kv_bytes_local_; }
    size_t paged_kv_bytes_cluster() const noexcept { return paged_kv_bytes_local_ * static_cast<size_t>(peer_ptrs_.kv_world_size); }

    // Ensure slot `s` has enough pages for up to `target_seq_len` tokens (updates GPU page table + COW!)
    bool ensure_capacity(int slot, int target_seq_len, cudaStream_t stream, comm::DirectComm* comm = nullptr);

    // Free all pages of slot `s` and reset its state
    void free_slot(int slot, cudaStream_t stream);

    // Zero-copy fork/copy prefix of length `prefix_len` from `src_slot` -> `dst_slot` (0-ULP Prefix Cache!)
    bool fork_prefix(int src_slot, int dst_slot, int prefix_len, cudaStream_t stream);

    // Move ownership of all pages + SWA ring + carry state from `src_slot` -> `dst_slot` (Y-Tree fork win!)
    void adopt_slot_move(int src_slot, int dst_slot, cudaStream_t stream);

    // Capture/restore exact SWA ring + odd-token carry checkpoint for 0-ULP partial/odd prefix reuse!
    void capture_checkpoint(int slot, KvCheckpoint& out, cudaStream_t stream);
    bool fork_from_checkpoint(int src_slot, int dst_slot, const KvCheckpoint& ckpt, cudaStream_t stream);

    // Wave 5D: Decoupled ParkedPrefixPool ownership transfer & COW fork + Host RAM L2 spill/restore
    void detach_pages(int src_slot, std::vector<int32_t> out_pages[4], int out_comp_len[4], int& out_seq_len);
    void release_detached_pages(std::vector<int32_t> pages[4]);
    bool fork_from_detached(int dst_slot, const std::vector<int32_t> pages[4], const KvCheckpoint& ckpt, cudaStream_t stream);
    void spill_detached_to_host(const std::vector<int32_t> pages[4], HostSpilledPages& out, cudaStream_t stream);
    bool can_restore_from_host(const HostSpilledPages& spill, const KvCheckpoint& ckpt) const;
    bool restore_from_host(int dst_slot, const HostSpilledPages& spill, const KvCheckpoint& ckpt,
                           cudaStream_t stream, comm::DirectComm* comm = nullptr);

    // Speculative checkpoint & O(1) 0-ULP rollback (supports single-slot and multi-slot row-range snapshots!)
    void snapshot_slot(int slot, cudaStream_t stream);
    void rollback_slot(int slot, int new_seq_len, cudaStream_t stream);
    void commit_verify_partial(int slot, int old_seq_len, int M, int n_commit, cudaStream_t stream);
    void snapshot_verify_rows(int slot, int old_seq_len, int row_off, int row_len, cudaStream_t stream);
    void commit_verify_partial_ex(int slot, int old_seq_len, int row_off, int row_len, int n_commit, cudaStream_t stream);

    // Sync slot `s`'s updated page table to GPU
    void sync_page_table(int slot, cudaStream_t stream);

    SlotKvState& slot(int s) { return slots_[s]; }
    const SlotKvState& slot(int s) const { return slots_[s]; }

    // Device pointers for kernels
    uint8_t*       d_comp_kv()       { return d_comp_kv_; }      // [local_pages, 64, 288]
    uint8_t*       d_idx_k()         { return d_idx_k_; }        // [local_pages, 64, 68]
    __half*        d_page_cent()     { return d_page_cent_; }    // [local_pages, 128] FP16 Higham centroid
    float*         d_page_rad()      { return d_page_rad_; }     // [local_pages] F32 Higham max radius (<0 => unsealed)
    const PeerKvPtrs& peer_ptrs() const noexcept { return peer_ptrs_; }
    __nv_bfloat16* d_win_ring()      { return d_win_ring_; }     // [max_slots, 40, 128, 512]
    __nv_bfloat16* d_snap_win_ring() { return d_snap_win_ring_; }// [1, 40, 128, 512] (5 MiB!)
    int32_t*       d_page_tables()   { return d_page_tables_; }  // [max_slots, 4, max_pages_per_src]
    int            max_pages_per_src() const noexcept { return max_pages_per_src_; }
    int            max_allocated_local_pages() const noexcept { return max_local_page_used_; }
    float*         d_carry_ckv()     { return d_carry_ckv_; }    // [max_slots, 3, 512] F32
    float*         d_carry_cscore()  { return d_carry_cscore_; } // [max_slots, 3, 512] F32
    int32_t*       d_carry_pos()     { return d_carry_pos_; }    // [max_slots, 3]
    float*         d_snap_ckv()      { return d_snap_ckv_; }     // [1, 3, 512]
    float*         d_snap_cscore()   { return d_snap_cscore_; }  // [1, 3, 512]
    int32_t*       d_snap_cpos()     { return d_snap_cpos_; }    // [1, 3]
    float*         d_ver_ckv()       { return d_ver_ckv_; }      // [3, 16, 512]
    float*         d_ver_cscore()    { return d_ver_cscore_; }   // [3, 16, 512]

private:
    int alloc_page();
    int alloc_page_with_owner(int owner);
    void release_page(int pid);

    int max_slots_ = 0;
    int total_pages_ = 0;
    int local_pages_ = 0;
    int total_free_pages_ = 0;
    int max_local_page_used_ = 0;
    int max_pages_per_src_ = 0;
    int snap_owner_slot_ = -1;
    size_t allocated_bytes_ = 0;
    size_t paged_kv_bytes_local_ = 0;

    PeerKvPtrs     peer_ptrs_{};
    uint8_t*       d_comp_kv_       = nullptr;
    uint8_t*       d_idx_k_         = nullptr;
    __half*        d_page_cent_     = nullptr;
    float*         d_page_rad_      = nullptr;
    __nv_bfloat16* d_win_ring_      = nullptr;
    __nv_bfloat16* d_snap_win_ring_ = nullptr;
    int32_t*       d_page_tables_   = nullptr;
    int32_t*       h_page_tables_   = nullptr;
    float*         d_carry_ckv_     = nullptr;
    float*         d_carry_cscore_  = nullptr;
    int32_t*       d_carry_pos_     = nullptr;
    float*         d_snap_ckv_      = nullptr;
    float*         d_snap_cscore_   = nullptr;
    int32_t*       d_snap_cpos_     = nullptr;
    float*         d_ver_ckv_       = nullptr;
    float*         d_ver_cscore_    = nullptr;
    // Wave 3E: Reusable pinned SWA ring staging + batched GPU page pack/unpack scratch for fast Prefix Cache!
    uint16_t*      h_ring_pin_      = nullptr;
    uint8_t*       d_spill_buf_     = nullptr;
    uint8_t*       h_spill_pin_     = nullptr;
    int32_t*       d_spill_lpids_   = nullptr;
    size_t         spill_cap_pages_ = 0;

    void ensure_spill_scratch(size_t n_pages);

    std::vector<SlotKvState> slots_;
    std::vector<int32_t> free_pages_by_owner_[comm::kMaxWorld];
    std::vector<uint32_t> page_refcnt_;
};

// Scratch workspace for CSA2 indexer + Split-KV FlashAttention + Zero-Duplication DCP=TP Local KV Staging
inline constexpr int kSplitKvMaxM        = kMaxVerifyRows;
inline constexpr int kSplitKvNumSplits   = 12; // 4 parallel SWA splits (32 keys each) + 8 compressed FP4 splits (64 keys each; 16*12=192=1 wave on 188 SMs!)
inline constexpr int kDcpStageCapPerRank = 32768; // 32K unique entries/rank (9 MiB/rank; 0 bytes on TP=1!)

struct AttnWorkspace {
    const __nv_bfloat16* pre_x = nullptr;   // when set: d_comp_ckv / d_comp_cscore already hold the compression projections of these rows
    int max_M = 0;
    int max_ctx = 0;
    int heads_local = 64;                   // 64 (TP=1), 32 (TP=2), or 16 (TP=4)
    int kv_world_size = 1;                  // 1 (TP=1), 2 (TP=2), or 4 (TP=4)
    int local_pages_cap = 0;                // KvPool::local_pages() when kv_world_size > 1
    int split_kv_cap = 16;                  // 48 on TP=2/4 (31-63 MiB), 16 on TP=1 (34 MiB -> zero VRAM bloat!)

    // Selected top-512 compressed indices per query [max_M, 512]
    int32_t* d_topk_comp = nullptr;         // [max_M, 512]
    // Layer-20 candidate block selection [max_M, 2048]
    int32_t* d_cand_blocks = nullptr;       // [max_M, 2048]
    int32_t* d_cand_count  = nullptr;       // [max_M]

    // Per-query L20 block-of-8 score scratch (16 rows x max_ctx/8 x 4B = 8 MiB @ 1M; ZERO full d_idx_scores!)
    int       idx_score_batch = 16;
    float*    d_blk_scores    = nullptr;    // [idx_score_batch, max_ctx / 8]
    int2*     d_owned_pages   = nullptr;    // [max_ctx / 64] compact {global_p, lpid} owned by this rank
    int32_t*  d_n_owned       = nullptr;    // [1] device count of owned pages
    int32_t*  h_n_owned       = nullptr;    // [1] pinned host count (used only on M > 16 L20 prefill)

    // Native Blackwell MXFP4 Indexer query buffers + Online In-SMEM Top-512 split staging
    uint8_t*  d_iq_fp4        = nullptr;    // [max_M, 32, 64] packed FP4 E2M1x2
    uint8_t*  d_iq_sc         = nullptr;    // [max_M, 32, 4]  UE8M0 scales
    float*    d_iq_norm       = nullptr;    // [max_M, 32]     L2 norm for Higham centroid pruning
    uint32_t* d_global_tau    = nullptr;    // [max_M]         atomic shared pruning threshold
    ScoreIdx* d_split_topk    = nullptr;    // [16, 32, 512]   2 MiB split-CTA Top-512 merge buffer

    // Distributed DCP=TP full-M top-K merge staging (0 bytes on TP=1!)
    ScoreIdx* d_local_topk    = nullptr;    // [max(max_M*512, 512*2048)] (8 MiB on TP>1)
    ScoreIdx* d_gather_topk   = nullptr;    // [kv_world_size, max(max_M*512, 512*2048)]

    // Zero-Duplication DCP=TP transient local KV staging (eliminates 75% remote PCIe reads across 38 layers! 0 bytes on TP=1!)
    int32_t*  d_topk_staged     = nullptr;  // [max_M, 512]: >=0 staged idx in d_kv_stage_all, -1 invalid, <=-2 overflow fallback -(cidx+2)
    uint8_t*  d_kv_stage_local  = nullptr;  // [kDcpStageCapPerRank, 288] (9 MiB on TP>1)
    uint8_t*  d_kv_stage_all    = nullptr;  // [kv_world_size, kDcpStageCapPerRank, 288] (18 MiB TP=2, 36 MiB TP=4)
    uint64_t* d_stage_page_mask = nullptr;  // [kv_world_size, local_pages_cap] (320 KiB @ 1M)
    int32_t*  d_stage_page_base = nullptr;  // [kv_world_size, local_pages_cap] (160 KiB @ 1M)
    int32_t*  d_stage_owner_cnt = nullptr;  // [kMaxWorld] device counts
    int32_t*  h_stage_owner_cnt = nullptr;  // [kMaxWorld] pinned host counts (used only for M > 16 prefill)

    // Split-KV FlashDecoding partial accumulators for decode/verify (M <= 16):
    //   [kSplitKvMaxM, heads_local, kSplitKvNumSplits, 512] F32 (<= 34 MiB @ 64h, 8.5 MiB @ 16h!)
    float*   d_split_o   = nullptr;
    float*   d_split_max = nullptr;         // [kSplitKvMaxM, heads_local, kSplitKvNumSplits]
    float*   d_split_sum = nullptr;         // [kSplitKvMaxM, heads_local, kSplitKvNumSplits]

    // Compressor intermediate scratch [max_M, 512]
    __nv_bfloat16* d_comp_latent = nullptr; // [max_M, 512]
    float*         d_comp_ckv    = nullptr; // [max_M, 512] F32
    float*         d_comp_cscore = nullptr; // [max_M, 512] F32
    __nv_bfloat16* d_idx_k_cur   = nullptr; // [max_M, 128]
    __nv_bfloat16* d_idx_q       = nullptr; // [max_M, 32 * 128]
    __nv_bfloat16* d_idx_w       = nullptr; // [max_M, 32]
    float2*        d_rope_cs     = nullptr; // [max_M, 32] precomputed exact FP64 inverse-RoPE (cos, -sin) -> 0 ABI spills!

    bool init(int max_m, int max_ctx_tokens, int heads_per_rank, int kv_ws = 1, int local_pages = 0);
    void destroy();
};

// Commit SWA sliding-window KV [M, 512] into slot's ring buffer at `start_pos..start_pos+M-1`
void kv_commit_swa_ring(
    KvPool& pool, int slot, int layer_id,
    const __nv_bfloat16* kv_win, int start_pos, int M,
    cudaStream_t s
);

// CUDA-Graph-safe & multi-slot batched SWA ring commit using device `BatchRowMeta` (M <= kMaxVerifyRows)
void kv_commit_swa_ring_meta(
    KvPool& pool, int layer_id,
    const __nv_bfloat16* kv_win,
    const BatchRowMeta* d_meta, int M,
    cudaStream_t s
);

// CUDA-Graph-safe Zero-Duplicate Y-Tree Fork prefix SWA ring commit (no-op when d_meta->fork_slot < 0)
void kv_commit_swa_fork_meta(
    KvPool& pool, int layer_id,
    const __nv_bfloat16* kv_win,
    const BatchRowMeta* d_meta,
    cudaStream_t s
);

// Run 2:1 or 1:1 KV compression + FP4 E2M1/E4M3 store + Indexer K FP4 E2M1/UE8M0 store.
// Under DCP=TP (`kv_world_size > 1`), each GPU writes ONLY its own pages & calls `comm->gpu_barrier(s)`.
// `yarn_inv_freq` is a tiny 32-double device array (256 bytes, replaces 256 MiB table!).
void kv_compress_and_store(
    KvPool& pool, AttnWorkspace& aws,
    int slot, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [M, 5120]
    const LayerWeights& lw,
    const double* yarn_inv_freq,            // [32] F64
    cublasLtHandle_t lt,
    int start_pos, int M,
    cudaStream_t s,
    comm::DirectComm* comm = nullptr,
    int ver_row_off = 0
);

// Pack C7 Batched KV Compress & Store across B=2..16 slots in ONE projection + ONE GPU barrier!
void kv_compress_and_store_batch(
    KvPool& pool, AttnWorkspace& aws,
    int n_segs,
    const int* slots,
    const int* start_pos,
    const int* row_offs,
    const int* row_lens,
    int total_M,
    int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [total_M, 5120]
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    cublasLtHandle_t lt,
    cudaStream_t s,
    comm::DirectComm* comm = nullptr
);

// Run CSA2 Sparse Indexer on index_source layers [2,8,14,20,24,28,32,36].
// Under DCP=TP (`kv_world_size > 1`), each GPU scores ONLY its locally owned pages (TPx faster!)
// and merges exact 0-ULP global top-512 / top-2048 via GPU-only P2P allgather!
void csa2_run_indexer(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [M, 5120]
    const __nv_bfloat16* qr_norm,           // [M, 1280]
    const LayerWeights& lw,
    const double* yarn_inv_freq,            // [32] F64
    int start_pos, int M,
    cudaStream_t s,
    comm::DirectComm* comm = nullptr,
    int topk_row_off = 0,
    int cand_row_off = -1
);

// Pack C7 Batched CSA2 Sparse Indexer across B=2..16 slots:
// ONE idx_wq_b + ONE RoPE + ONE FP4 quant + ONE idx_weights_proj + ONE P2P AllGather + ONE merge!
void csa2_run_indexer_batch(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int n_segs,
    const int* slots,
    const int* start_pos,
    const int* row_offs,
    const int* row_lens,
    int total_M,
    const int32_t* d_pos,                   // [total_M] on device
    int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [total_M, 5120]
    const __nv_bfloat16* qr_norm,           // [total_M, 1280]
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    cudaStream_t s,
    comm::DirectComm* comm = nullptr
);

// Zero-Duplication DCP=TP Local KV Staging (called ONCE per indexer layer on TP>1!):
// Each GPU packs ONLY its locally owned unique compressed FP4 KV entries referenced by
// `aws.d_topk_comp[0..M-1, 0..511]`, runs ONE coalesced AllGather into `aws.d_kv_stage_all`,
// and remaps `aws.d_topk_staged` so ALL 4-6 subsequent attention layers read 100% from local
// 1,800 GB/s GDDR7 / L2 cache (ZERO remote PCIe reads, ZERO KV pool duplication, 100% CUDA-Graph safe!).
void csa2_stage_dcp_topk_kv(
    KvPool& pool, AttnWorkspace& aws,
    int slot_arg, int kv_src_idx, int ratio,
    const BatchRowMeta* d_meta,             // non-null for forward_batch_meta, null for forward_chunk
    int start_pos_arg, int M,
    cudaStream_t s,
    comm::DirectComm* comm
);

// Exact CSA2 Sparse + SWA FlashAttention with `attn_sink`!
// Automatically uses 188-SM Split-KV FlashDecoding (17 parallel KV partitions + fused inverse-RoPE + FP8-QDQ!)
// for decode/verify (`M <= 16 && ratio > 0`), and Blackwell BF16 Tensor Core MQA attention for prefill!
// When `fused_post_inv_rope_qdq == true`, applies inverse RoPE (`inv_freq`) + block-32 FP8 QDQ directly in the epilogue!
bool pf_attn_nvfp4_active() noexcept;

void csa2_sparse_flash_attn(
    KvPool& pool, const AttnWorkspace& aws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,                 // [M, heads_local, 512]
    const __nv_bfloat16* kv_win_cur,        // [M, 512]
    const float* attn_sink,                 // [heads_local]
    __nv_bfloat16* attn_out,                // [M, heads_local, 512]
    int start_pos, int M, int heads_local,
    cudaStream_t s,
    const double* post_inv_freq = nullptr,  // non-null => fuse inverse RoPE + FP8 QDQ into epilogue!
    uint8_t* out_fp8 = nullptr,             // optional fused MXFP8 output for wo_a (linear M<=16 or swz128x4 M>16)
    uint8_t* out_sc_lin = nullptr,
    bool fuse_commit_swa = false,           // true (M<=16) => fuse kv_commit_swa_ring into splitkv_merge!
    bool out_fp8_swz128x4 = false,          // true (M>16 prefill) => write G x [M,4096] FP8 + G x [m_pad,128] 128x4 scales
    int topk_row_off = 0,                   // row offset into aws.d_topk_comp / d_topk_staged (for Decoder Pyramid!)
    bool out_nvfp4_swz128x4 = false         // true (M>16 NVFP4 prefill) => write G x [M,2048] E2M1 + G x [m_pad,256] UE4M3
);

// CUDA-Graph-safe & multi-slot batched CSA2 FlashAttention using device `BatchRowMeta` (M <= 16)
void csa2_sparse_flash_attn_meta(
    KvPool& pool, const AttnWorkspace& aws,
    int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,                 // [M, heads_local, 512]
    const __nv_bfloat16* kv_win_cur,        // [M, 512]
    const float* attn_sink,                 // [heads_local]
    __nv_bfloat16* attn_out,                // [M, heads_local, 512]
    const BatchRowMeta* d_meta, int M, int heads_local,
    cudaStream_t s,
    const double* post_inv_freq = nullptr,
    uint8_t* out_fp8 = nullptr,
    uint8_t* out_sc_lin = nullptr,
    bool fuse_commit_swa = false,
    int8_t*  out_i8 = nullptr,
    float*   out_i8_sc = nullptr,
    int32_t* out_i8_sum8 = nullptr
);

} // namespace ds41j::attn
