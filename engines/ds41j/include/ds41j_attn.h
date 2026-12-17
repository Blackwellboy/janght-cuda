#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace ds41j::attn {

// ============================================================================
// Exact 890 B/tok (~905 MiB @ 1M tokens!) Paged Compressed FP4 KV Pool
//
// Layout per token across the 4 shared KV sources (L2:r2, L8:r2, L14:r2, L20:r1):
//   - Compressed KV entry: 256 B FP4 E2M1 + 32 B FP8 E4M3 (block=16) = 288 B
//   - Index key entry:      64 B FP4 E2M1 +  4 B UE8M0    (block=32) =  68 B
//   - Total per compressed entry = 356 B; entries per token = 0.5+0.5+0.5+1 = 2.5
//   - 2.5 * 356 B = 890 B/token -> 890.0 MiB at 1,048,576 tokens!
//   - Plus 40L x 128 x 512 BF16 SWA ring = 5.0 MiB/slot -> ~905 MiB total @ 1M!
// ============================================================================

inline constexpr int kPageEntries = 64;     // 64 compressed entries per page
inline constexpr int kPageKvBytes = kPageEntries * kKvEntryBytes;     // 18,432 B
inline constexpr int kPageIkBytes = kPageEntries * kIndexKeyBytes;    //  4,352 B

struct SlotKvState {
    int seq_len = 0;                        // Committed token count
    int comp_len[4] = {0, 0, 0, 0};         // Committed compressed entries per source [L2, L8, L14, L20]
    int carry_valid[3] = {0, 0, 0};         // 1 if odd pending token is buffered for ratio=2 source [0..2]
    int carry_pos[3] = {-1, -1, -1};
    std::vector<int32_t> pages[4];          // Page IDs per KV source
    // Speculative rollback snapshot
    int snap_seq_len = -1;
    int snap_comp_len[4] = {0, 0, 0, 0};
    int snap_carry_valid[3] = {0, 0, 0};
    int snap_carry_pos[3] = {-1, -1, -1};
};

struct KvCheckpoint {
    int seq_len = 0;
    int comp_len[4] = {0, 0, 0, 0};
    int carry_valid[3] = {0, 0, 0};
    int carry_pos[3] = {-1, -1, -1};
    std::vector<uint16_t> win_ring_host;    // 40 * 128 * 512 BF16 = 5 MiB
    std::vector<float>    carry_ckv_host;   // 3 * 512 F32 = 6 KiB
    std::vector<float>    carry_cscore_host;// 3 * 512 F32 = 6 KiB
};

class KvPool {
public:
    KvPool() = default;
    ~KvPool();
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    // Allocates paged compressed FP4 KV pool for `kv_pool_tokens` total tokens across `max_slots` slots
    // (1,048,576 tokens -> ~890 MiB paged pool + ~5 MiB/slot SWA ring!).
    bool init(int max_slots, int kv_pool_tokens, int max_model_len);
    void destroy();

    int max_slots() const noexcept { return max_slots_; }
    int total_pages() const noexcept { return total_pages_; }
    int free_page_count() const noexcept { return static_cast<int>(free_pages_.size()); }
    int used_tokens_approx() const noexcept;
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }

    // Ensure slot `s` has enough pages for up to `target_seq_len` tokens (updates GPU page table!)
    bool ensure_capacity(int slot, int target_seq_len, cudaStream_t stream);

    // Free all pages of slot `s` and reset its state
    void free_slot(int slot, cudaStream_t stream);

    // Zero-copy fork/copy prefix of length `prefix_len` from `src_slot` -> `dst_slot`!
    // Shares committed read-only pages via refcounts (copy-on-write for partial tail page!)
    // and copies exact SWA ring (128 tokens) + odd-token pending carry -> 0-ULP Prefix Cache!
    bool fork_prefix(int src_slot, int dst_slot, int prefix_len, cudaStream_t stream);

    // Capture/restore exact SWA ring + odd-token carry checkpoint for 0-ULP partial/odd prefix reuse!
    void capture_checkpoint(int slot, KvCheckpoint& out, cudaStream_t stream);
    bool fork_from_checkpoint(int src_slot, int dst_slot, const KvCheckpoint& ckpt, cudaStream_t stream);

    // Speculative checkpoint & O(1) 0-ULP rollback (restores exact SWA ring + exact odd-token carry + comp_len!)
    void snapshot_slot(int slot, cudaStream_t stream);
    void rollback_slot(int slot, int new_seq_len, cudaStream_t stream);
    // Exact partial-accept rollback after verifying `[old_seq_len .. old_seq_len + M - 1]` and accepting `n_commit` tokens (`1 <= n_commit <= M`)!
    void commit_verify_partial(int slot, int old_seq_len, int M, int n_commit, cudaStream_t stream);

    // Sync slot `s`'s updated page table to GPU
    void sync_page_table(int slot, cudaStream_t stream);

    SlotKvState& slot(int s) { return slots_[s]; }
    const SlotKvState& slot(int s) const { return slots_[s]; }

    // Device pointers for kernels
    uint8_t*       d_comp_kv()       { return d_comp_kv_; }      // [total_pages, 64, 288]
    uint8_t*       d_idx_k()         { return d_idx_k_; }        // [total_pages, 64, 68]
    __nv_bfloat16* d_win_ring()      { return d_win_ring_; }     // [max_slots, 40, 128, 512]
    __nv_bfloat16* d_snap_win_ring() { return d_snap_win_ring_; }// [max_slots, 40, 128, 512]
    int32_t*       d_page_tables()   { return d_page_tables_; }  // [max_slots, 4, max_pages_per_src]
    int            max_pages_per_src() const noexcept { return max_pages_per_src_; }
    float*         d_carry_ckv()     { return d_carry_ckv_; }    // [max_slots, 3, 512] F32
    float*         d_carry_cscore()  { return d_carry_cscore_; } // [max_slots, 3, 512] F32
    int32_t*       d_carry_pos()     { return d_carry_pos_; }    // [max_slots, 3]
    float*         d_snap_ckv()      { return d_snap_ckv_; }
    float*         d_snap_cscore()   { return d_snap_cscore_; }
    int32_t*       d_snap_cpos()     { return d_snap_cpos_; }
    // Verify-row staging for 0-ULP partial-accept odd-carry recovery: [3, 16, 512] F32 (96 KiB)
    float*         d_ver_ckv()       { return d_ver_ckv_; }
    float*         d_ver_cscore()    { return d_ver_cscore_; }

private:
    int alloc_page();
    void release_page(int pid);

    int max_slots_ = 0;
    int total_pages_ = 0;
    int max_pages_per_src_ = 0;
    size_t allocated_bytes_ = 0;

    uint8_t*       d_comp_kv_       = nullptr;
    uint8_t*       d_idx_k_         = nullptr;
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

    std::vector<SlotKvState> slots_;
    std::vector<int32_t> free_pages_;
    std::vector<uint32_t> page_refcnt_;
};

// Scratch workspace for CSA2 indexer + sparse attention (per chunk up to max_M tokens)
struct AttnWorkspace {
    int max_M = 0;
    int max_ctx = 0;
    int heads_local = 64;                   // 64 (TP=1) or 32 (TP=2)

    // Selected top-512 compressed indices per query [max_M, 512] (shared across layers until next index_source)
    int32_t* d_topk_comp = nullptr;         // [max_M, 512]
    // Layer-20 candidate block selection [max_M, 2048] (block indices of size 8 -> 16,384 cap!)
    int32_t* d_cand_blocks = nullptr;       // [max_M, 2048]
    int32_t* d_cand_count  = nullptr;       // [max_M]

    // Per-query indexer score scratch (only for 1 query row at a time or chunked up to 16 rows -> small!)
    // At 1M context, max_comp = 1,048,576; chunked 16 rows x 1M x 4B = 64 MiB (or 8 rows = 32 MiB)!
    int      idx_score_batch = 8;
    float*   d_idx_scores = nullptr;        // [idx_score_batch, max_ctx]
    // Block max scores for L20 candidate selection [idx_score_batch, max_ctx / 8]
    float*   d_blk_scores = nullptr;

    // Compressor intermediate scratch [max_M, 512]
    __nv_bfloat16* d_comp_latent = nullptr; // [max_M, 512]
    float*         d_comp_ckv    = nullptr; // [max_M, 512] F32
    float*         d_comp_cscore = nullptr; // [max_M, 512] F32
    __nv_bfloat16* d_idx_k_cur   = nullptr; // [max_M, 128]
    __nv_bfloat16* d_idx_q       = nullptr; // [max_M, 32 * 128]
    __nv_bfloat16* d_idx_w       = nullptr; // [max_M, 32]

    bool init(int max_m, int max_ctx_tokens, int heads_per_rank);
    void destroy();
};

// Commit SWA sliding-window KV [M, 512] into slot's ring buffer at `start_pos..start_pos+M-1`
void kv_commit_swa_ring(
    KvPool& pool, int slot, int layer_id,
    const __nv_bfloat16* kv_win, int start_pos, int M,
    cudaStream_t s
);

// Run 2:1 or 1:1 KV compression + FP4 E2M1/E4M3 store + Indexer K FP4 E2M1/UE8M0 store
// Handles exact odd-token pending-carry across ANY chunk size (1, 5, 7, 512, 2048, unaligned!).
void kv_compress_and_store(
    KvPool& pool, AttnWorkspace& aws,
    int slot, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [M, 5120]
    const LayerWeights& lw,
    const float* yarn_cos, const float* yarn_sin,
    cublasLtHandle_t lt,
    int start_pos, int M,
    cudaStream_t s
);

// Run CSA2 Sparse Indexer on index_source layers [2,8,14,20,24,28,32,36]:
// Produces `aws.d_topk_comp [M, 512]` (and `aws.d_cand_blocks [M, 2048]` at layer 20!).
// Scales cleanly to full 1,048,576 (1M) context with bounded 32-64 MiB transient!
void csa2_run_indexer(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,            // [M, 5120]
    const __nv_bfloat16* qr_norm,           // [M, 1280]
    const LayerWeights& lw,
    const float* yarn_cos, const float* yarn_sin,
    int start_pos, int M,
    cudaStream_t s
);

// Exact CSA2 Sparse + SWA FlashAttention with `attn_sink`!
// Q [M, heads_local, 512] attends over:
//   - SWA window [max(0, pos-127)..pos] from `pool.d_win_ring()` (or `kv_win_cur` for current chunk)
//   - Selected compressed entries `aws.d_topk_comp[m, 0..511]` (when ratio > 0) dequantized on the fly from FP4!
// Writes `attn_out [M, heads_local * 512]` BF16!
void csa2_sparse_flash_attn(
    KvPool& pool, const AttnWorkspace& aws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,                 // [M, heads_local, 512]
    const __nv_bfloat16* kv_win_cur,        // [M, 512] (current chunk's SWA KV, already committed or live)
    const float* attn_sink,                 // [heads_local]
    __nv_bfloat16* attn_out,                // [M, heads_local, 512]
    int start_pos, int M, int heads_local,
    cudaStream_t s
);

} // namespace ds41j::attn
