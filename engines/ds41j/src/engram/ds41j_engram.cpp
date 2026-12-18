// ============================================================================
// ds41j_engram.cpp — SSD-Resident 203 GB Engram Provider
//
// Features:
//  - Zero external libraries: uses raw Linux kernel io_uring syscalls
//    (__NR_io_uring_setup / __NR_io_uring_enter / __NR_io_uring_register)
//    with IORING_OP_READ_FIXED!
//  - Probes STATX_DIOALIGN on NVMe (512 B on DGX Spark Samsung NVMe vs 4096 B
//    -> 6.16x less read amplification for 256B weight + 8B scale rows!).
//  - 8 parallel worker threads, each with its own O_DIRECT fd + io_uring +
//    registered aligned read buffer!
//  - Sharded 64-way concurrent LRU RAM hot cache (default 2 GiB, configurable)
//    storing dequantized BF16 [256] rows -> sub-ms hits on multi-turn agentic prompts!
//  - 25 ms background NVMe APST keepalive thread preventing SSD sleep latency spikes.
//  - Exact 1214 N-gram hash engine loaded from engram_aux.safetensors.
// ============================================================================

#include "ds41j_engram.h"
#include "ds41j_config.h"

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ds41j::engram {
namespace {

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Fast exact FP8 E4M3 -> float32 LUT (256 entries, initialized once!)
struct Fp8Tables {
    float e4m3[256];
    float ue8m0[256];
    Fp8Tables() {
        for (int i = 0; i < 256; ++i) {
            uint8_t b = static_cast<uint8_t>(i);
            uint32_t sign = (b >> 7) & 1u;
            uint32_t exp  = (b >> 3) & 0xFu;
            uint32_t mant = b & 0x7u;
            float val = 0.0f;
            if (exp == 0xFu && mant == 0x7u) {
                val = 0.0f; // NaN -> 0
            } else if (exp == 0u) {
                val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
            } else {
                val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            }
            e4m3[i] = sign ? -val : val;

            if (i == 255) {
                ue8m0[i] = 0.0f;
            } else if (i == 0) {
                uint32_t bits = 0x00400000u;
                std::memcpy(&ue8m0[i], &bits, 4);
            } else {
                uint32_t bits = static_cast<uint32_t>(i) << 23;
                std::memcpy(&ue8m0[i], &bits, 4);
            }
        }
    }
};

static const Fp8Tables& fp8_tables() {
    static const Fp8Tables t;
    return t;
}

static bool parse_safetensors_offset(
    const std::string& path,
    const std::string& tensor_name,
    uint64_t& out_abs_off,
    uint64_t& out_nbytes,
    uint64_t& out_rows
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ssize_t got = ::pread(fd, hdr.data(), static_cast<size_t>(hdr_len), 8);
    ::close(fd);
    if (got != static_cast<ssize_t>(hdr_len)) return false;

    const std::string key = "\"" + tensor_name + "\"";
    size_t pos = hdr.find(key);
    if (pos == std::string::npos) return false;
    size_t s0 = hdr.find('{', pos + key.size());
    size_t s1 = hdr.find('}', s0);
    if (s0 == std::string::npos || s1 == std::string::npos) return false;
    std::string obj = hdr.substr(s0, s1 - s0 + 1);

    size_t sp = obj.find("\"shape\"");
    if (sp == std::string::npos) return false;
    size_t sb = obj.find('[', sp);
    if (sb == std::string::npos) return false;
    out_rows = std::strtoull(obj.c_str() + sb + 1, nullptr, 10);

    size_t dp = obj.find("\"data_offsets\"");
    if (dp == std::string::npos) return false;
    size_t db = obj.find('[', dp);
    if (db == std::string::npos) return false;
    char* end1 = nullptr;
    uint64_t b0 = std::strtoull(obj.c_str() + db + 1, &end1, 10);
    if (!end1) return false;
    size_t comma = obj.find(',', static_cast<size_t>(end1 - obj.c_str()));
    if (comma == std::string::npos) return false;
    uint64_t b1 = std::strtoull(obj.c_str() + comma + 1, nullptr, 10);
    if (b1 < b0) return false;
    out_abs_off = 8ULL + hdr_len + b0;
    out_nbytes = b1 - b0;
    return true;
}

static uint32_t probe_dio_align(int fd) {
#ifdef STATX_DIOALIGN
    struct statx stx{};
    if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0) {
        if ((stx.stx_mask & STATX_DIOALIGN) && stx.stx_dio_offset_align >= 512u) {
            return stx.stx_dio_offset_align;
        }
    }
#endif
    return 4096u;
}

// Minimal raw Linux io_uring wrapper for batched IORING_OP_READ_FIXED (zero external deps!)
struct RawIoUring {
    static constexpr uint32_t kQueueDepth = 512;
    int ring_fd = -1;
    void* sq_ptr = nullptr;
    size_t sq_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    uint8_t* reg_buf = nullptr;
    size_t   reg_buf_bytes = 0;
    bool     registered = false;

    bool init(size_t buf_bytes) {
        struct io_uring_params p{};
        ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, kQueueDepth, &p));
        if (ring_fd < 0) return false;

        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(::mmap(
            nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

        auto* cb = static_cast<uint8_t*>(cq_ptr);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        // Allocate 4 KiB page-aligned registered buffer for O_DIRECT READ_FIXED
        reg_buf_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
        if (::posix_memalign(reinterpret_cast<void**>(&reg_buf), 4096, reg_buf_bytes) != 0) {
            reg_buf = nullptr;
            destroy();
            return false;
        }
        std::memset(reg_buf, 0, reg_buf_bytes);
        struct iovec iov{reg_buf, reg_buf_bytes};
        if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
            registered = true;
        }
        return true;
    }

    void destroy() {
        if (ring_fd >= 0 && registered) {
            ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            registered = false;
        }
        if (reg_buf) { std::free(reg_buf); reg_buf = nullptr; }
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }

    struct ReadReq {
        int fd;
        uint64_t offset;
        uint32_t len;
        uint32_t buf_off;
    };

    // Submit up to kQueueDepth aligned reads in a single io_uring_enter syscall and wait for all!
    bool submit_and_wait(const ReadReq* reqs, uint32_t count) {
        if (count == 0) return true;
        uint32_t tail = *sq_tail;
        const uint32_t mask = *sq_mask;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe.fd        = reqs[i].fd;
            sqe.off       = reqs[i].offset;
            sqe.addr      = reinterpret_cast<uint64_t>(reg_buf + reqs[i].buf_off);
            sqe.len       = reqs[i].len;
            sqe.buf_index = 0;
            sqe.user_data = i;
            sq_array[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

        uint32_t completed = 0;
        long ret = ::syscall(__NR_io_uring_enter, ring_fd, count, count, IORING_ENTER_GETEVENTS, nullptr, 0);
        if (ret < 0) return false;

        uint32_t c_head = *cq_head;
        const uint32_t c_mask = *cq_mask;
        while (completed < count) {
            uint32_t c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            if (c_head == c_tail) {
                ::syscall(__NR_io_uring_enter, ring_fd, 0, count - completed, IORING_ENTER_GETEVENTS, nullptr, 0);
                continue;
            }
            while (c_head != c_tail && completed < count) {
                const struct io_uring_cqe& cqe = cqes[c_head & c_mask];
                if (cqe.res < 0) return false;
                ++c_head;
                ++completed;
            }
            __atomic_store_n(cq_head, c_head, __ATOMIC_RELEASE);
        }
        return true;
    }
};

// 64-shard bounded LRU cache storing dequantized BF16 [256] rows (512 bytes/row)
struct RowCacheShard {
    struct Entry {
        uint64_t key;
        uint16_t vals[256];
    };
    std::mutex mu;
    size_t max_entries = 0;
    std::list<Entry> lru;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map;

    bool lookup(uint64_t key, uint16_t* dst) {
        if (max_entries == 0) return false;
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it == map.end()) return false;
        lru.splice(lru.begin(), lru, it->second);
        std::memcpy(dst, it->second->vals, 256 * sizeof(uint16_t));
        return true;
    }

    void insert(uint64_t key, const uint16_t* vals) {
        if (max_entries == 0) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it != map.end()) {
            std::memcpy(it->second->vals, vals, 256 * sizeof(uint16_t));
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        if (lru.size() >= max_entries) {
            auto last = std::prev(lru.end());
            map.erase(last->key);
            last->key = key;
            std::memcpy(last->vals, vals, 256 * sizeof(uint16_t));
            lru.splice(lru.begin(), lru, last);
            map[key] = last;
        } else {
            lru.emplace_front();
            auto fr = lru.begin();
            fr->key = key;
            std::memcpy(fr->vals, vals, 256 * sizeof(uint16_t));
            map[key] = fr;
        }
    }
};

static inline void dequant_engram_row(const uint8_t* w256, const uint8_t* s8, uint16_t* out256) noexcept {
    const auto& tbl = fp8_tables();
    for (int g = 0; g < 8; ++g) {
        const float sc = tbl.ue8m0[s8[g]];
        const uint8_t* wp = w256 + g * 32;
        uint16_t* op = out256 + g * 32;
        for (int i = 0; i < 32; ++i) {
            op[i] = f32_to_bf16_rn(tbl.e4m3[wp[i]] * sc);
        }
    }
}

} // namespace

struct EngramStore::Impl {
    EngramHashMeta meta;
    EngramConfig cfg;

    struct LayerFile {
        std::string path;
        int fd_dio = -1;
        int fd_buf = -1;
        uint64_t w_off = 0, w_nbytes = 0, num_rows = 0;
        uint64_t s_off = 0, s_nbytes = 0;
    };
    LayerFile files[2];
    uint32_t dio_align = 512u;
    bool using_dio = false;
    bool using_uring = false;

    static constexpr int kCacheShards = 64;
    RowCacheShard cache[kCacheShards];

    // Persistent worker pool with per-worker io_uring
    struct MissItem {
        uint64_t row;
        uint32_t uid;
    };
    struct Worker {
        std::thread th;
        RawIoUring ring;
        uint8_t* fallback_buf = nullptr;
        size_t fallback_sz = 0;
        std::vector<MissItem> misses;
    };
    std::vector<Worker> workers;

    // Work dispatch state
    enum class WorkMode : int { SmallUniq = 0, BulkLookup = 1, BulkRead = 2, BulkScatter = 3 };
    std::mutex bulk_mu;
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    bool stop_flag = false;
    uint64_t gen = 0;
    int active_workers = 0;

    WorkMode work_mode = WorkMode::SmallUniq;
    int cur_layer_slot = 0;
    const std::vector<int64_t>* cur_uniq = nullptr;
    std::vector<uint16_t>* cur_out_uniq = nullptr;

    // Reusable bulk-prefill scratch buffers (dedup -> parallel LRU -> LBA-sorted sector-coalesced io_uring -> parallel scatter)
    std::vector<int64_t>  dedup_keys;
    std::vector<uint32_t> dedup_vals;
    std::vector<uint64_t> bulk_uniq_rows;
    std::vector<int32_t>  bulk_slot_to_uniq;
    std::vector<uint16_t> bulk_uniq_bf16;
    std::vector<MissItem> bulk_misses;
    size_t bulk_total_slots = 0;
    uint16_t* bulk_out_bf16 = nullptr;

    // Async prefetch threads (one per layer slot 0=L1, 1=L14)
    std::thread pf_thread[2];
    bool pf_active[2] = {false, false};
    bool pf_ok[2] = {true, true};

    // APST keepalive thread
    std::thread apst_th;
    std::atomic<bool> apst_stop{false};

    // Telemetry
    std::atomic<uint64_t> stat_lookups{0};
    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_ssd_reads{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};

    void run_workers(WorkMode mode, int layer_slot) {
        std::unique_lock<std::mutex> lk(work_mu);
        work_mode = mode;
        cur_layer_slot = layer_slot;
        active_workers = static_cast<int>(workers.size());
        ++gen;
        work_cv.notify_all();
        done_cv.wait(lk, [&] { return active_workers == 0; });
    }

    void worker_loop(int wid) {
        uint64_t my_gen = 0;
        const size_t n_workers = workers.size();
        const uint32_t align = using_dio ? dio_align : 1u;
        // Per row we read 256B weight + 8B scale; aligned chunk is <= align*2 per op
        const uint32_t slot_stride = std::max(align * 2u, 1024u);
        const uint32_t max_batch_rows = RawIoUring::kQueueDepth / 2u;

        std::vector<RawIoUring::ReadReq> reqs(RawIoUring::kQueueDepth);
        std::vector<uint32_t> w_in_off(RawIoUring::kQueueDepth);
        std::vector<uint32_t> s_in_off(RawIoUring::kQueueDepth);
        std::vector<uint32_t> batch_uid(RawIoUring::kQueueDepth);
        std::vector<uint64_t> batch_row(RawIoUring::kQueueDepth);

        while (true) {
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait(lk, [&] { return stop_flag || gen > my_gen; });
                if (stop_flag) return;
                my_gen = gen;
            }

            const auto& lf = files[cur_layer_slot];
            const int fd = using_dio ? lf.fd_dio : lf.fd_buf;
            RawIoUring& ring = workers[wid].ring;
            uint64_t local_reads = 0;
            uint64_t local_bytes = 0;
            uint64_t local_hits = 0;

            if (work_mode == WorkMode::BulkLookup) {
                const size_t total_u = bulk_uniq_rows.size();
                const size_t chunk = (total_u + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total_u, wid * chunk);
                const size_t i1 = std::min(total_u, i0 + chunk);
                const int lslot = cur_layer_slot;
                auto& my_misses = workers[wid].misses;
                my_misses.clear();
                for (size_t u = i0; u < i1; ++u) {
                    const uint64_t row = bulk_uniq_rows[u];
                    const uint64_t ckey = (static_cast<uint64_t>(lslot) << 48) | row;
                    const size_t shard = (ckey * 11400714819323198485ULL) >> 58;
                    if (cache[shard].lookup(ckey, bulk_uniq_bf16.data() + u * 256ULL)) {
                        ++local_hits;
                    } else {
                        my_misses.push_back(MissItem{row, static_cast<uint32_t>(u)});
                    }
                }
                stat_hits.fetch_add(local_hits, std::memory_order_relaxed);
            } else if (work_mode == WorkMode::BulkRead) {
                // Contiguous sorted-LBA partition per worker -> maximal scale-sector (64 rows/512B) & weight-sector (2 rows/512B) coalescing!
                const size_t total_m = bulk_misses.size();
                const size_t chunk = (total_m + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total_m, wid * chunk);
                const size_t i1 = std::min(total_m, i0 + chunk);
                const int lslot = cur_layer_slot;

                if (using_uring && ring.ring_fd >= 0) {
                    uint32_t n_reqs = 0;
                    uint32_t n_rows = 0;
                    uint64_t last_w_al = UINT64_MAX, last_s_al = UINT64_MAX;
                    uint32_t last_w_buf = 0, last_w_len = 0, last_s_buf = 0, last_s_len = 0;

                    auto flush_coalesced = [&]() {
                        if (n_rows == 0) return;
                        ring.submit_and_wait(reqs.data(), n_reqs);
                        for (uint32_t j = 0; j < n_rows; ++j) {
                            uint16_t* dst = bulk_uniq_bf16.data() + static_cast<size_t>(batch_uid[j]) * 256ULL;
                            dequant_engram_row(ring.reg_buf + w_in_off[j], ring.reg_buf + s_in_off[j], dst);
                            const uint64_t ckey = (static_cast<uint64_t>(lslot) << 48) | batch_row[j];
                            const size_t shard = (ckey * 11400714819323198485ULL) >> 58;
                            cache[shard].insert(ckey, dst);
                        }
                        n_reqs = 0;
                        n_rows = 0;
                        last_w_al = UINT64_MAX;
                        last_s_al = UINT64_MAX;
                    };

                    for (size_t m = i0; m < i1; ++m) {
                        const uint64_t row = bulk_misses[m].row;
                        const uint32_t uid = bulk_misses[m].uid;
                        const uint64_t w_abs = lf.w_off + row * 256ULL;
                        const uint64_t s_abs = lf.s_off + row * 8ULL;
                        const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                        const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                        const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                        const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                        const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                        const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;

                        bool reuse_w = (using_dio && last_w_al != UINT64_MAX && w_abs >= last_w_al &&
                                        (w_abs - last_w_al) + 256ULL <= last_w_len);
                        bool reuse_s = (using_dio && last_s_al != UINT64_MAX && s_abs >= last_s_al &&
                                        (s_abs - last_s_al) + 8ULL <= last_s_len);
                        uint32_t add_reqs = (reuse_w ? 0u : 1u) + (reuse_s ? 0u : 1u);
                        if (n_reqs + add_reqs > RawIoUring::kQueueDepth || n_rows >= RawIoUring::kQueueDepth) {
                            flush_coalesced();
                            reuse_w = false;
                            reuse_s = false;
                        }
                        if (!reuse_w) {
                            const uint32_t buf_w = n_reqs * slot_stride;
                            reqs[n_reqs++] = {fd, w_al, w_len, buf_w};
                            last_w_al = w_al; last_w_buf = buf_w; last_w_len = w_len;
                            ++local_reads;
                            local_bytes += w_len;
                        }
                        if (!reuse_s) {
                            const uint32_t buf_s = n_reqs * slot_stride;
                            reqs[n_reqs++] = {fd, s_al, s_len, buf_s};
                            last_s_al = s_al; last_s_buf = buf_s; last_s_len = s_len;
                            ++local_reads;
                            local_bytes += s_len;
                        }
                        w_in_off[n_rows] = last_w_buf + static_cast<uint32_t>(w_abs - last_w_al);
                        s_in_off[n_rows] = last_s_buf + static_cast<uint32_t>(s_abs - last_s_al);
                        batch_uid[n_rows] = uid;
                        batch_row[n_rows] = row;
                        ++n_rows;
                    }
                    flush_coalesced();
                } else {
                    uint8_t* fbuf = workers[wid].fallback_buf;
                    for (size_t m = i0; m < i1; ++m) {
                        const uint64_t row = bulk_misses[m].row;
                        const uint32_t uid = bulk_misses[m].uid;
                        const uint64_t w_abs = lf.w_off + row * 256ULL;
                        const uint64_t s_abs = lf.s_off + row * 8ULL;
                        const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                        const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                        const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                        const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                        const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                        const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;
                        (void)::pread(fd, fbuf, w_len, static_cast<off_t>(w_al));
                        (void)::pread(fd, fbuf + slot_stride, s_len, static_cast<off_t>(s_al));
                        uint16_t* dst = bulk_uniq_bf16.data() + static_cast<size_t>(uid) * 256ULL;
                        dequant_engram_row(fbuf + w_pre, fbuf + slot_stride + s_pre, dst);
                        const uint64_t ckey = (static_cast<uint64_t>(lslot) << 48) | row;
                        const size_t shard = (ckey * 11400714819323198485ULL) >> 58;
                        cache[shard].insert(ckey, dst);
                        local_reads += 2;
                        local_bytes += w_len + s_len;
                    }
                }
            } else if (work_mode == WorkMode::BulkScatter) {
                const size_t total = bulk_total_slots;
                const size_t chunk = (total + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total, wid * chunk);
                const size_t i1 = std::min(total, i0 + chunk);
                for (size_t s = i0; s < i1; ++s) {
                    const int32_t uid = bulk_slot_to_uniq[s];
                    uint16_t* dst = bulk_out_bf16 + s * 256ULL;
                    if (uid < 0) {
                        std::memset(dst, 0, 256 * sizeof(uint16_t));
                    } else {
                        std::memcpy(dst, bulk_uniq_bf16.data() + static_cast<size_t>(uid) * 256ULL,
                                    256 * sizeof(uint16_t));
                    }
                }
            } else {
                const auto& uniq = *cur_uniq;
                auto& out_uniq = *cur_out_uniq;
                const size_t total = uniq.size();
                const size_t chunk = (total + n_workers - 1) / n_workers;
                const size_t i0 = std::min(total, wid * chunk);
                const size_t i1 = std::min(total, i0 + chunk);

                for (size_t idx = i0; idx < i1; idx += max_batch_rows) {
                    const uint32_t bcnt = static_cast<uint32_t>(std::min<size_t>(max_batch_rows, i1 - idx));
                    if (using_uring && ring.ring_fd >= 0) {
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            const uint64_t row = static_cast<uint64_t>(uniq[idx + j]);
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t s_abs = lf.s_off + row * 8ULL;

                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;

                            const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                            const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                            const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;

                            const uint32_t buf_w = (2u * j + 0u) * slot_stride;
                            const uint32_t buf_s = (2u * j + 1u) * slot_stride;
                            reqs[2u * j + 0u] = {fd, w_al, w_len, buf_w};
                            reqs[2u * j + 1u] = {fd, s_al, s_len, buf_s};
                            w_in_off[j] = buf_w + w_pre;
                            s_in_off[j] = buf_s + s_pre;
                            local_reads += 2;
                            local_bytes += w_len + s_len;
                        }
                        ring.submit_and_wait(reqs.data(), bcnt * 2u);
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            uint16_t* dst = out_uniq.data() + (idx + j) * 256ULL;
                            dequant_engram_row(ring.reg_buf + w_in_off[j], ring.reg_buf + s_in_off[j], dst);
                        }
                    } else {
                        uint8_t* fbuf = workers[wid].fallback_buf;
                        for (uint32_t j = 0; j < bcnt; ++j) {
                            const uint64_t row = static_cast<uint64_t>(uniq[idx + j]);
                            const uint64_t w_abs = lf.w_off + row * 256ULL;
                            const uint64_t s_abs = lf.s_off + row * 8ULL;
                            const uint64_t w_al = using_dio ? (w_abs & ~static_cast<uint64_t>(align - 1u)) : w_abs;
                            const uint32_t w_pre = static_cast<uint32_t>(w_abs - w_al);
                            const uint32_t w_len = using_dio ? ((w_pre + 256u + align - 1u) & ~(align - 1u)) : 256u;
                            const uint64_t s_al = using_dio ? (s_abs & ~static_cast<uint64_t>(align - 1u)) : s_abs;
                            const uint32_t s_pre = static_cast<uint32_t>(s_abs - s_al);
                            const uint32_t s_len = using_dio ? ((s_pre + 8u + align - 1u) & ~(align - 1u)) : 8u;
                            (void)::pread(fd, fbuf, w_len, static_cast<off_t>(w_al));
                            (void)::pread(fd, fbuf + slot_stride, s_len, static_cast<off_t>(s_al));
                            dequant_engram_row(fbuf + w_pre, fbuf + slot_stride + s_pre,
                                               out_uniq.data() + (idx + j) * 256ULL);
                            local_reads += 2;
                            local_bytes += w_len + s_len;
                        }
                    }
                }
            }

            stat_ssd_reads.fetch_add(local_reads, std::memory_order_relaxed);
            stat_ssd_bytes.fetch_add(local_bytes, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(work_mu);
                if (--active_workers == 0) done_cv.notify_one();
            }
        }
    }

    bool fetch_sync(int layer_slot, const int64_t* row_ids, int n_tokens, uint16_t* out_bf16) {
        if (layer_slot < 0 || layer_slot > 1 || n_tokens <= 0) return true;
        const size_t total_slots = static_cast<size_t>(n_tokens) * kEngramRowsPerTok;
        stat_lookups.fetch_add(total_slots, std::memory_order_relaxed);
        const uint64_t max_rows = files[layer_slot].num_rows;

        // Wave 3A: Deduplicated, Ascending-LBA Sorted, Sector-Coalesced QD=512 Bulk Prefill (n_tokens >= 64)
        if (n_tokens >= 64) {
            std::lock_guard<std::mutex> blk(bulk_mu);
            size_t cap = 1024;
            while (cap < total_slots * 2ULL) cap <<= 1;
            const size_t mask = cap - 1ULL;
            if (dedup_keys.size() < cap) {
                dedup_keys.resize(cap);
                dedup_vals.resize(cap);
            }
            std::fill_n(dedup_keys.data(), cap, -1LL);
            bulk_uniq_rows.clear();
            bulk_uniq_rows.reserve(total_slots);
            bulk_slot_to_uniq.resize(total_slots);

            for (size_t s = 0; s < total_slots; ++s) {
                const int64_t r = row_ids[s];
                if (r < 0 || static_cast<uint64_t>(r) >= max_rows) {
                    bulk_slot_to_uniq[s] = -1;
                    continue;
                }
                size_t idx = (static_cast<uint64_t>(r) * 11400714819323198485ULL) & mask;
                while (true) {
                    const int64_t k = dedup_keys[idx];
                    if (k == r) {
                        bulk_slot_to_uniq[s] = static_cast<int32_t>(dedup_vals[idx]);
                        break;
                    }
                    if (k < 0) {
                        const uint32_t uid = static_cast<uint32_t>(bulk_uniq_rows.size());
                        dedup_keys[idx] = r;
                        dedup_vals[idx] = uid;
                        bulk_uniq_rows.push_back(static_cast<uint64_t>(r));
                        bulk_slot_to_uniq[s] = static_cast<int32_t>(uid);
                        break;
                    }
                    idx = (idx + 1ULL) & mask;
                }
            }

            bulk_uniq_bf16.resize(bulk_uniq_rows.size() * 256ULL);
            bulk_total_slots = total_slots;
            bulk_out_bf16 = out_bf16;

            // 1. Parallel LRU lookup across unique rows
            run_workers(WorkMode::BulkLookup, layer_slot);

            // 2. Gather & sort unique misses by ascending row_id (sequential NVMe LBA sweeps + sector coalescing!)
            bulk_misses.clear();
            for (const auto& w : workers) {
                bulk_misses.insert(bulk_misses.end(), w.misses.begin(), w.misses.end());
            }
            if (!bulk_misses.empty()) {
                std::sort(bulk_misses.begin(), bulk_misses.end(),
                          [](const MissItem& a, const MissItem& b) { return a.row < b.row; });
                run_workers(WorkMode::BulkRead, layer_slot);
            }

            // 3. Parallel scatter unique BF16 rows -> out_bf16
            run_workers(WorkMode::BulkScatter, layer_slot);
            return true;
        }

        // 1. Check LRU RAM hot cache and collect deduplicated SSD misses (M < 64 decode/verify)
        std::vector<int64_t> miss_uniq;
        miss_uniq.reserve(total_slots);
        std::unordered_map<int64_t, uint32_t> miss_map;
        miss_map.reserve(total_slots);
        std::vector<int32_t> slot_to_miss(total_slots, -1);

        uint64_t hits = 0;
        for (size_t i = 0; i < total_slots; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || static_cast<uint64_t>(r) >= max_rows) {
                std::memset(out_bf16 + i * 256ULL, 0, 256 * sizeof(uint16_t));
                continue;
            }
            uint64_t ckey = (static_cast<uint64_t>(layer_slot) << 48) | static_cast<uint64_t>(r);
            size_t shard = (ckey * 11400714819323198485ULL) >> 58; // 64 shards
            if (cache[shard].lookup(ckey, out_bf16 + i * 256ULL)) {
                ++hits;
                continue;
            }
            auto it = miss_map.find(r);
            if (it == miss_map.end()) {
                uint32_t midx = static_cast<uint32_t>(miss_uniq.size());
                miss_uniq.push_back(r);
                miss_map[r] = midx;
                slot_to_miss[i] = static_cast<int32_t>(midx);
            } else {
                slot_to_miss[i] = static_cast<int32_t>(it->second);
            }
        }
        stat_hits.fetch_add(hits, std::memory_order_relaxed);

        if (miss_uniq.empty()) return true;

        // 2. Parallel io_uring SSD read + dequant of unique misses
        std::vector<uint16_t> miss_bf16(miss_uniq.size() * 256ULL);
        {
            std::lock_guard<std::mutex> blk(bulk_mu);
            cur_uniq = &miss_uniq;
            cur_out_uniq = &miss_bf16;
            run_workers(WorkMode::SmallUniq, layer_slot);
        }

        // 3. Populate LRU cache and scatter to output buffer
        for (size_t m = 0; m < miss_uniq.size(); ++m) {
            uint64_t ckey = (static_cast<uint64_t>(layer_slot) << 48) | static_cast<uint64_t>(miss_uniq[m]);
            size_t shard = (ckey * 11400714819323198485ULL) >> 58;
            cache[shard].insert(ckey, miss_bf16.data() + m * 256ULL);
        }
        for (size_t i = 0; i < total_slots; ++i) {
            int32_t mi = slot_to_miss[i];
            if (mi >= 0) {
                std::memcpy(out_bf16 + i * 256ULL, miss_bf16.data() + static_cast<size_t>(mi) * 256ULL,
                            256 * sizeof(uint16_t));
            }
        }
        return true;
    }
};

EngramStore::~EngramStore() { destroy(); }

bool EngramStore::init(const EngramHashMeta& meta, const EngramConfig& cfg, std::string* err) {
    destroy();
    if (!meta.valid || cfg.engram_dir.empty()) {
        if (err) *err = "Engram meta or directory missing";
        return false;
    }

    auto* impl = new Impl();
    impl->meta = meta;
    impl->cfg = cfg;

    const char* fnames[2] = {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"};
    const char* wnames[2] = {"layers.1.engram.embed.weight", "layers.14.engram.embed.weight"};
    const char* snames[2] = {"layers.1.engram.embed.scale",  "layers.14.engram.embed.scale"};

    for (int l = 0; l < 2; ++l) {
        std::string p = cfg.engram_dir + "/" + fnames[l];
        if (::access(p.c_str(), R_OK) != 0) {
            // Also check engram/ subdir
            std::string p2 = cfg.engram_dir + "/engram/" + fnames[l];
            if (::access(p2.c_str(), R_OK) == 0) p = p2;
        }
        uint64_t s_rows = 0;
        if (!parse_safetensors_offset(p, wnames[l], impl->files[l].w_off, impl->files[l].w_nbytes, impl->files[l].num_rows) ||
            !parse_safetensors_offset(p, snames[l], impl->files[l].s_off, impl->files[l].s_nbytes, s_rows)) {
            if (err) *err = "Failed to locate/parse Engram shard " + p;
            delete impl;
            return false;
        }
        impl->files[l].path = p;
        impl->files[l].fd_buf = ::open(p.c_str(), O_RDONLY);
        impl->files[l].fd_dio = cfg.use_o_direct ? ::open(p.c_str(), O_RDONLY | O_DIRECT) : -1;
        if (impl->files[l].fd_buf < 0) {
            if (err) *err = "Cannot open Engram shard " + p;
            delete impl;
            return false;
        }
    }

    impl->using_dio = (impl->files[0].fd_dio >= 0 && impl->files[1].fd_dio >= 0);
    impl->dio_align = impl->using_dio ? probe_dio_align(impl->files[0].fd_dio) : 4096u;

    // Configure bounded 64-shard LRU cache (512 bytes payload + ~48 bytes overhead per entry)
    const size_t total_entries = cfg.ram_cache_bytes / 576ULL;
    const size_t per_shard = total_entries / Impl::kCacheShards;
    for (int s = 0; s < Impl::kCacheShards; ++s) impl->cache[s].max_entries = per_shard;

    // Initialize parallel io_uring workers (up to 16, clamped to available CPU cores)
    const int hw_cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int nw = std::max(1, std::min({16, hw_cores, cfg.num_workers}));
    const uint32_t slot_stride = std::max(impl->dio_align * 2u, 1024u);
    const size_t ring_buf_sz = static_cast<size_t>(RawIoUring::kQueueDepth) * slot_stride;
    impl->workers.resize(nw);
    int uring_ok = 0;
    for (int w = 0; w < nw; ++w) {
        if (impl->workers[w].ring.init(ring_buf_sz)) {
            ++uring_ok;
        } else {
            impl->workers[w].fallback_sz = slot_stride * 2u;
            (void)::posix_memalign(reinterpret_cast<void**>(&impl->workers[w].fallback_buf), 4096, impl->workers[w].fallback_sz);
        }
    }
    impl->using_uring = (uring_ok == nw);
    for (int w = 0; w < nw; ++w) {
        impl->workers[w].th = std::thread([impl, w]() { impl->worker_loop(w); });
    }

    // Background 25 ms APST NVMe keepalive thread
    if (cfg.apst_keepalive_ms > 0 && impl->using_dio) {
        impl->apst_th = std::thread([impl]() {
            void* kbuf = nullptr;
            if (::posix_memalign(&kbuf, 4096, 4096) != 0) return;
            const uint32_t len = impl->dio_align;
            while (!impl->apst_stop.load(std::memory_order_relaxed)) {
                (void)::pread(impl->files[0].fd_dio, kbuf, len, 0);
                for (int i = 0; i < impl->cfg.apst_keepalive_ms && !impl->apst_stop.load(std::memory_order_relaxed); i += 5) {
                    ::usleep(5000);
                }
            }
            std::free(kbuf);
        });
    }

    impl_ = impl;
    available_ = true;
    return true;
}

void EngramStore::destroy() {
    if (!impl_) return;
    for (int l = 0; l < 2; ++l) wait_prefetch(l);
    impl_->apst_stop.store(true, std::memory_order_relaxed);
    if (impl_->apst_th.joinable()) impl_->apst_th.join();
    {
        std::lock_guard<std::mutex> lk(impl_->work_mu);
        impl_->stop_flag = true;
        impl_->work_cv.notify_all();
    }
    for (auto& w : impl_->workers) {
        if (w.th.joinable()) w.th.join();
        w.ring.destroy();
        if (w.fallback_buf) { std::free(w.fallback_buf); w.fallback_buf = nullptr; }
    }
    for (int l = 0; l < 2; ++l) {
        if (impl_->files[l].fd_dio >= 0) ::close(impl_->files[l].fd_dio);
        if (impl_->files[l].fd_buf >= 0) ::close(impl_->files[l].fd_buf);
    }
    delete impl_;
    impl_ = nullptr;
    available_ = false;
}

EngramStats EngramStore::stats() const noexcept {
    EngramStats s{};
    if (!impl_) return s;
    s.total_row_lookups = impl_->stat_lookups.load(std::memory_order_relaxed);
    s.cache_hits        = impl_->stat_hits.load(std::memory_order_relaxed);
    s.ssd_reads         = impl_->stat_ssd_reads.load(std::memory_order_relaxed);
    s.ssd_bytes_read    = impl_->stat_ssd_bytes.load(std::memory_order_relaxed);
    s.dio_align_bytes   = impl_->dio_align;
    s.io_uring_active   = impl_->using_uring;
    return s;
}

void EngramStore::hash_span(
    const int32_t* prev3_raw,
    const int32_t* tokens,
    int n_tokens,
    int64_t* out_rows_l1,
    int64_t* out_rows_l14,
    int sibling_local_start
) const {
    if (!impl_ || n_tokens <= 0) return;
    const auto& m = impl_->meta;
    const int vsize = static_cast<int>(m.token_map.size());
    auto map_tok = [&](int32_t t) -> int64_t {
        if (t < 0 || t >= vsize) return m.pad_id;
        return static_cast<int64_t>(m.token_map[static_cast<size_t>(t)]);
    };

    int64_t prev[3] = {m.pad_id, m.pad_id, m.pad_id};
    if (prev3_raw) {
        prev[0] = map_tok(prev3_raw[0]);
        prev[1] = map_tok(prev3_raw[1]);
        prev[2] = map_tok(prev3_raw[2]);
    }
    std::vector<int64_t> comp(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) comp[i] = map_tok(tokens[i]);

    auto get_hist = [&](int idx) -> int64_t {
        if (idx >= 0) return comp[static_cast<size_t>(idx)];
        int pi = 3 + idx; // idx=-1 -> prev[2], idx=-2 -> prev[1], idx=-3 -> prev[0]
        return (pi >= 0 && pi < 3) ? prev[pi] : m.pad_id;
    };

    int64_t* outs[2] = {out_rows_l1, out_rows_l14};
    for (int pos = 0; pos < n_tokens; ++pos) {
        const int base = (sibling_local_start >= 0 && pos >= sibling_local_start) ? sibling_local_start : pos;
        const int64_t t0 = comp[pos];
        const int64_t t1 = get_hist(base - 1);
        const int64_t t2 = get_hist(base - 2);
        const int64_t t3 = get_hist(base - 3);
        const int64_t tks[4] = {t0, t1, t2, t3};

        for (int l = 0; l < 2; ++l) {
            if (!outs[l]) continue;
            int64_t* dst = outs[l] + static_cast<size_t>(pos) * 24ULL;
            int64_t rolling = tks[0] * m.multipliers[l][0];
            for (int ngr = 1; ngr < 4; ++ngr) {
                rolling ^= (tks[ngr] * m.multipliers[l][ngr]);
                for (int h = 0; h < 8; ++h) {
                    const int slot = (ngr - 1) * 8 + h;
                    const int64_t p = m.primes[l][slot];
                    int64_t rem = rolling % p;
                    if (rem < 0) rem += p; // Python/PyTorch non-negative modulo!
                    dst[slot] = rem + m.offsets[l][slot];
                }
            }
        }
    }
}

bool EngramStore::fetch_bf16(int layer_slot, const int64_t* row_ids, int n_tokens, uint16_t* out_bf16) {
    if (!impl_) return false;
    return impl_->fetch_sync(layer_slot, row_ids, n_tokens, out_bf16);
}

void EngramStore::begin_prefetch(int layer_slot, const int64_t* row_ids, int n_tokens, uint16_t* out_bf16) {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return;
    wait_prefetch(layer_slot);
    // Copy row_ids so caller can free/mutate freely
    std::vector<int64_t> ids_copy(row_ids, row_ids + static_cast<size_t>(n_tokens) * kEngramRowsPerTok);
    impl_->pf_active[layer_slot] = true;
    impl_->pf_thread[layer_slot] = std::thread([this, layer_slot, ids = std::move(ids_copy), n_tokens, out_bf16]() {
        impl_->pf_ok[layer_slot] = impl_->fetch_sync(layer_slot, ids.data(), n_tokens, out_bf16);
    });
}

bool EngramStore::wait_prefetch(int layer_slot) {
    if (!impl_ || layer_slot < 0 || layer_slot > 1) return true;
    if (impl_->pf_active[layer_slot]) {
        if (impl_->pf_thread[layer_slot].joinable()) impl_->pf_thread[layer_slot].join();
        impl_->pf_active[layer_slot] = false;
    }
    return impl_->pf_ok[layer_slot];
}

} // namespace ds41j::engram
