// ============================================================================
// ds41j_comm.cpp — Unified Multi-GPU Transport
//   - TP=1: zero-overhead no-op
//   - TP=2 / TP=4 RTX PRO 6000: Single-process staged PCIe P2P (`PcieCommGroup`)
//   - TP=2 / TP=4 DGX Spark: ConnectX-7 200GbE / 400GbE RoCEv2 (`DS41J_HAS_IBVERBS`)
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"
#include "ds41j_tp4_guard.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#ifdef DS41J_HAS_IBVERBS
#include <infiniband/verbs.h>
#include "ds41j_comm_mesh.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ds41j::comm {

namespace {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

} // namespace

// ============================================================================
// 1. PcieCommGroup (Single-Process Multi-GPU RTX PRO 6000 PCIe P2P, TP=2 & 4)
// ============================================================================

bool PcieCommGroup::init(int ws, const int* dev_ids, std::string* err) {
    destroy();
    if (ws != 2 && ws != 4) {
        if (err) *err = "PcieCommGroup supports world_size in {2, 4}";
        return false;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < ws) {
        if (err) *err = "Not enough CUDA devices (" + std::to_string(dev_count) + " < " + std::to_string(ws) + ")";
        return false;
    }

    world_size = ws;
    for (int r = 0; r < ws; ++r) {
        device_ids[r] = dev_ids ? dev_ids[r] : r;
        if (device_ids[r] < 0 || device_ids[r] >= dev_count) {
            if (err) *err = "Invalid CUDA device_id " + std::to_string(device_ids[r]);
            destroy();
            return false;
        }
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // 1. Enable all-to-all P2P access across all participating GPUs
    for (int i = 0; i < ws; ++i) {
        CUDA_CHECK(cudaSetDevice(device_ids[i]));
        for (int j = 0; j < ws; ++j) {
            if (i == j) continue;
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, device_ids[i], device_ids[j]));
            if (!can) {
                if (err) {
                    *err = "PCIe P2P unavailable between GPU " + std::to_string(device_ids[i]) +
                           " and GPU " + std::to_string(device_ids[j]);
                }
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            cudaError_t pe = cudaDeviceEnablePeerAccess(device_ids[j], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                if (err) {
                    *err = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
                }
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            cudaGetLastError(); // clear cudaErrorPeerAccessAlreadyEnabled
        }
    }

    // 2. Allocate per-rank small P2P buffers, 128B-strided sync flags, seq counters & bulk DMA staging
    const size_t flags_elems = static_cast<size_t>(kCommSlots) * kMaxWorld * kMaxP2pCtas * kP2pFlagStrideU32;
    const size_t seq_elems   = static_cast<size_t>(kMaxP2pCtas) * kP2pFlagStrideU32;
    const size_t bar_elems   = static_cast<size_t>(kMaxWorld) * kP2pFlagStrideU32;

    for (int r = 0; r < ws; ++r) {
        CUDA_CHECK(cudaSetDevice(device_ids[r]));
        for (int s = 0; s < kCommSlots; ++s) {
            for (int p = 0; p < ws; ++p) {
                if (p == r) continue;
                if (cudaMalloc(&d_small_recv[r][s][p], kP2pSmallMaxBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P small recv buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                CUDA_CHECK(cudaMemset(d_small_recv[r][s][p], 0, kP2pSmallMaxBytes));
            }
        }
        const size_t mhc_part_bytes = static_cast<size_t>(kCommSlots) * kMaxVerifyRows * kMaxP2pCtas * (2ULL * sizeof(float));
        const size_t mhc_rsx_bytes  = static_cast<size_t>(kCommSlots) * kMaxVerifyRows * sizeof(float);
        const size_t mhc_arr_bytes  = static_cast<size_t>(kCommSlots) * kMaxP2pCtas * kP2pFlagStrideU32 * sizeof(uint32_t);
        const size_t mhc_done_bytes = static_cast<size_t>(kCommSlots) * kP2pFlagStrideU32 * sizeof(uint32_t);
        if (cudaMalloc(&d_small_flags[r], flags_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_cta_seq[r],     seq_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bcast_flags[r], flags_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bcast_seq[r],   seq_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bar_flags[r],   bar_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bar_seq[r],     kP2pFlagStrideU32 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_mhc_part[r],    mhc_part_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_rsqrt_x[r], mhc_rsx_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_arr[r],     mhc_arr_bytes) != cudaSuccess ||
            cudaMalloc(&d_mhc_done[r],    mhc_done_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc failed for P2P flags/seq";
            cudaSetDevice(prev_dev);
            destroy();
            return false;
        }
        CUDA_CHECK(cudaMemset(d_small_flags[r], 0, flags_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_cta_seq[r],     0, seq_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bcast_flags[r], 0, flags_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bcast_seq[r],   0, seq_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bar_flags[r],   0, bar_elems * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_bar_seq[r],     0, kP2pFlagStrideU32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_mhc_part[r],    0, mhc_part_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_rsqrt_x[r], 0, mhc_rsx_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_arr[r],     0, mhc_arr_bytes));
        CUDA_CHECK(cudaMemset(d_mhc_done[r],    0, mhc_done_bytes));
        if (r > 0) {
            for (int s = 0; s < kCommSlots; ++s) {
                if (cudaMalloc(&d_bcast_recv[r][s], kP2pSmallMaxBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P bcast recv buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                CUDA_CHECK(cudaMemset(d_bcast_recv[r][s], 0, kP2pSmallMaxBytes));
            }
        }

        bulk_slots = (ws >= 4) ? kMaxBulkSlots : 4;
        for (int sl = 0; sl < bulk_slots; ++sl) {
            bulk_user_ptrs[sl][r] = nullptr;
            bulk_slot_used[sl][r] = false;
            if (cudaEventCreateWithFlags(&bulk_done_ev[sl][r], cudaEventDisableTiming) != cudaSuccess) {
                if (err) *err = "cudaEventCreateWithFlags(bulk_done_ev) failed";
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            for (int p = 0; p < ws; ++p) {
                if (cudaEventCreateWithFlags(&bulk_ev[sl][r][p], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&bulk_ev2[sl][r][p], cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "cudaEventCreateWithFlags failed";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
                if (p == r) continue;
                if (cudaMalloc(&d_bulk_recv[sl][r][p], kP2pBulkSliceBytes) != cudaSuccess) {
                    if (err) *err = "cudaMalloc failed for P2P bulk DMA buffer";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
            }
        }
        for (int sl = 0; sl < kBulkDirectSlots; ++sl) {
            direct_user_ptrs[sl][r] = nullptr;
            direct_slot_used[sl][r] = false;
            if (cudaEventCreateWithFlags(&direct_done_ev[sl][r], cudaEventDisableTiming) != cudaSuccess) {
                if (err) *err = "cudaEventCreateWithFlags(direct_done_ev) failed";
                cudaSetDevice(prev_dev);
                destroy();
                return false;
            }
            for (int p = 0; p < ws; ++p) {
                if (cudaEventCreateWithFlags(&direct_ev[sl][r][p], cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "cudaEventCreateWithFlags(direct_ev) failed";
                    cudaSetDevice(prev_dev);
                    destroy();
                    return false;
                }
            }
        }
        bulk_slot_seq[r] = 0;
        direct_slot_seq[r] = 0;
        kv_comp_ptrs[r] = nullptr;
        kv_idx_ptrs[r]  = nullptr;
        worker_gen[r]   = 0;
    }

    kv_world_size = 1;
    bar_arrival.store(0, std::memory_order_relaxed);
    bar_epoch.store(0, std::memory_order_relaxed);
    ctrl_pub_gen.store(0, std::memory_order_relaxed);
    ctrl_sleepers.store(0, std::memory_order_relaxed);
    ctrl_done_cnt.store(0, std::memory_order_relaxed);
    ctrl_aborted.store(false, std::memory_order_relaxed);
    initialized = true;

    cudaSetDevice(prev_dev);
    std::printf("[ds41j_comm] PcieCommGroup READY: world_size=%d GPUs=[", ws);
    for (int r = 0; r < ws; ++r) std::printf("%s%d", r ? "," : "", device_ids[r]);
    std::printf("] (staged GPU-only P2P <= %zu KiB, bulk DMA RS+AG > %zu KiB)\n",
                kP2pSmallMaxBytes >> 10, kP2pSmallMaxBytes >> 10);
    std::fflush(stdout);
    return true;
}

void PcieCommGroup::destroy() {
    {
        std::lock_guard<std::mutex> lk(ctrl_mu);
        ctrl_aborted.store(true, std::memory_order_seq_cst);
        ctrl_cv.notify_all();
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int r = 0; r < kMaxWorld; ++r) {
        if (!initialized && d_small_flags[r] == nullptr && d_cta_seq[r] == nullptr) continue;
        cudaSetDevice(device_ids[r]);
        for (int s = 0; s < kCommSlots; ++s) {
            for (int p = 0; p < kMaxWorld; ++p) {
                if (d_small_recv[r][s][p]) { cudaFree(d_small_recv[r][s][p]); d_small_recv[r][s][p] = nullptr; }
            }
        }
        if (d_small_flags[r]) { cudaFree(d_small_flags[r]); d_small_flags[r] = nullptr; }
        if (d_cta_seq[r])     { cudaFree(d_cta_seq[r]);     d_cta_seq[r] = nullptr; }
        for (int s = 0; s < kCommSlots; ++s) {
            if (d_bcast_recv[r][s]) { cudaFree(d_bcast_recv[r][s]); d_bcast_recv[r][s] = nullptr; }
        }
        if (d_bcast_flags[r]) { cudaFree(d_bcast_flags[r]); d_bcast_flags[r] = nullptr; }
        if (d_bcast_seq[r])   { cudaFree(d_bcast_seq[r]);   d_bcast_seq[r] = nullptr; }
        if (d_bar_flags[r])   { cudaFree(d_bar_flags[r]);   d_bar_flags[r] = nullptr; }
        if (d_bar_seq[r])     { cudaFree(d_bar_seq[r]);     d_bar_seq[r] = nullptr; }
        if (d_mhc_part[r])    { cudaFree(d_mhc_part[r]);    d_mhc_part[r] = nullptr; }
        if (d_mhc_rsqrt_x[r]) { cudaFree(d_mhc_rsqrt_x[r]); d_mhc_rsqrt_x[r] = nullptr; }
        if (d_mhc_arr[r])     { cudaFree(d_mhc_arr[r]);     d_mhc_arr[r] = nullptr; }
        if (d_mhc_done[r])    { cudaFree(d_mhc_done[r]);    d_mhc_done[r] = nullptr; }
        for (int sl = 0; sl < kMaxBulkSlots; ++sl) {
            if (bulk_done_ev[sl][r]) { cudaEventDestroy(bulk_done_ev[sl][r]); bulk_done_ev[sl][r] = nullptr; }
            bulk_slot_used[sl][r] = false;
            bulk_user_ptrs[sl][r] = nullptr;
            for (int p = 0; p < kMaxWorld; ++p) {
                if (d_bulk_recv[sl][r][p]) { cudaFree(d_bulk_recv[sl][r][p]); d_bulk_recv[sl][r][p] = nullptr; }
                if (bulk_ev[sl][r][p])     { cudaEventDestroy(bulk_ev[sl][r][p]); bulk_ev[sl][r][p] = nullptr; }
                if (bulk_ev2[sl][r][p])    { cudaEventDestroy(bulk_ev2[sl][r][p]); bulk_ev2[sl][r][p] = nullptr; }
            }
        }
        for (int sl = 0; sl < kBulkDirectSlots; ++sl) {
            if (direct_done_ev[sl][r]) { cudaEventDestroy(direct_done_ev[sl][r]); direct_done_ev[sl][r] = nullptr; }
            direct_slot_used[sl][r] = false;
            direct_user_ptrs[sl][r] = nullptr;
            for (int p = 0; p < kMaxWorld; ++p) {
                if (direct_ev[sl][r][p]) { cudaEventDestroy(direct_ev[sl][r][p]); direct_ev[sl][r][p] = nullptr; }
            }
        }
        bulk_slot_seq[r] = 0;
        direct_slot_seq[r] = 0;
        kv_comp_ptrs[r] = nullptr;
        kv_idx_ptrs[r]  = nullptr;
        dspark_me_ptrs[r] = nullptr;
    }
    cudaSetDevice(prev_dev);
    kv_world_size = 1;
    dspark_me_ready = false;
    world_size = 1;
    initialized = false;
}

void PcieCommGroup::abort() {
    std::lock_guard<std::mutex> lk(ctrl_mu);
    ctrl_aborted.store(true, std::memory_order_seq_cst);
    ctrl_cv.notify_all();
}

bool PcieCommGroup::host_barrier() {
    if (world_size <= 1) return true;
    if (ctrl_aborted.load(std::memory_order_acquire)) return false;
    const uint64_t my_epoch = bar_epoch.load(std::memory_order_relaxed);
    if (bar_arrival.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint64_t>(world_size)) {
        bar_arrival.store(0, std::memory_order_relaxed);
        bar_epoch.store(my_epoch + 1, std::memory_order_release);
        return true;
    } else {
        while (bar_epoch.load(std::memory_order_acquire) == my_epoch) {
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        return !ctrl_aborted.load(std::memory_order_acquire);
    }
}

void PcieCommGroup::register_kv_pool(int rank, uint8_t* d_comp_kv, uint8_t* d_idx_k) {
    if (rank >= 0 && rank < world_size) {
        kv_comp_ptrs[rank] = d_comp_kv;
        kv_idx_ptrs[rank]  = d_idx_k;
    }
    host_barrier();
    if (rank == 0) {
        bool all_ok = true;
        for (int r = 0; r < world_size; ++r) {
            if (!kv_comp_ptrs[r] || !kv_idx_ptrs[r]) all_ok = false;
        }
        kv_world_size = all_ok ? world_size : 1;
    }
    host_barrier();
}

void PcieCommGroup::register_dspark_me(int rank, const void* d_me) {
    if (rank >= 0 && rank < world_size) {
        dspark_me_ptrs[rank] = d_me;
    }
    host_barrier();
    if (rank == 0) {
        bool all_ok = true;
        for (int r = 0; r < world_size; ++r) {
            if (!dspark_me_ptrs[r]) all_ok = false;
        }
        dspark_me_ready = all_ok;
    }
    host_barrier();
}

bool PcieCommGroup::host_bcast_ctrl(int rank, void* buf, size_t nbytes) {
    if (world_size <= 1) return true;
    const uint64_t next_gen = ++worker_gen[rank];

    if (rank == 0) {
        ctrl_src_ptr = buf;
        ctrl_nbytes  = nbytes;
        ctrl_done_cnt.store(0, std::memory_order_relaxed);
        // Dekker seq_cst publish paired with worker seq_cst sleeper increment
        ctrl_pub_gen.store(next_gen, std::memory_order_seq_cst);
        if (ctrl_sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(ctrl_mu);
            ctrl_cv.notify_all();
        }
        while (ctrl_done_cnt.load(std::memory_order_acquire) < world_size - 1) {
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        return true;
    } else {
        // Active-step fast spin (~40 us) for ~150 ns dispatch latency
        bool ready = false;
        for (int it = 0; it < 4096; ++it) {
            if (ctrl_pub_gen.load(std::memory_order_acquire) >= next_gen) {
                ready = true;
                break;
            }
            if (ctrl_aborted.load(std::memory_order_acquire)) return false;
            cpu_relax();
        }
        if (!ready) {
            // Idle server fallback -> zero CPU burn!
            std::unique_lock<std::mutex> lk(ctrl_mu);
            ctrl_sleepers.fetch_add(1, std::memory_order_seq_cst);
            ctrl_cv.wait(lk, [&]() {
                return ctrl_pub_gen.load(std::memory_order_seq_cst) >= next_gen ||
                       ctrl_aborted.load(std::memory_order_seq_cst);
            });
            ctrl_sleepers.fetch_sub(1, std::memory_order_relaxed);
            if (ctrl_aborted.load(std::memory_order_acquire) &&
                ctrl_pub_gen.load(std::memory_order_acquire) < next_gen) {
                return false;
            }
        }
        if (nbytes > 0 && buf && ctrl_src_ptr) {
            std::memcpy(buf, ctrl_src_ptr, std::min(nbytes, ctrl_nbytes));
        }
        ctrl_done_cnt.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
}

bool PcieCommGroup::host_allgather_small(int rank, const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (world_size <= 1) {
        if (send_buf != recv_all_buf && nbytes > 0) std::memcpy(recv_all_buf, send_buf, nbytes);
        return true;
    }
    ag_send_ptrs[rank] = send_buf;
    host_barrier();
    uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
    for (int r = 0; r < world_size; ++r) {
        if (nbytes > 0 && ag_send_ptrs[r]) {
            std::memcpy(dst + static_cast<size_t>(r) * nbytes, ag_send_ptrs[r], nbytes);
        }
    }
    host_barrier();
    return true;
}

// ============================================================================
// 2. ConnectX-7 RoCEv2 Transport (2x DGX Spark: one peer; 4x DGX Spark: full mesh, ds41j_comm_mesh.h)
// ============================================================================
namespace {

static bool send_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// The control messages of a decode step arrive within a few ms: poll that long (DS41J_CTRL_SPIN_US, 0: off) before sleeping in recv.
template<bool opcode=false>
static bool recv_exact(int fd, void* buf, size_t n, Tp4Guard* guard=nullptr) {
    static const long spin_us = [] { const char* e = std::getenv("DS41J_CTRL_SPIN_US"); return e ? std::atol(e) : 60000L; }();
    bool spin = spin_us > 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
    unsigned polls = 0;
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, spin ? MSG_DONTWAIT : 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && spin && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                cpu_relax();
                if ((++polls & 63) == 0 && std::chrono::steady_clock::now() > until) spin = false;
                continue;
            }
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
        if constexpr (opcode) {
            if (n != 0) {
                // Use the existing fast receive until the first partial read.
                guard->begin(1);
                if (!recv_exact<false>(fd,p,n)) return false;
                guard->end();
                return true;
            }
        }
    }
    return true;
}

static int tcp_bootstrap_connect(int rank, const std::string& peer_ip, int port, std::string* err) {
    int sock = -1;
    if (rank == 0) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { if (err) *err = "socket() failed"; return -1; }
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err) *err = "bind() failed on port " + std::to_string(port);
            ::close(lfd);
            return -1;
        }
        if (::listen(lfd, 4) != 0) {
            if (err) *err = "listen() failed";
            ::close(lfd);
            return -1;
        }
        sock = ::accept(lfd, nullptr, nullptr);
        ::close(lfd);
        if (sock < 0) { if (err) *err = "accept() failed"; return -1; }
    } else {
        for (int attempt = 0; attempt < 200; ++attempt) {
            int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) { if (err) *err = "socket() failed"; return -1; }
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (::inet_pton(AF_INET, peer_ip.c_str(), &addr.sin_addr) != 1) {
                if (err) *err = "invalid peer_ip: " + peer_ip;
                ::close(cfd);
                return -1;
            }
            if (::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                sock = cfd;
                break;
            }
            ::close(cfd);
            ::usleep(100000);
        }
        if (sock < 0) {
            if (err) *err = "connect() to " + peer_ip + ":" + std::to_string(port) + " timed out";
            return -1;
        }
    }
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return sock;
}

// More than two ranks: every worker keeps one control connection to rank 0. The hello names the rank, so workers may
// arrive in any order and stray connections are dropped.
struct StarHello {
    uint32_t magic;
    uint32_t rank;
    uint32_t world;
};
inline constexpr uint32_t kStarMagic   = 0x54503448u;
inline constexpr int      kStarWaitSec = 180;

static void set_recv_timeout(int fd, int sec) {
    struct timeval tv{};
    tv.tv_sec = sec;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static bool tcp_star_connect(int rank, int world, const std::string& rank0_ip, int port, int* fds, Tp4Guard& guard, std::string* err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStarWaitSec);
    const int one = 1;
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (rank == 0) {
        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) { if (err) *err = "socket() failed"; return false; }
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 8) != 0) {
            if (err) *err = "bind()/listen() failed on port " + std::to_string(port);
            ::close(lfd);
            return false;
        }
        int missing = world - 1;
        while (missing > 0 && std::chrono::steady_clock::now() < deadline) {
            struct pollfd pf{lfd, POLLIN, 0};
            if (::poll(&pf, 1, 250) <= 0) continue;
            const int fd = ::accept(lfd, nullptr, nullptr);
            if (fd < 0) continue;
            set_recv_timeout(fd, 5);
            StarHello h{};
            const bool ok = recv_exact(fd, &h, sizeof(h)) && h.magic == kStarMagic &&
                            h.world == static_cast<uint32_t>(world) && h.rank >= 1u &&
                            h.rank < static_cast<uint32_t>(world) && fds[h.rank] < 0 && send_exact(fd, &h, sizeof(h));
            if (!ok) {
                std::fprintf(stderr, "[ds41j_comm r=0] dropped a control connection (rank %u, world %u)\n", h.rank, h.world);
                ::close(fd);
                continue;
            }
            set_recv_timeout(fd, 0);
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            fds[h.rank] = fd;
            guard.attach(h.rank, fd);
            --missing;
        }
        ::close(lfd);
        if (missing == 0) return true;
        if (err) {
            *err = "no control connection from rank(s)";
            for (int r = 1; r < world; ++r) if (fds[r] < 0) *err += " " + std::to_string(r);
        }
        return false;
    }

    if (::inet_pton(AF_INET, rank0_ip.c_str(), &addr.sin_addr) != 1) {
        if (err) *err = "invalid rank 0 address: " + rank0_ip;
        return false;
    }
    while (std::chrono::steady_clock::now() < deadline) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { if (err) *err = "socket() failed"; return false; }
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
            set_recv_timeout(fd, 10);
            const StarHello h{kStarMagic, static_cast<uint32_t>(rank), static_cast<uint32_t>(world)};
            StarHello ack{};
            if (send_exact(fd, &h, sizeof(h)) && recv_exact(fd, &ack, sizeof(ack)) &&
                std::memcmp(&h, &ack, sizeof(h)) == 0) {
                set_recv_timeout(fd, 0);
                ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                fds[0] = fd;
                guard.attach(0, fd);
                return true;
            }
        }
        ::close(fd);
        ::usleep(100000);
    }
    if (err) *err = "rank 0 at " + rank0_ip + ":" + std::to_string(port) + " did not accept rank " + std::to_string(rank);
    return false;
}

inline constexpr size_t kRoceSmallBytes    = 65536ULL;
// Upper half of small slot 1: mailbox for decode-step control messages (see bcast_step). exchange_small keeps to the lower half.
inline constexpr size_t kMboxOff = 32768ULL, kMboxEntry = 256ULL, kMboxEntries = 64ULL;
struct MboxHead { uint64_t seq, tcp; uint32_t len, sum; };
inline constexpr size_t kMboxPayload = kMboxEntry - sizeof(MboxHead);
static uint32_t mbox_sum(const MboxHead& m, const uint8_t* p) {
    uint64_t v = 1469598103934665603ULL ^ m.seq; v *= 1099511628211ULL; v ^= m.tcp; v *= 1099511628211ULL; v ^= m.len; v *= 1099511628211ULL;
    for (uint32_t i = 0; i < m.len; ++i) { v ^= p[i]; v *= 1099511628211ULL; }
    return static_cast<uint32_t>(v ^ (v >> 32));
}

#ifdef DS41J_HAS_IBVERBS
static_assert(kMeshSmallBytes == kRoceSmallBytes, "mesh and pair transports share the small staging slots");
inline constexpr size_t kDualRailMinBytes  = 16384ULL; // Stripe ALL M >= 2 across both 200GbE ConnectX-7 rails!

struct QpWireInfo {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t mtu_code;
    uint32_t rkey_recv[kRoceSlots];
    uint64_t raddr_recv[kRoceSlots];
    uint32_t rkey_small_recv[kCommSlots];
    uint64_t raddr_small_recv[kCommSlots];
    uint8_t  gid[16];
};

struct RoceDevInfo {
    char     dev_name[32];
    uint32_t ipv4_net24;
    uint32_t ipv4_addr;
};

static std::string netdev_for_ib_dev(const char* ib_name) {
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/0", ib_name);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[64]{};
        if (std::fgets(buf, sizeof(buf), f)) {
            std::fclose(f);
            size_t len = std::strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ')) buf[--len] = '\0';
            if (len > 0) return std::string(buf);
        } else {
            std::fclose(f);
        }
    }
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", ib_name);
    if (DIR* d = ::opendir(path)) {
        std::string res;
        while (struct dirent* ent = ::readdir(d)) {
            if (ent->d_name[0] != '.') { res = ent->d_name; break; }
        }
        ::closedir(d);
        return res;
    }
    return "";
}

static uint32_t ipv4_for_netdev(const std::string& ndev) {
    if (ndev.empty()) return 0u;
    struct ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) != 0 || !ifa) return 0u;
    uint32_t best = 0u;
    for (struct ifaddrs* p = ifa; p != nullptr; p = p->ifa_next) {
        if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue;
        if (ndev != p->ifa_name) continue;
        auto* sin = reinterpret_cast<struct sockaddr_in*>(p->ifa_addr);
        best = ntohl(sin->sin_addr.s_addr);
        if (best != 0u) break;
    }
    ::freeifaddrs(ifa);
    return best;
}

static std::vector<RoceDevInfo> enumerate_active_roce_devs() {
    std::vector<RoceDevInfo> out;
    int ndevs = 0;
    struct ibv_device** list = ibv_get_device_list(&ndevs);
    if (!list) return out;
    for (int i = 0; i < ndevs; ++i) {
        const char* name = ibv_get_device_name(list[i]);
        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
            RoceDevInfo info{};
            std::snprintf(info.dev_name, sizeof(info.dev_name), "%s", name);
            std::string ndev = netdev_for_ib_dev(name);
            uint32_t ip = ipv4_for_netdev(ndev);
            info.ipv4_addr  = ip;
            info.ipv4_net24 = ip & 0xFFFFFF00u;
            out.push_back(info);
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    std::sort(out.begin(), out.end(), [](const RoceDevInfo& a, const RoceDevInfo& b) {
        if (a.ipv4_net24 != b.ipv4_net24) return a.ipv4_net24 < b.ipv4_net24;
        return std::strcmp(a.dev_name, b.dev_name) < 0;
    });
    return out;
}

static int select_rocev2_gid(struct ibv_context* ctx, int port, int requested) {
    if (requested >= 0) return requested;
    struct ibv_port_attr pattr{};
    if (ibv_query_port(ctx, port, &pattr) != 0) return 0;

    int best_v2_ipv4 = -1;
    int best_v2_any  = -1;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool all_zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) { all_zero = false; break; }
        if (all_zero) continue;

        char path[256];
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                      ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = std::fopen(path, "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), f)) {
                is_v2 = (std::strstr(line, "RoCE v2") != nullptr || std::strstr(line, "v2") != nullptr);
            }
            std::fclose(f);
        }
        bool is_ipv4 = true;
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_ipv4 = false;
        if (gid.raw[10] != 0xFF || gid.raw[11] != 0xFF) is_ipv4 = false;
        if (is_v2 && is_ipv4) { best_v2_ipv4 = i; break; }
        if (is_v2 && best_v2_any < 0) best_v2_any = i;
    }
    if (best_v2_ipv4 >= 0) return best_v2_ipv4;
    if (best_v2_any >= 0) return best_v2_any;
    return 3;
}

struct Rail {
    std::string dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kRoceSlots]{};
    struct ibv_mr*      mr_recv[kRoceSlots]{};
    struct ibv_mr*      mr_small_send[kCommSlots]{};
    struct ibv_mr*      mr_small_recv[kCommSlots]{};
    QpWireInfo          local_info{};
    QpWireInfo          remote_info{};
    int                 gid_idx = 0;
    uint32_t            seq = 1;
    uint32_t            send_cnt = 0;
    int                 pending_send_cqe = 0;
    int                 avail_recv_cqe = 0;
    int                 posted_recvs = 0;

    bool init_local(const std::string& name,
                    void* h_send[kRoceSlots], void* h_recv[kRoceSlots], size_t buf_bytes,
                    void* h_small_send[kCommSlots], void* h_small_recv[kCommSlots],
                    int req_gid, int rank) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) {
            if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
        }
        if (!found) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!ctx) return false;

        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) return false;

        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !cq) return false;

        struct ibv_qp_init_attr qinit{};
        qinit.send_cq = cq;
        qinit.recv_cq = cq;
        qinit.qp_type = IBV_QPT_RC;
        qinit.cap.max_send_wr = 128;
        qinit.cap.max_recv_wr = 128;
        qinit.cap.max_send_sge = 1;
        qinit.cap.max_recv_sge = 1;
        qinit.cap.max_inline_data = 256;
        qp = ibv_create_qp(pd, &qinit);
        if (!qp) return false;

        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kRoceSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], buf_bytes, access);
            mr_recv[s] = ibv_reg_mr(pd, h_recv[s], buf_bytes, access);
            if (!mr_send[s] || !mr_recv[s]) return false;
        }
        for (int s = 0; s < kCommSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, access);
            mr_small_recv[s] = ibv_reg_mr(pd, h_small_recv[s], kRoceSmallBytes, access);
            if (!mr_small_send[s] || !mr_small_recv[s]) return false;
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }

        local_info.qpn = qp->qp_num;
        local_info.psn = 0x121400u + static_cast<uint32_t>(rank) * 17u;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kRoceSlots; ++s) {
            local_info.rkey_recv[s] = mr_recv[s]->rkey;
            local_info.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        for (int s = 0; s < kCommSlots; ++s) {
            local_info.rkey_small_recv[s] = mr_small_recv[s]->rkey;
            local_info.raddr_small_recv[s] = reinterpret_cast<uint64_t>(h_small_recv[s]);
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const QpWireInfo& rem, int traffic_class) {
        remote_info = rem;
        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);

        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                       IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                       IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qp, &attr, rtr_mask) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn;
        attr.max_rd_atomic = 1;
        int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                       IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        if (ibv_modify_qp(qp, &attr, rts_mask) != 0) return false;

        return post_imm_recv_batch(32);
    }

    bool post_imm_recv_batch(int count) {
        if (count <= 0) return true;
        struct ibv_recv_wr wrs[32];
        struct ibv_recv_wr* bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].num_sge = 0;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm] ibv_post_recv(%d) failed errno=%d on %s\n", n, errno, dev_name.c_str());
            return false;
        }
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[ds41j_comm] RDMA WC error %d (wr_id=0x%llx) on %s\n",
                             (int)wc[i].status, (unsigned long long)wc[i].wr_id, dev_name.c_str());
                return false;
            }
            if (wc[i].wr_id == 0x1000ULL) {
                if (pending_send_cqe > 0) --pending_send_cqe;
            } else if (wc[i].wr_id == 0x2000ULL) {
                ++avail_recv_cqe;
                --posted_recvs;
            }
        }
        return true;
    }

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 3) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in post_write_imm on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_send[slot]->lkey;

        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (len <= 256) wr.send_flags |= IBV_SEND_INLINE;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_recv[slot] + off;
        wr.wr.rdma.rkey        = remote_info.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool post_write_imm_small(int slot, size_t len, uint32_t imm) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (pending_send_cqe >= 3) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in post_write_imm_small on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_small_send[slot]->addr);
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_small_send[slot]->lkey;

        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (len <= 256) wr.send_flags |= IBV_SEND_INLINE;
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot];
        wr.wr.rdma.rkey        = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    // Plain write (no completion on the other side) of `len` bytes at `off` in small slot `slot`.
    bool post_write_small_at(int slot, size_t off, size_t len) {
        for (uint64_t spins = 0; pending_send_cqe >= 3; ++spins) {
            if (!poll_once()) return false;
            if (spins > 2000000000ULL) return false;
        }
        struct ibv_sge sge{};
        sge.addr   = reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off;
        sge.length = static_cast<uint32_t>(len);
        sge.lkey   = mr_small_send[slot]->lkey;
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        wr.send_flags = IBV_SEND_SIGNALED | ((len <= 256) ? IBV_SEND_INLINE : 0);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot] + off;
        wr.wr.rdma.rkey        = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool wait_recv() {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::time_point{};
        while (avail_recv_cqe <= 0 || pending_send_cqe > 0) {
            if (!poll_once()) return false;
            if ((++spins & 65535ULL) == 0ULL) {
                auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                    std::fprintf(stderr, "[ds41j_comm] TIMEOUT in wait_recv on %s\n", dev_name.c_str());
                    return false;
                }
            }
        }
        --avail_recv_cqe;
        if (posted_recvs <= 16) {
            if (!post_imm_recv_batch(16)) return false;
        }
        return true;
    }

    void destroy() {
        send_cnt = 0;
        pending_send_cqe = 0;
        avail_recv_cqe = 0;
        posted_recvs = 0;
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kRoceSlots; ++s) {
            if (mr_send[s]) { ibv_dereg_mr(mr_send[s]); mr_send[s] = nullptr; }
            if (mr_recv[s]) { ibv_dereg_mr(mr_recv[s]); mr_recv[s] = nullptr; }
        }
        for (int s = 0; s < kCommSlots; ++s) {
            if (mr_small_send[s]) { ibv_dereg_mr(mr_small_send[s]); mr_small_send[s] = nullptr; }
            if (mr_small_recv[s]) { ibv_dereg_mr(mr_small_recv[s]); mr_small_recv[s] = nullptr; }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};
#endif // DS41J_HAS_IBVERBS

} // namespace

struct DirectComm::Impl {
    Tp4Guard guard;
    int tcp_fd = -1;                             // TP=2: the peer
    int star_fd[kMaxWorld] = {-1, -1, -1, -1};   // TP=4: rank 0 holds one per worker, a worker holds star_fd[0]
    // Watches the control connection: if the other engine is gone and we are still running 2 s later, stop instead of sitting out the
    // 60 s network timeouts (DS41J_PEER_WATCH=0: off). Keepalive + TCP_USER_TIMEOUT cover a host that vanished without closing (~13 s).
    std::atomic<bool>       watch_stop{false};
    std::mutex              watch_mu;
    std::condition_variable watch_cv;
    std::thread             watch_th;
    void watch_peer(int rank) {
        const char* e = std::getenv("DS41J_PEER_WATCH");
        std::vector<int> fds;
        if (tcp_fd >= 0) fds.push_back(tcp_fd);
        for (const int fd : star_fd) if (fd >= 0) fds.push_back(fd);
        if (fds.empty() || (e != nullptr && std::atoi(e) == 0)) return;
        const int one = 1, idle = 3, every = 2, tries = 5;
        for (const int fd : fds) {
            ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof(every));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &tries, sizeof(tries));
#ifdef TCP_USER_TIMEOUT
            const unsigned int user_timeout_ms = static_cast<unsigned int>((idle + every * tries) * 1000);
            ::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms, sizeof(user_timeout_ms));
#endif
        }
        watch_stop.store(false, std::memory_order_release);
        watch_th = std::thread([this, rank, fds] {
            int gone = 0;   // checks in a row with the peer gone
            std::unique_lock<std::mutex> lk(watch_mu);
            while (!watch_stop.load(std::memory_order_acquire)) {
                if (watch_cv.wait_for(lk, std::chrono::milliseconds(250),
                                      [this] { return watch_stop.load(std::memory_order_acquire); })) {
                    break;
                }
#ifdef POLLRDHUP
                constexpr short kGoneMask = POLLRDHUP | POLLHUP | POLLERR;
                constexpr short kAskMask = POLLRDHUP;
#else
                constexpr short kGoneMask = POLLHUP | POLLERR;
                constexpr short kAskMask = 0;
#endif
                bool any_gone = false;
                for (const int fd : fds) {
                    struct pollfd pf{fd, kAskMask, 0};
                    any_gone = any_gone || (::poll(&pf, 1, 0) > 0 && (pf.revents & kGoneMask));
                }
                gone = any_gone ? gone + 1 : 0;
                if (gone < 8 || watch_stop.load(std::memory_order_acquire)) continue;
                std::fprintf(stderr, "[ds41j FATAL] rank %d: the engine on another Spark is gone, stopping\n", rank);
                std::fflush(stderr);
                ::_exit(70);
            }
        });
    }
    void stop_watch() {
        {
            std::lock_guard<std::mutex> lk(watch_mu);
            watch_stop.store(true, std::memory_order_release);
        }
        watch_cv.notify_all();
        if (watch_th.joinable()) watch_th.join();
    }
#ifdef DS41J_HAS_IBVERBS
    Rail rails[kMaxRails];
    RoceMesh mesh;            // more than two ranks
    bool     use_mesh = false;
    std::atomic<bool> proxy_stop{false};
    std::thread       proxy_th;

    bool raw_post(int num_rails, int slot, size_t nbytes, int root = -1) {
        if (use_mesh) return mesh.post_all(slot, nbytes, root);
        const uint32_t s = seq++;
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            const size_t half = (nbytes / 2) & ~63ULL;
            const size_t rem = nbytes - half;
            return rails[0].post_write_imm(slot, 0, half, s) &&
                   rails[1].post_write_imm(slot, half, rem, s);
        } else {
            return rails[0].post_write_imm(slot, 0, nbytes, s);
        }
    }

    bool raw_wait(int num_rails, size_t nbytes) {
        if (use_mesh) return mesh.wait(nbytes);
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            uint64_t spins = 0;
            auto t0 = std::chrono::steady_clock::time_point{};
            while (rails[0].avail_recv_cqe <= 0 || rails[1].avail_recv_cqe <= 0 ||
                   rails[0].pending_send_cqe > 0 || rails[1].pending_send_cqe > 0) {
                if ((rails[0].avail_recv_cqe <= 0 || rails[0].pending_send_cqe > 0) && !rails[0].poll_once()) return false;
                if ((rails[1].avail_recv_cqe <= 0 || rails[1].pending_send_cqe > 0) && !rails[1].poll_once()) return false;
                if ((++spins & 65535ULL) == 0ULL) {
                    auto now = std::chrono::steady_clock::now();
                    if (t0.time_since_epoch().count() == 0) t0 = now;
                    else if (std::chrono::duration_cast<std::chrono::seconds>(now - t0).count() >= 60) {
                        std::fprintf(stderr, "[ds41j_comm] TIMEOUT in raw_wait (dual-rail)\n");
                        return false;
                    }
                }
            }
            --rails[0].avail_recv_cqe;
            --rails[1].avail_recv_cqe;
            if (rails[0].posted_recvs <= 16 && !rails[0].post_imm_recv_batch(16)) return false;
            if (rails[1].posted_recvs <= 16 && !rails[1].post_imm_recv_batch(16)) return false;
            return true;
        } else {
            return rails[0].wait_recv();
        }
    }
#endif
    uint32_t seq = 1;
};

std::vector<std::string> detect_local_roce_devs() {
    std::vector<std::string> out;
#ifdef DS41J_HAS_IBVERBS
    auto infos = enumerate_active_roce_devs();
    out.reserve(infos.size());
    for (const auto& info : infos) out.emplace_back(info.dev_name);
#endif
    return out;
}

DirectComm::~DirectComm() { destroy(); }

#ifdef DS41J_HAS_IBVERBS
// Two ranks: pair up to two rails with the one peer.
bool DirectComm::init_roce_pair(const CommConfig& cfg, std::string* err) {
    std::vector<std::string> devs = cfg.ib_devs;
    if (devs.empty()) {
        // Automatic IPv4 /24 subnet pairing across ranks (handles crossed f0<->f1 ring cabling automatically!)
        constexpr int kMaxWireDevs = 16;
        struct RoceWireList {
            uint32_t count;
            RoceDevInfo items[kMaxWireDevs];
        };
        auto loc_infos = enumerate_active_roce_devs();
        RoceWireList loc_w{}, rem_w{};
        loc_w.count = static_cast<uint32_t>(std::min<size_t>(loc_infos.size(), kMaxWireDevs));
        for (uint32_t i = 0; i < loc_w.count; ++i) loc_w.items[i] = loc_infos[i];
        if (!exchange_small(&loc_w, &rem_w, sizeof(RoceWireList))) {
            if (err) *err = "TCP RoCE subnet discovery exchange failed";
            destroy();
            return false;
        }
        struct MatchedPair { uint32_t net24; std::string local_dev; std::string remote_dev; };
        std::vector<MatchedPair> matched;
        for (uint32_t i = 0; i < loc_w.count; ++i) {
            if (loc_w.items[i].ipv4_net24 == 0u) continue;
            for (uint32_t j = 0; j < rem_w.count && j < kMaxWireDevs; ++j) {
                if (rem_w.items[j].ipv4_net24 == loc_w.items[i].ipv4_net24 &&
                    rem_w.items[j].ipv4_addr != loc_w.items[i].ipv4_addr) {
                    matched.push_back({loc_w.items[i].ipv4_net24, loc_w.items[i].dev_name, rem_w.items[j].dev_name});
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(), [](const MatchedPair& a, const MatchedPair& b) {
            return a.net24 < b.net24;
        });
        for (const auto& m : matched) {
            if (static_cast<int>(devs.size()) >= kMaxRails) break;
            devs.push_back(m.local_dev);
            std::fprintf(stderr, "[ds41j_comm r=%d] Auto-paired RoCE rail %zu: local=%s <-> remote=%s (%u.%u.%u.0/24)\n",
                         rank_, devs.size() - 1, m.local_dev.c_str(), m.remote_dev.c_str(),
                         (m.net24 >> 24) & 255u, (m.net24 >> 16) & 255u, (m.net24 >> 8) & 255u);
        }
        if (devs.empty()) {
            for (const auto& info : loc_infos) devs.emplace_back(info.dev_name);
        }
    }
    if (static_cast<int>(devs.size()) > kMaxRails) devs.resize(kMaxRails);

    uint32_t local_n = static_cast<uint32_t>(devs.size());
    uint32_t remote_n = 0;
    if (!exchange_small(&local_n, &remote_n, sizeof(uint32_t))) {
        if (err) *err = "TCP rail-count exchange failed";
        destroy();
        return false;
    }
    int n_try = std::min<int>(static_cast<int>(local_n), static_cast<int>(remote_n));
    int active = 0;
    for (int r = 0; r < n_try; ++r) {
        if (!impl_->rails[active].init_local(devs[r], h_send_, h_recv_, buf_bytes_,
                                             h_small_send_, h_small_recv_, cfg.gid_index, rank_)) {
            impl_->rails[active].destroy();
            continue;
        }
        QpWireInfo rem{};
        if (!exchange_small(&impl_->rails[active].local_info, &rem, sizeof(QpWireInfo))) {
            if (err) *err = "TCP QpWireInfo exchange failed";
            destroy();
            return false;
        }
        if (!impl_->rails[active].connect_remote(rem, cfg.traffic_class)) {
            impl_->rails[active].destroy();
            if (err) *err = "ibv_modify_qp RTR/RTS failed on " + devs[r];
            destroy();
            return false;
        }
        ++active;
    }
    int peer_active = 0;
    if (!exchange_small(&active, &peer_active, sizeof(int))) {
        if (err) *err = "TCP active-rail consensus failed";
        destroy();
        return false;
    }
    num_rails_ = std::min(active, peer_active);
    stats_.active_rails = num_rails_;
    stats_.roce_active = (num_rails_ > 0);

    if (!tcp_barrier()) {
        if (err) *err = "Pre-RDMA TCP barrier failed";
        destroy();
        return false;
    }

    if (num_rails_ > 0) {
        if (!rdma_exchange_pinned(0, 64)) {
            if (err) *err = "Initial RoCEv2 RDMA ping-pong test failed";
            destroy();
            return false;
        }
        if (num_rails_ == 2) {
            if (!rdma_exchange_pinned(1, 131072)) {
                if (err) *err = "Dual-rail RoCEv2 RDMA test failed";
                destroy();
                return false;
            }
        }
    }
    tcp_barrier();
    return true;
}

// More than two ranks: agree on the rails, connect every rank to every other rank, then prove the data path.
bool DirectComm::init_roce_mesh(const CommConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        destroy();
        return false;
    };
    constexpr int kMaxWireDevs = 16;
    struct DevList {
        uint32_t    count;
        uint32_t    named;   // --verbs given: use the devices in that order
        RoceDevInfo items[kMaxWireDevs];
    };
    const int W = world_size_;
    const auto found = enumerate_active_roce_devs();
    DevList mine{};
    if (cfg.ib_devs.empty()) {
        for (const auto& d : found) if (mine.count < kMaxWireDevs) mine.items[mine.count++] = d;
    } else {
        mine.named = 1u;
        for (const auto& name : cfg.ib_devs) {
            if (mine.count >= static_cast<uint32_t>(kMaxRails)) break;
            std::snprintf(mine.items[mine.count++].dev_name, sizeof(RoceDevInfo::dev_name), "%s", name.c_str());
        }
    }
    std::vector<DevList> all(static_cast<size_t>(W));
    if (!tcp_allgather(&mine, all.data(), sizeof(DevList))) return fail("RoCE device list exchange failed");

    std::vector<std::string> devs;
    for (const auto& l : all) if (l.named != mine.named) return fail("give --verbs on every rank or on none");
    if (mine.named != 0u) {
        uint32_t n = mine.count;
        for (const auto& l : all) n = std::min(n, l.count);
        for (uint32_t i = 0; i < n; ++i) devs.emplace_back(mine.items[i].dev_name);
    } else {
        // A rail is an IPv4 /24 subnet that every rank has an active port on (sorted, so all ranks pick the same ones).
        for (uint32_t i = 0; i < mine.count && static_cast<int>(devs.size()) < kMaxRails; ++i) {
            const uint32_t net = mine.items[i].ipv4_net24;
            if (net == 0u || (i > 0 && mine.items[i - 1].ipv4_net24 == net)) continue;
            bool everywhere = true;
            for (const auto& l : all) {
                bool has = false;
                for (uint32_t j = 0; j < l.count && j < static_cast<uint32_t>(kMaxWireDevs); ++j) has = has || l.items[j].ipv4_net24 == net;
                everywhere = everywhere && has;
            }
            if (everywhere) devs.emplace_back(mine.items[i].dev_name);
        }
    }

    auto everyone = [&](bool ok) {
        const uint32_t v = ok ? 1u : 0u;
        uint32_t got[kMaxWorld]{};
        if (!tcp_allgather(&v, got, sizeof(v))) return false;
        for (int r = 0; r < W; ++r) if (got[r] != 1u) return false;
        return true;
    };
    RoceMesh& mesh = impl_->mesh;
    int rails = 0;
    for (const auto& dev : devs) {
        const bool opened = mesh.open_rail(dev, rank_, W, cfg.gid_index, select_rocev2_gid, h_send_, h_recv_, buf_bytes_,
                                           h_small_send_, h_small_recv_);
        if (!opened) std::fprintf(stderr, "[ds41j_comm r=%d] cannot use RoCE device %s\n", rank_, dev.c_str());
        if (!everyone(opened)) { mesh.limit_rails(rails); break; }
        std::vector<MeshRailWire> wires(static_cast<size_t>(W));
        if (!tcp_allgather(&mesh.wire(rails), wires.data(), sizeof(MeshRailWire))) return fail("RoCE rail exchange failed");
        if (!everyone(mesh.connect_rail(rails, wires.data(), cfg.traffic_class))) { mesh.limit_rails(rails); break; }
        ++rails;
    }
    if (rails == 0) return fail("no RoCE rail is usable on all " + std::to_string(W) + " ranks");
    impl_->use_mesh = true;
    num_rails_ = rails;
    stats_.active_rails = rails;
    stats_.roce_active = true;
    if (!tcp_barrier()) return fail("Pre-RDMA TCP barrier failed");

    // One small and one striped exchange, contents checked.
    for (const size_t nbytes : {size_t{64}, size_t{131072}}) {
        const int slot = (nbytes == 64) ? 0 : 1;
        auto* out = static_cast<uint32_t*>(h_send_[slot]);
        const size_t n = nbytes / 4;
        for (size_t i = 0; i < n; ++i) out[i] = (static_cast<uint32_t>(rank_ + 1) << 24) | static_cast<uint32_t>(i);
        if (!rdma_exchange_pinned(slot, nbytes)) return fail("RoCE self-test exchange failed");
        for (int k = 0; k < n_peers(); ++k) {
            const int p = peer_rank(k);
            const auto* in = static_cast<const uint32_t*>(recv_from(slot, p, nbytes));
            for (size_t i = 0; i < n; ++i) {
                if (in[i] != ((static_cast<uint32_t>(p + 1) << 24) | static_cast<uint32_t>(i)))
                    return fail("RoCE self-test: wrong data from rank " + std::to_string(p));
            }
        }
    }
    if (!tcp_barrier()) return fail("Post-RDMA TCP barrier failed");
    return true;
}

#endif // DS41J_HAS_IBVERBS

bool DirectComm::init(const CommConfig& cfg, std::string* err) {
    destroy();
    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    if (world_size_ <= 1) {
        world_size_ = 1;
        rank_ = 0;
        num_rails_ = 0;
        transport_ = TransportKind::None;
        return true;
    }

    // Mode A: Single-process multi-GPU PCIe P2P (2x / 4x RTX PRO 6000)
    if (cfg.transport == TransportKind::PcieP2p || cfg.pcie_group != nullptr) {
        if (!cfg.pcie_group || !cfg.pcie_group->initialized) {
            if (err) *err = "DirectComm PcieP2p requires an initialized PcieCommGroup";
            return false;
        }
        if (world_size_ != cfg.pcie_group->world_size || rank_ < 0 || rank_ >= world_size_) {
            if (err) *err = "DirectComm PcieP2p rank/world_size mismatch";
            return false;
        }
        transport_ = TransportKind::PcieP2p;
        pcie_group_ = cfg.pcie_group;
        stats_.pcie_p2p_active = true;
        stats_.roce_active = false;
        stats_.active_rails = 0;
        return true;
    }

    // Mode B: Multi-process 2x / 4x DGX Spark ConnectX-7 RoCEv2 (TP=2 also has a TCP fallback)
    if ((world_size_ != 2 && world_size_ != 4) || rank_ < 0 || rank_ >= world_size_) {
        if (err) *err = "RoCEv2 DirectComm supports world_size in {1, 2, 4} with 0 <= rank < world_size";
        return false;
    }
    transport_ = TransportKind::RoceTp2;

    buf_bytes_ = std::max<size_t>(cfg.max_buf_bytes, 4ULL << 20);
    const size_t total_slab = buf_bytes_ * static_cast<size_t>(kRoceSlots);
    void *h_send_slab = nullptr, *h_recv_slab = nullptr, *d_send_slab = nullptr, *d_recv_slab = nullptr;
    if (cudaHostAlloc(&h_send_slab, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&h_recv_slab, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_send_slab, h_send_slab, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_recv_slab, h_recv_slab, 0) != cudaSuccess ||
        cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess) {
        if (h_send_slab) cudaFreeHost(h_send_slab);
        if (h_recv_slab) cudaFreeHost(h_recv_slab);
        if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = nullptr; d_ring_ctrl_ = nullptr; }
        if (err) *err = "cudaHostAlloc RoCE staging slab failed";
        destroy();
        return false;
    }
    std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
    ring_expected_seq_ = 0;
    capture_ring_ops_  = 0;
    ring_active_ = false;
    for (int s = 0; s < kRoceSlots; ++s) {
        const size_t off = static_cast<size_t>(s) * buf_bytes_;
        h_send_[s] = static_cast<uint8_t*>(h_send_slab) + off;
        h_recv_[s] = static_cast<uint8_t*>(h_recv_slab) + off;
        d_send_[s] = static_cast<uint8_t*>(d_send_slab) + off;
        d_recv_[s] = static_cast<uint8_t*>(d_recv_slab) + off;
        std::memset(h_send_[s], 0, 4096);
        std::memset(h_recv_[s], 0, 4096);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            if (err) *err = "cudaEventCreateWithFlags failed";
            destroy();
            return false;
        }
        pipe_ev_[s] = ev;
    }
    for (int s = 0; s < kCommSlots; ++s) {
        if (cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&h_small_recv_[s], kRoceSmallBytes * static_cast<size_t>(world_size_), cudaHostAllocMapped) != cudaSuccess) {
            if (err) *err = "cudaHostAlloc small staging failed";
            destroy();
            return false;
        }
        std::memset(h_small_send_[s], 0, kRoceSmallBytes);
        std::memset(h_small_recv_[s], 0, kRoceSmallBytes * static_cast<size_t>(world_size_));
    }

    impl_ = new Impl();
    if (world_size_ > 2) {
        impl_->guard.start(rank_);
        if (!tcp_star_connect(rank_, world_size_, cfg.peer_ip, cfg.tcp_port, impl_->star_fd, impl_->guard, err)) {
            destroy();
            return false;
        }
    } else {
        impl_->tcp_fd = tcp_bootstrap_connect(rank_, cfg.peer_ip, cfg.tcp_port, err);
        if (impl_->tcp_fd < 0) {
            destroy();
            return false;
        }
    }

#ifdef DS41J_HAS_IBVERBS
    if (!((world_size_ > 2) ? init_roce_mesh(cfg, err) : init_roce_pair(cfg, err))) return false;

    // Decode-step control over RDMA only if both ranks want it (DS41J_CTRL_RDMA=0 on either one: TCP for both). Four ranks: TCP.
    if (num_rails_ > 0 && world_size_ == 2) {
        const char* e = std::getenv("DS41J_CTRL_RDMA");
        uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u, theirs = 0u;
        if (!exchange_small(&mine, &theirs, sizeof(mine))) {
            if (err) *err = "control transport agreement failed";
            destroy();
            return false;
        }
        ctrl_rdma_ = (mine != 0u && theirs != 0u);
        if (mine != theirs) std::fprintf(stderr, "[ds41j_comm r=%d] DS41J_CTRL_RDMA differs between ranks: TCP control on both\n", rank_);
    }

    // Start pinned host-proxy RoCE ring thread (default ON on RoCE TP=2 -> unlocks 11-seg CUDA Graphs!)
    const bool want_ring = []() {
        const char* e = std::getenv("DS41J_ROCE_RING");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    if (num_rails_ > 0 && want_ring && h_ring_ctrl_ != nullptr) {
        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        const int nr = num_rails_;
        impl_->proxy_th = std::thread([this, ctrl, nr]() {
            cpu_set_t avail;
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                for (int cpu : {6, 5, 16, 15, 4}) {
                    if (CPU_ISSET(cpu, &avail)) {
                        cpu_set_t pin;
                        CPU_ZERO(&pin);
                        CPU_SET(cpu, &pin);
                        pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                        break;
                    }
                }
            }
            uint64_t cur_seq = 0;
            uint32_t idle_spins = 0;
            auto last_active = std::chrono::steady_clock::now();
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t word   = ctrl->gpu_slot;   // ring_slot_word()
                    const int      slot   = static_cast<int>(word & 0xffu);
                    const int      root   = static_cast<int>((word >> 8) & 0xffu) - 1;
                    const uint32_t nbytes = ctrl->gpu_nbytes;
                    const bool scatter    = (word & kRingScatter) != 0u;   // one segment per peer, mesh only
                    bool ok = (scatter ? impl_->use_mesh && impl_->mesh.post_scatter(slot, static_cast<size_t>(nbytes))
                                       : impl_->raw_post(nr, slot, static_cast<size_t>(nbytes), root)) &&
                              impl_->raw_wait(nr, static_cast<size_t>(nbytes));
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    if (!ok) {
                        __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE);
                        if (world_size_ == 4) impl_->guard.fatal("proxy exchange failed");
                        break;
                    }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle_spins = 0;
                } else {
                    if (++idle_spins >= 4096u) {
                        if (idle_spins == 4096u) {
                            last_active = std::chrono::steady_clock::now();
                        } else if ((idle_spins & 4095u) == 0u) {
                            auto now = std::chrono::steady_clock::now();
                            auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_active).count();
                            if (idle_us > 50000) {
                                ::usleep(50);
                            }
                        }
                    }
                    cpu_relax();
                }
            }
        });
        ring_active_ = true;
    }
#else
    if (world_size_ > 2) {
        if (err) *err = "TP=4 over RoCE needs a build with libibverbs";
        destroy();
        return false;
    }
    num_rails_ = 0;
    stats_.active_rails = 0;
    stats_.roce_active = false;
    tcp_barrier();
#endif
    if (world_size_ == 4) impl_->guard.ready();
    else impl_->watch_peer(rank_);
    std::printf("[ds41j_comm] Rank %d/%d RoCEv2 READY (%d rails, dual>=%zuKiB, ring=%d, %zu MiB x %d)\n",
                rank_, world_size_, num_rails_, static_cast<size_t>(16), (int)ring_active_, buf_bytes_ >> 20, kRoceSlots);
    std::fflush(stdout);
    return true;
}

void DirectComm::check_tp4_fault() {
    if (world_size_ != 4 || is_pcie_p2p() || !impl_ || !h_ring_ctrl_) return;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    if (__atomic_load_n(&ctrl->fault,__ATOMIC_ACQUIRE)) impl_->guard.fatal("ring fault before reply");
}

void DirectComm::loading_tp4(bool loading) {
    if (world_size_ != 4 || is_pcie_p2p() || !impl_) return;
    if (loading) impl_->guard.load_phase();
    else impl_->guard.ready();
}

void DirectComm::orderly_shutdown(uint32_t opcode) {
    // Workers enter only after receiving Shutdown. Keep the watchdog armed
    // until even the slowest worker has drained commands from its socket.
    const bool mesh = world_size_ == 4 && !is_pcie_p2p();
    if (!mesh) expect_close();
    if (rank_ == 0) bcast_ctrl(&opcode, sizeof(opcode));
    if (mesh) {
        tcp_barrier();
        expect_close();
    }
}

void DirectComm::expect_close() {
    if (impl_ && world_size_ == 4) impl_->guard.stop();
    if (impl_) impl_->stop_watch();
}

void DirectComm::destroy() {
    if (impl_) {
        if (world_size_ == 4) impl_->guard.stop();
        impl_->stop_watch();
#ifdef DS41J_HAS_IBVERBS
        impl_->proxy_stop.store(true, std::memory_order_release);
        if (impl_->proxy_th.joinable()) impl_->proxy_th.join();
        ring_active_ = false;
        ring_expected_seq_ = 0;
        capture_ring_ops_  = 0;
        for (int r = 0; r < kMaxRails; ++r) impl_->rails[r].destroy();
        impl_->mesh.destroy();
#endif
        for (int& fd : impl_->star_fd) if (fd >= 0) { ::close(fd); fd = -1; }
        if (impl_->tcp_fd >= 0) { ::close(impl_->tcp_fd); impl_->tcp_fd = -1; }
        delete impl_;
        impl_ = nullptr;
    }
    if (h_ring_ctrl_) {
        cudaFreeHost(h_ring_ctrl_);
        h_ring_ctrl_ = nullptr;
        d_ring_ctrl_ = nullptr;
    }
    for (int s = 0; s < kRoceSlots; ++s) {
        if (pipe_ev_[s]) { cudaEventDestroy(static_cast<cudaEvent_t>(pipe_ev_[s])); pipe_ev_[s] = nullptr; }
    }
    if (h_send_[0]) cudaFreeHost(h_send_[0]);
    if (h_recv_[0]) cudaFreeHost(h_recv_[0]);
    for (int s = 0; s < kRoceSlots; ++s) {
        h_send_[s] = nullptr; h_recv_[s] = nullptr;
        d_send_[s] = nullptr; d_recv_[s] = nullptr;
    }
    for (int s = 0; s < kCommSlots; ++s) {
        if (h_small_send_[s]) { cudaFreeHost(h_small_send_[s]); h_small_send_[s] = nullptr; }
        if (h_small_recv_[s]) { cudaFreeHost(h_small_recv_[s]); h_small_recv_[s] = nullptr; }
    }
    pcie_group_ = nullptr;
    transport_ = TransportKind::None;
    num_rails_ = 0;
    world_size_ = 1;
}

bool DirectComm::tcp_send_all(const void* buf, size_t nbytes) {
    return impl_ && impl_->tcp_fd >= 0 && send_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::tcp_recv_all(void* buf, size_t nbytes) {
    return impl_ && impl_->tcp_fd >= 0 && recv_exact(impl_->tcp_fd, buf, nbytes);
}

// Through rank 0: workers send their part, rank 0 returns all parts.
bool DirectComm::tcp_allgather(const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (!impl_ || nbytes == 0) return impl_ != nullptr;
    auto* all = static_cast<uint8_t*>(recv_all_buf);
    const size_t W = static_cast<size_t>(world_size_);
    auto& guard = impl_->guard;
    guard.begin(rank_ ? 1u : 14u);
    if (rank_ != 0) {
        if (!send_exact(impl_->star_fd[0], send_buf, nbytes) ||
            !recv_exact(impl_->star_fd[0], all, W * nbytes)) guard.fatal("gather head lost", 1);
    } else {
        // Consume each complete contribution once, in its own rank lane. Never
        // block behind a partial earlier frame or read ahead into the next op.
        std::memmove(all, send_buf, nbytes);
        pollfd fds[kMaxWorld]{};
        size_t used[kMaxWorld]{};
        for (size_t r=1; r<W; ++r) fds[r] = {impl_->star_fd[r], POLLIN, 0};
        unsigned spins=0;
        for (size_t left=W-1; left;) {
            int rc = ::poll(fds+1, W-1, ++spins < 128 ? 0 : -1);
            if (rc==0) { cpu_relax(); continue; }
            if (rc<0 && errno==EINTR) continue;
            if (rc<0) guard.fatal("gather poll");
            for (size_t r=1; r<W; ++r) {
                if (!fds[r].revents) continue;
                const auto n=::recv(fds[r].fd, all+r*nbytes+used[r], nbytes-used[r], MSG_DONTWAIT);
                if (n<0 && (errno==EINTR || errno==EAGAIN)) continue;
                if (n<=0) guard.fatal("gather read", 1u<<r);
                used[r]+=static_cast<size_t>(n);
                if (used[r]==nbytes) {
                    fds[r].fd=-1;
                    guard.received(r);
                    --left;
                }
            }
        }
        for (size_t r=1; r<W; ++r)
            if (!send_exact(impl_->star_fd[r], all, W*nbytes)) guard.fatal("gather write", 1u<<r);
    }
    guard.end();
    return true;
}

uint64_t DirectComm::mesh_fences() const noexcept {
#ifdef DS41J_HAS_IBVERBS
    return impl_ ? impl_->mesh.fences() : 0;
#else
    return 0;
#endif
}

bool DirectComm::exchange_small(const void* send_buf, void* recv_buf, size_t nbytes) {
    if (world_size_ <= 1) {
        if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, nbytes);
        return true;
    }
    if (is_pcie_p2p()) {
        std::vector<uint8_t> all(static_cast<size_t>(world_size_) * nbytes);
        if (!pcie_group_->host_allgather_small(rank_, send_buf, all.data(), nbytes)) return false;
        const int peer = (rank_ + 1) % world_size_;
        std::memcpy(recv_buf, all.data() + static_cast<size_t>(peer) * nbytes, nbytes);
        return true;
    }
    if (world_size_ > 2) return false;   // has more than one peer: use allgather_small
#ifdef DS41J_HAS_IBVERBS
    if (num_rails_ > 0 && nbytes > 0 && nbytes <= kMboxOff) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const int sslot = small_slot_;
        small_slot_ ^= 1;
        std::memcpy(h_small_send_[sslot], send_buf, nbytes);
        const uint32_t seq = impl_->seq++;
        if (!impl_->rails[0].post_write_imm_small(sslot, nbytes, seq) ||
            !impl_->rails[0].wait_recv()) {
            return false;
        }
        std::memcpy(recv_buf, h_small_recv_[sslot], nbytes);
        return true;
    }
#endif
    if (rank_ == 0) {
        return tcp_send_all(send_buf, nbytes) && tcp_recv_all(recv_buf, nbytes);
    } else {
        return tcp_recv_all(recv_buf, nbytes) && tcp_send_all(send_buf, nbytes);
    }
}

bool DirectComm::allgather_small(const void* send_buf, void* recv_all_buf, size_t nbytes) {
    if (world_size_ <= 1) {
        if (send_buf != recv_all_buf && nbytes > 0) std::memcpy(recv_all_buf, send_buf, nbytes);
        return true;
    }
    if (is_pcie_p2p()) {
        return pcie_group_->host_allgather_small(rank_, send_buf, recv_all_buf, nbytes);
    }
    uint8_t* dst = static_cast<uint8_t*>(recv_all_buf);
    if (world_size_ > 2) {
#ifdef DS41J_HAS_IBVERBS
        if (impl_ && impl_->use_mesh && nbytes > 0 && nbytes <= kRoceSmallBytes) {
            if (ring_active_ && !ring_wait_idle()) impl_->guard.fatal("small gather ring fault");
            const int sslot = small_slot_;
            small_slot_ ^= 1;
            std::memcpy(h_small_send_[sslot], send_buf, nbytes);
            if (!impl_->mesh.exchange_small(sslot, nbytes)) impl_->guard.fatal("small gather failed");
            std::memmove(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
            for (int k = 0; k < n_peers(); ++k) {
                const size_t p = static_cast<size_t>(peer_rank(k));
                std::memcpy(dst + p * nbytes, static_cast<const uint8_t*>(h_small_recv_[sslot]) + p * kRoceSmallBytes, nbytes);
            }
            return true;
        }
#endif
        return tcp_allgather(send_buf, recv_all_buf, nbytes);
    }
    // RoCEv2 TP=2
    std::memcpy(dst + static_cast<size_t>(rank_) * nbytes, send_buf, nbytes);
    return exchange_small(send_buf, dst + static_cast<size_t>(rank_ ^ 1) * nbytes, nbytes);
}

bool DirectComm::bcast_ctrl(void* buf, size_t nbytes) {
    if (world_size_ <= 1) return true;
    if (is_pcie_p2p()) {
        return pcie_group_->host_bcast_ctrl(rank_, buf, nbytes);
    }
    if (world_size_ > 2) {
        if (!impl_) return false;
        auto& guard=impl_->guard;
        guard.begin(rank_ ? 1u : 14u);
        if (rank_ != 0) {
            if (!recv_exact(impl_->star_fd[0], buf, nbytes)) guard.fatal("control read",1);
        } else {
            for (int r=1; r<world_size_; ++r)
                if (!send_exact(impl_->star_fd[r], buf, nbytes)) guard.fatal("control write",1u<<r);
        }
        guard.end();
        return true;
    }
    ++ctrl_tcp_;
    if (mbox_on()) {
        // Each TCP control message carries the number of mailbox messages sent before it, so rank 1 never takes it ahead
        // of an earlier step that is still on its way over RDMA.
        if (rank_ == 0) {
            const uint64_t w = mbox_seq_;
            return tcp_send_all(&w, sizeof(w)) && tcp_send_all(buf, nbytes);
        }
        uint64_t w = 0;
        if (wm_pending_) { w = wm_; wm_pending_ = false; }
        else if (!tcp_recv_all(&w, sizeof(w))) return false;
        if (w != mbox_seq_) {
            std::fprintf(stderr, "[ds41j_comm r=%d] control order lost: TCP message after mailbox %llu, at %llu here\n",
                         rank_, (unsigned long long)w, (unsigned long long)mbox_seq_);
            return false;
        }
        return tcp_recv_all(buf, nbytes);
    }
    return (rank_ == 0) ? tcp_send_all(buf, nbytes) : tcp_recv_all(buf, nbytes);
}

bool DirectComm::mbox_on() const {
#ifdef DS41J_HAS_IBVERBS
    return ctrl_rdma_ && world_size_ == 2 && impl_ && num_rails_ > 0 && !is_pcie_p2p();   // agreed by both ranks at startup; four ranks: plain TCP
#else
    return false;
#endif
}

bool DirectComm::mbox_send(const void* buf, size_t nbytes) {
#ifdef DS41J_HAS_IBVERBS
    if (ring_active_ && !ring_wait_idle()) return false;   // the ring thread uses the same queue pair
    const size_t off = kMboxOff + (mbox_seq_ % kMboxEntries) * kMboxEntry;
    uint8_t* p = static_cast<uint8_t*>(h_small_send_[1]) + off;
    MboxHead m{mbox_seq_++, ctrl_tcp_, static_cast<uint32_t>(nbytes), 0u};
    m.sum = mbox_sum(m, static_cast<const uint8_t*>(buf));
    std::memcpy(p, &m, sizeof(m));
    std::memcpy(p + sizeof(m), buf, nbytes);
    return impl_->rails[0].post_write_small_at(1, off, sizeof(m) + nbytes);
#else
    (void)buf; (void)nbytes; return false;
#endif
}

bool DirectComm::mbox_take(void* buf, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(h_small_recv_[1]) + kMboxOff + (mbox_seq_ % kMboxEntries) * kMboxEntry;
    if (__atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_ACQUIRE) != mbox_seq_) return false;
    uint8_t e[kMboxEntry];
    for (size_t i = 0; i < kMboxEntry; i += 8) { const uint64_t v = __atomic_load_n(reinterpret_cast<const uint64_t*>(p + i), __ATOMIC_RELAXED); std::memcpy(e + i, &v, 8); }
    MboxHead m;
    std::memcpy(&m, e, sizeof(m));
    if (m.len != nbytes || m.len > kMboxPayload || m.sum != mbox_sum(m, e + sizeof(m))) return false;   // still being written
    if (m.tcp != ctrl_tcp_) return false;                                                                // an earlier TCP message comes first
    std::memcpy(buf, e + sizeof(m), nbytes);
    ++mbox_seq_;
    return true;
}

bool DirectComm::send_step(uint32_t op) { return mbox_on() ? mbox_send(&op, sizeof(op)) : bcast_ctrl(&op, sizeof(op)); }

bool DirectComm::recv_op(uint32_t* op) {
    if (world_size_ == 4 && !is_pcie_p2p()) {
        // An idle server may wait indefinitely for the first byte. A partial
        // opcode, like every payload, must complete before its deadline.
        if (!recv_exact<true>(impl_->star_fd[0],op,sizeof(*op),&impl_->guard))
            impl_->guard.fatal("opcode read",1);
        return true;
    }
    if (!mbox_on()) return bcast_ctrl(op, sizeof(*op));
    const auto t0 = std::chrono::steady_clock::now();
    bool idle = false;
    for (unsigned n = 0;; ++n) {
        // A TCP message whose header has been read goes next once every mailbox message sent before it is taken.
        if (wm_pending_ && mbox_seq_ >= wm_) return bcast_ctrl(op, sizeof(*op));
        if (mbox_take(op, sizeof(*op))) return true;
        if (!wm_pending_ && (idle || (n & 15u) == 0u)) {
            // Busy for 60 ms after the last operation, then look once a millisecond.
            struct pollfd pf{impl_->tcp_fd, POLLIN, 0};
            if (::poll(&pf, 1, idle ? 1 : 0) > 0) {
                if (!tcp_recv_all(&wm_, sizeof(wm_))) return false;
                wm_pending_ = true;
                continue;
            }
            if (!idle && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(60)) idle = true;
        }
        cpu_relax();
    }
}

bool DirectComm::bcast_step(void* buf, size_t nbytes) {
    if (!mbox_on() || nbytes > kMboxPayload) return bcast_ctrl(buf, nbytes);
    if (rank_ == 0) return mbox_send(buf, nbytes);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned n = 1;; ++n) {
        if (mbox_take(buf, nbytes)) return true;
        if ((n & 65535u) == 0u && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
            std::fprintf(stderr, "[ds41j_comm r=%d] TIMEOUT waiting for step message %llu\n", rank_, (unsigned long long)mbox_seq_);
            return false;
        }
        cpu_relax();
    }
}

bool DirectComm::tcp_barrier() {
    if (world_size_ <= 1) return true;
    if (is_pcie_p2p()) {
        pcie_group_->host_barrier();
        return true;
    }
    uint32_t s = 0x5A5A1214u, r = 0;
    if (world_size_ > 2) {
        uint32_t all[kMaxWorld]{};
        if (!tcp_allgather(&s, all, sizeof(s))) return false;
        for (int q=0; q<world_size_; ++q) if (all[q]!=s) impl_->guard.fatal("barrier mismatch",1u<<q);
        return true;
    }
    const bool ok = (rank_ == 0)
        ? (tcp_send_all(&s, sizeof(s)) && tcp_recv_all(&r, sizeof(r)))
        : (tcp_recv_all(&r, sizeof(r)) && tcp_send_all(&s, sizeof(s)));
    return ok && r == s;
}

bool DirectComm::ring_wait_idle() {
    if (!ring_active_ || !h_ring_ctrl_) return true;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    const uint64_t target = ring_expected_seq_;
    // The mesh wait limit cannot cover a submission that never reaches the
    // proxy. Only arm during an actual wait. Progress restarts the deadline.
    auto* guard = world_size_ == 4 && !is_pcie_p2p() && impl_ ? &impl_->guard : nullptr;
    uint64_t last = target;
    for (;;) {
        const uint64_t done = __atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE);
        if (done >= target) break;
        if (guard && done != last) {
            guard->ring_progress();
            last = done;
        }
        uint32_t flt = __atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE);
        if (flt != 0u) {
            if (guard) guard->fatal("ring idle fault");
            std::fprintf(stderr, "[ds41j_comm r=%d] ring_wait_idle FAULT=%u target=%llu dev=%llu ready=%llu done=%llu\n",
                         rank_, flt, (unsigned long long)target, (unsigned long long)ctrl->dev_seq,
                         (unsigned long long)ctrl->gpu_ready_seq, (unsigned long long)ctrl->cpu_done_seq);
            return false;
        }
        cpu_relax();
    }
    if (guard && last != target) guard->ring_drained();
    return __atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) == 0u;
}

bool DirectComm::rdma_post_pinned(int slot, size_t nbytes, int root) {
    (void)root;   // the pair transport always exchanges both ways
    if (world_size_ <= 1) return true;
    if (!impl_) return false;
#ifdef DS41J_HAS_IBVERBS
    if (num_rails_ == 0) {
        return (rank_ == 0)
            ? (tcp_send_all(h_send_[slot], nbytes) && tcp_recv_all(h_recv_[slot], nbytes))
            : (tcp_recv_all(h_recv_[slot], nbytes) && tcp_send_all(h_send_[slot], nbytes));
    }
    const bool ok = (!ring_active_ || ring_wait_idle()) && impl_->raw_post(num_rails_, slot, nbytes, root);
    if (!ok && world_size_ == 4) impl_->guard.fatal("post failed");
    return ok;
#else
    return exchange_small(h_send_[slot], h_recv_[slot], nbytes);
#endif
}

bool DirectComm::rdma_wait_pinned(int slot, size_t nbytes) {
    (void)slot;
    if (world_size_ <= 1) return true;
    if (!impl_) return false;
#ifdef DS41J_HAS_IBVERBS
    if (num_rails_ == 0) return true;
    const bool ok = impl_->raw_wait(num_rails_, nbytes);
    if (!ok && world_size_ == 4) impl_->guard.fatal("wait failed");
    return ok;
#else
    return true;
#endif
}

bool DirectComm::rdma_exchange_pinned(int slot, size_t nbytes, int root) {
    return rdma_post_pinned(slot, nbytes, root) && rdma_wait_pinned(slot, nbytes);
}

bool DirectComm::rdma_scatter_pinned(int slot, size_t seg_bytes) {
#ifdef DS41J_HAS_IBVERBS
    if (!impl_ || !impl_->use_mesh) return false;
    if ((ring_active_ && !ring_wait_idle()) || !impl_->mesh.post_scatter(slot, seg_bytes) ||
        !impl_->mesh.wait(seg_bytes)) impl_->guard.fatal("scatter failed");
    return true;
#else
    (void)slot; (void)seg_bytes;
    return false;
#endif
}

} // namespace ds41j::comm
