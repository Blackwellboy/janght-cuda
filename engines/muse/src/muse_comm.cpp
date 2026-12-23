// ============================================================================
// muse_comm.cpp — Direct 1x / 2x DGX Spark ConnectX-7 400GbE RoCEv2 Transport
//                 with GPU-Initiated Ring Proxy & RDMA Control Mailbox
// ============================================================================

#define MUSE_WITH_CUDA 1
#include "muse_comm.h"
#include "muse_config.h"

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

#ifdef MUSE_HAS_IBVERBS
#include <infiniband/verbs.h>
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

namespace muse::comm {

namespace {

inline constexpr int    kMaxRails         = 2;
inline constexpr size_t kRoceSmallBytes   = 65536ULL;
inline constexpr size_t kMboxOff          = 32768ULL;
inline constexpr size_t kMboxEntry        = 256ULL;
inline constexpr size_t kMboxEntries      = 64ULL;
inline constexpr size_t kDualRailMinBytes = 16384ULL;

struct MboxHead { uint64_t seq, tcp; uint32_t len, sum; };
inline constexpr size_t kMboxPayload = kMboxEntry - sizeof(MboxHead);

static uint32_t mbox_sum(const MboxHead& m, const uint8_t* p) {
    uint64_t v = 1469598103934665603ULL ^ m.seq; v *= 1099511628211ULL;
    v ^= m.tcp; v *= 1099511628211ULL;
    v ^= m.len; v *= 1099511628211ULL;
    for (uint32_t i = 0; i < m.len; ++i) { v ^= p[i]; v *= 1099511628211ULL; }
    return static_cast<uint32_t>(v ^ (v >> 32));
}

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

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

static bool recv_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    const auto t0 = std::chrono::steady_clock::now();
    bool spun = false;
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, spun ? 0 : MSG_DONTWAIT);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (!spun && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(60)) spun = true;
                else cpu_relax();
                continue;
            }
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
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
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) {
            if (err) *err = "bind/listen failed on port " + std::to_string(port);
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

#ifdef MUSE_HAS_IBVERBS
struct QpWireInfo {
    uint32_t qpn, psn;
    uint16_t lid, mtu_code;
    uint32_t rkey_recv[kRoceSlots];
    uint64_t raddr_recv[kRoceSlots];
    uint32_t rkey_small_recv[kSmallSlots];
    uint64_t raddr_small_recv[kSmallSlots];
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
        } else std::fclose(f);
    }
    std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", ib_name);
    if (DIR* d = ::opendir(path)) {
        std::string res;
        while (auto* ent = ::readdir(d)) { if (ent->d_name[0] != '.') { res = ent->d_name; break; } }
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
    for (auto* p = ifa; p != nullptr; p = p->ifa_next) {
        if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET || ndev != p->ifa_name) continue;
        best = ntohl(reinterpret_cast<struct sockaddr_in*>(p->ifa_addr)->sin_addr.s_addr);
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
            uint32_t ip = ipv4_for_netdev(netdev_for_ib_dev(name));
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
    int best_v2_ipv4 = -1, best_v2_any = -1;
    for (int i = 0; i < pattr.gid_tbl_len && i < 64; ++i) {
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, port, i, &gid) != 0) continue;
        bool zero = true;
        for (int b = 0; b < 16; ++b) if (gid.raw[b] != 0) zero = false;
        if (zero) continue;
        char path[256];
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", ibv_get_device_name(ctx->device), port, i);
        bool is_v2 = false;
        if (FILE* f = std::fopen(path, "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), f)) is_v2 = (std::strstr(line, "v2") != nullptr);
            std::fclose(f);
        }
        bool is_ipv4 = (gid.raw[10] == 0xFF && gid.raw[11] == 0xFF);
        for (int b = 0; b < 10; ++b) if (gid.raw[b] != 0) is_ipv4 = false;
        if (is_v2 && is_ipv4) { best_v2_ipv4 = i; break; }
        if (is_v2 && best_v2_any < 0) best_v2_any = i;
    }
    return (best_v2_ipv4 >= 0) ? best_v2_ipv4 : ((best_v2_any >= 0) ? best_v2_any : 3);
}

struct Rail {
    std::string dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kRoceSlots]{};
    struct ibv_mr*      mr_recv[kRoceSlots]{};
    struct ibv_mr*      mr_small_send[kSmallSlots]{};
    struct ibv_mr*      mr_small_recv[kSmallSlots]{};
    QpWireInfo local_info{}, remote_info{};
    int gid_idx = 0, pending_send_cqe = 0, avail_recv_cqe = 0, posted_recvs = 0;

    bool init_local(const std::string& name, void* h_send[kRoceSlots], void* h_recv[kRoceSlots], size_t buf_bytes,
                    void* h_small_send[kSmallSlots], void* h_small_recv[kSmallSlots], int req_gid, int rank) {
        dev_name = name;
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < ndevs; ++i) if (name == ibv_get_device_name(list[i])) { found = list[i]; break; }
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
        qinit.send_cq = cq; qinit.recv_cq = cq; qinit.qp_type = IBV_QPT_RC;
        qinit.cap.max_send_wr = 128; qinit.cap.max_recv_wr = 128;
        qinit.cap.max_send_sge = 1;  qinit.cap.max_recv_sge = 1;
        qinit.cap.max_inline_data = 256;
        qp = ibv_create_qp(pd, &qinit);
        if (!qp) return false;

        int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (int s = 0; s < kRoceSlots; ++s) {
            mr_send[s] = ibv_reg_mr(pd, h_send[s], buf_bytes, acc);
            mr_recv[s] = ibv_reg_mr(pd, h_recv[s], buf_bytes, acc);
            if (!mr_send[s] || !mr_recv[s]) return false;
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            mr_small_send[s] = ibv_reg_mr(pd, h_small_send[s], kRoceSmallBytes, acc);
            mr_small_recv[s] = ibv_reg_mr(pd, h_small_recv[s], kRoceSmallBytes, acc);
            if (!mr_small_send[s] || !mr_small_recv[s]) return false;
        }

        gid_idx = select_rocev2_gid(ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return false;

        local_info.qpn = qp->qp_num;
        local_info.psn = 0x202600u + static_cast<uint32_t>(rank) * 19u;
        local_info.lid = pattr.lid;
        local_info.mtu_code = static_cast<uint16_t>(pattr.active_mtu);
        for (int s = 0; s < kRoceSlots; ++s) {
            local_info.rkey_recv[s]  = mr_recv[s]->rkey;
            local_info.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            local_info.rkey_small_recv[s]  = mr_small_recv[s]->rkey;
            local_info.raddr_small_recv[s] = reinterpret_cast<uint64_t>(h_small_recv[s]);
        }
        std::memcpy(local_info.gid, gid.raw, 16);
        return true;
    }

    bool connect_remote(const QpWireInfo& rem) {
        remote_info = rem;
        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<uint16_t>(local_info.mtu_code, rem.mtu_code));
        attr.dest_qp_num = rem.qpn; attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1; attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1; attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS; attr.timeout = 14; attr.retry_cnt = 7; attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn; attr.max_rd_atomic = 1;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) return false;
        return post_imm_recv_batch(32);
    }

    bool post_imm_recv_batch(int count) {
        struct ibv_recv_wr wrs[32], *bad = nullptr;
        const int n = std::min(count, 32);
        for (int i = 0; i < n; ++i) {
            std::memset(&wrs[i], 0, sizeof(wrs[i]));
            wrs[i].wr_id = 0x2000ULL;
            wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) return false;
        posted_recvs += n;
        return true;
    }

    bool poll_once() {
        struct ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) return false;
            if (wc[i].wr_id == 0x1000ULL) { if (pending_send_cqe > 0) --pending_send_cqe; }
            else if (wc[i].wr_id == 0x2000ULL) { ++avail_recv_cqe; --posted_recvs; }
        }
        return true;
    }

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm) {
        while (pending_send_cqe >= 3) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | ((len <= 256) ? IBV_SEND_INLINE : 0);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool post_write_imm_small(int slot, size_t len, uint32_t imm) {
        while (pending_send_cqe >= 3) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr), static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | ((len <= 256) ? IBV_SEND_INLINE : 0);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot];
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool post_write_small_at(int slot, size_t off, size_t len) {
        while (pending_send_cqe >= 3) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_SIGNALED | ((len <= 256) ? IBV_SEND_INLINE : 0);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        ++pending_send_cqe;
        return true;
    }

    bool wait_recv() {
        while (avail_recv_cqe <= 0 || pending_send_cqe > 0) { if (!poll_once()) return false; }
        --avail_recv_cqe;
        if (posted_recvs <= 16 && !post_imm_recv_batch(16)) return false;
        return true;
    }

    void destroy() {
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (int s = 0; s < kRoceSlots; ++s) {
            if (mr_send[s]) { ibv_dereg_mr(mr_send[s]); mr_send[s] = nullptr; }
            if (mr_recv[s]) { ibv_dereg_mr(mr_recv[s]); mr_recv[s] = nullptr; }
        }
        for (int s = 0; s < kSmallSlots; ++s) {
            if (mr_small_send[s]) { ibv_dereg_mr(mr_small_send[s]); mr_small_send[s] = nullptr; }
            if (mr_small_recv[s]) { ibv_dereg_mr(mr_small_recv[s]); mr_small_recv[s] = nullptr; }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};
#endif

} // namespace

struct DirectComm::Impl {
    int tcp_fd = -1;
    uint32_t seq = 1;
#ifdef MUSE_HAS_IBVERBS
    Rail rails[kMaxRails];
    std::atomic<bool> proxy_stop{false};
    std::thread       proxy_th;

    bool raw_post(int num_rails, int slot, size_t nbytes) {
        const uint32_t s = seq++;
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            const size_t half = (nbytes / 2) & ~63ULL;
            return rails[0].post_write_imm(slot, 0, half, s) &&
                   rails[1].post_write_imm(slot, half, nbytes - half, s);
        }
        return rails[0].post_write_imm(slot, 0, nbytes, s);
    }

    bool raw_wait(int num_rails, size_t nbytes) {
        if (num_rails == 2 && nbytes >= kDualRailMinBytes) {
            while (rails[0].avail_recv_cqe <= 0 || rails[1].avail_recv_cqe <= 0 ||
                   rails[0].pending_send_cqe > 0 || rails[1].pending_send_cqe > 0) {
                if ((rails[0].avail_recv_cqe <= 0 || rails[0].pending_send_cqe > 0) && !rails[0].poll_once()) return false;
                if ((rails[1].avail_recv_cqe <= 0 || rails[1].pending_send_cqe > 0) && !rails[1].poll_once()) return false;
            }
            --rails[0].avail_recv_cqe; --rails[1].avail_recv_cqe;
            if (rails[0].posted_recvs <= 16 && !rails[0].post_imm_recv_batch(16)) return false;
            if (rails[1].posted_recvs <= 16 && !rails[1].post_imm_recv_batch(16)) return false;
            return true;
        }
        return rails[0].wait_recv();
    }
#endif
};

std::vector<std::string> detect_local_roce_devs() {
    std::vector<std::string> out;
#ifdef MUSE_HAS_IBVERBS
    for (const auto& info : enumerate_active_roce_devs()) out.emplace_back(info.dev_name);
#endif
    return out;
}

DirectComm::~DirectComm() { destroy(); }

bool DirectComm::init(const CommConfig& cfg, std::string* err) {
    destroy();
    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    if (world_size_ <= 1) { world_size_ = 1; rank_ = 0; return true; }

    buf_bytes_ = std::max<size_t>(cfg.max_buf_bytes, 4ULL << 20);
    const size_t total_slab = buf_bytes_ * static_cast<size_t>(kRoceSlots);
    void *hs = nullptr, *hr = nullptr, *ds = nullptr, *dr = nullptr;
    if (cudaHostAlloc(&hs, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&hr, total_slab, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&ds, hs, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&dr, hr, 0) != cudaSuccess ||
        cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0) != cudaSuccess) {
        if (err) *err = "cudaHostAlloc RoCE staging failed";
        destroy();
        return false;
    }
    std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
    for (int s = 0; s < kRoceSlots; ++s) {
        size_t off = static_cast<size_t>(s) * buf_bytes_;
        h_send_[s] = static_cast<uint8_t*>(hs) + off;
        h_recv_[s] = static_cast<uint8_t*>(hr) + off;
        d_send_[s] = static_cast<uint8_t*>(ds) + off;
        d_recv_[s] = static_cast<uint8_t*>(dr) + off;
    }
    for (int s = 0; s < kSmallSlots; ++s) {
        if (cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&h_small_recv_[s], kRoceSmallBytes, cudaHostAllocMapped) != cudaSuccess) {
            if (err) *err = "cudaHostAlloc small staging failed";
            destroy();
            return false;
        }
        std::memset(h_small_send_[s], 0, kRoceSmallBytes);
        std::memset(h_small_recv_[s], 0, kRoceSmallBytes);
    }

    impl_ = new Impl();
    impl_->tcp_fd = tcp_bootstrap_connect(rank_, cfg.peer_ip, cfg.tcp_port, err);
    if (impl_->tcp_fd < 0) { destroy(); return false; }

#ifdef MUSE_HAS_IBVERBS
    std::vector<std::string> devs = cfg.ib_devs;
    if (devs.empty()) {
        struct RoceWireList { uint32_t count; RoceDevInfo items[16]; };
        auto loc = enumerate_active_roce_devs();
        RoceWireList lw{}, rw{};
        lw.count = static_cast<uint32_t>(std::min<size_t>(loc.size(), 16));
        for (uint32_t i = 0; i < lw.count; ++i) lw.items[i] = loc[i];
        if (!exchange_small(&lw, &rw, sizeof(RoceWireList))) { destroy(); return false; }
        for (uint32_t i = 0; i < lw.count; ++i) {
            if (lw.items[i].ipv4_net24 == 0) continue;
            for (uint32_t j = 0; j < rw.count && j < 16; ++j) {
                if (rw.items[j].ipv4_net24 == lw.items[i].ipv4_net24 && rw.items[j].ipv4_addr != lw.items[i].ipv4_addr) {
                    devs.emplace_back(lw.items[i].dev_name);
                    break;
                }
            }
        }
        if (devs.empty()) for (const auto& x : loc) devs.emplace_back(x.dev_name);
    }
    if (static_cast<int>(devs.size()) > kMaxRails) devs.resize(kMaxRails);

    uint32_t ln = static_cast<uint32_t>(devs.size()), rn = 0;
    if (!exchange_small(&ln, &rn, 4)) { destroy(); return false; }
    int n_try = static_cast<int>(std::min(ln, rn));
    int active = 0;
    for (int r = 0; r < n_try; ++r) {
        if (!impl_->rails[active].init_local(devs[r], h_send_, h_recv_, buf_bytes_, h_small_send_, h_small_recv_, cfg.gid_index, rank_)) {
            impl_->rails[active].destroy(); continue;
        }
        QpWireInfo rem{};
        if (!exchange_small(&impl_->rails[active].local_info, &rem, sizeof(QpWireInfo)) ||
            !impl_->rails[active].connect_remote(rem)) {
            if (err) *err = "RoCE QP connect failed on " + devs[r];
            destroy(); return false;
        }
        ++active;
    }
    int peer_active = 0;
    if (!exchange_small(&active, &peer_active, sizeof(int))) { destroy(); return false; }
    num_rails_ = std::min(active, peer_active);
    stats_.active_rails = num_rails_;
    stats_.roce_active = (num_rails_ > 0);
    if (!tcp_barrier()) { destroy(); return false; }

    if (num_rails_ > 0) {
        const char* e = std::getenv("MUSE_CTRL_RDMA");
        uint32_t mine = (e == nullptr || std::atoi(e) != 0) ? 1u : 0u, theirs = 0u;
        if (!exchange_small(&mine, &theirs, 4)) { destroy(); return false; }
        ctrl_rdma_ = (mine && theirs);
        stats_.ctrl_rdma = ctrl_rdma_;

        // Start pinned host-proxy RoCE ring thread
        impl_->proxy_stop.store(false, std::memory_order_relaxed);
        ring_expected_seq_ = 0;
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        const int nr = num_rails_;
        impl_->proxy_th = std::thread([this, ctrl, nr]() {
            uint64_t cur_seq = 0;
            uint32_t idle = 0;
            while (!impl_->proxy_stop.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready > cur_seq) {
                    const uint32_t slot = ctrl->gpu_slot;
                    const uint32_t nb   = ctrl->gpu_nbytes;
                    bool ok = impl_->raw_post(nr, static_cast<int>(slot), nb) && impl_->raw_wait(nr, nb);
#if defined(__aarch64__)
                    asm volatile("dsb sy" ::: "memory");
#endif
                    if (!ok) { __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE); break; }
                    cur_seq = ready;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                    idle = 0;
                } else {
                    if (++idle > 50000u) ::usleep(50);
                    else cpu_relax();
                }
            }
        });
        ring_active_ = true;
    }
#endif
    std::printf("[muse_comm] Rank %d/2 RoCEv2 READY (%d rails, ring=%d, ctrl_rdma=%d, %zu MiB x %d)\n",
                rank_, num_rails_, (int)ring_active_, (int)ctrl_rdma_, buf_bytes_ >> 20, kRoceSlots);
    std::fflush(stdout);
    return true;
}

void DirectComm::expect_close() {}

void DirectComm::destroy() {
    if (impl_) {
#ifdef MUSE_HAS_IBVERBS
        impl_->proxy_stop.store(true, std::memory_order_release);
        if (impl_->proxy_th.joinable()) impl_->proxy_th.join();
        ring_active_ = false;
        for (int r = 0; r < kMaxRails; ++r) impl_->rails[r].destroy();
#endif
        if (impl_->tcp_fd >= 0) { ::close(impl_->tcp_fd); impl_->tcp_fd = -1; }
        delete impl_;
        impl_ = nullptr;
    }
    if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = nullptr; d_ring_ctrl_ = nullptr; }
    if (h_send_[0]) cudaFreeHost(h_send_[0]);
    if (h_recv_[0]) cudaFreeHost(h_recv_[0]);
    for (int s = 0; s < kRoceSlots; ++s) h_send_[s] = h_recv_[s] = d_send_[s] = d_recv_[s] = nullptr;
    for (int s = 0; s < kSmallSlots; ++s) {
        if (h_small_send_[s]) { cudaFreeHost(h_small_send_[s]); h_small_send_[s] = nullptr; }
        if (h_small_recv_[s]) { cudaFreeHost(h_small_recv_[s]); h_small_recv_[s] = nullptr; }
    }
    num_rails_ = 0;
    world_size_ = 1;
}

bool DirectComm::ring_wait_idle() {
    if (!ring_active_ || !h_ring_ctrl_) return true;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    const uint64_t target = ring_expected_seq_;
    while (__atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE) < target) {
        if (__atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) != 0u) return false;
        cpu_relax();
    }
    return true;
}

bool DirectComm::exchange_small(const void* send_buf, void* recv_buf, size_t nbytes) {
    if (world_size_ <= 1) { if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, nbytes); return true; }
#ifdef MUSE_HAS_IBVERBS
    if (num_rails_ > 0 && nbytes > 0 && nbytes <= kMboxOff) {
        if (ring_active_ && !ring_wait_idle()) return false;
        const int ss = small_slot_; small_slot_ ^= 1;
        std::memcpy(h_small_send_[ss], send_buf, nbytes);
        if (!impl_->rails[0].post_write_imm_small(ss, nbytes, impl_->seq++) || !impl_->rails[0].wait_recv()) return false;
        std::memcpy(recv_buf, h_small_recv_[ss], nbytes);
        return true;
    }
#endif
    return (rank_ == 0)
        ? (send_exact(impl_->tcp_fd, send_buf, nbytes) && recv_exact(impl_->tcp_fd, recv_buf, nbytes))
        : (recv_exact(impl_->tcp_fd, recv_buf, nbytes) && send_exact(impl_->tcp_fd, send_buf, nbytes));
}

bool DirectComm::tcp_barrier() {
    if (world_size_ <= 1) return true;
    uint32_t s = 0x5A5A2026u, r = 0;
    bool ok = (rank_ == 0)
        ? (send_exact(impl_->tcp_fd, &s, 4) && recv_exact(impl_->tcp_fd, &r, 4))
        : (recv_exact(impl_->tcp_fd, &r, 4) && send_exact(impl_->tcp_fd, &s, 4));
    return ok && r == s;
}

bool DirectComm::mbox_on() const {
#ifdef MUSE_HAS_IBVERBS
    return ctrl_rdma_ && impl_ && num_rails_ > 0;
#else
    return false;
#endif
}

bool DirectComm::mbox_send(const void* buf, size_t nbytes) {
#ifdef MUSE_HAS_IBVERBS
    if (ring_active_ && !ring_wait_idle()) return false;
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
    for (size_t i = 0; i < kMboxEntry; i += 8) {
        uint64_t v = __atomic_load_n(reinterpret_cast<const uint64_t*>(p + i), __ATOMIC_RELAXED);
        std::memcpy(e + i, &v, 8);
    }
    MboxHead m; std::memcpy(&m, e, sizeof(m));
    if (m.len != nbytes || m.len > kMboxPayload || m.sum != mbox_sum(m, e + sizeof(m)) || m.tcp != ctrl_tcp_) return false;
    std::memcpy(buf, e + sizeof(m), nbytes);
    ++mbox_seq_;
    return true;
}

bool DirectComm::bcast_ctrl(void* buf, size_t nbytes) {
    if (world_size_ <= 1) return true;
    ++ctrl_tcp_;
    if (mbox_on()) {
        if (rank_ == 0) {
            uint64_t w = mbox_seq_;
            return send_exact(impl_->tcp_fd, &w, 8) && send_exact(impl_->tcp_fd, buf, nbytes);
        }
        uint64_t w = 0;
        if (wm_pending_) { w = wm_; wm_pending_ = false; }
        else if (!recv_exact(impl_->tcp_fd, &w, 8)) return false;
        if (w != mbox_seq_) return false;
        return recv_exact(impl_->tcp_fd, buf, nbytes);
    }
    return (rank_ == 0) ? send_exact(impl_->tcp_fd, buf, nbytes) : recv_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::send_step(uint32_t op) { return mbox_on() ? mbox_send(&op, 4) : bcast_ctrl(&op, 4); }

bool DirectComm::recv_op(uint32_t* op) {
    if (!mbox_on()) return bcast_ctrl(op, 4);
    const auto t0 = std::chrono::steady_clock::now();
    bool idle = false;
    for (unsigned n = 0;; ++n) {
        if (wm_pending_ && mbox_seq_ >= wm_) return bcast_ctrl(op, 4);
        if (mbox_take(op, 4)) return true;
        if (!wm_pending_ && (idle || (n & 15u) == 0u)) {
            struct pollfd pf{impl_->tcp_fd, POLLIN, 0};
            if (::poll(&pf, 1, idle ? 1 : 0) > 0) {
                if (!recv_exact(impl_->tcp_fd, &wm_, 8)) return false;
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
    for (;;) {
        if (mbox_take(buf, nbytes)) return true;
        cpu_relax();
    }
}

} // namespace muse::comm
