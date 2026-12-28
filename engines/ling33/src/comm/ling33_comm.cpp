// ============================================================================
// ling33_comm.cpp — Direct 1x / 2x DGX Spark ConnectX-7 Dual-Rail RoCEv2
//                   Transport with GPU-Direct Host-Proxy & RDMA Control Mailbox
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_comm.h"
#include "ling33_config.h"

#define LING33_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)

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

#ifdef LING33_HAS_IBVERBS
#include <infiniband/verbs.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ling33::comm {
namespace {

inline constexpr size_t kRoceSmallBytes   = 65536ULL;
inline constexpr size_t kMboxOff          = 32768ULL;
inline constexpr size_t kMboxEntry        = 256ULL;
inline constexpr size_t kMboxEntries      = 64ULL;
inline constexpr size_t kDualRailMinBytes = 16384ULL;
inline constexpr int    kJoinSeconds      = 300;

struct MboxHead { uint64_t seq, tcp; uint32_t len, sum; };
inline constexpr size_t kMboxPayload = kMboxEntry - sizeof(MboxHead);
inline constexpr size_t kExchSlots   = 16ULL;
inline constexpr size_t kExchEntry   = 4096ULL; // 16 * 4096 = 65536 == kRoceSmallBytes (slot 1)
inline constexpr size_t kExchPayload = kExchEntry - sizeof(MboxHead);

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

static inline void dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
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

static constexpr uint32_t kHelloMagic   = 0x4C333348u; // "L33H"
static constexpr int      kHelloSeconds = 5;

static bool join_timeout_us(int fd, int64_t usec) {
    timeval tv{static_cast<time_t>(usec / 1000000), static_cast<suseconds_t>(usec % 1000000)};
    return ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0 &&
           ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
}

static bool recv_exact_timed(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, 0);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        p += r; n -= static_cast<size_t>(r);
    }
    return true;
}

// Ignore stray TCP probes on the bootstrap port while honoring the total join deadline (PR #176 parity)
static int accept_worker(int listener, std::string* err) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(kJoinSeconds);
    while (true) {
        const auto rem = std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()).count();
        if (rem <= 0) {
            if (err) *err = "timed out waiting for rank 1";
            return -1;
        }
        if (!join_timeout_us(listener, rem)) { if (err) *err = "setsockopt() failed"; return -1; }
        int fd;
        do { fd = ::accept(listener, nullptr, nullptr); } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (err) *err = "timed out waiting for rank 1";
                return -1;
            }
            if (err) *err = "accept() failed";
            return -1;
        }
        const auto rem_hello = std::min<int64_t>(
            static_cast<int64_t>(kHelloSeconds) * 1000000LL,
            std::max<int64_t>(1000LL, std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()).count()));
        uint32_t magic = 0;
        if (!join_timeout_us(fd, rem_hello) || !recv_exact_timed(fd, &magic, sizeof(magic)) || magic != kHelloMagic) {
            ::close(fd);
            continue; // stray probe or scanner — keep listening until real rank 1 connects!
        }
        uint32_t ack = kHelloMagic;
        if (!send_exact(fd, &ack, sizeof(ack)) || !join_timeout_us(fd, 0)) {
            ::close(fd);
            continue;
        }
        return fd;
    }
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
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 8) != 0) {
            if (err) *err = "bind/listen failed on port " + std::to_string(port);
            ::close(lfd);
            return -1;
        }
        sock = accept_worker(lfd, err);
        ::close(lfd);
        if (sock < 0) return -1;
    } else {
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::seconds(kJoinSeconds);
        while (Clock::now() < deadline) {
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
                uint32_t magic = kHelloMagic, ack = 0;
                if (join_timeout_us(cfd, static_cast<int64_t>(kHelloSeconds) * 1000000LL) &&
                    send_exact(cfd, &magic, sizeof(magic)) &&
                    recv_exact_timed(cfd, &ack, sizeof(ack)) && ack == kHelloMagic &&
                    join_timeout_us(cfd, 0)) {
                    sock = cfd;
                    break;
                }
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

#ifdef LING33_HAS_IBVERBS
// Poll only on the slow path. Never consume a later TCP payload or time
// out a healthy peer just because it is idle or still loading.
static bool peer_closed(int fd) {
    pollfd p{fd, POLLRDHUP, 0};
    return ::poll(&p, 1, 0) > 0 && (p.revents & (POLLHUP | POLLRDHUP | POLLERR | POLLNVAL));
}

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
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                      ibv_get_device_name(ctx->device), port, i);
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

static struct ibv_qp* create_fast_rc_qp(
    struct ibv_context* ctx, struct ibv_pd* pd, struct ibv_cq* cq,
    struct ibv_td*& td_out, struct ibv_pd*& parent_pd_out, uint32_t& max_inline_out)
{
    struct ibv_td_init_attr td_attr{};
    td_out = ibv_alloc_td(ctx, &td_attr);
    if (td_out) {
        struct ibv_parent_domain_init_attr pda{};
        pda.pd = pd; pda.td = td_out;
        parent_pd_out = ibv_alloc_parent_domain(ctx, &pda);
    }
    struct ibv_pd* qp_pd = parent_pd_out ? parent_pd_out : pd;
    for (uint32_t inl : {512u, 256u}) {
        struct ibv_qp_init_attr_ex qex{};
        qex.send_cq = cq; qex.recv_cq = cq; qex.qp_type = IBV_QPT_RC;
        qex.cap.max_send_wr = 128; qex.cap.max_recv_wr = 128;
        qex.cap.max_send_sge = 1;  qex.cap.max_recv_sge = 1;
        qex.cap.max_inline_data = inl;
        qex.comp_mask = IBV_QP_INIT_ATTR_PD;
        qex.pd = qp_pd;
        struct ibv_qp* qp = ibv_create_qp_ex(ctx, &qex);
        if (qp) { max_inline_out = std::min(inl, qex.cap.max_inline_data); return qp; }
    }
    struct ibv_qp_init_attr qinit{};
    qinit.send_cq = cq; qinit.recv_cq = cq; qinit.qp_type = IBV_QPT_RC;
    qinit.cap.max_send_wr = 128; qinit.cap.max_recv_wr = 128;
    qinit.cap.max_send_sge = 1;  qinit.cap.max_recv_sge = 1;
    qinit.cap.max_inline_data = 256;
    struct ibv_qp* qp = ibv_create_qp(pd, &qinit);
    max_inline_out = std::min(256u, qinit.cap.max_inline_data);
    return qp;
}

struct Rail {
    std::string dev_name;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_td*      td  = nullptr;
    struct ibv_pd*      parent_pd = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr_send[kRoceSlots]{};
    struct ibv_mr*      mr_recv[kRoceSlots]{};
    struct ibv_mr*      mr_small_send[kSmallSlots]{};
    struct ibv_mr*      mr_small_recv[kSmallSlots]{};
    QpWireInfo local_info{}, remote_info{};
    int gid_idx = 0;
    uint32_t max_inline = 256, send_cnt = 0;
    int pending_send_cqe = 0, avail_recv_cqe = 0, posted_recvs = 0;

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
        qp = create_fast_rc_qp(ctx, pd, cq, td, parent_pd, max_inline);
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

        const uint32_t ent = static_cast<uint32_t>(std::chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(getpid()) << 11));
        local_info.qpn = qp->qp_num;
        local_info.psn = (0x333300u + static_cast<uint32_t>(rank) * 19u + (ent & 0xFFFFu)) & 0xFFFFFFu;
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
        if (!post_imm_recv_batch(32) || !post_imm_recv_batch(32)) return false;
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
        attr.qp_state = IBV_QPS_RTS; attr.timeout = 18; attr.retry_cnt = 7; attr.rnr_retry = 7;
        attr.sq_psn = local_info.psn; attr.max_rd_atomic = 1;
        return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0;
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

    bool post_write_imm(int slot, size_t off, size_t len, uint32_t imm, bool force_sig = true) {
        while (pending_send_cqe >= 6) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        ++send_cnt;
        const bool sig = force_sig || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                      | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = remote_info.raddr_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool post_write_small_at(int slot, size_t off, size_t len) {
        while (pending_send_cqe >= 6) { if (!poll_once()) return false; }
        struct ibv_sge sge{reinterpret_cast<uint64_t>(mr_small_send[slot]->addr) + off, static_cast<uint32_t>(len), mr_small_send[slot]->lkey};
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = 0x1000ULL; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        ++send_cnt;
        const bool sig = (len > max_inline) || ((send_cnt & 7u) == 0u);
        wr.send_flags = (sig ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u)
                      | ((len <= max_inline) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr = remote_info.raddr_small_recv[slot] + off;
        wr.wr.rdma.rkey = remote_info.rkey_small_recv[slot];
        if (ibv_post_send(qp, &wr, &bad) != 0) return false;
        if (sig) ++pending_send_cqe;
        return true;
    }

    bool wait_recv(int fd) {
        unsigned spins = 0;
        while (avail_recv_cqe <= 0) {
            if (!poll_once() || ((++spins & 65535u) == 0 && peer_closed(fd))) return false;
        }
        --avail_recv_cqe;
        if (posted_recvs <= 16 && !post_imm_recv_batch(16)) return false;
        return true;
    }

    void destroy() {
        send_cnt = 0; pending_send_cqe = 0; avail_recv_cqe = 0; posted_recvs = 0;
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
        if (parent_pd) { ibv_dealloc_pd(parent_pd); parent_pd = nullptr; }
        if (td) { ibv_dealloc_td(td); td = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
    }
};
#endif

} // namespace

struct DirectComm::Impl {
    int tcp_fd = -1;
    std::atomic<bool> stop_ring{false};
    std::atomic<bool> closing{false};
    std::thread ring_thread;
#ifdef LING33_HAS_IBVERBS
    Rail rails[kMaxRails]{};
#endif
};

std::vector<std::string> detect_local_roce_devs() {
    std::vector<std::string> res;
#ifdef LING33_HAS_IBVERBS
    for (const auto& d : enumerate_active_roce_devs()) res.emplace_back(d.dev_name);
#endif
    return res;
}

DirectComm::~DirectComm() { destroy(); }

void DirectComm::expect_close() {
    if (!impl_) return;
    // A posted mailbox write may still be in flight. The worker reaches
    // this point only after reading Stop. Keep both endpoints up until then.
    if (mbox_on() && (!join_timeout_us(impl_->tcp_fd, 5000000) || !tcp_barrier())) {
        std::fprintf(stderr, "[ling33_comm] rank %d could not confirm shutdown\n", rank_);
        std::_Exit(EXIT_FAILURE);
    }
    impl_->closing.store(true, std::memory_order_release);
}

bool DirectComm::init(const CommConfig& cfg, std::string* err) {
    destroy();
    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    buf_bytes_ = cfg.max_buf_bytes;
    impl_ = new Impl();

    if (world_size_ <= 1) {
        stats_.roce_active = false;
        stats_.active_rails = 0;
        return true;
    }
    if (world_size_ != 2) {
        if (err) *err = "ling33::DirectComm supports world_size 1 or 2";
        return false;
    }

    // Allocate pinned zero-copy GPU-accessible buffers
    for (int s = 0; s < kRoceSlots; ++s) {
        LING33_CUDA_CHECK(cudaHostAlloc(&h_send_[s], buf_bytes_, cudaHostAllocMapped));
        LING33_CUDA_CHECK(cudaHostAlloc(&h_recv_[s], buf_bytes_, cudaHostAllocMapped));
        LING33_CUDA_CHECK(cudaHostGetDevicePointer(&d_send_[s], h_send_[s], 0));
        LING33_CUDA_CHECK(cudaHostGetDevicePointer(&d_recv_[s], h_recv_[s], 0));
    }
    for (int s = 0; s < kSmallSlots; ++s) {
        LING33_CUDA_CHECK(cudaHostAlloc(&h_small_send_[s], kRoceSmallBytes, cudaHostAllocMapped));
        LING33_CUDA_CHECK(cudaHostAlloc(&h_small_recv_[s], kRoceSmallBytes, cudaHostAllocMapped));
        std::memset(h_small_send_[s], 0, kRoceSmallBytes);
        std::memset(h_small_recv_[s], 0, kRoceSmallBytes);
    }
    LING33_CUDA_CHECK(cudaHostAlloc(&h_ring_ctrl_, sizeof(CommRingCtrl), cudaHostAllocMapped));
    std::memset(h_ring_ctrl_, 0, sizeof(CommRingCtrl));
    {
        auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
        for (int s = 0; s < kRoceSlots; ++s) {
            ctrl->d_send_ptrs[s] = d_send_[s];
            ctrl->d_recv_ptrs[s] = d_recv_[s];
        }
    }
    LING33_CUDA_CHECK(cudaHostGetDevicePointer(&d_ring_ctrl_, h_ring_ctrl_, 0));
    LING33_CUDA_CHECK(cudaMalloc(&d_ring_bar_, 2 * sizeof(uint32_t)));
    LING33_CUDA_CHECK(cudaMemset(d_ring_bar_, 0, 2 * sizeof(uint32_t)));
    LING33_CUDA_CHECK(cudaStreamCreateWithFlags(&comm_stream_, cudaStreamNonBlocking));
    for (int s = 0; s < kRoceSlots; ++s) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        LING33_CUDA_CHECK(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming));
        LING33_CUDA_CHECK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
        ev_send_ready_[s] = e0;
        ev_recv_done_[s]  = e1;
    }

    impl_->tcp_fd = tcp_bootstrap_connect(rank_, cfg.peer_ip, cfg.tcp_port, err);
    if (impl_->tcp_fd < 0) return false;

#ifdef LING33_HAS_IBVERBS
    std::vector<std::string> req_devs = cfg.ib_devs;
    // Zero means automatic. Agree before one rank sends a card list while
    // the other is already waiting for a queue pair descriptor.
    uint32_t my_n = std::min<size_t>(req_devs.size(), kMaxRails), peer_n = 0;
    if (!exchange_small(&my_n, &peer_n, sizeof(my_n))) return false;
    if ((my_n == 0) != (peer_n == 0)) {
        if (err) *err = "Set --ib-devs on both ranks or omit it on both";
        return false;
    }
    if (req_devs.empty()) {
        // Multi-HCA peer-subnet auto-matching: exchange all active local HCAs over TCP
        // and pair matching /24 subnets (essential on 4-port mesh DGX Sparks!).
        std::vector<RoceDevInfo> mine = enumerate_active_roce_devs();
        if (mine.size() > 16) mine.resize(16);
        uint32_t my_cnt = static_cast<uint32_t>(mine.size());
        uint32_t peer_cnt = 0;
        if (rank_ == 0) {
            if (!send_exact(impl_->tcp_fd, &my_cnt, 4) || !recv_exact(impl_->tcp_fd, &peer_cnt, 4)) return false;
        } else {
            if (!recv_exact(impl_->tcp_fd, &peer_cnt, 4) || !send_exact(impl_->tcp_fd, &my_cnt, 4)) return false;
        }
        std::vector<RoceDevInfo> peer(std::min<uint32_t>(peer_cnt, 16u));
        if (rank_ == 0) {
            if (my_cnt > 0 && !send_exact(impl_->tcp_fd, mine.data(), my_cnt * sizeof(RoceDevInfo))) return false;
            if (!peer.empty() && !recv_exact(impl_->tcp_fd, peer.data(), peer.size() * sizeof(RoceDevInfo))) return false;
        } else {
            if (!peer.empty() && !recv_exact(impl_->tcp_fd, peer.data(), peer.size() * sizeof(RoceDevInfo))) return false;
            if (my_cnt > 0 && !send_exact(impl_->tcp_fd, mine.data(), my_cnt * sizeof(RoceDevInfo))) return false;
        }
        // Parse optional peer_ip /24 subnet to prioritize its rail first
        uint32_t pref_net24 = 0u;
        if (!cfg.peer_ip.empty()) {
            struct in_addr ia{};
            if (::inet_pton(AF_INET, cfg.peer_ip.c_str(), &ia) == 1) {
                pref_net24 = ntohl(ia.s_addr) & 0xFFFFFF00u;
            }
        }
        struct MatchedRail { uint32_t net24; std::string dev; };
        std::vector<MatchedRail> matched;
        for (const auto& l : mine) {
            if (l.ipv4_net24 == 0u) continue;
            for (const auto& p : peer) {
                if (p.ipv4_net24 == l.ipv4_net24 && p.ipv4_addr != l.ipv4_addr) {
                    matched.push_back({l.ipv4_net24, std::string(l.dev_name)});
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(), [pref_net24](const MatchedRail& a, const MatchedRail& b) {
            const bool pa = (pref_net24 != 0u && a.net24 == pref_net24);
            const bool pb = (pref_net24 != 0u && b.net24 == pref_net24);
            if (pa != pb) return pa;
            return a.net24 < b.net24;
        });
        for (const auto& m : matched) {
            if (req_devs.size() >= kMaxRails) break;
            req_devs.push_back(m.dev);
        }
        if (req_devs.empty()) {
            for (const auto& l : mine) {
                if (req_devs.size() >= kMaxRails) break;
                req_devs.emplace_back(l.dev_name);
            }
        }
        my_n = static_cast<uint32_t>(req_devs.size());
        if (!exchange_small(&my_n, &peer_n, sizeof(my_n))) return false;
    }
    const int n_rails = static_cast<int>(std::min<uint32_t>(my_n, peer_n));
    int active = 0;
    for (int r = 0; r < n_rails; ++r) {
        // Never leave the setup loop on just one rank. Zero QPN marks
        // a local setup failure, so the peer still gets a full descriptor.
        auto& rail = impl_->rails[r];
        const bool ready = rail.init_local(req_devs[r], h_send_, h_recv_, buf_bytes_,
                                           h_small_send_, h_small_recv_, cfg.gid_index, rank_);
        const QpWireInfo local = ready ? rail.local_info : QpWireInfo{};
        QpWireInfo rem{};
        if (!exchange_small(&local, &rem, sizeof(local))) return false;
        if (!ready || rem.qpn == 0) break;
        const uint32_t connected = rail.connect_remote(rem) ? 1u : 0u;
        uint32_t peer_connected = 0;
        if (!exchange_small(&connected, &peer_connected, sizeof(connected))) return false;
        if (!connected || !peer_connected) break;
        ++active;
    }
    num_rails_ = active;
    stats_.active_rails = active;
    stats_.roce_active = (active > 0);
    ctrl_rdma_ = (active > 0);
    stats_.ctrl_rdma = ctrl_rdma_;

    if (num_rails_ > 0) {
        ring_active_ = true;
        impl_->stop_ring.store(false, std::memory_order_relaxed);
        impl_->ring_thread = std::thread([this]() {
#if defined(__linux__)
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpus >= 4) {
                CPU_SET(static_cast<int>(ncpus - 1), &cpuset);
                ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
#endif
            auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
            uint64_t done = 0;
            while (!impl_->stop_ring.load(std::memory_order_relaxed)) {
                uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
                if (ready <= done) { cpu_relax(); continue; }
                const int slot = static_cast<int>(ctrl->gpu_slot & 3u);
                const size_t nbytes = static_cast<size_t>(ctrl->gpu_nbytes);
                dma_fence();
                bool ok = true;
                if (num_rails_ >= 2 && nbytes >= kDualRailMinBytes) {
                    const size_t half = (nbytes / 2ULL) & ~63ULL;
                    const size_t rem  = nbytes - half;
                    ok = impl_->rails[0].post_write_imm(slot, 0, half, static_cast<uint32_t>(ready), false) &&
                         impl_->rails[1].post_write_imm(slot, half, rem, static_cast<uint32_t>(ready), false) &&
                         impl_->rails[0].wait_recv(impl_->tcp_fd) &&
                         impl_->rails[1].wait_recv(impl_->tcp_fd);
                } else {
                    ok = impl_->rails[0].post_write_imm(slot, 0, nbytes, static_cast<uint32_t>(ready), false) &&
                         impl_->rails[0].wait_recv(impl_->tcp_fd);
                }
                dma_fence();
                if (!ok) {
                    // Releasing the GPU wait here would consume an incomplete receive buffer.
                    std::fprintf(stderr, "[ling33_comm] rank %d lost a ring exchange, stopping\n", rank_);
                    std::_Exit(EXIT_FAILURE);
                }
                done = ready;
                __atomic_store_n(&ctrl->cpu_done_seq, done, __ATOMIC_RELEASE);
            }
        });
    }
#endif
    return tcp_barrier();
}

void DirectComm::destroy() {
    if (impl_) {
        impl_->closing.store(true, std::memory_order_release);
        impl_->stop_ring.store(true, std::memory_order_release);
        if (impl_->ring_thread.joinable()) impl_->ring_thread.join();
#ifdef LING33_HAS_IBVERBS
        for (int r = 0; r < kMaxRails; ++r) impl_->rails[r].destroy();
#endif
        if (impl_->tcp_fd >= 0) { ::close(impl_->tcp_fd); impl_->tcp_fd = -1; }
        delete impl_;
        impl_ = nullptr;
    }
    ring_active_ = false;
    num_rails_ = 0;
    for (int s = 0; s < kRoceSlots; ++s) {
        if (h_send_[s]) { cudaFreeHost(h_send_[s]); h_send_[s] = d_send_[s] = nullptr; }
        if (h_recv_[s]) { cudaFreeHost(h_recv_[s]); h_recv_[s] = d_recv_[s] = nullptr; }
    }
    for (int s = 0; s < kSmallSlots; ++s) {
        if (h_small_send_[s]) { cudaFreeHost(h_small_send_[s]); h_small_send_[s] = nullptr; }
        if (h_small_recv_[s]) { cudaFreeHost(h_small_recv_[s]); h_small_recv_[s] = nullptr; }
    }
    if (h_ring_ctrl_) { cudaFreeHost(h_ring_ctrl_); h_ring_ctrl_ = d_ring_ctrl_ = nullptr; }
    if (d_ring_bar_)  { cudaFree(d_ring_bar_); d_ring_bar_ = nullptr; }
    for (int s = 0; s < kRoceSlots; ++s) {
        if (ev_send_ready_[s]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_send_ready_[s])); ev_send_ready_[s] = nullptr; }
        if (ev_recv_done_[s])  { cudaEventDestroy(static_cast<cudaEvent_t>(ev_recv_done_[s]));  ev_recv_done_[s]  = nullptr; }
    }
    if (comm_stream_) { cudaStreamDestroy(comm_stream_); comm_stream_ = nullptr; }
}

bool DirectComm::ring_wait_idle() {
    if (!ring_active_ || !h_ring_ctrl_) return true;
    auto* ctrl = static_cast<CommRingCtrl*>(h_ring_ctrl_);
    while (__atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE) < ring_expected_seq_) {
        if (__atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) != 0u) return false;
        cpu_relax();
    }
    return __atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) == 0u;
}

bool DirectComm::mbox_on() const { return ctrl_rdma_ && num_rails_ > 0 && world_size_ == 2; }

bool DirectComm::mbox_send(const void* buf, size_t nbytes) {
#ifdef LING33_HAS_IBVERBS
    if (!mbox_on() || nbytes > kMboxPayload) return false;
    // Ensure background ring_thread is idle before main thread posts on lockless TD QP rails[0]
    if (ring_active_ && !ring_wait_idle()) return false;
    const size_t idx = static_cast<size_t>((mbox_seq_ - 1ULL) % kMboxEntries);
    const size_t off = kMboxOff + idx * kMboxEntry;
    uint8_t* dst = static_cast<uint8_t*>(h_small_send_[0]) + off;
    MboxHead h{mbox_seq_, ctrl_tcp_, static_cast<uint32_t>(nbytes), 0u};
    if (nbytes > 0) std::memcpy(dst + sizeof(MboxHead), buf, nbytes);
    h.sum = mbox_sum(h, dst + sizeof(MboxHead));
    std::memcpy(dst, &h, sizeof(MboxHead));
    ++mbox_seq_;
    dma_fence();
    return impl_->rails[0].post_write_small_at(0, off, sizeof(MboxHead) + nbytes);
#else
    (void)buf; (void)nbytes; return false;
#endif
}

bool DirectComm::exch_rdma(const void* send_buf, void* recv_buf, size_t nbytes) {
#ifdef LING33_HAS_IBVERBS
    if (!mbox_on() || nbytes > kExchPayload) return false;
    if (ring_active_ && !ring_wait_idle()) return false;
    const uint64_t want = exch_seq_++;
    const size_t idx = static_cast<size_t>((want - 1ULL) % kExchSlots);
    const size_t off = idx * kExchEntry;
    uint8_t* dst = static_cast<uint8_t*>(h_small_send_[1]) + off;
    MboxHead sh{want, 0ULL, static_cast<uint32_t>(nbytes), 0u};
    std::memcpy(dst + sizeof(MboxHead), send_buf, nbytes);
    sh.sum = mbox_sum(sh, dst + sizeof(MboxHead));
    std::memcpy(dst, &sh, sizeof(MboxHead));
    dma_fence();
    if (!impl_->rails[0].post_write_small_at(1, off, sizeof(MboxHead) + nbytes)) return false;

    volatile uint8_t* src = static_cast<volatile uint8_t*>(h_small_recv_[1]) + off;
    uint8_t tmp[kExchPayload];
    unsigned spins = 0;
    while (true) {
        MboxHead rh{};
        std::memcpy(&rh, const_cast<const uint8_t*>(src), sizeof(MboxHead));
        if (rh.seq == want && rh.len == static_cast<uint32_t>(nbytes)) {
            dma_fence();
            std::memcpy(tmp, const_cast<const uint8_t*>(src) + sizeof(MboxHead), nbytes);
            if (mbox_sum(rh, tmp) == rh.sum) {
                std::memcpy(recv_buf, tmp, nbytes);
                return true;
            }
        }
        if (impl_->closing.load(std::memory_order_acquire) ||
            ((++spins & 65535u) == 0 && peer_closed(impl_->tcp_fd))) return false;
        cpu_relax();
    }
#else
    (void)send_buf; (void)recv_buf; (void)nbytes; return false;
#endif
}

bool DirectComm::mbox_take(void* buf, size_t nbytes) {
#ifdef LING33_HAS_IBVERBS
    if (!mbox_on() || nbytes > kMboxPayload) return false;
    const size_t idx = static_cast<size_t>((mbox_seq_ - 1ULL) % kMboxEntries);
    const size_t off = kMboxOff + idx * kMboxEntry;
    volatile uint8_t* src = static_cast<volatile uint8_t*>(h_small_recv_[0]) + off;
    const uint64_t want = mbox_seq_;
    unsigned spins = 0;
    while (true) {
        MboxHead h{};
        std::memcpy(&h, const_cast<const uint8_t*>(src), sizeof(MboxHead));
        if (h.seq == want && h.len == static_cast<uint32_t>(nbytes)) {
            dma_fence();
            uint8_t tmp[kMboxPayload];
            if (nbytes > 0) std::memcpy(tmp, const_cast<const uint8_t*>(src) + sizeof(MboxHead), nbytes);
            if (mbox_sum(h, tmp) == h.sum) {
                if (nbytes > 0) std::memcpy(buf, tmp, nbytes);
                ++mbox_seq_;
                return true;
            }
        }
        if (impl_->closing.load(std::memory_order_acquire) ||
            ((++spins & 65535u) == 0 && peer_closed(impl_->tcp_fd))) return false;
        cpu_relax();
    }
#else
    (void)buf; (void)nbytes; return false;
#endif
}

bool DirectComm::tcp_barrier() {
    if (world_size_ <= 1) return true;
    uint32_t tok = 0x5A5A3333u, rx = 0u;
    if (rank_ == 0) {
        return send_exact(impl_->tcp_fd, &tok, 4) && recv_exact(impl_->tcp_fd, &rx, 4) && rx == tok;
    } else {
        return recv_exact(impl_->tcp_fd, &rx, 4) && send_exact(impl_->tcp_fd, &tok, 4) && rx == tok;
    }
}

bool DirectComm::bcast_ctrl(void* buf, size_t nbytes) {
    if (world_size_ <= 1 || nbytes == 0) return true;
    bool ok;
    if (mbox_on() && nbytes <= kMboxPayload) {
        ok = (rank_ == 0) ? mbox_send(buf, nbytes) : mbox_take(buf, nbytes);
    } else {
        ++ctrl_tcp_;
        ok = (rank_ == 0) ? send_exact(impl_->tcp_fd, buf, nbytes) : recv_exact(impl_->tcp_fd, buf, nbytes);
    }
    if (!ok) {
        std::fprintf(stderr, "[ling33_comm] rank %d lost a control message, stopping\n", rank_);
        std::_Exit(EXIT_FAILURE);
    }
    return true;
}

bool DirectComm::bcast_from(int root, void* buf, size_t nbytes) {
    if (world_size_ <= 1 || nbytes == 0) return true;
    ++ctrl_tcp_;
    return (rank_ == root) ? send_exact(impl_->tcp_fd, buf, nbytes) : recv_exact(impl_->tcp_fd, buf, nbytes);
}

bool DirectComm::send_step(uint32_t op) { return bcast_ctrl(&op, sizeof(op)); }
bool DirectComm::recv_op(uint32_t* op)  { return bcast_ctrl(op, sizeof(*op)); }
bool DirectComm::bcast_step(void* buf, size_t nbytes) { return bcast_ctrl(buf, nbytes); }

bool DirectComm::exchange_small(const void* send_buf, void* recv_buf, size_t nbytes) {
    if (world_size_ <= 1 || nbytes == 0) return true;
    bool ok = false;
#ifdef LING33_HAS_IBVERBS
    if (mbox_on() && nbytes <= kExchPayload) {
        ok = exch_rdma(send_buf, recv_buf, nbytes);
    } else
#endif
    {
        ok = rank_ == 0
            ? send_exact(impl_->tcp_fd, send_buf, nbytes) && recv_exact(impl_->tcp_fd, recv_buf, nbytes)
            : recv_exact(impl_->tcp_fd, recv_buf, nbytes) && send_exact(impl_->tcp_fd, send_buf, nbytes);
    }
    if (!ok) {
        std::fprintf(stderr, "[ling33_comm] rank %d lost a peer exchange, stopping\n", rank_);
        std::_Exit(EXIT_FAILURE);
    }
    return true;
}

} // namespace ling33::comm
