#pragma once
// Test-only stand-in for libibverbs: queue pairs between threads of ONE process, used by test_comm_mesh.
// Each queue pair has its own delivery thread with random delays, so messages to different ranks arrive in any order
// (as on a real switch), while one queue pair stays in order. Bounds, keys and pairing are checked like a NIC would.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

enum ibv_mtu { IBV_MTU_256 = 1, IBV_MTU_512, IBV_MTU_1024, IBV_MTU_2048, IBV_MTU_4096 };
enum ibv_port_state { IBV_PORT_NOP, IBV_PORT_DOWN, IBV_PORT_INIT, IBV_PORT_ARMED, IBV_PORT_ACTIVE };
enum ibv_qp_type { IBV_QPT_RC = 2 };
enum ibv_qp_state { IBV_QPS_RESET, IBV_QPS_INIT, IBV_QPS_RTR, IBV_QPS_RTS };
enum ibv_wc_status { IBV_WC_SUCCESS = 0, IBV_WC_LOC_PROT_ERR = 4, IBV_WC_REM_ACCESS_ERR = 10, IBV_WC_RNR_RETRY_EXC_ERR = 13 };
enum ibv_wr_opcode { IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM };
enum { IBV_SEND_SIGNALED = 2, IBV_SEND_INLINE = 8 };
enum { IBV_ACCESS_LOCAL_WRITE = 1, IBV_ACCESS_REMOTE_WRITE = 2, IBV_ACCESS_REMOTE_READ = 4 };
enum {
    IBV_QP_STATE = 1 << 0, IBV_QP_ACCESS_FLAGS = 1 << 3, IBV_QP_PKEY_INDEX = 1 << 4, IBV_QP_PORT = 1 << 5, IBV_QP_AV = 1 << 7,
    IBV_QP_PATH_MTU = 1 << 8, IBV_QP_TIMEOUT = 1 << 9, IBV_QP_RETRY_CNT = 1 << 10, IBV_QP_RNR_RETRY = 1 << 11,
    IBV_QP_RQ_PSN = 1 << 12, IBV_QP_MAX_QP_RD_ATOMIC = 1 << 13, IBV_QP_MIN_RNR_TIMER = 1 << 15, IBV_QP_SQ_PSN = 1 << 16,
    IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 17, IBV_QP_DEST_QPN = 1 << 20
};

union ibv_gid { uint8_t raw[16]; };
struct ibv_device { char name[32]; };
struct ibv_context { ibv_device* device; };
struct ibv_pd { ibv_context* context; };
struct ibv_port_attr { ibv_port_state state; ibv_mtu max_mtu, active_mtu; int gid_tbl_len; uint16_t lid; };
struct ibv_mr { void* addr; size_t length; uint32_t lkey, rkey; };
struct ibv_wc { uint64_t wr_id; ibv_wc_status status; uint32_t imm_data; };
struct ibv_cq { std::mutex mu; std::deque<ibv_wc> q; };
struct ibv_sge { uint64_t addr; uint32_t length, lkey; };
struct ibv_send_wr {
    uint64_t wr_id; ibv_send_wr* next; ibv_sge* sg_list; int num_sge; ibv_wr_opcode opcode; unsigned send_flags; uint32_t imm_data;
    union { struct { uint64_t remote_addr; uint32_t rkey; } rdma; } wr;
};
struct ibv_recv_wr { uint64_t wr_id; ibv_recv_wr* next; ibv_sge* sg_list; int num_sge; };
struct ibv_global_route { ibv_gid dgid; uint32_t flow_label; uint8_t sgid_index, hop_limit, traffic_class; };
struct ibv_ah_attr { ibv_global_route grh; uint8_t is_global, port_num; };
struct ibv_qp_attr {
    ibv_qp_state qp_state; ibv_mtu path_mtu; uint32_t rq_psn, sq_psn, dest_qp_num; int qp_access_flags; ibv_ah_attr ah_attr;
    uint16_t pkey_index; uint8_t max_rd_atomic, max_dest_rd_atomic, min_rnr_timer, port_num, timeout, retry_cnt, rnr_retry;
};
struct ibv_qp_cap { uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data; };
struct ibv_qp_init_attr { ibv_cq *send_cq, *recv_cq; ibv_qp_cap cap; ibv_qp_type qp_type; };

struct ibv_qp {
    uint32_t qp_num = 0, dest = 0;
    ibv_cq *scq = nullptr, *rcq = nullptr;
    ibv_qp_cap cap{};
    std::mutex mu;
    std::condition_variable cv;
    struct Msg { ibv_send_wr wr; ibv_sge sge; std::vector<uint8_t> inl; };
    std::deque<Msg> sq;
    std::deque<uint64_t> rq;
    uint32_t outstanding = 0;
    bool stop = false;
    std::thread nic;
};

namespace mock_verbs {
inline std::mutex g_mu;
inline std::map<uint32_t, ibv_mr*> g_mr;
inline std::map<uint32_t, ibv_qp*> g_qp;
inline uint32_t g_next = 100;
inline ibv_device g_dev[2] = {{"mock0"}, {"mock1"}};
inline int max_delay_us() { static const int v = [] { const char* e = std::getenv("MOCK_DELAY_US"); return e ? std::atoi(e) : 0; }(); return v; }

inline void complete(ibv_cq* cq, uint64_t id, ibv_wc_status st, uint32_t imm) {
    std::lock_guard<std::mutex> lk(cq->mu);
    cq->q.push_back(ibv_wc{id, st, imm});
}
inline bool covers(uint32_t key, uint64_t addr, size_t len) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_mr.find(key);
    if (it == g_mr.end()) return false;
    const auto base = reinterpret_cast<uint64_t>(it->second->addr);
    return addr >= base && addr + len <= base + it->second->length;
}
inline void nic_loop(ibv_qp* qp) {
    uint32_t rng = qp->qp_num * 2654435761u;
    for (;;) {
        ibv_qp::Msg m;
        {
            std::unique_lock<std::mutex> lk(qp->mu);
            qp->cv.wait(lk, [&] { return qp->stop || !qp->sq.empty(); });
            if (qp->sq.empty()) return;
            m = std::move(qp->sq.front());
            qp->sq.pop_front();
        }
        if (max_delay_us() > 0) {
            rng = rng * 1664525u + 1013904223u;
            std::this_thread::sleep_for(std::chrono::microseconds((rng >> 8) % static_cast<uint32_t>(max_delay_us())));
        }
        const size_t len = (m.wr.num_sge > 0) ? m.sge.length : 0;
        ibv_wc_status st = IBV_WC_SUCCESS;
        if (len > 0 && !covers(m.wr.wr.rdma.rkey, m.wr.wr.rdma.remote_addr, len)) st = IBV_WC_REM_ACCESS_ERR;
        ibv_qp* peer = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            auto it = g_qp.find(qp->dest);
            if (it != g_qp.end()) peer = it->second;
        }
        if (peer == nullptr || peer->dest != qp->qp_num) st = IBV_WC_REM_ACCESS_ERR;
        uint64_t rid = 0;
        if (st == IBV_WC_SUCCESS) {
            const void* src = m.inl.empty() ? reinterpret_cast<const void*>(m.sge.addr) : m.inl.data();
            if (len > 0) std::memcpy(reinterpret_cast<void*>(m.wr.wr.rdma.remote_addr), src, len);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            bool have = false;
            for (int i = 0; i < 20000 && !have; ++i) {
                {
                    std::lock_guard<std::mutex> lk(peer->mu);
                    if (!peer->rq.empty()) { rid = peer->rq.front(); peer->rq.pop_front(); have = true; }
                }
                if (!have) std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            if (!have) st = IBV_WC_RNR_RETRY_EXC_ERR;
        }
        if (st == IBV_WC_SUCCESS) complete(peer->rcq, rid, IBV_WC_SUCCESS, m.wr.imm_data);
        { std::lock_guard<std::mutex> lk(qp->mu); --qp->outstanding; }
        complete(qp->scq, m.wr.wr_id, st, 0);
    }
}
} // namespace mock_verbs

inline ibv_device** ibv_get_device_list(int* n) {
    auto** l = new ibv_device*[3]{&mock_verbs::g_dev[0], &mock_verbs::g_dev[1], nullptr};
    if (n) *n = 2;
    return l;
}
inline void ibv_free_device_list(ibv_device** l) { delete[] l; }
inline const char* ibv_get_device_name(ibv_device* d) { return d->name; }
inline ibv_context* ibv_open_device(ibv_device* d) { return new ibv_context{d}; }
inline int ibv_close_device(ibv_context* c) { delete c; return 0; }
inline int ibv_query_port(ibv_context*, int, ibv_port_attr* a) { *a = {IBV_PORT_ACTIVE, IBV_MTU_4096, IBV_MTU_1024, 4, 0}; return 0; }
inline int ibv_query_gid(ibv_context*, int, int i, ibv_gid* g) { std::memset(g, 0, sizeof(*g)); g->raw[15] = static_cast<uint8_t>(i + 1); return 0; }
inline ibv_pd* ibv_alloc_pd(ibv_context* c) { return new ibv_pd{c}; }
inline int ibv_dealloc_pd(ibv_pd* p) { delete p; return 0; }
inline ibv_cq* ibv_create_cq(ibv_context*, int, void*, void*, int) { return new ibv_cq; }
inline int ibv_destroy_cq(ibv_cq* c) { delete c; return 0; }
inline ibv_mr* ibv_reg_mr(ibv_pd*, void* a, size_t n, int) {
    std::lock_guard<std::mutex> lk(mock_verbs::g_mu);
    const uint32_t k = mock_verbs::g_next++;
    return mock_verbs::g_mr[k] = new ibv_mr{a, n, k, k};
}
inline int ibv_dereg_mr(ibv_mr* m) {
    std::lock_guard<std::mutex> lk(mock_verbs::g_mu);
    mock_verbs::g_mr.erase(m->rkey);
    delete m;
    return 0;
}
inline ibv_qp* ibv_create_qp(ibv_pd*, ibv_qp_init_attr* a) {
    auto* q = new ibv_qp;
    q->scq = a->send_cq; q->rcq = a->recv_cq; q->cap = a->cap;
    std::lock_guard<std::mutex> lk(mock_verbs::g_mu);
    q->qp_num = mock_verbs::g_next++;
    mock_verbs::g_qp[q->qp_num] = q;
    return q;
}
inline int ibv_modify_qp(ibv_qp* q, ibv_qp_attr* a, int mask) {
    if (mask & IBV_QP_DEST_QPN) q->dest = a->dest_qp_num;
    if (a->qp_state == IBV_QPS_RTS) q->nic = std::thread(mock_verbs::nic_loop, q);
    return 0;
}
inline int ibv_destroy_qp(ibv_qp* q) {
    { std::lock_guard<std::mutex> lk(q->mu); q->stop = true; }
    q->cv.notify_all();
    if (q->nic.joinable()) q->nic.join();
    std::lock_guard<std::mutex> lk(mock_verbs::g_mu);
    mock_verbs::g_qp.erase(q->qp_num);   // the object is leaked on purpose: a peer may still be delivering to it
    return 0;
}
inline int ibv_post_send(ibv_qp* q, ibv_send_wr* w, ibv_send_wr** bad) {
    ibv_qp::Msg m;
    m.wr = *w;
    if (w->num_sge > 0) {
        m.sge = w->sg_list[0];
        if (w->send_flags & IBV_SEND_INLINE) {
            const auto* s = reinterpret_cast<const uint8_t*>(m.sge.addr);
            m.inl.assign(s, s + m.sge.length);
        } else if (!mock_verbs::covers(m.sge.lkey, m.sge.addr, m.sge.length)) {
            *bad = w; errno = EINVAL; return EINVAL;
        }
    }
    {
        std::lock_guard<std::mutex> lk(q->mu);
        if (q->outstanding >= q->cap.max_send_wr) { *bad = w; errno = ENOMEM; return ENOMEM; }
        ++q->outstanding;
        q->sq.push_back(std::move(m));
    }
    q->cv.notify_one();
    return 0;
}
inline int ibv_post_recv(ibv_qp* q, ibv_recv_wr* w, ibv_recv_wr** bad) {
    std::lock_guard<std::mutex> lk(q->mu);
    for (; w; w = w->next) {
        if (q->rq.size() >= q->cap.max_recv_wr) { *bad = w; errno = ENOMEM; return ENOMEM; }
        q->rq.push_back(w->wr_id);
    }
    return 0;
}
inline int ibv_poll_cq(ibv_cq* c, int n, ibv_wc* wc) {
    std::lock_guard<std::mutex> lk(c->mu);
    int i = 0;
    for (; i < n && !c->q.empty(); ++i) { wc[i] = c->q.front(); c->q.pop_front(); }
    return i;
}
