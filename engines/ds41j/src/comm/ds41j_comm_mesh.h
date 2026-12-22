#pragma once
// ============================================================================
// ds41j_comm_mesh.h — full-mesh RoCEv2 transport for more than two DGX Sparks (TP=4 through a switch)
//
// One RC queue pair per (rail, peer). Every operation is a lockstep exchange: each rank writes straight into a
// per-source region of each peer's receive slot (roce_peer_stride() apart) and waits for one immediate from every peer.
//   post_all(slot, n)       same n bytes to every peer (small all-reduce, all-gather)
//   post_all(slot, n, root) only `root` sends data; the others send empty immediates, so ranks stay in lockstep
//   post_scatter(slot, n)   bytes [p*n, (p+1)*n) of the send slot to peer p (first half of a bulk all-reduce)
//
// Slot reuse: a receive slot may be overwritten once this rank has sent its next message. Two operations in a row on the
// SAME slot (a replayed CUDA graph can end and start on one slot) would let a fast peer overwrite data the GPU is still
// reading, so those are preceded by an empty exchange ("fence"). All ranks see the same slot sequence, so all fence together.
//
// Every message carries a tag of (sequence number, operation, slot, root, length). A rank that is doing something else than
// its peers is reported at once instead of handing over wrong bytes, and the mesh then refuses all further work.
// ============================================================================
#include "ds41j_comm.h"

#include <arpa/inet.h>
#include <infiniband/verbs.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ds41j::comm {

inline constexpr size_t kMeshSmallBytes   = 65536ULL;   // host control-plane slot, per source rank
inline constexpr size_t kMeshDualRailMin  = 16384ULL;   // messages this large are striped over both rails
inline constexpr int    kMeshTimeoutSec   = 60;
inline constexpr int    kMeshTagQueue     = 8;          // a peer is never more than a fence and one operation ahead

struct MeshRailWire {   // what one rank publishes about one rail
    uint32_t qpn[kMaxWorld];
    uint32_t psn[kMaxWorld];
    uint32_t mtu_code;
    uint32_t rkey_recv[kRoceSlots];
    uint64_t raddr_recv[kRoceSlots];
    uint32_t rkey_small[kCommSlots];
    uint64_t raddr_small[kCommSlots];
    uint8_t  gid[16];
};

struct MeshRail {
    std::string         dev;
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_cq*      cq  = nullptr;
    struct ibv_qp*      qp[kMaxWorld]{};
    struct ibv_mr*      mr_send[kRoceSlots]{};
    struct ibv_mr*      mr_recv[kRoceSlots]{};
    struct ibv_mr*      mr_ssend[kCommSlots]{};
    struct ibv_mr*      mr_srecv[kCommSlots]{};
    MeshRailWire        local{};
    MeshRailWire        remote[kMaxWorld]{};
    int                 gid_idx = 0;
    int                 pending = 0;               // sends without a completion yet
    int                 avail[kMaxWorld]{};        // immediates received from each peer and not consumed
    uint32_t            tag[kMaxWorld][kMeshTagQueue]{};  // their tags, oldest at tag_head
    int                 tag_head[kMaxWorld]{};
    int                 posted[kMaxWorld]{};       // receive entries outstanding per peer
};

class RoceMesh {
public:
    using GidPicker = int (*)(struct ibv_context*, int port, int requested);

    RoceMesh() = default;
    ~RoceMesh() { destroy(); }
    RoceMesh(const RoceMesh&) = delete;
    RoceMesh& operator=(const RoceMesh&) = delete;

    int rails() const noexcept { return n_rails_; }
    uint64_t fences() const noexcept { return fences_; }
    const MeshRailWire& wire(int rail) const noexcept { return rail_[rail].local; }

    // Opens `dev` as the next rail.
    bool open_rail(const std::string& dev, int rank, int world, int req_gid, GidPicker pick,
                   void* const h_send[kRoceSlots], void* const h_recv[kRoceSlots], size_t buf_bytes,
                   void* const h_ssend[kCommSlots], void* const h_srecv[kCommSlots]) {
        if (n_rails_ >= kMaxRails) return false;
        rank_ = rank; world_ = world; buf_bytes_ = buf_bytes;
        MeshRail& r = rail_[n_rails_];
        r.dev = dev;
        int n = 0;
        struct ibv_device** list = ibv_get_device_list(&n);
        if (!list) return false;
        struct ibv_device* found = nullptr;
        for (int i = 0; i < n; ++i) if (dev == ibv_get_device_name(list[i])) { found = list[i]; break; }
        if (found) r.ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        struct ibv_port_attr port{};
        if (!r.ctx || ibv_query_port(r.ctx, 1, &port) != 0 || port.state != IBV_PORT_ACTIVE) { close_rail(r); return false; }
        r.pd = ibv_alloc_pd(r.ctx);
        r.cq = ibv_create_cq(r.ctx, 1024, nullptr, nullptr, 0);
        if (!r.pd || !r.cq) { close_rail(r); return false; }

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        for (int s = 0; s < kRoceSlots; ++s) {
            r.mr_send[s] = ibv_reg_mr(r.pd, h_send[s], buf_bytes, access);
            r.mr_recv[s] = ibv_reg_mr(r.pd, h_recv[s], buf_bytes, access);
            if (!r.mr_send[s] || !r.mr_recv[s]) { close_rail(r); return false; }
            r.local.rkey_recv[s]  = r.mr_recv[s]->rkey;
            r.local.raddr_recv[s] = reinterpret_cast<uint64_t>(h_recv[s]);
        }
        for (int s = 0; s < kCommSlots; ++s) {
            r.mr_ssend[s] = ibv_reg_mr(r.pd, h_ssend[s], kMeshSmallBytes, access);
            r.mr_srecv[s] = ibv_reg_mr(r.pd, h_srecv[s], kMeshSmallBytes * static_cast<size_t>(world), access);
            if (!r.mr_ssend[s] || !r.mr_srecv[s]) { close_rail(r); return false; }
            r.local.rkey_small[s]  = r.mr_srecv[s]->rkey;
            r.local.raddr_small[s] = reinterpret_cast<uint64_t>(h_srecv[s]);
        }
        r.gid_idx = pick(r.ctx, 1, req_gid);
        union ibv_gid gid{};
        if (ibv_query_gid(r.ctx, 1, r.gid_idx, &gid) != 0) { close_rail(r); return false; }
        std::memcpy(r.local.gid, gid.raw, 16);
        r.local.mtu_code = static_cast<uint32_t>(port.active_mtu);

        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            struct ibv_qp_init_attr qi{};
            qi.send_cq = r.cq; qi.recv_cq = r.cq; qi.qp_type = IBV_QPT_RC;
            qi.cap.max_send_wr = 32; qi.cap.max_recv_wr = 64;
            qi.cap.max_send_sge = 1; qi.cap.max_recv_sge = 1; qi.cap.max_inline_data = 256;
            r.qp[p] = ibv_create_qp(r.pd, &qi);
            if (!r.qp[p]) { close_rail(r); return false; }
            struct ibv_qp_attr a{};
            a.qp_state = IBV_QPS_INIT; a.port_num = 1;
            a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
            if (ibv_modify_qp(r.qp[p], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                close_rail(r); return false;
            }
            r.local.qpn[p] = r.qp[p]->qp_num;
            r.local.psn[p] = 0x4d3500u + static_cast<uint32_t>(n_rails_ * 64 + rank * 8 + p);
        }
        ++n_rails_;
        return true;
    }

    // `all[q]` is rank q's wire(rail).
    bool connect_rail(int rail, const MeshRailWire* all, int traffic_class) {
        MeshRail& r = rail_[rail];
        for (int p = 0; p < world_; ++p) {
            if (p == rank_) continue;
            r.remote[p] = all[p];
            struct ibv_qp_attr a{};
            a.qp_state    = IBV_QPS_RTR;
            a.path_mtu    = static_cast<enum ibv_mtu>(std::min(r.local.mtu_code, all[p].mtu_code));
            a.dest_qp_num = all[p].qpn[rank_];
            a.rq_psn      = all[p].psn[rank_];
            a.max_dest_rd_atomic = 1;
            a.min_rnr_timer = 12;
            a.ah_attr.is_global = 1;
            a.ah_attr.port_num  = 1;
            a.ah_attr.grh.sgid_index    = static_cast<uint8_t>(r.gid_idx);
            a.ah_attr.grh.hop_limit     = 64;
            a.ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
            std::memcpy(a.ah_attr.grh.dgid.raw, all[p].gid, 16);
            if (ibv_modify_qp(r.qp[p], &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                           IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                std::fprintf(stderr, "[ds41j_comm r=%d] rail %s: RTR to rank %d failed (errno %d)\n", rank_, r.dev.c_str(), p, errno);
                return false;
            }
            struct ibv_qp_attr s{};
            s.qp_state = IBV_QPS_RTS; s.timeout = 14; s.retry_cnt = 7; s.rnr_retry = 7;
            s.sq_psn = r.local.psn[p]; s.max_rd_atomic = 1;
            if (ibv_modify_qp(r.qp[p], &s, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                std::fprintf(stderr, "[ds41j_comm r=%d] rail %s: RTS to rank %d failed (errno %d)\n", rank_, r.dev.c_str(), p, errno);
                return false;
            }
            if (!refill(r, p, 32)) return false;
        }
        return true;
    }

    // Keep only the first n rails (all ranks must use the same number).
    void limit_rails(int n) {
        while (n_rails_ > n) close_rail(rail_[--n_rails_]);
    }

    bool post_all(int slot, size_t nbytes, int root = -1) {
        const size_t stride = roce_peer_stride(nbytes);
        if (nbytes == 0 || nbytes > buf_bytes_ || (root < 0 && stride * static_cast<size_t>(world_) > buf_bytes_)) return too_big(nbytes);
        // The receiver looks for rank 0's data at offset 0, so a one-sender message may use the whole slot; see recv_offset().
        const size_t dst = (root < 0) ? static_cast<size_t>(rank_) * stride : 0;
        return post(slot, nbytes, 0, dst, root < 0 || root == rank_, 1u, root);
    }

    bool post_scatter(int slot, size_t seg_bytes) {
        const size_t stride = roce_peer_stride(seg_bytes);
        if (seg_bytes == 0 || stride * static_cast<size_t>(world_) > buf_bytes_) return too_big(seg_bytes);
        return post(slot, seg_bytes, seg_bytes, static_cast<size_t>(rank_) * stride, true, 2u, -1);
    }

    // Completes the exchange posted last; nbytes must match, it decides which rails were used.
    bool wait(size_t nbytes) { return wait_rails(rails_for(nbytes)); }

    // False after any error: ranks may disagree about what was exchanged, so nothing may be retried on this mesh.
    bool healthy() const noexcept { return !broken_; }

    // Host control plane: h_ssend[slot] -> every peer's h_srecv[slot] + rank * kMeshSmallBytes.
    bool exchange_small(int slot, size_t nbytes) {
        if (nbytes == 0 || nbytes > kMeshSmallBytes) return too_big(nbytes);
        if (broken_) return false;
        MeshRail& r = rail_[0];
        next_tag(3u, slot, -1, nbytes);
        for (int k = 1; k < world_; ++k) {
            const int p = (rank_ + k) % world_;
            if (!write_imm(r, p, reinterpret_cast<uint64_t>(r.mr_ssend[slot]->addr), r.mr_ssend[slot]->lkey, nbytes,
                           r.remote[p].raddr_small[slot] + static_cast<uint64_t>(rank_) * kMeshSmallBytes,
                           r.remote[p].rkey_small[slot])) return false;
        }
        return wait_rails(1);
    }

    void destroy() {
        while (n_rails_ > 0) close_rail(rail_[--n_rails_]);
        last_slot_ = -1;
        seq_ = 0;
        broken_ = false;
    }

private:
    MeshRail rail_[kMaxRails];
    int      n_rails_ = 0, rank_ = 0, world_ = 1;
    int      last_slot_ = -1;
    size_t   buf_bytes_ = 0;
    uint64_t fences_ = 0;
    uint32_t seq_ = 0, tag_ = 0;
    bool     broken_ = false;

    void next_tag(uint32_t op, int slot, int root, size_t nbytes) {
        uint64_t h = (static_cast<uint64_t>(seq_++) << 32) ^ (static_cast<uint64_t>(op) << 8) ^
                     (static_cast<uint64_t>(slot) << 4) ^ static_cast<uint64_t>(root + 1);
        h = (h ^ (static_cast<uint64_t>(nbytes) * 0x9e3779b97f4a7c15ULL)) * 0xff51afd7ed558ccdULL;
        h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
        tag_ = static_cast<uint32_t>(h >> 32);
    }

    bool fail() { broken_ = true; return false; }

    int rails_for(size_t nbytes) const noexcept { return (n_rails_ == 2 && nbytes >= kMeshDualRailMin) ? 2 : 1; }

    bool too_big(size_t n) const {
        std::fprintf(stderr, "[ds41j_comm r=%d] mesh message of %zu bytes does not fit a %zu byte slot\n", rank_, n, buf_bytes_);
        return false;
    }

    bool fence() {
        ++fences_;
        next_tag(4u, 0, -1, 0);
        for (int k = 1; k < world_; ++k) {
            if (!write_imm(rail_[0], (rank_ + k) % world_, 0, 0, 0, 0, 0)) return false;
        }
        return wait_rails(1);
    }

    bool post(int slot, size_t nbytes, size_t src_stride, size_t dst_off, bool send_data, uint32_t op, int root) {
        if (broken_) return false;
        if (slot == last_slot_ && !fence()) return false;
        last_slot_ = slot;
        next_tag(op, slot, root, nbytes);
        const int    nr   = rails_for(nbytes);
        const size_t half = (nr == 2) ? ((nbytes / 2) & ~size_t{63}) : nbytes;
        for (int k = 1; k < world_; ++k) {          // start at the next rank: spreads the load over receivers
            const int p = (rank_ + k) % world_;
            for (int i = 0; i < nr; ++i) {
                MeshRail& r = rail_[i];
                const size_t off = (i == 0) ? 0 : half;
                const size_t len = send_data ? ((i == 0) ? half : nbytes - half) : 0;
                const uint64_t src = reinterpret_cast<uint64_t>(r.mr_send[slot]->addr) + static_cast<size_t>(p) * src_stride + off;
                if (!write_imm(r, p, src, r.mr_send[slot]->lkey, len,
                               r.remote[p].raddr_recv[slot] + dst_off + off, r.remote[p].rkey_recv[slot])) return false;
            }
        }
        return true;
    }

    bool write_imm(MeshRail& r, int p, uint64_t src, uint32_t lkey, size_t len, uint64_t dst, uint32_t rkey) {
        struct ibv_sge sge{};
        sge.addr = src; sge.length = static_cast<uint32_t>(len); sge.lkey = lkey;
        struct ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = kSendTag | static_cast<uint64_t>(p);
        wr.sg_list = (len > 0) ? &sge : nullptr;
        wr.num_sge = (len > 0) ? 1 : 0;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | ((len > 0 && len <= 256) ? IBV_SEND_INLINE : 0);
        wr.imm_data = htonl(tag_);
        wr.wr.rdma.remote_addr = dst;
        wr.wr.rdma.rkey = rkey;
        if (ibv_post_send(r.qp[p], &wr, &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm r=%d] send to rank %d on %s failed (errno %d)\n", rank_, p, r.dev.c_str(), errno);
            return fail();
        }
        ++r.pending;
        return true;
    }

    bool refill(MeshRail& r, int p, int count) {
        struct ibv_recv_wr wr[32], *bad = nullptr;
        count = std::min(count, 32);
        for (int i = 0; i < count; ++i) {
            std::memset(&wr[i], 0, sizeof(wr[i]));
            wr[i].wr_id = kRecvTag | static_cast<uint64_t>(p);
            wr[i].next = (i + 1 < count) ? &wr[i + 1] : nullptr;
        }
        if (ibv_post_recv(r.qp[p], &wr[0], &bad) != 0) {
            std::fprintf(stderr, "[ds41j_comm r=%d] ibv_post_recv failed on %s (errno %d)\n", rank_, r.dev.c_str(), errno);
            return false;
        }
        r.posted[p] += count;
        return true;
    }

    bool poll(MeshRail& r) {
        struct ibv_wc wc[16];
        const int n = ibv_poll_cq(r.cq, 16, wc);
        if (n < 0) return fail();
        for (int i = 0; i < n; ++i) {
            const int p = static_cast<int>(wc[i].wr_id & 0xffu);
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[ds41j_comm r=%d] RDMA error %d with rank %d on %s\n",
                             rank_, static_cast<int>(wc[i].status), p, r.dev.c_str());
                return fail();
            }
            if (wc[i].wr_id & kRecvTag) {
                if (r.avail[p] >= kMeshTagQueue) return mismatch(r, p, "is too far ahead");
                r.tag[p][(r.tag_head[p] + r.avail[p]) % kMeshTagQueue] = ntohl(wc[i].imm_data);
                ++r.avail[p]; --r.posted[p];
            }
            else                        { --r.pending; }
        }
        return true;
    }

    bool mismatch(const MeshRail& r, int p, const char* what) {
        std::fprintf(stderr, "[ds41j_comm r=%d] RANKS OUT OF STEP on %s: rank %d %s (exchange %u); stopping the mesh\n",
                     rank_, r.dev.c_str(), p, what, seq_ - 1);
        return fail();
    }

    // The oldest message of every peer must belong to the exchange this rank is in.
    bool tags_ok(const MeshRail& r) {
        for (int p = 0; p < world_; ++p) {
            if (p != rank_ && r.avail[p] > 0 && r.tag[p][r.tag_head[p]] != tag_) return mismatch(r, p, "runs another operation");
        }
        return true;
    }

    bool rail_done(const MeshRail& r) const noexcept {
        if (r.pending > 0) return false;
        for (int p = 0; p < world_; ++p) if (p != rank_ && r.avail[p] <= 0) return false;
        return true;
    }

    bool wait_rails(int nr) {
        uint32_t spins = 0;
        std::chrono::steady_clock::time_point t0{};
        if (broken_) return false;
        for (int i = 0; i < nr; ++i) if (!tags_ok(rail_[i])) return false;
        for (;;) {
            bool done = true;
            for (int i = 0; i < nr; ++i) {
                if (rail_done(rail_[i])) continue;
                if (!poll(rail_[i]) || !tags_ok(rail_[i])) return false;
                done = done && rail_done(rail_[i]);
            }
            if (done) break;
            if ((++spins & 65535u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (t0.time_since_epoch().count() == 0) t0 = now;
                else if (now - t0 >= std::chrono::seconds(kMeshTimeoutSec)) { report_stall(nr); return fail(); }
            }
        }
        for (int i = 0; i < nr; ++i) {
            for (int p = 0; p < world_; ++p) {
                if (p == rank_) continue;
                --rail_[i].avail[p];
                rail_[i].tag_head[p] = (rail_[i].tag_head[p] + 1) % kMeshTagQueue;
                if (rail_[i].posted[p] <= 16 && !refill(rail_[i], p, 16)) return fail();
            }
        }
        return true;
    }

    void report_stall(int nr) const {
        for (int i = 0; i < nr; ++i) {
            std::fprintf(stderr, "[ds41j_comm r=%d] TIMEOUT on %s: sends pending %d, waiting for rank(s)",
                         rank_, rail_[i].dev.c_str(), rail_[i].pending);
            for (int p = 0; p < world_; ++p) if (p != rank_ && rail_[i].avail[p] <= 0) std::fprintf(stderr, " %d", p);
            std::fprintf(stderr, "\n");
        }
    }

    static void close_rail(MeshRail& r) {
        for (auto*& q : r.qp)       if (q) ibv_destroy_qp(q);
        for (auto*& m : r.mr_send)  if (m) ibv_dereg_mr(m);
        for (auto*& m : r.mr_recv)  if (m) ibv_dereg_mr(m);
        for (auto*& m : r.mr_ssend) if (m) ibv_dereg_mr(m);
        for (auto*& m : r.mr_srecv) if (m) ibv_dereg_mr(m);
        if (r.cq)  ibv_destroy_cq(r.cq);
        if (r.pd)  ibv_dealloc_pd(r.pd);
        if (r.ctx) ibv_close_device(r.ctx);
        r = MeshRail{};
    }

    static constexpr uint64_t kSendTag = 0x1000ULL;
    static constexpr uint64_t kRecvTag = 0x2000ULL;
};

} // namespace ds41j::comm
