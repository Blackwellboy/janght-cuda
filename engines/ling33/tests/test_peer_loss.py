"""Local sockets, actual control and exchange paths, no CUDA or verbs device."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_peer_loss():
    src = (ROOT / "src/comm/ling33_comm.cpp").read_text()
    # Keep the mailbox receiver but replace the card and the pinned allocation.
    body = src[src.index("bool DirectComm::mbox_take("):].split("} // namespace ling33::comm")[0]
    helpers = src[src.index("inline constexpr size_t kRoceSmallBytes"):src.index("static bool join_timeout_us")]
    helpers += src[src.index("static bool join_timeout_us"):src.index("static bool recv_exact_timed")]
    body += src[src.index("void DirectComm::expect_close"):src.index("bool DirectComm::init")]
    if "static bool peer_closed" in src:
        helpers += src[src.index("static bool peer_closed"):src.index("struct QpWireInfo")]
    wait = src[src.index("    bool wait_recv("):].split("\n    }", 1)[0] + "\n    }"
    code = r"""
#define LING33_HAS_IBVERBS
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <thread>
HELPERS
struct DirectComm {
    int rank_ = 0, world_size_ = 2, tcp_fd;
    std::atomic<bool> closing{false};
    DirectComm* impl_ = this;
    uint64_t mbox_seq_ = 1, ctrl_tcp_ = 0;
    bool mailbox = false;
    bool mbox_on() const { return mailbox; }
    bool mbox_send(const void*,size_t) { return false; }
    bool exch_rdma(const void*,void*,size_t) { return false; }
    unsigned char page[kRoceSmallBytes]{};
    void* h_small_recv_[1] = {page};
    bool mbox_take(void*,size_t);
    bool bcast_ctrl(void*,size_t);
    bool bcast_step(void*,size_t);
    bool bcast_from(int,void*,size_t);
    bool send_step(uint32_t);
    bool recv_op(uint32_t*);
    bool exchange_small(const void*,void*,size_t);
    bool tcp_barrier();
    void expect_close();
    int avail_recv_cqe = 0, pending_send_cqe = 0, posted_recvs = 20;
    bool poll_once() { return true; }
    bool post_imm_recv_batch(int) { return true; }
    WAIT
};
BODY
int main(int argc, char** argv) {
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd)) return 2;
    DirectComm pair;
    pair.tcp_fd = fd[0];
    pair.rank_ = atoi(argv[2]);
    int mode = atoi(argv[1]);
    uint32_t x = 33, y = 0;
    if (!mode) {
        DirectComm peer;
        peer.tcp_fd = fd[1]; peer.rank_ = 1;
        std::thread w([&] {
            uint32_t op, got;
            if (!peer.recv_op(&op) || op != x || !peer.exchange_small(&op,&got,4) || got != x)
                std::_Exit(2);
            peer.mailbox = true;
            peer.expect_close();
        });
        pair.send_step(x);
        pair.exchange_small(&x,&y,4);
        pair.mailbox = true;
        pair.expect_close();
        w.join();
        return y == x ? 0 : 2;
    }
    close(fd[1]);
    if (mode == 1) pair.exchange_small(&x,&y,4);
    if (mode == 2) pair.bcast_ctrl(&x,4);
    if (mode == 3) { pair.mailbox = true; pair.bcast_ctrl(&x,4); }
    if (mode == 4) return pair.wait_recv(fd[0]) ? 2 : 0;
    puts("continued after a failed exchange");
    return 2;
}
"""
    code = code.replace("WAIT", wait).replace("HELPERS", helpers).replace("BODY", body)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "peer"
        subprocess.run(["c++", "-std=c++17", "-O2", "-pthread", "-x", "c++", "-", "-o", exe],
                       input=code, text=True, check=True)
        errors = []
        for mode in range(5):
            for rank in range(1 if mode == 0 else 2):
                try:
                    p = subprocess.run([exe, str(mode), str(rank)], capture_output=True, timeout=2)
                    if mode in (0, 4):
                        assert not p.returncode, (mode, rank)
                    elif p.returncode != 1 or b"stopping" not in p.stderr:
                        errors.append((mode, rank, p.stdout))
                except subprocess.TimeoutExpired:
                    errors.append((mode, rank, "stuck"))
        assert not errors, errors


if __name__ == "__main__":
    test_peer_loss()
