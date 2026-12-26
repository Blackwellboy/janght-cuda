"""Run the actual rail negotiation over local sockets, with fake adapters."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_rail_setup():
    src = (ROOT / "src/comm/ling33_comm.cpp").read_text()
    setup = src[src.index("    const int n_rails ="):src.index("    num_rails_ = active;")]
    exchange = src[src.index("bool DirectComm::exchange_small("):].split("\n} // namespace")[0]
    io = src[src.index("static bool send_exact("):src.index("\n}", src.index("static bool recv_exact(")) + 2]
    code = r"""
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <sys/socket.h>
#include <unistd.h>
using namespace std;
void cpu_relax() {}
IO
struct QpWireInfo { uint32_t qpn; int payload[31]; };
struct Rail {
    bool init, connect;
    QpWireInfo local_info{42};
    template<typename... Args> bool init_local(Args...) { return init; }
    bool connect_remote(QpWireInfo) { return connect; }
};
struct DirectComm {
    int rank_, tcp_fd, world_size_ = 2;
    Rail rails[2];
    DirectComm* impl_ = this;
    bool exchange_small(const void*, void*, size_t);
    int run() {
        struct { int gid_index; } cfg{};
        int req_devs[2]{}, h_send_=0, h_recv_=0, buf_bytes_=0, h_small_send_=0, h_small_recv_=0;
        uint32_t my_n = 2, peer_n = 2;
        SETUP
        // A barrier follows immediately. Never let it stand in for a descriptor.
        uint32_t word = 99, peer = 0;
        return exchange_small(&word, &peer, 4) && peer == word ? active : -1;
    }
};
EXCHANGE
int main() {
    for (int side : {0,1}) for (int link : {0,1}) for (int fail : {0,2,1}) {
        fprintf(stderr, "Testing failure %d on rank %d link %d\n", fail, side, link);
        int fd[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd)) return 2;
        DirectComm pair[2]{{0,fd[0]}, {1,fd[1]}};
        for (auto& rank : pair) for (auto& rail : rank.rails) rail.init = rail.connect = true;
        if (fail == 1) pair[side].rails[link].init = false;
        if (fail == 2) pair[side].rails[link].connect = false;
        int a, b;
        thread worker([&] { b=pair[1].run(); close(fd[1]); });
        a=pair[0].run();
        close(fd[0]);
        worker.join();
        if (a != b || a != (fail ? link : 2)) {
            printf("failure %d on rank %d link %d left active counts %d and %d\n", fail, side, link, a, b);
            return 1;
        }
    }
}
"""
    code = code.replace("IO", io).replace("SETUP", setup).replace("EXCHANGE", exchange)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "pair"
        subprocess.run(["c++", "-std=c++17", "-pthread", "-x", "c++", "-", "-o", exe],
                       input=code, text=True, check=True)
        subprocess.run([exe], timeout=5, check=True)


if __name__ == "__main__":
    test_rail_setup()
