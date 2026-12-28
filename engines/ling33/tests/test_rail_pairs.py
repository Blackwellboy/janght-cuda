"""Run automatic link selection on both ends of a local socket with made-up active cards."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_rail_pairs():
    src = (ROOT / "src/comm/ling33_comm.cpp").read_text()
    io = src[src.index("static bool send_exact("):src.index("static constexpr uint32_t kHelloMagic")]
    info = src[src.index("struct RoceDevInfo"):src.index("static std::string netdev_for_ib_dev")]
    exchange = src[src.index("bool DirectComm::exchange_small("):].split("\n} // namespace")[0]
    setup = src[src.index("    std::vector<std::string> req_devs ="):src.index("    int active = 0;")]
    code = r"""
#include <algorithm>
#include <arpa/inet.h>
#include <cassert>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace std;
constexpr int kMaxRails = 2;
void cpu_relax() {}
IO
INFO
RoceDevInfo card(const char* name, unsigned net, unsigned id) {
    RoceDevInfo d{};
    strcpy(d.dev_name, name);
    d.ipv4_net24 = net << 8;
    d.ipv4_addr = d.ipv4_net24 + id;
    return d;
}
struct DirectComm {
    int rank_, tcp_fd;
    vector<RoceDevInfo> cards;
    DirectComm* impl_ = this;
    int world_size_ = 2;
    bool exchange_small(const void*, void*, size_t);
    vector<RoceDevInfo> enumerate_active_roce_devs() { return cards; }
    bool run(string peer_ip, vector<string> expected) {
        struct { string peer_ip; vector<string> ib_devs; } cfg{peer_ip};
        string error;
        string* err = &error;
        SETUP
        // The next exchange must start on a clean stream on both ends.
        uint32_t marker = 91, received = 0;
        if (!exchange_small(&marker, &received, sizeof(marker)) || received != marker) return false;
        req_devs.resize(n_rails);
        if (req_devs == expected) return true;
        fprintf(stderr, "rank %d picked %s first, expected %s\n", rank_,
                req_devs.empty() ? "none" : req_devs[0].c_str(), expected[0].c_str());
        return false;
    }
};
EXCHANGE
void check(vector<RoceDevInfo> a, vector<RoceDevInfo> b, unsigned net,
           vector<string> left, vector<string> right) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    DirectComm server{0, fd[0], a}, worker{1, fd[1], b};
    in_addr dest{htonl((net << 8) + 1)};
    char peer[INET_ADDRSTRLEN];
    assert(inet_ntop(AF_INET, &dest, peer, sizeof(peer)));
    bool ok;
    thread t([&] { ok = worker.run(peer, right); });
    bool local = server.run("", left);
    t.join();
    if (!local || !ok) exit(1);
    close(fd[0]); close(fd[1]);
}
int main() {
    auto a = card("left", 1, 1), b = card("second", 2, 1), c = card("third", 3, 1);
    auto x = card("other", 1, 2), y = card("port", 2, 2), z = card("last", 3, 2);
    check({a}, {x}, 1, {"left"}, {"other"});
    check({a,b}, {x}, 1, {"left"}, {"other"}); // second port is down on one side
    check({a,b}, {x,y}, 2, {"second","left"}, {"port","other"});
    check({a,b,c,card("spare",4,1)}, {x,y,z,card("unused",5,2)}, 3,
          {"third","left"}, {"last","other"});
    // Two ports share a subnet on only one side. Don't count the same peer twice.
    check({a,card("more",1,3),b}, {x,y}, 1, {"left","second"}, {"other","port"});
    check({a,b}, {x,card("twin",1,3),y}, 1, {"left","second"}, {"other","port"});
}
"""
    code = code.replace("INFO", info).replace("IO", io).replace("SETUP", setup).replace("EXCHANGE", exchange)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "pair"
        subprocess.run(["c++", "-std=c++17", "-pthread", "-x", "c++", "-", "-o", exe],
                       input=code, text=True, check=True)
        subprocess.run([exe], timeout=5, check=True)


if __name__ == "__main__":
    test_rail_pairs()
