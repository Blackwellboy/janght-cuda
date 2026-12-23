"""Compile the real startup decision and two-rank barrier with local sockets, no GPU."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
engine = (root / "src/model/ds41j_engine.cu").read_text()
comm = (root / "src/comm/ds41j_comm.cpp").read_text()
i = engine.index("short_prompt_most() = agreed;")
decision = engine[i + len("short_prompt_most() = agreed;"):engine.index("const bool graphs_en", i)]
i = comm.index("bool DirectComm::tcp_barrier()")
# The two-rank socket path, excluding the PCIe and multi-peer branches.
barrier = comm[comm.index("const bool ok = (rank_", i):comm.index("\n}", i)]
# The declaration just before the two-rank exchange (the four-Spark branch has its own).
j = comm.index("const bool ok = (rank_", i)
word = comm[comm.rindex("uint32_t s =", i, j):].split(";", 1)[0]
program = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <sys/socket.h>
#include <unistd.h>

struct Comm {
    int rank_, fd;
    int calls = 0;
    bool tcp_send_all(void *p, size_t n) { return send(fd,p,n,MSG_NOSIGNAL)==(ssize_t)n; }
    bool tcp_recv_all(void *p, size_t n) { return recv(fd,p,n,MSG_WAITALL)==(ssize_t)n; }
    void loading_tp4(bool) { assert(false); }
    bool is_pcie_p2p() { return false; }
    bool tcp_barrier() {
        calls++;
        WORD;
        BARRIER
    }
};
struct Engine {
    Comm comm_;
    struct { int rank, world_size; } weights_;
    bool initialized_ = false, cleaned = false;
    void destroy() { cleaned = true; }
    bool reading_settings_agree() { return true; }
    int init() {
        const int JANGHT_ERR_INTERNAL = -6, JANGHT_ERR_BAD_ARG = -2;
        if (weights_.world_size > 1) {
            DECISION
        return 0;
    }
};
int main() {
    int failures = 0;
    for (int rank : {0,1}) for (int mode : {0,1,2,3}) {
        int fd[2];
        assert(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0);
        Engine e{{rank,fd[0]}, {rank,2}};
        WORD;
        if (mode==1) s ^= 1;
        if (mode!=2) assert(send(fd[1],&s,mode==3 ? 1 : sizeof(s),0)>0);
        shutdown(fd[1],SHUT_WR);
        const int rc = e.init();
        if (mode==0) assert(recv(fd[1],&r,sizeof(r),0)==sizeof(r) && r==s);
        if ((rc==0)!=(mode==0) || e.initialized_!=(mode==0) ||
            e.cleaned!=(mode!=0) || e.comm_.calls!=1) ++failures;
        close(fd[0]); close(fd[1]);
    }
    std::printf("%d incorrect startup decisions out of 8\n", failures);
    return failures!=0;
}
"""
program = "#include <initializer_list>\n" + program.replace("WORD",word).replace("BARRIER",barrier).replace("DECISION",decision)
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "check"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=program, text=True, check=True, timeout=20)
    test = subprocess.run([exe], text=True, capture_output=True, timeout=5)
    print(test.stdout, end="")
    assert test.returncode == 0, test.stderr
    assert len(test.stderr.splitlines()) == 6 and "READY" not in test.stderr
    for rank in (0,1):
        assert test.stderr.count(f"rank {rank} failed the final startup check") == 3
