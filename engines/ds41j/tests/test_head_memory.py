"""CPU only. Compare the actual head exchange sizes when only one rank has room for INT8."""
from pathlib import Path
import os
import subprocess
import tempfile

src = Path(__file__).resolve().parents[1] / "src"
loader = (src / "weights/ds41j_loader.cpp").read_text()
engine = (src / "model/ds41j_engine.cu").read_text()
head = (src / "kernels/ds41j_spark_i4.cu").read_text()


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
constexpr int kHiddenSize = 5120, kMaxVerifyRows = 256;
struct AffineLinear {
    int N, K = kHiddenSize, bits = 6;
    const void *w_i4{}, *s_i4{}, *row_err_l2{}, *row_w_l2{}, *w_i8{}, *s_i8{}, *row_err_l2_i8{}, *row_w_l2_i8{};
    bool valid() const { return true; }
};
namespace kernels {
""" + part(head, "size_t affine_head_int8_shadow_w_bytes(", "\n}") + r"""
}
}
size_t available;
void cudaMemGetInfo(size_t* f, size_t*) { *f = available; }
namespace comm {
constexpr int kMaxWorld = 4;
int votes[4];
struct DirectComm {
    int n, rank;
    vector<size_t> calls;
    bool allgather_small(int* in, int* out, size_t bytes) {
        assert(bytes == 4);
        votes[rank] = *in;
        for (int r = 0; r < n; ++r) out[r] = votes[r] ? votes[r] : *in;
        return true;
    }
    bool ring_active() { return true; }
    bool is_distributed() { return n > 1; }
    bool is_roce_tp4() { return n == 4; }
    int world_size() { return n; }
    void ring_exchange_raw(int,int,size_t size,int) { calls.push_back(size); }
    void allgather_bytes_gpu(int,int,size_t size,int) { calls.push_back(size); }
};
}
struct Engine {
    struct { int rank, world_size; AffineLinear head; bool is_uma = true; } weights_;
    comm::DirectComm comm_;
    void destroy() {}
    void load(bool allocated) {
        auto& head = weights_.head;
        const bool is_uma = true;
""" + part(loader, "const bool build_head_i4 =", "constexpr size_t kHcI8Bytes") + r"""
        if (allocated && build_head_i4) head.w_i4 = head.s_i4 = head.row_err_l2 = head.row_w_l2 = this;
        if (allocated && build_head_i8) head.w_i8 = head.s_i8 = head.row_err_l2_i8 = head.row_w_l2_i8 = this;
    }
    int start(bool allocated, bool local_ok = true, bool attempted = true) {
        load(allocated);
        const int JANGHT_ERR_INTERNAL = -1, JANGHT_ERR_ENGRAM = -2;
""" + part(engine, "// Reject older readers", "if (every_ok)") + r"""
        return 0;
    }
};
using MxFp8Workspace = int;
using cudaStream_t = int;
using __nv_bfloat16 = int;
namespace ds41j { namespace comm = ::comm; }
bool use_int4_decode() { return true; }
bool use_certified_head() { return true; }
""" + part(head, "bool affine_lm_head_certified_i4(", "auto& scr = spark_cert_head_scratch();") + r"""
    struct { int d_lb, d_lb_peer; } scr{};
""" + part(head, "int lb_world  = 1;", "const float* lb_peer_ptr") + r"""
    return true;
}
int main() {
    int bad = 0;
    for (int n : {2,4}) for (int missing = -1; missing < n; ++missing) for (int failed : {0,1}) {
        Engine e[4]{};
        // Collect each startup word first, then replay the complete vote on every rank.
        for (int pass : {0,1}) for (int r = 0; r < n; ++r) {
            e[r] = {{r,n,{129280/n}},{n,r}};
            available = (r == missing ? 4ULL : 8ULL) << 30;
            int rc = e[r].start(!failed || r != missing);
            if (pass) assert(rc == 0);
        }
        for (int m : {1,9,64,65,80,128}) {
            vector<size_t> expected;
            if (missing < 0) expected.push_back((m*4+15)&~15);
            else if (!failed) for (int i=0; i<m; i+=64) expected.push_back((min(64,m-i)*4+15)&~15);
            for (int r=0; r<n; ++r) {
                int ws = 0;
                auto& c = e[r].comm_;
                c.calls.clear();
                static int x[kMaxVerifyRows*kHiddenSize];
                static float y[kMaxVerifyRows*64640];
                affine_lm_head_certified_i4(ws,e[r].weights_.head,x,y,m,0,&c);
                if (c.calls != expected) {
                    if (!bad) {
                        printf("rank %d, %d rows:", r, m);
                        for (auto b : c.calls) printf(" %zu", b);
                        printf(" bytes vs");
                        for (auto b : expected) printf(" %zu", b);
                        puts(" bytes");
                    }
                    ++bad;
                }
            }
        }
    }
    Engine e{{0,2,{64640}},{2,0}};
    comm::votes[1] = 0x45480001; // previous protocol: no agreement on the output head
    if (e.start(true) == 0) { puts("accepted the old protocol"); return 1; }
    comm::votes[1] = 0;
    assert(e.start(true, false, false) == 0);
    assert(e.start(true, false, true) != 0);
    printf("%d failed checks\n",bad);
    return bad != 0;
}
"""
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / "head"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
    subprocess.run([exe], env={k: v for k, v in os.environ.items() if not k.startswith("DS41J_")}, check=True)
