"""CPU only. Compile the actual startup path up to the first UMA kernel.
Requires a C++20 compiler and CUDA headers. No CUDA runtime or network.
"""

import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def section(s, start, end):
    i = s.index(start)
    return s[i : s.index(end, i)]


def program():
    src = (ROOT / "src/model/ds41j_dspark.cu").read_text()
    init = section(src, "bool DsparkDrafter::init(", "if (weights.dspark.markov_head != nullptr)")
    init = init.replace("comm::DirectComm* comm", "Peer* comm")
    # Stop at the end of the allocation phase, before running any device work.
    init += "}\n" * (init.count("{") - init.count("}") - 1)
    init += section(src, "win_last_pos_.assign(max_slots_", "void DsparkDrafter::destroy()")
    destroy = section(
        src, "void DsparkDrafter::destroy()", "bool DsparkDrafter::build_head_i2_gpu("
    )
    reset = section(src, "void DsparkDrafter::reset_slot(", "void DsparkDrafter::fork_slot(")
    rollback = section(
        src, "void DsparkDrafter::rollback_slot(", "void DsparkDrafter::seed_from_taps("
    )
    init = init.replace("std::fprintf(stderr,", "std::fprintf(logfile,")
    cand = section(src, "struct alignas(16) DsparkCand2Uma", "static_assert(sizeof(DsparkCand2Uma)")
    return PRE + cand + init + destroy + reset + rollback + POST


PRE = r"""
#include "ds41j_dspark.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <set>
using namespace ds41j;
using namespace ds41j::dspark;
LoadedRankWeights::~LoadedRankWeights() = default;
DsparkDrafter::~DsparkDrafter() { destroy(); }

// Record each rank's vote and replay with all votes. No thread can hang on a missing call.
struct Peer {
    int n, rank;
    bool pcie;
    int votes=0, copies=0;
    static inline unsigned char rows[4][8];
    bool is_distributed() const { return n>1; }
    bool is_pcie_p2p() const { return pcie; }
    bool allgather_small(const void* p, void* out, size_t b) {
        assert(++votes==1 && (n==4 || n==2) && !pcie && b<=8 && copies==0);
        memcpy(rows[rank], p, b);
        for(int r=0;r<n;r++) memcpy((char*)out+r*b,rows[r],b);
        return true;
    }
    void allgather_bf16(const void* in, void* out, size_t count, cudaStream_t) {
        assert(in && out && count==size_t(kVocabSize/n)*kDsparkMarkovRank);
        copies++;
    }
};
static int fault, calls;
static size_t bytes[64];
static std::set<void*> live;
static bool pending;
template<class T> int take(T** p, size_t n) {
    bytes[++calls]=n;
    if(calls==fault) { pending=true; return cudaErrorMemoryAllocation; }
    *p=(T*)malloc(1);
    assert(*p && live.insert(*p).second);
    return 0;
}
template<class T> int map_host(T** dst, T* src) {
    if(++calls==fault) { pending=true; return cudaErrorMemoryAllocation; }
    *dst=src; return 0;
}
void release(void* p) { assert(live.erase(p)==1); free(p); }
#undef CUDA_CHECK
#define CUDA_CHECK(x) ((void)0)
#define cudaMalloc(p,n) take(p,n)
#define cudaHostAlloc(p,n,flags) take(p,n)
#define cudaHostGetDevicePointer(dst,p,flags) map_host(dst,p)
#define cudaFree(p) release(p)
#define cudaFreeHost(p) release(p)
#define cudaGetLastError() (pending=false)
#define cudaGraphExecDestroy(p) ((void)0)
#define die(...) abort()
static FILE* logfile;
namespace ds41j::dspark {
"""

POST = r"""
}
int main() {
    int bad=0, total=0, sites=0;
    logfile=std::tmpfile(); assert(logfile);
    auto run=[&](int n,bool pcie,int mask,int fail) {
        bool ok=true;
        int copies[4]{};
        const bool mesh=(n==4 || n==2) && !pcie;
        for(int pass=0;pass<2;++pass) for(int r=0;r<n;r++) {
            const bool victim=(mask>>r)&1;
            LoadedRankWeights w;
            w.rank=r; w.world_size=n; w.is_uma=true; w.head.N=kVocabSize/n;
            w.dspark.valid=!(victim && fail==-1);
            w.dspark.markov_embed=(victim && fail==-2)?nullptr:&w;
            w.dspark.markov_head=(victim && fail==-3)?nullptr:&w;
            Peer peer{n,r,pcie};
            std::rewind(logfile); calls=0; fault=victim?fail:0; pending=false;
            {
                DsparkDrafter d;
                bool result=d.init(w,16,kMaxVerifyRows,nullptr,&peer);
                if(pass && mesh && !mask) sites=calls;
                if(pass) {
                    bool want_draft=!mask;
                    bool want_copy=want_draft && n>1 && !pcie;
                    copies[r]=peer.copies;
                    ok &= result && d.available()==want_draft && peer.votes==int(mesh)
                        && peer.copies==int(want_copy) && !pending;
                    bool warn = mesh && mask && r==0;
                    char expected[160]{}, actual[160]{};
                    if(warn) {
                        const char* reason = fail<0 ? "missing draft weights" :
                            fail==34 ? "no full Markov table" : "no draft workspace";
                        std::snprintf(expected,sizeof(expected),
                            "[ds41j] DSpark off on %s: rank %d has %s\n",
                            n==4?"all four ranks":"both ranks",__builtin_ctz(unsigned(mask)),reason);
                    }
                    long len=std::ftell(logfile);
                    assert(len>=0 && size_t(len)<sizeof(actual));
                    std::rewind(logfile);
                    assert(std::fread(actual,1,len,logfile)==size_t(len));
                    ok &= size_t(len)==std::strlen(expected) && std::memcmp(actual,expected,len)==0;
                    if(!d.available() && result) {
                        ok &= live.empty();
                        d.reset_slot(0); d.reset_slot(15); d.rollback_slot(0,1);
                    }
                }
            }
            assert(live.empty());
        }
        if(!ok) ++bad;
        if(!ok && (fail==1 || fail==34) && mask && !(mask&(mask-1))) printf("FAIL site=%d mask=%x gathers=%d/%d/%d/%d\n",
                                   fail,mask,copies[0],copies[1],copies[2],copies[3]);
        ++total;
    };
    run(4,false,0,0);
    assert(sites==52);
    for (int end : {28,33,34,52}) {
        size_t b=0;
        for(int i=1;i<=end;++i) b+=bytes[i];
        printf("through site %d: %zu bytes\n",end,b);
    }
    for(int i=-3;i<=sites;i++) if(i) for(int m=1;m<16;m++) run(4,false,m,i);
    for(int i=-3;i<=sites;i++) if(i) for(int m=1;m<4;m++) run(2,false,m,i);
    run(1,false,0,0); run(2,false,0,0); run(2,true,0,0); run(4,true,0,0);
    printf("failed %d/%d cases\n",bad,total);
    std::fclose(logfile);
    return bad!=0;
}
"""


def main():
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        header = (ROOT / "include/ds41j_dspark.h").read_text()
        (path / "ds41j_dspark.h").write_text(
            "struct Peer;\n"
            + header.replace("comm::DirectComm* comm = nullptr", "Peer* comm = nullptr")
        )
        (path / "test.cpp").write_text(program())
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++20",
                "-O1",
                "-I",
                ROOT / "include",
                "-I",
                cuda / "include",
                path / "test.cpp",
                "-o",
                path / "test",
            ],
            check=True,
            timeout=45,
        )
        subprocess.run([path / "test"], check=True, timeout=15)


if __name__ == "__main__":
    main()
