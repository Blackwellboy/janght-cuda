"""Run the four-rank bulk loop bodies with CPU copies, tagged integer sums and a four-peer rendezvous."""
import re
from pathlib import Path
import subprocess as sp
import tempfile

root=Path(__file__).resolve().parents[2]
src=(root/'src/comm/ds41j_comm_kernels.cu').read_text()
hdr=(root/'include/ds41j_comm.h').read_text()
begin=src.index('template <typename F>\nvoid DirectComm::ring_bulk')
body=re.sub(r'<<<.*?>>>','',src[begin:src.index('bool DirectComm::ring_bulk_ok()',begin)])
assert '<<<' not in body
cpu=r'''
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
using namespace std;
using __nv_bfloat16=uint16_t;
using cudaStream_t=int;
constexpr size_t cap=4096;
struct CommRingCtrl {int rank;uint32_t word,n;};
CommRingCtrl control[4];
barrier meet(4);
alignas(256) uint8_t tx[4][2][4*cap],rx[4][2][4*cap];
#define CUDA_CHECK(call) call
#define cudaMemcpyAsync(to,from,n,k,s) memcpy(to,from,n)
void k_copy_u4(void* d,const void* s,size_t k){memcpy(d,s,k*16);}
'''+'\n'.join(x for x in hdr.splitlines() if x.startswith(('inline constexpr uint32_t kRingScatter ', 'inline constexpr size_t roce_peer_stride(')))+r'''
void k_comm_ring_xchg_u4(void*,void*,int,CommRingCtrl* c,uint32_t word,uint32_t n){
    int r=c->rank;
    c->word=word;c->n=n;
    meet.arrive_and_wait();
    unsigned slot=word&255u;
    assert(n&&n<=cap&&slot<2);
    for(int p=0;p<4;p++)if(p!=r){
        assert(control[p].word==word && control[p].n==n);
        memcpy(rx[r][slot]+p*roce_peer_stride(n),tx[p][slot]+((word&kRingScatter)?r*n:0),n);
    }
    meet.arrive_and_wait();
}
void k_reduce_bf16_ranks(uint16_t* d,const uint16_t* x,const uint16_t* parts,
                         size_t stride,size_t n,int r,int world){
    for(size_t i=0;i<n;i++){
        unsigned sum=x[i];
        for(int p=0;p<world;p++)if(p!=r)sum+=parts[p*stride+i];
        d[i]=sum;
    }
}
struct DirectComm {
    int rank_,world_size_=4,next_slot_=0,ring_expected_seq_=0;
    size_t buf_bytes_=4*cap;
    struct {int allreduce_calls=0,allgather_calls=0; size_t allreduce_bytes=0,allgather_bytes=0;}stats_;
    void *d_send_[2],*d_recv_[2],*d_ring_ctrl_;
    int n_peers(){return 3;}
    int peer_rank(int i){return i+(i>=rank_);}
    size_t exchange_capacity(){return cap;}
    template<class F>void ring_bulk(const void*,size_t,int,F);
    void ring_allgather_mesh(const void*,void*,size_t,int);
    void ring_reduce_scatter_mesh(const uint16_t*,uint16_t*,size_t,int);
};
''' + body + r'''
int main(){
    thread t[4];
    for(int r=0;r<4;++r)t[r]=thread([r]{
        DirectComm c{r};control[r].rank=r;c.d_ring_ctrl_=&control[r];
        for(int s:{0,1}) {c.d_send_[s]=tx[r][s];c.d_recv_[s]=rx[r][s];}
        int expected=0;
        for(int n:{8,64,128,136,2040,2048,2056,6152,10240,16384,33280,65544})
        for(bool alias:{false,true}){
            vector<uint16_t> a(4*n),b(4*n),shard(n);
            auto* dst=alias?a.data():b.data();
            auto* mine=alias?a.data()+r*n:shard.data();
            for(int i=0;i<4*n;++i)a[i]=r*1000+i%997;
            c.ring_reduce_scatter_mesh(a.data(),mine,n,0);
            c.ring_allgather_mesh(mine,dst,n*2,0);
            for(int i=0;i<4*n;++i)assert(dst[i]==6000+4*(i%997));
            expected+=2*((2*n+cap-1)/cap);
            assert(c.ring_expected_seq_==expected && c.next_slot_==(expected&1));
        }
        if(!r)printf("24 rounds, %d transfers per rank, in-place and disjoint OK\n",expected);
    });
    for(auto& x:t)x.join();
}
'''
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    (p/'m.cpp').write_text(cpu)
    sp.run(['g++','-std=c++20','-O2','-pthread','-fsanitize=undefined','-fno-sanitize-recover=all',
            str(p/'m.cpp'),'-o',str(p/'m')],check=True,timeout=20)
    sp.run([p/'m'],check=True,timeout=8)
