"""Compile the ring kernel's scalar fallback with one simulated lane. No CUDA calls."""
from pathlib import Path
import tempfile, subprocess as sp
root=Path(__file__).resolve().parents[2]
s=(root/'src/comm/ds41j_comm_kernels.cu').read_text()
i=s.index('k_comm_ring_xchg_raw_u4(')
src=r'''
#include <cassert>
#include <cstdint>
#include <cstddef>
struct CommRingCtrl {
    uint64_t dev_seq=0,gpu_ready_seq=0,cpu_done_seq=0;
    uint32_t gpu_slot=0,gpu_nbytes=0,fault=0;
};
struct uint4 {uint32_t x,y,z,w;};
struct Lane {int x;} threadIdx{0},blockDim{1};
void __nanosleep(unsigned){}
void __syncthreads(){}
int __syncthreads_or(int a){return a;}
void __threadfence_system(){}
void atomicOr_system(uint32_t* ptr,unsigned a){*ptr|=a;}
template<bool Mesh> void '''+s[i:s.index('\n}',i)]+r'''
}
int main(){
    for (int r=0;r<4;r++) for(int ok:{0,1}) {
        CommRingCtrl c{};c.cpu_done_seq=ok;c.fault=!ok;
        uint4 data[4]={{1},{2},{3},{4}},out[3]={{99},{99},{99}};
        k_comm_ring_xchg_raw_u4<true>(nullptr,nullptr,out,data,1,&c,0,16,r,3,1);
        for(int j=0;j<3;j++)assert(out[j].x==unsigned(ok?1+j+(j>=r):99));
    }
    for (int r=0;r<2;r++) {
        CommRingCtrl c{};c.cpu_done_seq=1;uint4 a{56},b{};
        k_comm_ring_xchg_raw_u4<false>(nullptr,nullptr,&b,&a,1,&c,0,16,r,1,0);
        assert(b.x==56);
    }
}
'''
with tempfile.TemporaryDirectory() as tmp:
    exe=tmp+'/copy'
    sp.run(['g++','-std=c++17','-include','initializer_list','-x','c++','-','-o',exe],
           input=src,text=True,check=True,timeout=25)
    sp.run([exe],timeout=3,check=True)
    print("PASS scalar copy success, fault suppression across 4 ranks, pair success")
