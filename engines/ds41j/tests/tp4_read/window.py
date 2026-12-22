"""Mock one tagged BF16 lane per KV row, retaining the production gather and copy offsets."""
import os
from pathlib import Path
import subprocess as sp
import tempfile
root=Path(__file__).resolve().parents[2]
def run(ref):
    def load(name):
        if not ref: return (root/name).read_text()
        return sp.check_output(['git','show',ref+':engines/ds41j/'+name],cwd=root,text=True)
    e=load('src/model/ds41j_engine.cu')
    a=load('src/kernels/ds41j_attn_csa2.cu')
    assert 'q_pos - kSwaWindow + 1' in a and 'kp >= seg_start_pos && kp < seg_start_pos + seg_len' in a
    assert 'const int m_off = M - n_write;' in a and 'const int n_write = min(M, kSwaWindow);' in a
    assert 'if (h == 1) attn::kv_commit_swa_ring(kv_pool_, slot_idx, l, d_kv_win_, start_pos, M,' in e
    assert 'const int back = std::min(g0, kSwaWindow);' in e
    at=e.index('if (own_heads && kv_tail_ && M_h_loc')
    gather=e[at:e.index('if (need_x)',at)]
    code=r'''
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <vector>
#include <array>
using __nv_bfloat16=unsigned short;
using T=__nv_bfloat16;
constexpr int kHeadDim=1,W=4,kSwaWindow=128;
constexpr int stream_comm_=0,cudaMemcpyDeviceToDevice=1;
#define CUDA_CHECK(expr) expr
void cudaMemcpyAsync(T* dst,T* src,size_t bytes,int,int){std::memcpy(dst,src,bytes);}
T tag(int p){return 1+(p%65534);}
struct Wire {
    T* base; int start,rank,h,b,tx=0;
    void allgather_bf16(T* src,T* dst,size_t n,int){
        assert(n<=size_t(b)&&src==base+(h*4+rank+1)*b-n);
        tx=int(n);
        for(int r=0;r<4;++r)for(size_t j=0;j<n;++j){
            T v=tag(start+(h*4+r+1)*b-int(n)+int(j));
            if(r==rank)assert(src[j]==v);
            dst[r*n+j]=v;
        }
    }
};
int main(){
    int count=0,halves=0,negative=0;
    for(int M=512;M<=16384;M+=8){
      for(int start: {0,1,63,127,128,129,8191,229023,390017,1048576-M-17})
      for(bool kv_tail_:{false,true}){
        int tx[2]={};
        for(int rank=0;rank<W;++rank){
          ++count;
          const bool own_heads=true;int M_h=M/2,M_h_loc=M_h/W;
          std::vector<T> win(M,0),tail(4*128);
          T* d_kv_win_=win.data();T* d_kv_tail_=tail.data();
          std::array<T,128> ring{};
          auto write=[&](int pos,T v){ring[pos&127]=v;};
          for(int i=std::max(0,start-128);i<start;++i)write(i,tag(i));
          for(int h=0;h<2;++h){
            const int g0=h*M_h+rank*M_h_loc;
            for(int j=g0;j<g0+M_h_loc;++j)win[j]=tag(start+j);
            Wire comm_{d_kv_win_,start,rank,h,M_h_loc};
            '''+gather+r'''
            if(!rank)tx[h]=comm_.tx;
            assert(tx[h]==comm_.tx && tx[h]==(kv_tail_?std::min(128,M_h_loc):M_h_loc));
            ++halves;
            // The first query has the largest nonlocal dependency. Every
            // later query drops an older row and adds a local one.
            for(int j=std::max(0,g0-128);j<g0;++j)write(start+j,win[j]);
            for(int p=std::max(0,start+g0-127);p<start+g0;++p)assert(ring[p&127]==tag(p));
            for(int j=g0;j<g0+M_h_loc;++j)assert(win[j]==tag(start+j));
          }
          for(int j=M-128;j<M;++j)write(start+j,win[j]);
          for(int j=M-128;j<M;++j)assert(ring[(start+j)&127]==tag(start+j));
          // A 127-row copy would miss the first row of the checkpoint.
          if(rank!=3 && M_h_loc>=128 && kv_tail_){
            assert(win[M-128]!=0); ++negative;
          }
          const auto saved=ring;
          for(int n:{1,2,3,7,15,63,127,128,129}){
            ring=saved;
            for(int j=0;j<n;++j){
              int p=start+M+j;
              assert(ring[(p-127)&127]==tag(p-127));
              write(p,tag(p));
            }
            for(int p=start+M+n-128;p<start+M+n;++p)assert(ring[p&127]==tag(p));
          }
        }
      }
    }
    printf("PASS %d rank cases, %d half exchanges, %d remote checkpoint boundary checks\n",count,halves,negative);
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        (path/'test.cpp').write_text(code)
        sp.run(['g++','-std=c++17','-O2','-fsanitize=undefined','-fno-sanitize-recover=all',str(path/'test.cpp'),'-o',str(path/'test')],check=True,timeout=20)
        print(ref or 'current',flush=True)
        sp.run([str(path/'test')],check=True,timeout=45)
if __name__=='__main__':
    # Optional: DS41J_WINDOW_BASE=<git ref> also runs the source from that ref.
    if os.getenv('DS41J_WINDOW_BASE'): run(os.environ['DS41J_WINDOW_BASE'])
    run(None)
