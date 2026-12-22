"""Which pieces are read by rows, whose rows each Spark fetches, and how a prompt is cut."""
from pathlib import Path
import os
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[2]
engine = (root/'src/model/ds41j_engine.cu').read_text()
comm = (root/'src/comm/ds41j_comm_kernels.cu').read_text()


def take(s, a, b):
    start = s.index(a)
    return s[start:s.index(b, start)]


# Use one process per env setting. DirectComm caches the value on first use.
switch = take(comm, 'bool DirectComm::ring_bulk_ok()', '\n}\n') + '\n}\n'
packing = take(engine, 'auto spark_shards =', '\n    if (fetch_engram_here)')
modes = take(engine, 'const bool spark_shard = spark_shards', 'const int my_row0')
owned = take(engine, 'auto own_attention =', '// 1. Attention Prep')
assert '/*topk_row_off=*/g0' in owned and 'start_pos + g0, M_h_loc, kNumHeads' in owned
assert 'if (h == 1) attn::kv_commit_swa_ring' in owned and 'start_pos, M, stream_' in owned
assert 'start_pos + g0 - back, back' in owned
assert 'begin_engram(0, h_rows_l1_, next_M,' in engine
assert 'next_l1_slot_ == slot_idx' in engine and 'next_l1_len_  == M' in engine
assert 'next_l1_pos_  == start_pos' in engine and 'next_l1_slot_ == i' in engine
code = r'''
#include "ds41j_config.h"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <vector>
using namespace ds41j;
struct DirectComm {
    int world_size_;
    bool tp4_bulk_blocked_=false, ring_active_=true, d_ring_ctrl_=true;
    bool d_send_[2]={true,true},d_recv_[2]={true,true};
    bool is_pcie_p2p() const {return false;}
    bool ring_bulk_ok() const;
};
struct Reader {
    int size=-1;
    void begin_prefetch_packed_fp8(int,const int64_t*,int m,uint8_t*){size=m;}
};
''' + switch + r'''
int main(){
    const char* v=std::getenv("DS41J_SPARK_SHARD");
    for(int W: {1,2,4}) for(int M:{1,2,3,4,7,8,511,512,513,520,528,1016,1024,6800,6804,8184,8192,16384})
    for(int start_pos:{0,1,137,8189,393213}){
        const bool expected = M>=512 && M%(W==4?16:8)==0 &&
            ((W==2 && (!v||atoi(v)))||(W==4 && v&&atoi(v)));
        std::vector<int> owners(M);
        if(expected) assert(M/(2*W)*24%16==0);   // whole 16-byte words: no slow host exchange
        for(int rank=0;rank<W;rank++){
            DirectComm comm_{W};
            Reader engram_;
            const bool disable_ce_overlap=false,disable_row_shard=false;
            int engram_mode_=1, anchor;
            auto d_embed_full_slab_=&anchor,stream_comm_=&anchor,stream_aux_=&anchor;
            ''' + packing + modes + r'''
            assert(use_ce_overlap==expected && use_row_shard==expected);
            std::vector<int64_t> rows(M*kEngramRowsPerTok);
            std::iota(rows.begin(),rows.end(),int64_t(start_pos)*kEngramRowsPerTok);
            begin_engram(0,rows,M,nullptr);
            const bool packed = expected && W==4;
            assert(engram_.size==(packed?M_loc:M));
            if(!packed) {
                for(int i=0;i<M*kEngramRowsPerTok;++i)
                    assert(rows[i]==int64_t(start_pos)*kEngramRowsPerTok+i);
                continue;
            }
            int ring[kSwaWindow];
            auto commit=[&](int first,int count){
                for(int i=std::max(first,first+count-kSwaWindow);i<first+count;++i)
                    ring[i%kSwaWindow]=i;
            };
            commit(0,start_pos);
            for(int h:{0,1}) {
                ''' + take(owned,'const int g0 =','const __nv_bfloat16* kv0') + take(owned,'const int back =','if (back > 0)') + r'''
                commit(start_pos+g0-back,back);
                for(int m=0;m<M_h_loc;++m) {
                    int q=start_pos+g0+m;
                    owners[g0+m]++;
                    for(int b=0;b<kEngramRowsPerTok;++b)
                        assert(rows[(h*M_h_loc+m)*kEngramRowsPerTok+b]==int64_t(q)*kEngramRowsPerTok+b);
                    for(int p=std::max(0,q-127);p<start_pos+g0;++p) assert(ring[p%128]==p);
                }
                if(h==1) commit(start_pos,M);
            }
            for(int p=start_pos+M-128;p<start_pos+M;++p)assert(ring[p%128]==p);
        }
        if(expected && W==4)for(int n:owners)assert(n==1);
    }
}
'''
with tempfile.TemporaryDirectory() as t:
    p = Path(t)
    (p/'r.cpp').write_text(code)
    sp.run(['g++','-std=c++17','-O2','-fsanitize=undefined','-fno-sanitize-recover=all',
            '-I'+str(root/'include'),str(p/'r.cpp'),'-o',str(p/'r')],check=True,timeout=20)
    for v in (None,'0','1'):
        env = os.environ.copy()
        env.pop('DS41J_SPARK_SHARD',None)
        if v is not None:
            env['DS41J_SPARK_SHARD']=v
        sp.run([p/'r'],env=env,check=True,timeout=15)
piece = take(engine, 'int Engine::prefill_piece(', '\n}\n') + '\n}\n'
code = r'''
#include <algorithm>
#include <cassert>
struct Engine {
    struct { int world_size=4; } weights_;
    struct { bool ring_bulk_ok() const { return true; } } comm_;
    int max_prefill_chunk_;
    int prefill_piece(int start_pos, int end) const;
};
''' + piece + r'''
int main() {
    // Every piece of 2,048 tokens or more takes the fast path, and only one short tail can follow.
    for (int chunk : {4096, 8192, 16384}) for (int end = 1; end <= 40000; ++end) for (int from : {0, 137, 8189}) {
        Engine e; e.max_prefill_chunk_ = chunk;
        int small = 0;
        for (int at = from; at < end;) {
            const int n = e.prefill_piece(at, end);
            assert(n > 0 && n <= chunk && at + n <= end);
            assert(n % 16 == 0 || n < 2048);
            small += n < 16;
            at += n;
        }
        assert(small <= 1);
    }
}
'''
with tempfile.TemporaryDirectory() as t:
    p = Path(t)
    (p/'c.cpp').write_text(code)
    sp.run(['g++','-std=c++17','-O2',str(p/'c.cpp'),'-o',str(p/'c')],check=True,timeout=20)
    sp.run([p/'c'],check=True,timeout=30)
print('PASS row choice, Engram rows and saved window (810 combinations), and how prompts are cut')

