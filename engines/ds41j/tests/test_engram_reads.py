"""CPU-only. Compile the tree's Engram reader, substituting only kernel I/O in the ring tests."""
from pathlib import Path
import tempfile,subprocess as sp,os
root=Path(__file__).resolve().parents[1]
src=(root/'src/engram/ds41j_engram.cpp').read_text()
u=(root/'src/model/ds41j_engine.cu').read_text()
fixture=(root/'tests/engram_read_fixture.cpp').read_text()
# Exercise real setup refusal via the syscall wrapper, or stand in for kernel
# queue maps. The fake ring consumes at most one entry per call and can return
# completions in reverse order. No accelerator, device or network calls.
ring=r'''
    uint32_t head=0,tail=0,mask=511,read=0,ready=0;
    uint32_t idx[512]{};
    bool init(size_t size) {
        if (!std::getenv("MOCK_RING")) return false;
        sq_array=idx; sq_head=&head; sq_tail=&tail; sq_mask=cq_mask=&mask;
        cq_head=&read; cq_tail=&ready;
        reg_buf=new uint8_t[size]{};
        sqes=new io_uring_sqe[512]{};
        cqes=new io_uring_cqe[512]{};
        ring_fd=42;
        return true;
    }
    void destroy() {
        delete[] sqes;delete[] cqes;delete[] reg_buf;
        sqes=nullptr;cqes=nullptr;reg_buf=nullptr;ring_fd=-1;
    }
    long fake_enter(uint32_t n){
        if(inject==8){errno=EIO;return -1;}
        if(!n){assert(read!=ready);return 0;}
        assert(tail-head==n);
        const uint32_t take=std::getenv("SPLIT")?1:n;
        for(uint32_t i=take;i>0;i--){
            auto& q=sqes[idx[(head+i-1)&mask]];
            auto& c=cqes[ready++ & mask];
            c.user_data=q.user_data;
            c.res=::pread(q.fd,reinterpret_cast<void*>(q.addr),q.len,q.off);
        }
        head+=take;
        return take;
    }
'''
def build(d,code,name,wrap=False):
    exe=d/name
    flags=['-Wl,--wrap=pread,--wrap=syscall'] if wrap else []
    sp.run(['g++','-std=c++17','-O1','-pthread','-I'+str(root/'include'),
        '-I'+os.environ.get('CUDA_HOME','/usr/local/cuda')+'/include',
        '-x','c++','-',*flags,'-o',exe],input=code,text=True,timeout=45,check=True)
    return exe

def run(d,exe,**config):
    env={k:v for k,v in os.environ.items() if not k.startswith('DS41') and k not in ('SPLIT','MOCK_RING','ALIGNED')}
    result=sp.run([exe],cwd=d,env={**env,'DS41J_ENGRAM_CACHE_MIB':'1',**config},timeout=30,capture_output=True,text=True)
    if result.returncode:raise AssertionError((config,result.stdout[-600:],result.stderr[-500:]))
    print(config,result.stdout.strip(),flush=True)

with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    plain=build(d,fixture+'\n'+src,'disk',True)
    run(d,plain,DS41J_ENGRAM_QUICK='0')
    run(d,plain,IMAGE_HASH='1')
    fake=src[:src.index('    bool init(size_t buf_bytes)')]+ring+src[src.index('    struct ReadReq {'):]
    fake=fake.replace('::syscall(__NR_io_uring_enter, ring_fd, submit, wait, IORING_ENTER_GETEVENTS, nullptr, 0)','fake_enter(submit)')
    fake=fake.replace('O_RDONLY | O_DIRECT','O_RDONLY').replace('probe_dio_align(impl->files[0].fd_dio)','512u')
    assert '::syscall(__NR_io_uring_enter' not in fake
    exe=build(d,fixture+'\n'+fake,'mock',True)
    for aligned,scales,quick,split in [(0,0,1,0),(0,0,0,1),(1,0,1,1),(1,1,1,0),(1,1,0,1)]:
        opts={'SPLIT':'1'} if split else {}
        if aligned:opts['ALIGNED']='1'
        run(d,exe,MOCK_RING='1',DS41J_ENGRAM_QUICK=str(quick),DS41J_ENGRAM_RESIDENT_SCALES=str(scales),**opts)
    # Compile the actual five exchange sites and the final publication guard.
    import re
    body=u[u.index('janght_rc_t Engine::finish_tables'):u.index('janght_rc_t Engine::step(')]
    assert 'allgather_small' not in body and 'comm_.bcast' not in body, "extra status exchange"
    assert u.count('finish_tables(')==5 and u.count('(void)finish_tables(')==2
    assert u.count('if (table_status_ != JANGHT_OK) return table_status_;') == 4
    assert '0x45480000' in u and 'all_ok[r] != table_protocol' in u
    assert u.index('engram::stop_reader(') < u.index('const uint8_t* h_src = (eslot')
    middle=re.search(r'if \(!read_ok && logits_mode.*?engram::stop_reader\(.*?;',u,re.S)[0]
    sites=re.findall(r'(?:auto\* first = static_cast<kernels::\w+\*>\(comm_\.send_buf\(0\)\);\s*)?if \(!engram::checked_exchange\(.*?\}\)\) (?:return|break);',u,re.S)
    assert len(sites)==5
    actual='\n'.join('case '+str(i)+': {\n'+site.replace(')) break;', ')) return;')+'\nbreak;}' for i,site in enumerate(sites))
    k=(root/'include/ds41j_kernels.h').read_text()
    rows=k[k.index('struct ShardSampleCand {'):k.index('void sample_filter_rows(')]
    score=re.search(r'struct LpStat \{[^}]+\};',u)[0]
    text=r'''
#include <array>
#include <thread>
#include <vector>
#include <cassert>
#include <atomic>
#include <cstring>
#include "ds41j_engram_status.h"
using namespace ds41j;
namespace kernels {
''' + rows + '}\n'+score+r'''
struct Mesh {
    std::atomic<int> arrived{0};
    alignas(16) unsigned char data[4][8192]{};
};
struct Comm {
    Mesh* group;
    int rank, n;
    size_t expected;
    bool drop=false;
    bool is_distributed(){return n>1;}
    int world_size(){return n;}
    size_t exchange_capacity(){return 8192;}
    void* send_buf(int){return group->data[rank];}
    void* recv_buf(int){assert(n==2);return group->data[1-rank];}
    const void* peer_recv_buf(int,int src){return group->data[src];}
    bool rdma_exchange_pinned(int,size_t bytes){
        assert(bytes==expected && bytes<=8192);
        if(drop)return false;
        ++group->arrived;
        while(group->arrived<n)std::this_thread::yield();
        return true;
    }
    bool allgather_small(const void* local,void* out,size_t bytes){
        std::memcpy(send_buf(0),local,bytes);
        if(!rdma_exchange_pinned(0,bytes))return false;
        for(int r=0;r<n;++r)std::memcpy((char*)out+r*bytes,group->data[r],bytes);
        return true;
    }
};
struct Engine {
    janght_rc_t table_status_=JANGHT_OK;
    struct {int rank;} weights_;
    struct {bool bad;bool read_failed(){return bad;}} engram_;
    Comm comm_;
    enum class LogitsMode { None, LastOnly };
    void middle(bool read_ok,LogitsMode logits_mode){
''' + middle + r'''
    }
    bool published=false;
    janght_rc_t finish_tables(janght_rc_t,size_t*);
    void sample(int path,int n_rows){
        int chunk=n_rows;
        using kernels::ShardSampleCand;
        using kernels::FilterRow;
        size_t cbytes=n_rows*sizeof(ShardSampleCand),bytes=n_rows*sizeof(FilterRow);
        auto& c=comm_;
        ShardSampleCand local_c[8]{},all_c[32]{},loc_mm[8]{},all_mm[32]{};
        std::vector<LpStat> loc(chunk+1), all_s(4*(chunk+1));
        const int id=300+c.rank;
        local_c[0].token_id=loc_mm[0].token_id=id;
        FilterRow f{}; f.n=c.rank ? 1 : -1; // normal filter fallback
        const void* orig=path==2?(void*)&f:path==4?(void*)loc.data():(void*)local_c;
        const size_t stride=path==2?sizeof(f):path==4?sizeof(LpStat):sizeof(ShardSampleCand);
        std::memcpy(c.send_buf(0),orig,stride);
        unsigned char expected[8192]{};
        std::memcpy(expected,orig,stride);
        c.expected=stride*n_rows;
        switch(path){
''' + actual + r'''
        }
        // Ordinary healthy packets, are bit-identical.
        assert(std::memcmp(expected,c.send_buf(0),c.expected)==0);
        published=true;
    }
};
''' + body + r'''
int main(int argc,char** argv){
    Mesh group;
    Engine local{};
    local.engram_.bad=true;
    local.comm_={&group,0,1};
    size_t out=5;
    assert(local.finish_tables(JANGHT_OK,&out)==JANGHT_ERR_ENGRAM && !out && !group.arrived);
    if(argc>1){
        local.weights_={1};
        local.comm_={&group,1,2,0,true};
        if(argv[1][0]=='p')local.middle(false,Engine::LogitsMode::None);
        local.sample(0,1);
        return 99;
    }
    int checks=0;
    for(int n:WORLDS)for(int path=0;path<5;++path)for(int len:{1,3,6})
    for(int mask=0;mask<(1<<n);++mask){
        Mesh shared;
        std::vector<std::thread> workers;
        for(int r=0;r<n;++r)workers.emplace_back([&,r]{
            Engine e{};
            e.weights_={r};
            e.comm_={&shared,r,n};
            e.engram_.bad=(mask>>r)&1;
            e.middle(true,Engine::LogitsMode::None);
            e.middle(!e.engram_.bad,Engine::LogitsMode::LastOnly);
            e.sample(path,len);
            size_t count=4;
            auto rc=e.finish_tables(JANGHT_OK,&count);
            assert(rc==(mask?JANGHT_ERR_ENGRAM:JANGHT_OK));
            assert(e.published==!mask && count==(mask?0:4));
        });
        for(auto& worker:workers)worker.join();
        assert(shared.arrived==n); // only the original exchange
        ++checks;
    }
    std::printf("%d cases passed, one exchange, same size\n",checks);
}
'''
    exe=build(d,text.replace('WORLDS','{2,4}'),'ranks')
    run(d,exe)
    for mode,reason in [('prompt','during prompt read'),('drop','peer exchange failed')]:
        p=sp.run([exe,mode],timeout=3,text=True,capture_output=True)
        assert p.returncode==1 and 'Rank 1:' in p.stderr and reason in p.stderr, p.stderr
