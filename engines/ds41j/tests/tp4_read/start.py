"""Startup on four Sparks with one of them different, without CUDA or a network:
different settings make every Spark refuse to start, and a missing buffer turns the feature off on all four."""
from pathlib import Path
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[2]
s = (root/'src/model/ds41j_engine.cu').read_text()


def section(first, last):
    i = s.index(first)
    return s[i:s.index(last, i)]


embed = section('embed_active_    = weights_.embed;', '\n    if (!dspark_.init')
heads = section('// DS41J_SPARK_HEADS=1 (four', '\n    slots_.resize(')
policy = section('static bool exact_turns()', 'static bool may_reuse(') + section('static size_t ckpt_max(', 'static double plan_rate()')
policy += section("static int chain_min_match()", "static double chain_p(")
policy += section("static double multi_row_ms()", "static double g_multi_gain")
alloc = section('static size_t mxfp8_slab_bytes(', 'template <typename G>\nvoid Engine::gather_full_attn')
# The pack's real dimensions, but only counted: no memory is taken.
code = r'''
#include "ds41j_config.h"
#include <algorithm>
#include <array>
#include <barrier>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
using namespace ds41j;
constexpr size_t GiB = 1ULL<<30, MiB = 1ULL<<20;
static size_t align256(size_t n) { return (n + 255ULL) & ~size_t{255}; }
constexpr size_t base_bytes = 20ULL*((40+32+40)*MiB*34/32+256);
constexpr size_t need = base_bytes + 40*MiB;
constexpr int cudaSuccess=0, cudaErrorMemoryAllocation=2, kUnused=0;
using __nv_bfloat16=uint16_t;
namespace comm {constexpr int kMaxWorld=4;}
namespace kernels {template<class L> bool janght_moe_one_input(const L&, const L&){return true;}
size_t mxfp8_swizzled_scale_bytes(int n,int k){return ((n+127)&~127)*size_t(((k/32)+3)&~3);}}
struct Fake {
    bool uma=true, local=true, malformed=false, shard=true, heads=true, ce=true, rows=true, fail_embed=false, fail_parts=false, abort=false, refused=false;
    int copies=0, full=0, calls=0;
    const char *odd=nullptr;   // a setting that only this Spark has, as 0
    bool embed=false, extra=false, shared=false, tail=false;
    size_t free=18*GiB, low=18*GiB, mandatory=0;
    std::array<unsigned char,4096> storage{};
};
thread_local Fake* f;
const char* fake_env(const char* name) {
    if (f->odd && !strcmp(name,f->odd) && strstr(name,"CHAIN_OFF"))return "1";
    if (f->odd && !strcmp(name,f->odd) && strstr(name,"MIN_MATCH"))return "6";
    if (f->odd && !strcmp(f->odd,"fraction") && !strcmp(name,"DS41J_RAM_PREFIX_GIB"))return "0.0009";
    if (f->odd && !strcmp(name,f->odd) && strstr(name,"BATCH_CAP"))return "16";
    if (f->odd && !strcmp(name,f->odd) && (strstr(name,"COPY")||strstr(name,"BLOCKS")))return "1";
    if (f->odd && !strcmp(name,f->odd)) return strstr(name,"DISABLE")||strstr(name,"MESH")||strstr(name,"RAM") ? "2" : "0";
    if (!strcmp(name,"DS41J_SPARK_SHARD")) return f->shard?"1":"0";
    if (!strcmp(name,"DS41J_SPARK_HEADS")) return f->heads?"1":"0";
    if (!strcmp(name,"DS41J_DISABLE_CE_OVERLAP")) return f->ce?"0":"1";
    if (!strcmp(name,"DS41J_DISABLE_ROW_SHARD")) return f->rows?"0":"1";
    if (!strcmp(name,"DS41J_SPARK_SHARED")||!strcmp(name,"DS41J_SPARK_KV_TAIL")) return f->extra?"1":nullptr;
    return nullptr;
}
int cudaMemGetInfo(size_t* a,size_t* b){*a=f->free; *b=128*GiB;return 0;}
template<class T> int cudaMalloc(T** p,size_t n) {
    if ((n<4096 && f->fail_embed)||(n==40*MiB && f->fail_parts)||n>f->free) return 2;
    *p=reinterpret_cast<T*>(f->storage.data());f->low=std::min(f->low,f->free-=n);return 0;
}
int cudaFree(void*){return 0;}
FILE* fake_open(const char*, const char*){return nullptr;}
int fake_print(...){return 0;}
[[noreturn]] void stop(const char*){abort();}
int cudaStreamSynchronize(int){return 0;}
#define CUDA_CHECK(call) do{ if((call)!=cudaSuccess) f->abort=true; }while(0)
std::barrier syncpoint(4);
unsigned char votes[4][256];
struct Comm {
    int rank, world=4;
    bool ring_bulk_ok()const{return f->shard;}
    bool is_distributed()const{return world>1;}
    bool is_pcie_p2p()const{return false;}
    bool allgather_small(const void* a,void* b,size_t n){
        if(world<4){++f->calls;fprintf(stderr,"unexpected startup vote, %zu bytes\n",n);return false;}
        assert(n<=256);memcpy(votes[rank],a,n);syncpoint.arrive_and_wait();
        for(int r=0;r<4;++r) memcpy(static_cast<unsigned char*>(b)+r*n,votes[r],n);
        syncpoint.arrive_and_wait();++f->calls;return true;
    }
};
struct Layer {
    struct Proj {int N,K; bool valid() const{return true;}};
    Proj wq_b{8192,1280},wo_a{2048,4096},wo_b{5120,2048};
    Proj shared_w1{kMoeInterSize/4,kHiddenSize},shared_w3{kMoeInterSize/4,kHiddenSize},shared_w2{kHiddenSize,kMoeInterSize/4};
    int exp_gate=0,exp_up=0;
    bool attn_sink=true;
};
struct Embed {
    int N=4,K=64,bits=8;bool valid()const{return true;}
    const uint32_t* weight{};void *scales{},*biases{},*w_i4{},*s_i4{};
};
struct Engine {
    struct {int rank,world_size=4;bool is_uma=true;Layer layers[20];Embed embed;} weights_{};
    int stream_=0,stream_aux_=1,stream_comm_=1,engram_mode_=0,embed_vocab_off_=0,vocab_offset_=0;
    Comm comm_{};
    Embed embed_active_;
    uint8_t *d_embed_full_slab_=nullptr,*d_full_attn_slab_=nullptr,*d_full_attn_parts_=nullptr;
    uint16_t* d_kv_tail_=nullptr;
    bool own_shared_=false,kv_tail_=false;
    uint32_t fp8_x_layers_=0;
    size_t full_attn_bytes_=0;
    std::vector<int> full_attn_;
    struct {bool reuse_exact=true,enable_skeleton_sam=true;} cfg_;
    bool reading_settings_agree();
    bool alloc_full_attn(bool with_shared);
    void drop_full_attn();
    template<class T> void alloc(T** p,size_t n){assert(cudaMalloc(p,n*sizeof(T))==cudaSuccess);}
    template<class G> void gather_full_attn(bool,G&&){++f->full;full_attn_.resize(20);cudaFree(d_full_attn_parts_);d_full_attn_parts_=nullptr;}
    int run(int r){
        weights_.rank=comm_.rank=r; comm_.world=weights_.world_size;
        if(f->odd && !strcmp(f->odd,"sam")) cfg_.enable_skeleton_sam=false;
        if (f->malformed) weights_.layers[19].wo_b.K+=32;
        weights_.is_uma=f->uma;
        engram_mode_=f->local?1:2;
        if(!reading_settings_agree()){f->refused=true;return 0;}
        auto allgather_bytes=[](auto...){++f->copies;};
        EMBED_BLOCK
        f->low=std::min(f->low,f->free-=f->mandatory);
        HEADS_BLOCK
        f->embed=d_embed_full_slab_!=nullptr; f->shared=fp8_x_layers_!=0; f->tail=kv_tail_;
        return 0;
    }
};
POLICY_BLOCK
ALLOC_BLOCK
int main(){
    int failures=0;
    for (int w : {1,2}) for (int r=0;r<w;++r) for (int fail=0;fail<=1;++fail) {
        Fake x; f=&x; x.fail_embed=fail;
        Engine e; e.weights_.world_size=w;
        assert(!e.run(r));
        assert(x.calls==0 && !x.refused && !x.full && !x.shared && !x.tail);
        assert(x.copies==((w==2 && !fail)?3:0));
    }
    for (int test=0;test<42;++test){
        Fake ranks[4];
        if (test==0) ranks[3].shard=false;
        if (test==1) ranks[2].fail_embed=true;
        if (test==2) ranks[1].ce=false;
        if (test==3) ranks[2].rows=false;
        if (test==4) ranks[3].heads=false;
        if (test==5) ranks[2].fail_parts=true;
        if (test==6) for(auto& x:ranks) x.free=10*GiB+base_bytes+MiB;
        if (test==7) for(auto& x:ranks){x.free=10*GiB+need+512*MiB;x.mandatory=GiB;}
        if (test==8) for(auto& x:ranks){x.shard=x.heads=false;}
        if (test==10) ranks[1].malformed=true;
        if (test==11) ranks[3].shard=ranks[3].heads=false;
        if (test==12) for(auto& x:ranks) x.local=false;
        if (test==13) for(auto& x:ranks)x.heads=false;
        if (test==14) ranks[2].uma=false;
        if (test==15) ranks[0].free=11*GiB;
        if (test==16||test==17) for(auto& x:ranks) x.extra=true;
        if (test==17) ranks[2].extra=false;
        if (test==30||test==31) {
            // Spend the mandatory workspace first. The last rank has
            // the shared slab and staging requirement, +/- 1 MiB.
            constexpr size_t extra = 20ULL * 3 * 2304 * 5120 * 34 / 32;
            for(auto& x:ranks)x.extra=true;
            ranks[3].free=10*GiB + need + extra + (test==30?0:2*MiB) - MiB;
        }
        if (test>=18&&test<30) {
            const char* names[]={"DS41J_EXACT_TURNS","DS41J_CKPT_MAX","DS41J_RAM_PREFIX_GIB","DS41J_MESH_SPLIT","DS41J_DISABLE_SPEC","DS41J_DISABLE_GRAPHS",
                                 "DS41J_CONF_PLAN","DS41J_FORCE_K","DS41J_MULTI_COPY","DS41J_UMA_BATCH_CAP","DS41J_DSPARK_ITER_BLOCKS","fraction"};
            ranks[3].odd=names[test-18];
        }
        if (test>=32) {
            const char* names[]={"DS41J_MULTI_ROW_MS","DS41J_CHAIN_OFF","DS41J_CHAIN_MIN_MATCH","DS41J_YTREE_FORK","sam",
                                 "DS41J_CHAIN_MIN_REACH","DS41J_ITER_REACH5","DS41J_ITER_REACH10","DS41J_ITER_REACH15","DS41J_FORK_GAP"};
            ranks[3].odd=names[test-32];
        }
        std::thread th[4];
        for(int r=0;r<4;r++)th[r]=std::thread([&,r]{f=&ranks[r];Engine e;assert(!e.run(r));});
        for(auto& t:th)t.join();
        bool ok=true;
        for (auto& x:ranks){
            ok &= !x.abort && x.refused==(test==0||test==2||test==3||test==11||test==14||(test>=18&&test<30)||test>=32);   // 14: not a Spark, so it would keep another number of saved points
            if (x.refused) continue;
            ok &= x.embed==(test!=1&&test!=14) && x.copies==(x.embed?3:0);
            ok &= x.full==int(test==9||test==16||test==17||test==31) && x.shared==(test==16||test==31) && x.tail==(test==16||test==31);
            if(x.full)ok &= x.low>=10*GiB;
        }
        fprintf(stderr,"case %d %s\n",test,ok?"PASS":"FAIL");failures+=!ok;
    }
    return failures ? 1 : 0;
}
'''
for token, sub in [('EMBED_BLOCK', embed), ('HEADS_BLOCK', heads), ('ALLOC_BLOCK', alloc), ('POLICY_BLOCK', policy.replace('static const', 'const'))]:
    for a, b in [('std::getenv(', 'fake_env('), ('std::printf(', 'fake_print('), ('std::fprintf(', 'fake_print('), ('std::fopen(', 'fake_open('), (' die(', ' stop(')]:
        sub = sub.replace(a, b)
    code = code.replace(token, sub)
with tempfile.TemporaryDirectory() as t:
    path = Path(t)
    (path/'test.cpp').write_text(code)
    sp.run(['g++','-std=c++20','-pthread','-O1','-fsanitize=undefined','-fno-sanitize-recover=all',
            '-I'+str(root/'include'), str(path/'test.cpp'), '-o', str(path/'test')], check=True, timeout=20)
    raise SystemExit(sp.run([path/'test'],timeout=6).returncode)
