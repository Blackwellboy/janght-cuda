// CPU only. Link real Engram with -Wl,--wrap=pread,--wrap=syscall.
#include "ds41j_engram.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
using namespace ds41j;
using namespace ds41j::engram;
extern "C" ssize_t __real_pread(int,void*,size_t,off_t);
static std::atomic<int> inject{0},hits{0};
extern "C" long __wrap_syscall(long nr,...) {
    assert(nr==__NR_io_uring_setup || nr==__NR_statx);
    errno=EPERM;
    return -1;
}
extern "C" ssize_t __wrap_pread(int fd,void* p,size_t n,off_t off){
    int m=inject.load();
    if(m && off>=512){
        ++hits;
        // The first of two rows is complete, the second one is missing.
        if(m>=9 && off==1024 && n==512)n=256;
        if(m==10 && off==1280)return 0;
        if(m==1 && hits==1){errno=EINTR;return -1;}
        if(m==2)n=std::min<size_t>(n,3);
        if(m==3){errno=EIO;return -1;}
        if(m==4)return 0;
        if(m==5 && n<=8){errno=EIO;return -1;}
    }
    return __real_pread(fd,p,n,off);
}
static std::string file(int l){
    return l?"model-00048-of-00048.safetensors":"model-00047-of-00048.safetensors";
}
static void tables(){
    for(int l=0;l<2;l++){
        std::ofstream f(file(l),std::ios::binary);
        std::string base="layers."+std::to_string(l?14:1)+".engram.embed.";
        std::string h="{\""+base+"weight\":{\"shape\":[4,256],\"data_offsets\":[0,1024]},\""+
            base+"scale\":{\"shape\":[4,8],\"data_offsets\":[1024,1056]}}";
        h.resize(504,' '); uint64_t n=h.size();
        f.write(reinterpret_cast<char*>(&n),8);f<<h;
        for(int width:{256,8})for(int i=0;i<4;i++)f<<std::string(width,char((width==8?90:40)+i+l));
    }
}
// Every n-gram stops at the first image token, itself included, and is padded from there.
static int image_hash_failures(){
    EngramHashMeta m{};m.valid=true;m.pad_id=2;
    for(int l=0;l<2;l++){
        for(int j=0;j<4;j++)m.multipliers[l][j]=1000003LL*(j+1)+l;
        for(int s=0;s<24;s++){m.primes[l][s]=10007+2*s;m.offsets[l][s]=s;}
    }
    m.token_map.resize(kImageTokenId+1);
    for(size_t i=0;i<m.token_map.size();i++)m.token_map[i]=int32_t(i);
    EngramConfig cfg{};cfg.engram_dir=".";cfg.num_workers=1;cfg.apst_keepalive_ms=0;
    tables();EngramStore store;std::string error;
    assert(store.init(m,cfg,&error));
    const int pad=2,I=kImageTokenId;
    auto rows=[&](std::vector<int32_t> hist,std::vector<int32_t> t,int sibling=-1){
        std::vector<int64_t> a(t.size()*24),b(t.size()*24);
        store.hash_span(hist.data(),t.data(),int(t.size()),a.data(),b.data(),sibling);
        a.insert(a.end(),b.begin(),b.end());return a;
    };
    // The last token's rows after a run of others must equal those with a padded history.
    auto last=[&](const std::vector<int64_t>& r){
        const size_t half=r.size()/2;
        std::vector<int64_t> o(r.begin()+half-24,r.begin()+half);
        o.insert(o.end(),r.end()-24,r.end());return o;
    };
    int bad=0;
    bad+=last(rows({pad,pad,pad},{10,11,I,12}))!=rows({pad,pad,pad},{12});
    bad+=last(rows({pad,pad,pad},{10,I,11,12}))!=rows({pad,pad,11},{12});
    bad+=last(rows({pad,pad,pad},{I,10,11,12}))!=rows({pad,10,11},{12});
    bad+=rows({10,11,I},{12})!=rows({pad,pad,pad},{12});           // image in the carried history
    bad+=rows({10,11,12},{I})!=rows({pad,pad,pad},{pad});          // the image token itself
    bad+=last(rows({pad,pad,pad},{10,11,I,12,13},3))!=rows({pad,pad,pad},{13});  // sibling drafts
    bad+=last(rows({pad,pad,pad},{9,10,11,12}))!=rows({9,10,11},{12});  // plain text is unchanged
    if(bad)std::printf("%d image n-gram failures\n",bad);
    return bad;
}
int main(){
    if(std::getenv("IMAGE_HASH"))return image_hash_failures()!=0;
    EngramHashMeta meta{};meta.valid=true;
    EngramConfig cfg{};cfg.engram_dir=".";cfg.num_workers=1;cfg.use_o_direct=std::getenv("ALIGNED")!=nullptr;
    cfg.apst_keepalive_ms=0;cfg.ram_cache_bytes=1<<20;cfg.resident_scales=0;
    bool rings=std::getenv("MOCK_RING");
    bool skip_scale=std::getenv("DS41J_ENGRAM_RESIDENT_SCALES") && *std::getenv("DS41J_ENGRAM_RESIDENT_SCALES")=='1';
    int failures=0,cases=0;
    for(int l:{0,1})for(int n:{1,64})for(int mode:{0,1,2,3,4,5,6,7,8,9,10}){
        if((mode==8&&!rings)||(mode==5&&(skip_scale||cfg.use_o_direct)))continue;
        ++cases;
        inject=0;tables();EngramStore store;std::string error;
        if(mode==7)assert(!truncate(file(l).c_str(),512+1055));
        bool started=store.init(meta,cfg,&error);
        if(mode==7){failures+=started;continue;}
        assert(started && store.stats().io_uring_active==rings);
        std::vector<int64_t> ids(n*kEngramRowsPerTok,0);
        std::vector<uint8_t> buf(n*kEngramPackedTokBytes,1);
        assert(store.fetch_packed_fp8(l,ids.data(),n,buf.data()) && buf[0]==40+l);
        if(mode==6)assert(!truncate(file(l).c_str(),512+257));
        std::fill(ids.begin(),ids.end(),1);
        if(mode>=9)for(size_t j=0;j<ids.size();++j)ids[j]=2+(j%2);
        hits=0;inject=mode;
        store.begin_prefetch_packed_fp8(l,ids.data(),n,buf.data());
        bool good=store.wait_prefetch(l);
        const bool expected=mode<3 || mode==9;
        bool valid=(expected==good) && store.read_failed()!=expected;
        for(size_t j=0;j<buf.size();++j){
            const auto at=j%kEngramPackedTokBytes;
            const auto row=at<6144?at/256:(at-6144)/8;
            const int want=expected?(at<6144?40:90)+l+ids[row]:0;
            valid&=buf[j]==want;
        }
        if(!expected){
            inject=0;
            auto prior=store.stats().cache_hits;
            valid&=!store.fetch_packed_fp8(l,ids.data(),n,buf.data());
            valid&=store.stats().cache_hits==prior;
        }
        if(!valid){++failures;std::printf("bad layer=%d rows=%d mode=%d\n",l,n,mode);}
    }
    std::printf("%d disk cases, %d failures\n",cases,failures);
    return failures!=0;
}
