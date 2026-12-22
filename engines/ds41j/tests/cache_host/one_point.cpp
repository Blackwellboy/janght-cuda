// Run with python3 tests/cache_host/run.py one_point.cpp
#include "host.h"
#include "methods.h"
int main() {
    setenv("DS41J_CKPT_MAX", "1", 1);
    int cases=0;
    for (int world : {1,2,4}) for (int n : {1024,6274,16385})
    for (bool use_cut : {false,true}) for (int change : {0,1,2}) {
        Engine e(3);
        e.weights_.world_size=world;
        std::vector<int> doc(n,42);
        const int cut=(n-64)&~15;
        ds41_submit_opts_t opts{};
        opts.cache_breakpoint=use_cut ? cut : 0;
        uint32_t hit=0;
        assert(!e.add(1,doc,hit,{},opts));
        for (int len : {cut,n}) {
            e.kv_pool_.slot(0)={len,99};
            e.maybe_capture_checkpoint(0,true);
            e.trim_checkpoints();
        }
        e.slots_[0].state=Engine::SlotState::Decode;
        e.kv_pool_.slot(0)={n+8,99};
        e.park_or_free_slot(0,true);
        e.trim_checkpoints();
        const auto& ck=e.slots_[0].checkpoints;
        if (world==4) {
            assert(ck.size()==1);
            assert(ck.front().seq_len==(use_cut ? cut : n));
        } else assert(ck.size()==2);
        if (change==1) ++doc[cut-1];
        if (change==2) ++doc[cut];
        assert(!e.add(2,doc,hit,{},opts));
        assert(hit==((world!=4 || use_cut) && change!=1 ? uint32_t(cut) : 0u));
        ++cases;
    }
    printf("%d checkpoint retention and ownership cases passed\n",cases);
}
