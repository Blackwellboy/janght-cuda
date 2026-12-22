"""CPU host-path checks with fake verbs. No devices or endpoints."""
from pathlib import Path
import subprocess as sp,tempfile,os
root=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory() as d:
    out=Path(d)
    def run(name,text,opts=None,typ='c++17'):
        cpp=out/(name+'.cpp')
        cpp.write_text(text)
        sp.run(['g++','-std='+typ,'-pthread','-O2','-o',out/name,cpp]+(opts or []),cwd=root,timeout=30,check=True)
        for _ in range(3):sp.run([out/name],timeout=10,check=True)

    # Keep the actual wait/refill code. Make only the mocked NIC reject a refill of 16.
    verbs=(root/'tests/mock_verbs/infiniband/verbs.h').read_text()
    start=verbs.index('{',verbs.index('inline int ibv_post_recv('))+1
    verbs=verbs[:start]+'''
    int size=0;for(auto* node=w;node;node=node->next)++size;
    if(size==16){errno=ENOMEM;return ENOMEM;}
'''+verbs[start:]
    (out/'infiniband').mkdir()
    (out/'infiniband/verbs.h').write_text(verbs)
    base=(root/'tests/test_mesh_divergence.cpp').read_text().split('    std::atomic<int> wrong')[0]
    replay='#include <barrier>\n#include <cassert>\n'+base+r'''
    std::barrier boundary(W);
    std::atomic<int> failed{0},healthy{0};
    std::vector<std::thread> ts;
    for(int r=0;r<W;r++)ts.emplace_back([&,r]{
        // Drain the current turn on every simulated rank before any peer sends
        // the next one. Otherwise a queued future receive can trigger refill early.
        for(int i=0;i<15;i++){
            assert(all(mesh[r],i%2,128));
            boundary.arrive_and_wait();
        }
        if(!all(mesh[r],1,128))++failed;
        if(mesh[r].healthy())++healthy;
        assert(!mesh[r].post_all(0,128));
        assert(!mesh[r].exchange_small(1,128));
    });
    for(auto& t:ts)t.join();
    printf("RX refill failure returned false on %d/4, healthy() still true on %d/4\n",failed.load(),healthy.load());
    fflush(stdout);std::_Exit(failed==4 && healthy==0?0:1);
}
}
int main(){return run("rx",true,{},{});}
'''
    run('refill',replay,['-I'+d,'-Iinclude','-Isrc/comm','-I'+os.getenv('CUDA_HOME','/usr/local/cuda')+'/include'],'c++20')
