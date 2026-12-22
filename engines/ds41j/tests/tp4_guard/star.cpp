// Include the transport to exercise the real control methods. No device or HCA init.
// The driver passes only preconnected private socketpairs.
#include "transport.cpp"
#include <cassert>
#include <chrono>
using namespace ds41j::comm;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    assert(argc==8);
    const std::string mode=argv[1];
    int r=atoi(argv[2]), drop=atoi(argv[3]);
    auto* c=new DirectComm;
    if(mode=="local"){
        int x=1234,y=0;
        assert(c->allgather_small(&x,&y,sizeof(x)) && y==x);
        assert(c->bcast_ctrl(&x,sizeof(x)) && c->tcp_barrier());
        _exit(0);
    }
    c->world_size_=mode=="pair" ? 2 : 4;c->rank_=r;c->transport_=TransportKind::RoceTp2;
    c->impl_=new DirectComm::Impl;
    auto& t=*c->impl_;
    if(mode=="pair"){
        t.tcp_fd=atoi(argv[r ? 4:5]);
        t.watch_peer(r);
        for(unsigned i=1;i<=4096;i++){
            uint32_t op=i;
            if(!r) assert(c->send_step(op));
            else {op=0;assert(c->recv_op(&op) && op==i);}
            if((i%64)==0)assert(c->tcp_barrier());
        }
        c->expect_close();
        _exit(0);
    }
    for(int i=0;i<4;i++)t.star_fd[i]=atoi(argv[4+i]);
#ifndef BASE
    t.guard.start(r,mode=="silent" || mode=="hidden" ? 600 : 3000,mode=="stop"?2500:400);
    for(int p=0;p<4;p++)if(t.star_fd[p]>=0)t.guard.observe(p,t.star_fd[p]);
    if(mode!="silent" && mode!="hidden")t.guard.ready();
#else
    t.watch_peer(r);
#endif
    auto gather=[&]{
        int got[4]={};
        assert(c->tcp_allgather(&r,got,sizeof(int)));
        for(int k=0;k<4;k++)assert(got[k]==k);
    };
    gather();
#ifndef BASE
    if(mode=="stalled" || mode=="progress"){
        CommRingCtrl ctrl{};
        c->h_ring_ctrl_=&ctrl;
        c->ring_active_=true;
        c->ring_expected_seq_=3;
        std::thread proxy;
        if(mode=="progress")proxy=std::thread([&]{
            for(uint64_t i=1;i<=3;i++){
                usleep(180000);
                __atomic_store_n(&ctrl.cpu_done_seq,i,__ATOMIC_RELEASE);
            }
        });
        // Neither the fault bit nor any mesh timeout can fire before publication.
        alarm(3);
        assert(c->ring_wait_idle());
        if(mode!="progress")_exit(99);
        proxy.join();
        usleep(500000); // no stale deadline
        gather(); c->expect_close(); _exit(0);
    }
    if(mode=="load"){
        t.guard.load_phase();
        if(r==3) usleep(850000); // exceeds test control_ms
        gather(); t.guard.ready();
        gather(); c->expect_close(); _exit(0);
    }
    if(mode=="stop"){
        uint32_t op=123;
        if(r==0){
            c->send_step(22);
            c->orderly_shutdown(op);
        } else {
            c->recv_op(&op);
            assert(op==22);
            if(r==2)usleep(1400000); // slow last reply before consuming Shutdown
            c->recv_op(&op);assert(op==123);
            c->orderly_shutdown(op);
        }
        _exit(0);
    }
#endif
    if(mode=="normal"){
        constexpr unsigned N=20000;
        for(int loop=0;loop<2;++loop){
            gather();
            const auto start=Clock::now();
            for(unsigned i=0;i<N;++i) {
                uint32_t msg=i;
                if(r==0)assert(c->send_step(msg));
                else {msg=~i;assert(c->recv_op(&msg));assert(msg==i);}
                if((i%64)==63)gather();
            }
            gather();
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/N;
            if(!r && loop==1){printf("%.4f\n",us);fflush(stdout);}
        }
        c->expect_close();
        _exit(0);
    }
    if(mode=="idle"){
        usleep(950000);
        gather();
        c->expect_close();
        _exit(0);
    }
    if(mode=="silent"||mode=="hidden"){
        if(r==1) {char b=0;assert(::write(t.star_fd[0],&b,1)==1);}
        else if(r==3 && mode=="hidden"){usleep(75000);_exit(17);}
        else gather();
    }
    if(mode=="partial"){
        if(r==0){char b=0;assert(::write(t.star_fd[1],&b,1)==1);}
        else {uint32_t op; c->recv_op(&op); _exit(99);}
    }
    if(mode=="drop" || mode=="fanout"){
        if(r==drop){usleep(50000);_exit(17);}
        if(mode=="fanout"){
            if(!r){usleep(140000);c->send_step(11);_exit(99);}
            uint32_t op=0;c->recv_op(&op);
            assert(op==11);
        }
    }
    if(mode=="fault" && r==2) {
#ifndef BASE
        CommRingCtrl ctrl{};ctrl.fault=2;c->h_ring_ctrl_=&ctrl;
        c->check_tp4_fault();
#endif
        _exit(99);
    }
    usleep(6000000);
    _exit(98);
}
