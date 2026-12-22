// CPU only, real TCP star in four children. Restrict even the wildcard bind
// to loopback. No device, pack, verbs, HTTP listener or external interface.
#include "transport.cpp"
#include <cassert>
#include <sys/wait.h>
using namespace ds41j::comm;
extern "C" int __real_bind(int, const sockaddr*, socklen_t);
extern "C" int __wrap_bind(int fd, const sockaddr* a, socklen_t len) {
    assert(len==sizeof(sockaddr_in) && a->sa_family==AF_INET);
    auto local=*reinterpret_cast<const sockaddr_in*>(a);
    local.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    return __real_bind(fd,reinterpret_cast<sockaddr*>(&local),len);
}
int main(){
    alarm(17);
    int sock=socket(AF_INET,SOCK_STREAM,0);
    sockaddr_in a{};
    a.sin_family=AF_INET;
    a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    socklen_t size=sizeof(a);
    assert(bind(sock,reinterpret_cast<sockaddr*>(&a),size)==0);
    assert(getsockname(sock,reinterpret_cast<sockaddr*>(&a),&size)==0);
    close(sock);
    for(int run=0;run<2;++run){
        pid_t kids[4]{};
        for(int r=0;r<4;r++){
            kids[r]=fork();assert(kids[r]>=0);
            if(kids[r])continue;
            alarm(7);
            if(r==3)usleep(300000);
            auto* c=new DirectComm;
            c->rank_=r;c->world_size_=4;c->transport_=TransportKind::RoceTp2;
            c->impl_=new DirectComm::Impl;
            auto& impl=*c->impl_;
            impl.guard.start(r,3000,2000);
            std::string err;
            assert(tcp_star_connect(r,4,inet_ntoa(a.sin_addr),ntohs(a.sin_port),
                                    impl.star_fd,impl.guard,&err));
            impl.guard.load_phase();
            assert(c->tcp_barrier());
            impl.guard.ready();
            if(run==0){
                if(r==2)_exit(17);
                usleep(5000000);
                _exit(99);
            }
            uint32_t op=43;
            if(r) { assert(c->recv_op(&op)); assert(op==43); }
            c->orderly_shutdown(op);
            _exit(0);
        }
        for(int r=0;r<4;r++){
            int st=0;
            assert(waitpid(kids[r],&st,0)==kids[r] && WIFEXITED(st));
            assert(WEXITSTATUS(st)==(run==0?(r==2?17:70):0));
        }
    }
    puts("PASS late worker, crash, group exit, immediate same-port restart and normal stop");
}
