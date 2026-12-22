#pragma once
// Multi-process four-rank transport only. No thread and no timers on the pair path.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace ds41j::comm {
class Tp4Guard {
    using Clock = std::chrono::steady_clock;
    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
    }
    int rank_ = -1;
    std::atomic<int> fd_[4]{{-1},{-1},{-1},{-1}};
    std::atomic<unsigned> pending_{0};
    std::atomic<int64_t> boot_{0}, io_{0}, ring_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    bool stopping_ = false;
    int io_ms_ = 60000;
    void monitor() {
        std::unique_lock<std::mutex> lock(mu_);
        int gone[4]{};
        while (!cv_.wait_for(lock, std::chrono::milliseconds(50), [this]{ return stopping_; })) {
            const auto t = now();
            const auto boot = boot_.load(), io = io_.load();
            if (boot && t >= boot) fatal("startup deadline", pending_.load());
            const auto ring = ring_.load();
            if (ring && t >= ring) fatal("ring progress deadline");
            if (io && t >= io) fatal("control deadline", pending_.load());
            for (int p = 0; p < 4; ++p) {
                const int fd = fd_[p].load();
                if (fd < 0) continue;
                pollfd f{fd, POLLRDHUP, 0};
                // Allow an already queued Shutdown opcode to be consumed.
                if (poll(&f, 1, 0) > 0 && (f.revents & (POLLRDHUP|POLLHUP|POLLERR|POLLNVAL))) {
                    if (++gone[p] >= 20) fatal("closed connection", 1u << p);
                } else gone[p] = 0;
            }
        }
    }
public:
    ~Tp4Guard() { stop(); }
    void start(int rank, int startup_ms=240000, int control_ms=60000) {
        rank_ = rank;
        io_ms_ = control_ms;
        pending_.store(rank ? 1u : 14u);
        boot_.store(now() + startup_ms + (rank ? 1000 : 0));
        thread_ = std::thread([this]{ monitor(); });
    }
    void observe(int p, int fd) {
        fd_[p].store(fd);
        pending_.fetch_and(~(1u << p));
    }
    void attach(int p, int fd) {
        observe(p, fd);
        // Cover a powered-off peer even when no requests are arriving.
        // Same timing as DirectComm::Impl::watch_peer: about 13 s.
        const int one=1, idle=3, interval=2, tries=5, ms=13000;
        const timeval tx{60,0};
        if (setsockopt(fd,SOL_SOCKET,SO_KEEPALIVE,&one,sizeof(one)) ||
            setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tx,sizeof(tx)) ||
            setsockopt(fd,IPPROTO_TCP,TCP_KEEPIDLE,&idle,sizeof(idle)) ||
            setsockopt(fd,IPPROTO_TCP,TCP_KEEPINTVL,&interval,sizeof(interval)) ||
            setsockopt(fd,IPPROTO_TCP,TCP_KEEPCNT,&tries,sizeof(tries)) ||
            setsockopt(fd,IPPROTO_TCP,TCP_USER_TIMEOUT,&ms,sizeof(ms)))
            fatal("could not arm TCP watchdog",1u<<p);
    }
    void load_phase() {
        // Weight loading is much longer than one control message, and a pack on a slow or shared disk can take many minutes.
        boot_.store(now() + 1800000 + (rank_ ? 1000 : 0));
    }
    void ring_progress() { ring_.store(now()+io_ms_); }
    void ring_drained() { ring_.store(0); }
    void ready() { boot_.store(0); }
    void begin(unsigned peers) {
        pending_.store(peers, std::memory_order_relaxed);
        if (!boot_.load(std::memory_order_relaxed)) io_.store(now()+io_ms_);
    }
    void received(int p) { pending_.fetch_and(~(1u << p)); }
    void end() { io_.store(0); pending_.store(0, std::memory_order_relaxed); }
    void stop() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
    [[noreturn]] void fatal(const char* reason, unsigned mask=0) const {
        // A blocked proxy, worker or device wait cannot safely re-enter engine teardown.
        // First break every owned link so rank zero propagates failure to its siblings.
        static std::atomic_flag dying = ATOMIC_FLAG_INIT;
        if (dying.test_and_set()) for (;;) ::pause();
        for (const auto& peer : fd_) {
            int fd = peer.load();
            if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
        }
        char buf[200];
        const int n = std::snprintf(buf,sizeof(buf),
            "[ds41j TP4] rank %d: %s. pending rank(s)%s%s%s%s\n",rank_,reason,
            mask&1?" 0":"",mask&2?" 1":"",mask&4?" 2":"",mask&8?" 3":"");
        pollfd err{2,POLLOUT,0};
        if (n>0 && n<int(sizeof(buf)) && ::poll(&err,1,0)>0 && (err.revents&POLLOUT)) { auto written=::write(2,buf,n); (void)written; }
        ::_exit(70);
    }
};
} // namespace ds41j::comm
