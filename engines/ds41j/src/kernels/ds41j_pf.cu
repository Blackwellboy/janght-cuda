#include "ds41j_pf.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
namespace ds41j::pf {
struct Arg { const char* p[8]; int64_t n[8]; int cnt; int piece; };

__global__ __launch_bounds__(256) void k_weights_l2(const Arg a) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t i = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    for (int r = 0; r < a.cnt; ++r) {
        const int64_t m = (a.n[r] + a.piece - 1) / a.piece;
        for (; i < m; i += step) {
            const int64_t o = i * a.piece;
            const int64_t left = a.n[r] - o;
            const unsigned n = static_cast<unsigned>((left < a.piece ? left : a.piece) & ~15LL);
            if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a.p[r] + o), "r"(n) : "memory");
        }
        i -= m;
    }
}

struct Cfg { bool slot[3] = {false, false, false}; int piece = 64 << 10; int blocks = 1; int64_t cap = 8 << 20; };
static const Cfg& cfg() {
    static const Cfg c = [] {
        Cfg v;
        const char* e = std::getenv("DS41J_PF");
        if (!e || !*e) e = "101,64,1,6";
        char s[8] = "000"; int kib = 64, bl = 1; double mib = 8.0;
        std::sscanf(e, "%7[01],%d,%d,%lf", s, &kib, &bl, &mib);
        for (int i = 0; i < 3 && s[i]; ++i) v.slot[i] = s[i] == '1';
        v.piece = std::max(1, kib) << 10; v.blocks = std::max(1, bl); v.cap = static_cast<int64_t>(mib * 1048576.0);
        return v;
    }();
    return c;
}
// Streams, events and the open flag belong to one GPU: in single-process PCIe TP 2/4 every rank thread has its own device.
struct Dev { cudaStream_t side = nullptr, work = nullptr; cudaEvent_t ev[2] = {}, wev[2] = {}; bool open = false, work_open = false, armed = false; };
static Dev& dev() {
    constexpr int kMaxDev = 64;
    static Dev d[kMaxDev];
    static std::once_flag once[kMaxDev];
    int i = 0;
    cudaGetDevice(&i);
    if (i < 0 || i >= kMaxDev) i = 0;
    std::call_once(once[i], [i] {
        cudaStreamCreateWithFlags(&d[i].side, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&d[i].work, cudaStreamNonBlocking);
        for (auto& e : d[i].ev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        for (auto& e : d[i].wev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    });
    return d[i];
}
static cudaStream_t side() { return dev().side; }
static cudaEvent_t ev(int i) { return dev().ev[i]; }

bool on(int slot) { return cfg().slot[slot]; }

void weights(int slot, const MxFp8Linear* const* w, int cnt, cudaStream_t main) {
    const Cfg& c = cfg();
    if (!c.slot[slot]) return;
    Arg a{}; a.piece = c.piece;
    int64_t left = c.cap;
    for (int i = 0; i < cnt && a.cnt < 7; ++i) {
        if (!w[i] || !w[i]->w_i4 || !w[i]->s_i4) continue;
        const int64_t nk = static_cast<int64_t>(w[i]->N) * w[i]->K;
        const int64_t sz[2] = {nk / 32, nk / 2};   // uint8_t scale per 32 values, then 4-bit values
        const char* p[2] = {static_cast<const char*>(w[i]->s_i4), reinterpret_cast<const char*>(w[i]->w_i4)};
        for (int j = 0; j < 2; ++j) {
            const int64_t n = std::min(sz[j], left) & ~15LL;
            if (n <= 0) continue;
            a.p[a.cnt] = p[j]; a.n[a.cnt++] = n; left -= n;
        }
    }
    if (a.cnt == 0) return;
    cudaEventRecord(ev(0), main);
    cudaStreamWaitEvent(side(), ev(0), 0);
    k_weights_l2<<<c.blocks, 256, 0, side()>>>(a);
    dev().open = true;
}

void join(cudaStream_t main) {
    Dev& d = dev();
    if (!d.open) return;
    d.open = false;
    cudaEventRecord(ev(1), side());
    cudaStreamWaitEvent(main, ev(1), 0);
}

static cudaStream_t work() { return dev().work; }
static cudaEvent_t wev(int i) { return dev().wev[i]; }

bool beside(int what) {
    static const char* const c = [] { const char* e = std::getenv("DS41J_BESIDE"); return (e && std::strlen(e) >= 3) ? e : "111"; }();
    return c[what] == '1';
}
void arm(bool on) { dev().armed = on; }
bool armed() { return dev().armed; }
cudaStream_t fork(cudaStream_t main) {
    cudaEventRecord(wev(0), main);
    cudaStreamWaitEvent(work(), wev(0), 0);
    dev().work_open = true;
    return work();
}
cudaStream_t open_work(cudaStream_t main) { return dev().work_open ? work() : main; }
void join_work(cudaStream_t main) {
    Dev& d = dev();
    if (!d.work_open) return;
    d.work_open = false;
    cudaEventRecord(wev(1), work());
    cudaStreamWaitEvent(main, wev(1), 0);
}
}  // namespace ds41j::pf
