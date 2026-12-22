// Message-order test of RoceMesh without a GPU or a network: every rank is a thread, tests/mock_verbs delivers each queue
// pair's messages after random delays (MOCK_DELAY_US). As in the engine, a rank finishes reading a receive slot before it
// posts the next operation, and the reader is sometimes slow. Every byte of every operation is checked.
//   g++ -std=c++20 -O2 -pthread -Itests/mock_verbs -Iinclude -Isrc/comm -I<cuda>/include tests/test_mesh_order.cpp -o t
//   MOCK_DELAY_US=300 ./t [seconds=8] [seed=1]
#include "ds41j_comm_mesh.h"
#include <atomic>
#include <barrier>
#include <random>
#include <thread>
using namespace ds41j::comm;
namespace {
constexpr int W = 4;
constexpr size_t kBuf = 1u << 20;
uint8_t want(int src, int dst, uint32_t op, size_t i) { return static_cast<uint8_t>((i * 31u + op * 97u + static_cast<uint32_t>(src) * 57u + static_cast<uint32_t>(dst) * 11u) ^ (i >> 8)); }
struct Op { int kind, slot; size_t n; };   // 0 all, 1 rank 0 only, 2 scatter, 3 host control plane
}
int main(int argc, char** argv) {
    const double secs = argc > 1 ? std::atof(argv[1]) : 8.0;
    const uint32_t seed = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 1u;
    RoceMesh mesh[W];
    std::vector<uint8_t> mem[W][4];
    void *snd[W][kRoceSlots], *rcv[W][kRoceSlots], *ss[W][kCommSlots], *sr[W][kCommSlots];
    for (int r = 0; r < W; ++r) {
        mem[r][0].resize(kBuf * kRoceSlots); mem[r][1].resize(kBuf * kRoceSlots);
        mem[r][2].resize(kMeshSmallBytes * kCommSlots); mem[r][3].resize(kMeshSmallBytes * kCommSlots * W);
        for (int s = 0; s < kRoceSlots; ++s) { snd[r][s] = mem[r][0].data() + s * kBuf; rcv[r][s] = mem[r][1].data() + s * kBuf; }
        for (int s = 0; s < kCommSlots; ++s) { ss[r][s] = mem[r][2].data() + s * kMeshSmallBytes; sr[r][s] = mem[r][3].data() + s * kMeshSmallBytes * W; }
    }
    auto pick = [](struct ibv_context*, int, int) { return 1; };
    for (int rail = 0; rail < 2; ++rail) {
        MeshRailWire all[W];
        for (int r = 0; r < W; ++r) {
            if (!mesh[r].open_rail(rail ? "mock1" : "mock0", r, W, -1, pick, snd[r], rcv[r], kBuf, ss[r], sr[r])) return 2;
            all[r] = mesh[r].wire(rail);
        }
        for (int r = 0; r < W; ++r) if (!mesh[r].connect_rail(rail, all, 106)) return 2;
    }
    std::atomic<uint64_t> bad{0}, ops{0};
    std::atomic<bool> stop{false};
    std::barrier done(W);
    auto rank = [&](int me) {
        std::mt19937 same(seed), own(seed * 101u + static_cast<uint32_t>(me));   // `same`: identical op sequence on all ranks
        int small = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t op = 0;; ++op) {
            if (op % 64 == 0) {
                if (me == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > secs) stop = true;
                done.arrive_and_wait();
                if (stop) return;
            }
            Op o{static_cast<int>(same() % 8), static_cast<int>(same() % 2), 0};
            o.kind = o.kind < 5 ? 0 : o.kind - 4;
            const size_t sizes[] = {32, 200, 10240, 16384, 16640, 30724, 61440, 122880, 262144};
            o.n = sizes[same() % (o.kind == 3 ? 7 : 9)];
            const size_t st = o.kind == 3 ? kMeshSmallBytes : roce_peer_stride(o.n);
            auto* out = static_cast<uint8_t*>(o.kind == 3 ? ss[me][small] : snd[me][o.slot]);
            const auto* in = static_cast<const uint8_t*>(o.kind == 3 ? sr[me][small] : rcv[me][o.slot]);
            if (o.kind == 2) { for (int p = 0; p < W; ++p) for (size_t i = 0; i < o.n; ++i) out[p * o.n + i] = want(me, p, op, i); }
            else for (size_t i = 0; i < o.n; ++i) out[i] = want(me, 0, op, i);
            const bool ok = o.kind == 3 ? mesh[me].exchange_small(small, o.n)
                          : (o.kind == 2 ? mesh[me].post_scatter(o.slot, o.n) : mesh[me].post_all(o.slot, o.n, o.kind == 1 ? 0 : -1)) && mesh[me].wait(o.n);
            if (!ok) { std::fprintf(stderr, "rank %d: operation %u failed\n", me, op); std::_Exit(1); }
            if (own() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(own() % 400));   // slow reader
            for (int p = 0; p < W; ++p) {
                if (p == me || (o.kind == 1 && p != 0)) continue;
                const uint8_t* d = in + (o.kind == 1 ? 0 : static_cast<size_t>(p) * st);
                size_t b = 0;
                for (size_t i = 0; i < o.n; ++i) b += d[i] != want(p, o.kind == 2 ? me : 0, op, i);
                if (b && bad.fetch_add(1) < 5) std::fprintf(stderr, "rank %d op %u kind %d slot %d n %zu: %zu wrong bytes from rank %d\n", me, op, o.kind, o.slot, o.n, b, p);
            }
            if (o.kind == 3) small ^= 1;
            if (me == 0) ++ops;
        }
    };
    std::vector<std::thread> th;
    for (int r = 0; r < W; ++r) th.emplace_back(rank, r);
    for (auto& t : th) t.join();
    std::printf("%s: %llu operations, %llu fences, %llu bad parts\n", bad ? "MESH ORDER FAIL" : "MESH ORDER PASS",
                (unsigned long long)ops.load(), (unsigned long long)mesh[0].fences(), (unsigned long long)bad.load());
    std::fflush(stdout);
    std::_Exit(bad ? 1 : 0);
}
