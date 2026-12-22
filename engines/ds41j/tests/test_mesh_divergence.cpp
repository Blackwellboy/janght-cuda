// RoceMesh must notice ranks that are out of step. Rank 0 does something else than ranks 1-3 in each case; every rank has to
// get an error within seconds (no wrong bytes, no 60 s timeout) and the mesh has to refuse further work.
//   g++ -std=c++20 -O2 -pthread -Itests/mock_verbs -Iinclude -Isrc/comm -I<cuda>/include tests/test_mesh_divergence.cpp -o t
#include "ds41j_comm_mesh.h"
#include <atomic>
#include <functional>
#include <thread>
using namespace ds41j::comm;
namespace {
constexpr int W = 4;
constexpr size_t kBuf = 1u << 20;
using Step = std::function<bool(RoceMesh&)>;
bool all(RoceMesh& m, int slot, size_t n, int root = -1) { return m.post_all(slot, n, root) && m.wait(n); }
bool scatter(RoceMesh& m, int slot, size_t n) { return m.post_scatter(slot, n) && m.wait(n); }

// Returns the number of ranks that did not behave as expected.
int run(const char* name, bool expect_ok, const Step& rank0, const Step& others) {
    auto* mesh = new RoceMesh[W];
    static std::vector<uint8_t> mem[W][4];
    void *snd[W][kRoceSlots], *rcv[W][kRoceSlots], *ss[W][kCommSlots], *sr[W][kCommSlots];
    for (int r = 0; r < W; ++r) {
        mem[r][0].resize(kBuf * kRoceSlots); mem[r][1].resize(kBuf * kRoceSlots);
        mem[r][2].resize(kMeshSmallBytes * kCommSlots); mem[r][3].resize(kMeshSmallBytes * kCommSlots * W);
        for (int s = 0; s < kRoceSlots; ++s) { snd[r][s] = mem[r][0].data() + s * kBuf; rcv[r][s] = mem[r][1].data() + s * kBuf; }
        for (int s = 0; s < kCommSlots; ++s) { ss[r][s] = mem[r][2].data() + s * kMeshSmallBytes; sr[r][s] = mem[r][3].data() + s * kMeshSmallBytes * W; }
    }
    auto pick = [](struct ibv_context*, int, int) { return 1; };
    for (int rail = 0; rail < 2; ++rail) {
        MeshRailWire wires[W];
        for (int r = 0; r < W; ++r) {
            if (!mesh[r].open_rail(rail ? "mock1" : "mock0", r, W, -1, pick, snd[r], rcv[r], kBuf, ss[r], sr[r])) std::_Exit(2);
            wires[r] = mesh[r].wire(rail);
        }
        for (int r = 0; r < W; ++r) if (!mesh[r].connect_rail(rail, wires, 106)) std::_Exit(2);
    }
    std::atomic<int> wrong{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int me = 0; me < W; ++me) th.emplace_back([&, me] {
        RoceMesh& m = mesh[me];
        bool ok = all(m, 0, 10240) && scatter(m, 1, 61440);           // in step first
        ok = ok && (me == 0 ? rank0 : others)(m);
        ok = ok && all(m, 0, 122880) && m.exchange_small(0, 64);      // a rank may only notice at its next exchange
        if (ok != expect_ok || m.healthy() != expect_ok) ++wrong;
        if (!expect_ok && (m.post_all(1, 64) || m.exchange_small(1, 64))) ++wrong;
    });
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool late = s > 10.0;
    std::printf("  %-34s %s  %.2f s, %d of %d ranks wrong\n", name, wrong || late ? "FAIL" : "ok", s, wrong.load(), W);
    return wrong || late ? 1 : 0;       // the meshes are not freed: mock deliveries may still be running
}
}
int main() {
    const Step a = [](RoceMesh& m) { return all(m, 0, 30720); };
    int bad = 0;
    bad += run("all in step", true, a, a);
    bad += run("scatter against all-gather", false, [](RoceMesh& m) { return scatter(m, 0, 30720); }, a);
    bad += run("same rails, other length", false, [](RoceMesh& m) { return all(m, 0, 30784); }, a);
    bad += run("one rail against two (16383/16384)", false, [](RoceMesh& m) { return all(m, 0, 16383); }, [](RoceMesh& m) { return all(m, 0, 16384); });
    bad += run("other slot", false, [](RoceMesh& m) { return all(m, 1, 30720); }, a);
    bad += run("broadcast against all-gather", false, [](RoceMesh& m) { return all(m, 0, 30720, 0); }, a);
    bad += run("one operation skipped", false, [](RoceMesh&) { return true; }, a);
    bad += run("one operation extra", false, [&](RoceMesh& m) { return a(m) && all(m, 1, 122880); }, a);
    std::printf("%s\n", bad ? "MESH DIVERGENCE FAIL" : "MESH DIVERGENCE PASS");
    std::fflush(stdout);
    std::_Exit(bad ? 1 : 0);
}
