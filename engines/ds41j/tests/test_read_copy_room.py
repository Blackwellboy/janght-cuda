#!/usr/bin/env python3
"""CPU test, no GPU: takes the check that gives back the 4-bit copy for reading prompts out of ds41j_engine.cu and runs it on
1, 2 and 4 ranks. If any rank has less left at the end of the start than heavy use takes, every rank must free its copy and forget
all pointers to it. If the loader of any rank made no copy, every rank must free its copy before DP-Heads are built."""
import pathlib, subprocess as sp, sys, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()
name = "void Engine::drop_read_copy_if_tight() {"
if name not in s:
    sys.exit("FAIL the copy is never given back")
def part(head):
    i = s.index(head)
    return s[i : s.index("\n}\n", i) + 3]
agree = "void Engine::agree_read_copy() {"
if agree not in s:
    sys.exit("FAIL one rank can keep a copy that another rank doesn't have, and the start is refused")
func = part("void Engine::free_read_copy() {") + part(agree) + part(name)
call = s.index("    drop_read_copy_if_tight();")
order = s.index("alloc_full_attn(with_shared, want_nvfp4)") < s.index("    slots_.resize(cfg_.max_slots);") < call < s.index("    initialized_ = true;")

order &= s.index("    agree_read_copy();") < s.index("const bool want_nvfp4  =")
code = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CUDA_CHECK(x) (void)(x)
namespace comm { constexpr int kMaxWorld = 4; }
[[noreturn]] void die(const char* m) { puts(m); std::abort(); }
size_t avail_now;
size_t mem_available_bytes_eng() { return avail_now; }
size_t points_max;
size_t ckpt_max(bool) { return points_max; }
constexpr size_t kCheckpointBytes = size_t(5) << 20;
int freed;
int cudaFree(void*) { ++freed; return 0; }
int cudaDeviceSynchronize() { return 0; }
struct MxFp8Linear { const uint8_t *w_nvfp4, *s_nvfp4; float nvfp4_gscale; };
struct Layer { MxFp8Linear wq_a, wq_b, wkv, wo_a, wo_b, engram_wkv, shared_w1, shared_w3, shared_w2; };
struct Weights { bool is_uma; int rank, world_size; uint8_t* d_nvfp4_slab; size_t d_nvfp4_bytes; Layer layers[40]; };
int32_t votes[4];
struct Comm {
    int n, rank, calls = 0;
    bool is_distributed() { return n > 1; }
    bool allgather_small(const void* mine, void* all, size_t b) {
        ++calls;
        std::memcpy(&votes[rank], mine, b);
        std::memcpy(all, votes, n * b);
        return true;
    }
};
struct Engine { Weights weights_; Comm comm_; struct { uint32_t max_slots; } cfg_; std::vector<int> full_attn_; void free_read_copy(); void agree_read_copy(); void drop_read_copy_if_tight(); };
''' + func + r'''
int main() {
    static uint8_t copy[8];
    int bad = 0, total = 0;
    // what heavy use takes: saved chats + 2.25 GiB. The word-row cache is in memory before the check, so it must not count
    struct { size_t points, need_mib; uint32_t slots; } sizes[] = {{160, 3104, 16}, {40, 2504, 8}, {SIZE_MAX, (24 * 2 + 160) * 5 + 2304, 2}};
    // mask: ranks that are short of memory. missing: rank whose loader made no copy
    for (auto& z : sizes) for (int heads : {0, 1}) for (int uma : {1, 0}) for (int keep : {0, 1}) for (int n : {1, 2, 4}) for (int mask = 0; mask < (1 << n); ++mask) for (int missing = -1; missing < n; ++missing) {
        keep ? setenv("DS41J_PF_DENSE_NVFP4", "1", 1) : unsetenv("DS41J_PF_DENSE_NVFP4");
        const int short_with_copy = missing < 0 ? mask : mask & ~(1 << missing);
        const bool want = uma && !heads && !keep && short_with_copy != 0;
        points_max = z.points;
        std::memset(votes, 0, sizeof votes);
        bool ok = true;
        for (int pass = 0; pass < 2; ++pass) for (int r = 0; r < n; ++r) {   // the second time with everyone's votes
            uint8_t* mine = r == missing ? nullptr : copy;
            Engine e{{uma != 0, r, n, mine, mine ? size_t(2) << 30 : 0, {}}, {n, r}, {z.slots}, std::vector<int>(heads)};
            for (auto& l : e.weights_.layers) std::fill_n(&l.wq_a, 9, MxFp8Linear{mine, mine, 1.0f});
            avail_now = (mask >> r) & 1 ? (z.need_mib << 20) - 1 : z.need_mib << 20;
            freed = 0;
            e.drop_read_copy_if_tight();
            ok &= e.comm_.calls == (uma && !heads && n > 1);
            if (!pass) continue;
            const bool gone = want && mine;
            ok &= freed == gone && (e.weights_.d_nvfp4_slab == nullptr) == (gone || !mine) && (e.weights_.d_nvfp4_bytes == 0) == (gone || !mine);
            for (auto& l : e.weights_.layers) for (auto* p = &l.wq_a; p <= &l.shared_w2; ++p)
                ok &= (p->w_nvfp4 != nullptr) == (mine && !gone) && (p->s_nvfp4 != nullptr) == (mine && !gone);
        }
        ++total; bad += !ok;
        if (!ok) std::printf("FAIL need=%zu heads=%d uma=%d keep=%d ranks=%d short=%d missing=%d\n", z.need_mib, heads, uma, keep, n, mask, missing);
    }
    // the loaders' choice: a copy stays only if every rank has one
    for (int n : {1, 2, 4}) for (int has = 0; has < (1 << n); ++has) {
        std::memset(votes, 0, sizeof votes);
        bool ok = true;
        for (int pass = 0; pass < 2; ++pass) for (int r = 0; r < n; ++r) {
            uint8_t* mine = (has >> r) & 1 ? copy : nullptr;
            Engine e{{true, r, n, mine, mine ? size_t(2) << 30 : 0, {}}, {n, r}, {16}, {}};
            for (auto& l : e.weights_.layers) std::fill_n(&l.wq_a, 9, MxFp8Linear{mine, mine, 1.0f});
            freed = 0;
            e.agree_read_copy();
            ok &= e.comm_.calls == (n > 1);
            if (!pass) continue;
            const bool stays = has == (1 << n) - 1;
            ok &= (e.weights_.d_nvfp4_slab != nullptr) == stays && freed == (mine && !stays);
            for (auto& l : e.weights_.layers) for (auto* p = &l.wq_a; p <= &l.shared_w2; ++p)
                ok &= (p->w_nvfp4 != nullptr) == stays && (p->s_nvfp4 != nullptr) == stays;
        }
        ++total; bad += !ok;
        if (!ok) std::printf("FAIL ranks=%d with a copy=%d\n", n, has);
    }
    {   // free memory unknown: leave the copy alone
        Engine e{{true, 0, 1, copy, 8, {}}, {1, 0}, {16}, {}};
        avail_now = 0; freed = 0; unsetenv("DS41J_PF_DENSE_NVFP4");
        e.drop_read_copy_if_tight();
        ++total; bad += freed != 0;
    }
    std::printf("%s %d of %d cases right\n", bad ? "FAIL" : "ok  ", total - bad, total);
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as d:
    (pathlib.Path(d) / "t.cpp").write_text(code)
    sp.run(["g++", "-std=c++17", "-w", "t.cpp", "-o", "t"], cwd=d, check=True)
    out = sp.run([pathlib.Path(d) / "t"], stdout=sp.PIPE, text=True)
print("\n".join([l for l in out.stdout.splitlines() if not l.startswith("[ds41j]")]))
print("ok  " if order else "FAIL", "checked at the end of the start")
raise SystemExit(out.returncode or not order)
