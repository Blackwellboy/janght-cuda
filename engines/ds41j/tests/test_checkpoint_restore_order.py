"""Restore saved chats into several slots before the GPU has run any copy: each slot must get its own window."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
source = (root / "src/kernels/ds41j_attn_csa2.cu").read_text()
header = (root / "include/ds41j_attn.h").read_text()


def section(start, end):
    i = header.index(start)
    return header[i:header.index(end, i)]


def method(name):
    start = source.rindex("\n", 0, source.index("KvPool::" + name + "("))
    return source[start:source.index("\n}", start) + 2].replace("KvPool::", "")


code = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>
using __nv_bfloat16 = uint16_t;
using cudaStream_t = int;
#define CUDA_CHECK(x) ((void)(x))
constexpr int kNumLayers = 40, kSwaWindow = 128, kHeadDim = 512;
enum { cudaMemcpyHostToDevice };
// Like the real stream: a copy from pinned memory reads it when the copy runs, from ordinary memory when it is queued.
std::vector<std::function<void()>> queue_;
const char *pin_lo = nullptr, *pin_hi = nullptr;
int cudaMemcpyAsync(void* dst, const void* src, size_t n, int, int) {
    const char* s = static_cast<const char*>(src);
    if (s >= pin_lo && s < pin_hi) queue_.push_back([=] { std::memcpy(dst, s, n); });
    else queue_.push_back([=, v = std::vector<char>(s, s + n)] { std::memcpy(dst, v.data(), n); });
    return 0;
}
int cudaStreamSynchronize(int) {
    for (auto& f : queue_) f();
    queue_.clear();
    return 0;
}
constexpr int kPageEntries = 64;
@types@
struct KvPool {
    std::vector<SlotKvState> slots_{4};
    std::vector<uint32_t> page_refcnt_;
    std::vector<uint16_t> win, pin;
    std::vector<float> ckv, csc;
    std::vector<int32_t> cpos;
    uint16_t *d_win_ring_, *h_ring_pin_;
    float *d_carry_ckv_, *d_carry_cscore_;
    int32_t* d_carry_pos_;
    static constexpr size_t kRing = size_t(kNumLayers) * kSwaWindow * kHeadDim;
    KvPool() : win(4 * kRing), pin(kRing), ckv(4 * 3 * kHeadDim), csc(ckv), cpos(12) {
        d_win_ring_ = win.data(); h_ring_pin_ = pin.data();
        d_carry_ckv_ = ckv.data(); d_carry_cscore_ = csc.data(); d_carry_pos_ = cpos.data();
        pin_lo = reinterpret_cast<char*>(pin.data()); pin_hi = reinterpret_cast<char*>(pin.data() + kRing);
    }
    void sync_page_table(int, int) {}
    void free_slot(int s, int) { slots_[s] = {}; }
    @methods@
    bool holds(int s, uint16_t v) const {
        for (size_t i = 0; i < kRing; ++i) if (win[s * kRing + i] != v) return false;
        return true;
    }
};
KvCheckpoint saved(uint16_t v) {
    KvCheckpoint ck;
    ck.seq_len = 0;
    ck.win_ring_host.assign(KvPool::kRing, v);
    ck.carry_ckv_host.assign(3 * kHeadDim, float(v));
    ck.carry_cscore_host = ck.carry_ckv_host;
    return ck;
}
int main() {
    int errors = 0;
    for (bool pooled : {false, true}) {
        KvPool kv;
        const std::vector<int32_t> pages[4];
        for (int s = 1; s <= 3; ++s) {
            const auto ck = saved(uint16_t(100 + s));
            if (!(pooled ? kv.fork_from_detached(s, pages, ck, 0) : kv.fork_from_checkpoint(0, s, ck, 0))) return 2;
        }
        cudaStreamSynchronize(0);
        for (int s = 1; s <= 3; ++s) {
            const bool ok = kv.holds(s, uint16_t(100 + s));
            std::printf("%s chat %d from %s, slot holds %d\n", ok ? "ok  " : "FAIL", s, pooled ? "pool" : "slot", kv.win[s * KvPool::kRing] - 100);
            errors += !ok;
        }
    }
    return errors != 0;
}
"""
types = section("struct SlotKvState", "inline constexpr size_t kPageSpillBytes")
code = code.replace("@types@", types).replace("@methods@", method("fork_from_checkpoint") + method("fork_from_detached"))
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / "restore"
    subprocess.run(["c++", "-std=c++17", "-O1", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True, timeout=60)
    sys.exit(subprocess.run([exe], timeout=30).returncode)
