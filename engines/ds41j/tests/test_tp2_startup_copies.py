#!/usr/bin/env python3
"""CPU test, no GPU: takes the two startup copies between a pair of Sparks (embedding, attention weights) out of ds41j_engine.cu.
The other Spark writes straight into our receive buffer and doesn't wait for us, so a piece must not land in the buffer
that the previous piece is still being copied out of. Rank 1 is slow here; it still has to end up with rank 0's bytes."""
import pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()


def body(name, indent):
    i = s.index(f"{indent}auto {name} = [&](const void* d_src, uint8_t* d_dst, size_t rank_b) {{")
    j = s.index(f"\n{indent}}};", i)
    k = s.rindex("\n", 0, i - 1) + 1
    if "int slot" not in s[k:i]:   # a slot counter kept between calls sits right above
        k = i
    return s[k:j] + f"\n{indent}}};"


code = r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#define CUDA_CHECK(x) x
constexpr size_t kCap = 4096;
constexpr int cudaMemcpyDeviceToDevice = 0;
using Stream = std::vector<std::function<void()>>*;
thread_local bool slow;
void cudaMemcpyAsync(void* d, const void* a, size_t n, int, Stream q) { q->push_back([=] { std::memcpy(d, a, n); }); }
void cudaStreamSynchronize(Stream q) {
    if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(3));
    for (auto& f : *q) f();
    q->clear();
}
[[noreturn]] void die(const char* m) { puts(m); std::abort(); }
alignas(64) uint8_t send_[2][2][kCap], recv_[2][2][kCap];
std::atomic<int> arrived[2];
struct Comm {
    int rank, taken = 0;
    bool is_roce_tp4() { return false; }
    void allgather_bytes_gpu(const void*, uint8_t*, size_t, Stream) {}
    size_t slot_capacity() { return kCap; }
    uint8_t* d_send_bf16(int s) { return send_[rank][s]; }
    uint8_t* d_recv_bf16(int s) { return recv_[rank][s]; }
    bool rdma_exchange_pinned(int s, size_t n) {   // one-sided write + immediate: only waits for the other one's piece
        std::memcpy(recv_[rank ^ 1][s], send_[rank][s], n);
        arrived[rank ^ 1].fetch_add(1);
        while (arrived[rank].load() <= taken) std::this_thread::yield();
        ++taken;
        return true;
    }
};
long run(int copy) {
    const std::vector<size_t> sizes{5 * kCap + 160, 640, 64, 3 * kCap, 128};
    long wrong[2]{};
    arrived[0] = arrived[1] = 0;
    auto fill = [](int r, size_t i, size_t k) { return uint8_t((k / 7 + i * 31 + r * 101 + k / kCap * 13) & 255); };
    auto rank_main = [&](int r) {
        slow = r == 1;
        struct { int rank; } weights_{r};
        Comm comm_{r};
        std::vector<std::function<void()>> q;
        Stream stream_ = &q;
        std::vector<std::vector<uint8_t>> src, dst;
        for (size_t i = 0; i < sizes.size(); ++i) {
            src.emplace_back(sizes[i]);
            dst.emplace_back(2 * sizes[i]);
            for (size_t k = 0; k < sizes[i]; ++k) src[i][k] = fill(r, i, k);
        }
        if (copy == 0) {
''' + body("allgather_bytes", "        ") + r'''
            for (size_t i = 0; i < sizes.size(); ++i) allgather_bytes(src[i].data(), dst[i].data(), sizes[i]);
        } else {
''' + body("ag_startup", "            ") + r'''
            for (size_t i = 0; i < sizes.size(); ++i) ag_startup(src[i].data(), dst[i].data(), sizes[i]);
        }
        cudaStreamSynchronize(stream_);
        for (size_t i = 0; i < sizes.size(); ++i) for (int p = 0; p < 2; ++p) for (size_t k = 0; k < sizes[i]; ++k)
            wrong[r] += dst[i][p * sizes[i] + k] != fill(p, i, k);
    };
    std::thread a(rank_main, 0), b(rank_main, 1);
    a.join(); b.join();
    printf("%s: rank 0 has %ld wrong bytes, rank 1 has %ld\n", copy ? "attention weights" : "embedding", wrong[0], wrong[1]);
    return wrong[0] + wrong[1];
}
int main() { const long n = run(0) + run(1); return n != 0; }
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-pthread", src, "-o", exe], check=True)
    sp.run([exe], check=True, timeout=120)
