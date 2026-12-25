// Runs CUDA kernels on a CPU: every thread of a block is a fiber, __syncthreads and the warp shuffles are real meeting points,
// and between two of them the threads run one after another. Lowest number first by default, highest first with cpu::reversed,
// so a missing __syncthreads shows up as a wrong result. cpu::eager lets the first threads run on as far as they can before the others move. Blocks run one at a time. For tests only: it is slow and not exact GPU arithmetic.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <setjmp.h>
#include <ucontext.h>

#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static          // one block at a time, so one copy is enough
#define __syncthreads() cpu::meet(0, cpu::n_threads)

struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct dim3 { int x, y, z; dim3(int a = 1, int b = 1, int c = 1) : x(a), y(b), z(c) {} };
static inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

using cudaStream_t = void*;
using cublasHandle_t = void*;
using cublasLtHandle_t = void*;
inline constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
template <class F> static int cudaFuncSetAttribute(F, int, int) { return 0; }
using std::max; using std::min;

struct __nv_bfloat16 { uint16_t v; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __bfloat162float(__nv_bfloat16 b) { return __uint_as_float(static_cast<uint32_t>(b.v) << 16); }
static inline __nv_bfloat16 __float2bfloat16_rn(float f) {
    if (std::isnan(f)) return {0x7FFF};
    const uint32_t u = __float_as_uint(f);
    return {static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)};
}
static inline float2 __bfloat1622float2(__nv_bfloat162 b) { return {__bfloat162float(b.x), __bfloat162float(b.y)}; }
static inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)}; }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
template <class T> static inline T __ldg(const T* p) { return *p; }
template <class T, class U> static inline T atomicAdd(T* p, U v) { T o = *p; *p = o + static_cast<T>(v); return o; }

namespace cpu {
inline bool reversed = false, eager = false;
struct Fiber { ucontext_t ctx; jmp_buf at; bool started, done; const int* gate; int gen; std::vector<char> stack; };
inline std::vector<Fiber> fibers;
inline ucontext_t home;
inline jmp_buf home_at;                         // _setjmp is much faster than swapcontext, which is only used to start a fiber
inline int now = 0, n_threads = 0;
inline const std::function<void()>* body = nullptr;
struct Meeting { int waiting = 0, gen = 0; };
inline Meeting meetings[1 + 64];                 // 0: the block, 1 + w: warp w
inline uint32_t lanes[1024][8];

inline void meet(int id, int count) {
    Meeting& m = meetings[id];
    if (++m.waiting == count) { m.waiting = 0; ++m.gen; return; }
    Fiber& f = fibers[now];
    f.gate = &m.gen; f.gen = m.gen;
    if (!_setjmp(f.at)) _longjmp(home_at, 1);
}
inline void warp_meet() { meet(1 + now / 32, 32); }
inline void entry() { (*body)(); fibers[now].done = true; _longjmp(home_at, 1); }
}  // namespace cpu

inline dim3 blockIdx, threadIdx;
alignas(16) inline uint8_t smem_raw[128 * 1024];    // the dynamic shared memory

template <class T> static inline T __shfl_xor_sync(unsigned, T v, int mask) {
    static_assert(sizeof(T) == 4, "4 bytes only");
    const int me = cpu::now;
    std::memcpy(&cpu::lanes[me][0], &v, 4);
    cpu::warp_meet();
    T o; std::memcpy(&o, &cpu::lanes[me ^ mask][0], 4);
    cpu::warp_meet();
    return o;
}

// mma.sync m16n8k16, BF16 in and F32 out: D[16, 8] += A[16, 16] @ B[16, 8]
static inline void cpu_mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int me = cpu::now, w0 = me & ~31, g = (me & 31) >> 2, t = me & 3;
    const uint32_t mine[6] = {a0, a1, a2, a3, b0, b1};
    std::memcpy(cpu::lanes[me], mine, sizeof mine);
    cpu::warp_meet();
    auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
    auto hi = [](uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); };
    auto cell = [&](int low_half, int col) {
        float s = 0.0f;
        for (int k = 0; k < 4; ++k) for (int half = 0; half < 2; ++half) {
            const uint32_t a = cpu::lanes[w0 + g * 4 + k][half * 2 + low_half], b = cpu::lanes[w0 + col * 4 + k][4 + half];
            s += lo(a) * lo(b) + hi(a) * hi(b);
        }
        return s;
    };
    const float r0 = cell(0, t * 2), r1 = cell(0, t * 2 + 1), r2 = cell(1, t * 2), r3 = cell(1, t * 2 + 1);
    cpu::warp_meet();
    d0 += r0; d1 += r1; d2 += r2; d3 += r3;
}

// kernel<<<grid, threads, smem, stream>>>(args) becomes cpu_launch(grid, threads, [&] { kernel(args); })
static void cpu_launch(dim3 grid, int threads, const std::function<void()>& fn) {
    using namespace cpu;
    fibers.resize(std::max<size_t>(fibers.size(), threads));
    n_threads = threads; body = &fn;
    for (int z = 0; z < grid.z; ++z) for (int y = 0; y < grid.y; ++y) for (int x = 0; x < grid.x; ++x) {
        for (auto& m : meetings) m = Meeting{};
        for (int i = 0; i < threads; ++i) {
            Fiber& f = fibers[i];
            f.stack.resize(64 * 1024); f.started = f.done = false; f.gate = nullptr;
            getcontext(&f.ctx);
            f.ctx.uc_stack.ss_sp = f.stack.data(); f.ctx.uc_stack.ss_size = f.stack.size(); f.ctx.uc_link = nullptr;
            makecontext(&f.ctx, entry, 0);
        }
        for (int left = threads; left > 0;) {
            bool moved = false;
            for (int k = 0; k < threads; ++k) {
                const volatile int i = reversed ? threads - 1 - k : k;
                Fiber& f = fibers[i];
                if (f.done || (f.gate && *f.gate == f.gen)) continue;
                f.gate = nullptr; now = i; moved = true;
                blockIdx = dim3(x, y, z); threadIdx = dim3(i, 0, 0);
                if (!_setjmp(home_at)) {
                    if (f.started) _longjmp(f.at, 1);
                    f.started = true;
                    swapcontext(&home, &f.ctx);
                }
                if (f.done) --left;
                if (eager) break;      // back to the first thread that can go on
            }
            if (!moved) {          // some threads have left the kernel while the others wait for them
                std::printf("STUCK: block (%d, %d, %d): %d threads wait at a __syncthreads that the others never reach\n", x, y, z, left);
                std::fflush(stdout); std::_Exit(1);
            }
        }
    }
}
