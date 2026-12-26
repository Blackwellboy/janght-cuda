// Runs CUDA kernels on a CPU: every thread of a block is a fiber, __syncthreads and the warp shuffles are real meeting points,
// and between two of them the threads run one after another. Lowest number first by default, highest first with cpu::reversed,
// so a missing __syncthreads shows up as a wrong result. cpu::eager lets the first threads run on as far as they can before the others move. Blocks run one at a time, last one first with cpu::blocks_reversed. For tests only: it is slow and not exact GPU arithmetic.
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
static inline float2 make_float2(float a, float b) { return {a,b}; }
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
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
// FP4 (e2m1) and FP8 (e4m3), as far as the FP4 kernels use them
struct __half2_raw { float x, y; };
using __half2 = __half2_raw;
using __nv_fp4x2_storage_t = uint8_t;
inline constexpr int __NV_E2M1 = 0;
static inline float cpu_e2m1(uint32_t n) { static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return (n & 8u) ? -v[n & 7u] : v[n & 7u]; }
static inline __half2_raw __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t b, int) { return {cpu_e2m1(b & 15u), cpu_e2m1(b >> 4)}; }
static inline float2 __half22float2(__half2 h) { return {h.x, h.y}; }
struct __nv_fp8_e4m3 {
    uint8_t __x = 0;
    __nv_fp8_e4m3() = default;
    explicit __nv_fp8_e4m3(float f) {            // -448 to 448, nearest even
        const int sign = f < 0 ? 128 : 0;
        f = std::fabs(f);
        const int e = std::max(-9, f > 0 ? std::ilogb(f) - 3 : -9), n = static_cast<int>(std::nearbyint(std::ldexp(f, -e)));
        __x = sign | ((e + 9) * 8 + n);
    }
    explicit operator float() const {
        const int e = (__x >> 3) & 15, m = __x & 7;
        return (__x & 128 ? -1 : 1) * (e ? std::ldexp(8.0f + m, e - 10) : std::ldexp(float(m), -9));
    }
};
static inline int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return 0; }
template <class T> static inline T __ldg(const T* p) { return *p; }
template <class T, class U> static inline T atomicAdd(T* p, U v) { T o = *p; *p = o + static_cast<T>(v); return o; }

namespace cpu {
inline bool reversed = false, eager = false, blocks_reversed = false;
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
inline void entry() {                           // a fiber stays, and runs its thread number in every later block
    for (;;) { (*body)(); Fiber& f = fibers[now]; f.done = true; if (!_setjmp(f.at)) _longjmp(home_at, 1); }
}
}  // namespace cpu

inline dim3 blockIdx, threadIdx, gridDim, blockDim;
alignas(16) inline uint8_t smem_raw[128 * 1024];    // the dynamic shared memory

static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline unsigned __ballot_sync(unsigned, bool v) {
    const int me = cpu::now;
    cpu::lanes[me][0] = v;
    cpu::warp_meet();
    unsigned o = 0;
    for (int i = 0; i < 32; ++i) o |= cpu::lanes[(me & ~31) + i][0] << i;
    cpu::warp_meet();
    return o;
}

template <class T> static inline T __shfl_xor_sync(unsigned, T v, int mask) {
    static_assert(sizeof(T) == 4, "4 bytes only");
    const int me = cpu::now;
    std::memcpy(&cpu::lanes[me][0], &v, 4);
    cpu::warp_meet();
    T o; std::memcpy(&o, &cpu::lanes[me ^ mask][0], 4);
    cpu::warp_meet();
    return o;
}

// The JANG kernels use signed bytes, or signed E4M3, and four 8x8 tiles per ldmatrix.
using __half = _Float16;
static inline float __half2float(__half v) { return v; }
static inline int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static inline int __float_as_int(float v) { return int(__float_as_uint(v)); }
static inline float __int_as_float(int v) { return __uint_as_float(v); }
struct int4 { int x, y, z, w; };
static inline int4 make_int4(int x, int y, int z, int w) { return {x,y,z,w}; }
static inline int atomicSub(int* p, int v) { return atomicAdd(p, -v); }
static inline uint32_t __funnelshift_r(uint32_t x, uint32_t y, int s) { return ((uint64_t(y) << 32) | x) >> (s & 31); }
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t sel) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i)
        out |= (uint32_t(((uint64_t(y) << 32) | x) >> (8 * ((sel >> (4*i)) & 7))) & 255u) << (8*i);
    return out;
}
static inline unsigned __shfl_sync(unsigned mask, unsigned x, int src) {
    return __shfl_xor_sync(mask, x, (cpu::now ^ src) & 31);
}
static inline void cpu_ldmatrix(uint32_t (&d)[4], const void* ptr) {
    static const void* rows[1024];
    const int me = cpu::now;
    rows[me] = ptr;
    cpu::warp_meet();
    for (int m = 0; m < 4; ++m)
        std::memcpy(&d[m], static_cast<const char*>(rows[(me & ~31) + m*8 + (me%32)/4]) + (me%4)*4, 4);
    cpu::warp_meet();
}
template<class T> static void cpu_mma8(T& d0, T& d1, T& d2, T& d3, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const int me = cpu::now, base = me & ~31;
    const uint32_t mine[] = {a[0], a[1], a[2], a[3], b0, b1};
    std::memcpy(cpu::lanes[me], mine, sizeof mine);
    cpu::warp_meet();
    static const auto lut = [] {
        std::vector<T> v(256);
        for (int i = 0; i < 256; ++i) {
            __nv_fp8_e4m3 x; x.__x = i;
            v[i] = std::is_same<T, int>::value ? T(int8_t(i)) : T(float(x));
        }
        return v;
    }();
    auto dot = [&](int half, int col) {
        T s = 0;
        for (int i = 0; i < 8; ++i) {
            auto x = cpu::lanes[base + (me & 28) + i%4][half + 2*(i/4)];
            auto y = cpu::lanes[base + 4*col + i%4][4 + i/4];
            for (int k = 0; k < 32; k += 8) s += lut[(x >> k) & 255] * lut[(y >> k) & 255];
        }
        return s;
    };
    const int c = 2*(me%4);
    d0 += dot(0,c); d1 += dot(0,c+1); d2 += dot(1,c); d3 += dot(1,c+1);
    cpu::warp_meet();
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

// mma.sync m16n8k64 on FP4 with one scale for 16 numbers: D[16, 8] += A[16, 64] @ B[64, 8]
static inline void cpu_mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    const int me = cpu::now, w0 = me & ~31, g = (me & 31) >> 2, t = me & 3;
    const uint32_t mine[8] = {a0, a1, a2, a3, b0, b1, sfa, sfb};
    std::memcpy(cpu::lanes[me], mine, sizeof mine);
    cpu::warp_meet();
    static const std::vector<float> scale = [] { std::vector<float> v(256); for (int i = 0; i < 256; ++i) { __nv_fp8_e4m3 f; f.__x = i; v[i] = float(f); } return v; }();
    static const std::vector<float> two = [] {   // the products of two pairs of numbers, added
        std::vector<float> v(65536);
        for (int i = 0; i < 65536; ++i) v[i] = cpu_e2m1(i >> 8 & 15) * cpu_e2m1(i & 15) + cpu_e2m1(i >> 12) * cpu_e2m1(i >> 4 & 15);
        return v;
    }();
    auto sf = [](uint32_t four, int i) { return scale[(four >> (8 * i)) & 255u]; };
    auto cell = [&](int low_half, int col) {
        const uint32_t(*a)[8] = &cpu::lanes[w0 + g * 4];
        const uint32_t(*b)[8] = &cpu::lanes[w0 + col * 4];
        float sum = 0.0f;
        for (int word = 0; word < 8; ++word) {
            const uint32_t x = a[word & 3][(word >> 2) * 2 + low_half], y = b[word & 3][4 + (word >> 2)];
            float s = 0.0f;
            for (int i = 0; i < 32; i += 8) s += two[((x >> i) & 255u) << 8 | ((y >> i) & 255u)];
            sum += s * sf(a[low_half][6], word >> 1) * sf(b[0][7], word >> 1);
        }
        return sum;
    };
    const float r0 = cell(0, t * 2), r1 = cell(0, t * 2 + 1), r2 = cell(1, t * 2), r3 = cell(1, t * 2 + 1);
    cpu::warp_meet();
    d0 += r0; d1 += r1; d2 += r2; d3 += r3;
}

// kernel<<<grid, threads, smem, stream>>>(args) becomes cpu_launch(grid, threads, [&] { kernel(args); })
static void cpu_launch(dim3 grid, int threads, const std::function<void()>& fn) {
    using namespace cpu;
    if (fibers.empty()) fibers.resize(1024);        // started fibers must not move
    n_threads = threads; body = &fn; gridDim = grid; blockDim = dim3(threads);
    const int blocks = grid.x * grid.y * grid.z;
    for (int nth = 0; nth < blocks; ++nth) {
        const int b = blocks_reversed ? blocks - 1 - nth : nth, x = b % grid.x, y = b / grid.x % grid.y, z = b / grid.x / grid.y;
        for (auto& m : meetings) m = Meeting{};
        for (int i = 0; i < threads; ++i) {
            Fiber& f = fibers[i];
            f.done = false; f.gate = nullptr;
            if (f.started) continue;
            f.stack.resize(64 * 1024);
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
