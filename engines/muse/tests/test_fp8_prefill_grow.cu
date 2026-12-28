// CPU test, no GPU: the real FP8 prefill code with the CUDA calls replaced by stand-ins on host memory.
// The rows that the fused o_proj step leaves in FP8 must reach the MLP, also when a larger chunk makes the buffer grow.
//   nvcc -std=c++17 --expt-relaxed-constexpr -arch=sm_121a -cudart none -Wno-deprecated-declarations -I engines/muse/include
//        engines/muse/tests/test_fp8_prefill_grow.cu -o /tmp/t && /tmp/t
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <vector>

template <class T> static cudaError_t fake_cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::calloc(n, 1)); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
static cudaError_t fake_cudaFree(void* p) { std::free(p); return cudaSuccess; }
static cudaError_t fake_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
static cudaError_t fake_cudaDeviceSynchronize() { return cudaSuccess; }
static cudaError_t fake_cudaStreamCreateWithFlags(cudaStream_t*, unsigned) { return cudaSuccess; }
static cudaError_t fake_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
static cudaError_t fake_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
static cudaError_t fake_cudaEventCreateWithFlags(cudaEvent_t*, unsigned) { return cudaSuccess; }
static cudaError_t fake_cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
static cudaError_t fake_cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return cudaSuccess; }
static cudaError_t fake_cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
static cudaError_t fake_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
static cudaError_t fake_cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static cudaError_t fake_cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 1.0f; return cudaSuccess; }
template <class F> static cudaError_t fake_cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
static const char* fake_cudaGetErrorString(cudaError_t) { return ""; }
#define cudaMalloc fake_cudaMalloc
#define cudaFree fake_cudaFree
#define cudaMemcpy fake_cudaMemcpy
#define cudaDeviceSynchronize fake_cudaDeviceSynchronize
#define cudaStreamCreateWithFlags fake_cudaStreamCreateWithFlags
#define cudaStreamSynchronize fake_cudaStreamSynchronize
#define cudaStreamWaitEvent fake_cudaStreamWaitEvent
#define cudaEventCreateWithFlags fake_cudaEventCreateWithFlags
#define cudaEventRecord fake_cudaEventRecord
#define cudaMemsetAsync fake_cudaMemsetAsync
#define cudaEventCreate fake_cudaEventCreate
#define cudaEventDestroy fake_cudaEventDestroy
#define cudaEventSynchronize fake_cudaEventSynchronize
#define cudaEventElapsedTime fake_cudaEventElapsedTime
#define cudaFuncSetAttribute fake_cudaFuncSetAttribute
#define cudaGetErrorString fake_cudaGetErrorString
#include "../src/muse_fp8_prefill.cu"

using namespace muse;
using namespace muse::kernels;

// The first int of a buffer says what it holds.
enum : int { kOldNorm = 11, kSandwich = 22, kAct = 33 };
static std::vector<int> g_x; // what each GEMM read as X
template <class F> static cudaKernel_t kernel(F* f) { return reinterpret_cast<cudaKernel_t>(f); }
template <class T> static T arg(void** a, int i) { return *static_cast<T*>(a[i]); }

static bool no_plan, reject;
static cudaKernel_t fallback;
static int retries;

extern "C" {
unsigned __cudaPushCallConfiguration(dim3, dim3, size_t, cudaStream_t) { return 0; }
cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t*, void*) { return cudaSuccess; }
void** __cudaRegisterFatBinary(void*) { static void* h; return &h; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
char __cudaInitModule(void**) { return 0; }
void __cudaRegisterFunction(void**, const char* host, char*, const char* name, int, uint3*, uint3*, dim3*, dim3*, int*) {
    if (std::strstr(name, "k_row_fp8_fallback")) fallback = reinterpret_cast<cudaKernel_t>(const_cast<char*>(host));
}
cudaError_t __cudaGetKernel(cudaKernel_t* k, const void* f) { *k = reinterpret_cast<cudaKernel_t>(const_cast<void*>(f)); return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t f, dim3, dim3, void** a, size_t, cudaStream_t) {
    if (f == fallback) {
        ++retries;
        g_x.push_back(*arg<const int*>(a, 0));
        *arg<int*>(a, 2) = 42;  // distinct from a stale output
    }
    if (f == kernel(k_bf16_to_row_fp8_pad)) *arg<int*>(a, 1) = *arg<const int*>(a, 0);
    if (f == kernel(k_fp8_rescale_sandwich_to_fp8) && arg<bool>(a, 15)) *arg<int*>(a, 7) = kSandwich;
    if (f == kernel(k_fp8_fused_swiglu_to_row_fp8)) *arg<int*>(a, 5) = kAct;
    return cudaSuccess;
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* h) { static int x; *h = reinterpret_cast<cublasLtHandle_t>(&x); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t*, cudaDataType, uint64_t, uint64_t, int64_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t[], int* n) { *n = no_plan ? 0 : 1; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void* x, cublasLtMatrixLayout_t,
    const void*, const void*, cublasLtMatrixLayout_t, void* out, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) {
    if (reject) return CUBLAS_STATUS_NOT_SUPPORTED;
    *static_cast<int*>(out) = 42;
    g_x.push_back(*static_cast<const int*>(x)); return CUBLAS_STATUS_SUCCESS;
}
}
namespace muse::kernels { void hadamard32_bf16(const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t) {} }

static LinearWeight weight(int N, int K) {
    static int id[16]; static int n = 0;
    LinearWeight w; w.kind = QuantKind::Affine; w.bits = 6; w.N = N; w.K = K; w.d_weight = &id[n++];
    return w;
}

int main() {
    // One Spark, one layer of the real size, in the order of MuseEngine::forward_rows_body
    const int H = 6656, I = 19968;
    const LinearWeight q = weight(4096, H), ag = weight(4096, H), k = weight(256, H), v = weight(256, H), o = weight(H, 4096);
    const LinearWeight gate = weight(I, H), up = weight(I, H), down = weight(H, I);
    int norm_i[4] = {kOldNorm}, attn_i[4] = {}, act_i[4] = {};
    auto* norm = reinterpret_cast<__nv_bfloat16*>(norm_i);
    auto* attn = reinterpret_cast<__nv_bfloat16*>(attn_i);
    auto* act  = reinterpret_cast<__nv_bfloat16*>(act_i);
    int fail = 0;
    for (int M : {2048, 3000, 4096, 4096}) { // --chunk 4096: a short prompt, then longer ones
        g_x.clear();
        fp8_prefill_invalidate_x_cache();
        bool ok = fp8_prefill_qkva_overlapped(q, ag, k, v, norm, norm, norm, norm, norm, M, nullptr, &o);
        ok = ok && fp8_prefill_linear_sandwich(o, attn, norm, norm, norm, norm, M, 1e-8f, 1e-5f, false, false, true, nullptr, &gate);
        ok = ok && fp8_prefill_fused_gate_up_swiglu(gate, up, norm, act, M, false, false, nullptr, &down);
        ok = ok && fp8_prefill_linear_sandwich(down, act, norm, norm, norm, norm, M, 1e-8f, 1e-5f, false, false, true, nullptr, nullptr);
        const bool right = ok && g_x.size() == 8 && g_x[5] == kSandwich && g_x[6] == kSandwich && g_x[7] == kAct;
        std::printf("%s M=%d: gate read %d, up read %d (want %d), down read %d (want %d)\n", right ? "ok  " : "FAIL", M,
                    ok ? g_x[5] : -1, ok ? g_x[6] : -1, kSandwich, ok ? g_x[7] : -1, kAct);
        fail += !right;
    }
    // A missing plan is cached. The raw projection must still produce its
    // output on both ranks, even if the other rank has a working Lt plan.
    for (int mode : {0, 1, 2}) {
        no_plan = mode == 1;
        reject = mode == 2;
        const int m = 257;
        // The plans are remembered per weight shape, so each mode has to look them up again.
        fp8_state().plans.clear();
        fp8_state().shape_algos.clear();
        for (int repeat = 0; repeat < 2; ++repeat) {
            g_x.clear();
            retries = 0;
            fp8_prefill_invalidate_x_cache();
            bool ok = fp8_prefill_qkva_overlapped(q, ag, k, v, norm, norm, norm, norm, norm, m, nullptr, &o);
            ok = ok && fp8_prefill_linear_sandwich(o, attn, norm, norm, norm, norm, m, 1e-8f, 1e-5f, false, false, true, nullptr, &gate);
            ok = ok && fp8_prefill_fused_gate_up_swiglu(gate, up, norm, act, m, false, false, nullptr, &down);
            // Exercise each critical call even if an earlier shape failed.
            *reinterpret_cast<int*>(fp8_state().d_c0) = -1;
            Fp8PrefillRaw raw{};
            const bool raw_ok = fp8_prefill_linear_raw(down, act, m, false, raw, nullptr, nullptr);
            const bool written = raw_ok && raw.d_c0 && *reinterpret_cast<const int*>(raw.d_c0) == 42;
            if (raw_ok) fp8_prefill_finish_raw(raw, nullptr, m, H, false, false, nullptr);
            // Ordinary linear is also used for draft KV and its output is consumed unconditionally.
            const bool kv_ok = fp8_prefill_linear(k, norm, norm, nullptr, m, 1, 0, false, false, nullptr);
            ok = ok && written && kv_ok && retries == (mode ? 9 : 0) && g_x.size() == 9
                && g_x[5] == kSandwich && g_x[6] == kSandwich && g_x[7] == kAct;
            std::printf("%s %s pass %d, raw=%d KV=%d fallback launches=%d\n", ok ? "ok" : "FAIL",
                        no_plan ? "missing plan" : reject ? "rejected plan" : "normal plan",
                        repeat, written, kv_ok, retries);
            fail += !ok;
        }
    }
    return fail != 0;
}
