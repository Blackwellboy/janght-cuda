"""Run the host Lt selector with two heuristic results and opposite rank timings."""
from pathlib import Path
import subprocess
import tempfile


STUBS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
using cublasLtHandle_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;
using cudaEvent_t = void*;
using cudaStream_t = void*;
using cudaStreamCaptureStatus = int;
using cublasStatus_t = int;
using cublasOperation_t = int;
using cublasLtMatmulMatrixScale_t = int;
using cublasLtMatmulAlgo_t = int;
using cudaDataType_t = int;
using __nv_bfloat16 = uint16_t;
struct cublasLtMatmulHeuristicResult_t { int algo; };
enum { CUBLAS_STATUS_SUCCESS=0, cudaSuccess=0, cudaStreamCaptureStatusNone=0,
       CUDA_R_32F, CUDA_R_16BF, CUDA_R_8F_E4M3, CUBLAS_OP_T, CUBLAS_OP_N,
       CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, CUBLASLT_REDUCTION_SCHEME_NONE };
#define cublasLtMatmulDescCreate(...) 0
#define cublasLtMatmulDescSetAttribute(...)
#define cublasLtMatmulDescDestroy(...)
#define cublasLtMatrixLayoutCreate(...)
#define cublasLtMatrixLayoutDestroy(...)
#define cublasLtMatmulPreferenceCreate(...)
#define cublasLtMatmulPreferenceSetAttribute(...)
#define cublasLtMatmulPreferenceDestroy(...)
#define cudaStreamIsCapturing(...) 0
#define cudaStreamSynchronize(...) 0
#define cudaEventCreate(...) 0
#define cudaEventRecord(...)
#define cudaEventDestroy(...)
#define cudaEventSynchronize(...) 0
int fastest, chosen, timings;
#define cublasLtMatmulAlgoGetHeuristic(h,d,a,b,c,e,p,n,list,count) \
    ((list)[0].algo=1, (list)[1].algo=2, *(count)=2, 0)
#define cublasLtMatmul(h,d,alpha,w,a,x,b,beta,y,c,z,e,algo,...) (chosen=*(algo), 0)
int cudaEventElapsedTime(float* ms, void*, void*) {
    ++timings;
    *ms = chosen == fastest ? 1.f : 2.f;
    return 0;
}
"""


def test_replicated_lt():
    root = Path(__file__).resolve().parents[1]
    header = (root / "include/ling33_weights.h").read_text()
    loader = (root / "src/weights/ling33_weights.cpp").read_text()
    kernel = (root / "src/kernels/ling33_mxfp8.cu").read_text()
    weight = ""
    for name in ("Int4Linear", "Mxfp8Linear"):
        start = header.index(f"struct {name} {{")
        weight += header[start:header.index("\n};", start) + 3] + "\n"
    start = kernel.index("struct LtAlgoKey {")
    selector = kernel[start:kernel.index("\n}", kernel.index("return ok;", start)) + 2]
    dispatch = [line.strip()[4:-3] for line in kernel.splitlines()
                if line.strip().startswith("if (run_cublaslt_mxfp8(")]
    labels = "\n".join(line for line in loader.splitlines() if ".replicated =" in line)
    program = STUBS + weight + r"""
struct Mxfp8Workspace { void *cublaslt, *d_ws; size_t ws_bytes = 0; uint8_t *d_act_fp8, *d_act_sc; };
""" + selector + r"""
int main() {
    uint8_t byte = 0;
    for (int world : {1, 2}) {
        struct { struct { Mxfp8Linear qkvg_fp8, idx_wq_b_fp8; } mla; } lw;
        struct { Mxfp8Linear qkvg_fp8; } dl;
        struct { Mxfp8Linear target_proj_fp8; } dspark;
""" + labels + r"""
        for (int rank = 0; rank < world; ++rank) {
            fastest = rank ? 1 : 2;
            Mxfp8Workspace ws{&byte, &byte};
            void* stream = nullptr;
            __nv_bfloat16* d_y = nullptr;
            const uint8_t* w_sc_swz = &byte;
            auto check = [&](Mxfp8Linear w, int N, int K, bool shared) {
                bool tune = world == 1 || !shared;
                timings = 0;
                for (int M_pad16 : {32, 256, 2048, 32}) {
                    assert(""" + dispatch[0] + r""");
                    assert(chosen == (tune && timings ? fastest : 1));
                }
                assert(timings == (tune ? 2 : 0));
            };
            g_lt_cache.clear();
            check(lw.mla.qkvg_fp8, 2112 + 64 / world, 4096, true);
            check({}, 4096, 1536, false); // sharded, same dimensions
            if (world == 1) g_lt_cache.clear();
            check(lw.mla.idx_wq_b_fp8, 4096, 1536, true);
            g_lt_cache.clear();
            check(dl.qkvg_fp8, 2112 + 64 / world, 4096, true);
            check(dspark.target_proj_fp8, 4096, 12288, true);
        }
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "selector"
        subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                       input=program, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_replicated_lt()
