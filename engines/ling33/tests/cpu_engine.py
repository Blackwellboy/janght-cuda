"""Builds the real engine code with a toy model for the CPU and runs one check of cpu_engine.cpp."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CUDA = """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
using cudaStream_t = void*; using cudaGraph_t = void*; using cudaGraphExec_t = void*;
enum cudaError_t { cudaSuccess, cudaErrorUnknown };
enum { cudaMemcpyDeviceToDevice, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaStreamCaptureModeThreadLocal, cudaDevAttrIntegrated };
cudaError_t cudaMalloc_(void** p, size_t n);
template <typename T> cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc_((void**)p, n); }
cudaError_t cudaFree(void* p);
cudaError_t cudaMemGetInfo(size_t* f, size_t* t);
inline cudaError_t cudaGetDevice(int*) { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int, int);
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t*) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, int) { return cudaErrorUnknown; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return cudaErrorUnknown; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, void*, void*, int) { return cudaErrorUnknown; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaErrorUnknown; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
"""
CUBLAS = """#pragma once
using cublasHandle_t = void*;
enum { CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
template <typename... A> int cublasGemmEx(A...) { return 0; }
template <typename... A> int cublasSetStream(A...) { return 0; }
"""


def run_check(check):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, text in {"cuda_runtime": CUDA, "cuda_bf16": "#pragma once\nstruct __nv_bfloat16 { unsigned short x; };",
                           "cuda_fp16": "", "cublas_v2": CUBLAS, "cublasLt": "using cublasLtHandle_t = void*;"}.items():
            (tmp / f"{name}.h").write_text(text)
        for h in (ROOT / "include").glob("*.h"):
            (tmp / h.name).write_text(h.read_text())
        # Same code, narrow rows: the real widths would only copy gigabytes of zeros.
        cfg = tmp / "ling33_config.h"
        text = cfg.read_text()
        for name, value in dict(kHidden=16, kDenseInter=16, kMoeInter=16, kNumHeads=2, kKdaHeadDim=8,
                                kQLoraRank=16, kKvLoraRank=16, kQkRopeDim=16, kIdxHeadDim=16).items():
            text, n = re.subn(rf"(constexpr int\s+{name}\s*=\s*)\d+", rf"\g<1>{value}", text)
            assert n == 1, name
        cfg.write_text(text)
        (tmp / "meminfo").write_text(f"MemFree: 1 kB\nMemAvailable: {100 << 20} kB\n")
        engine = tmp / "engine.cu"
        engine.write_text((ROOT / "src/model/ling33_engine.cu").read_text().replace("/proc/meminfo", str(tmp / "meminfo")))
        srcs = [a for s in (engine, "src/model/ling33_dspark.cu", "tests/cpu_engine.cpp") for a in ("-x", "c++", ROOT / s)]
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-w", "-pthread", "-I", tmp, *srcs, "-o", tmp / "t"], check=True)
        run = subprocess.run([tmp / "t", check], capture_output=True, text=True, timeout=60)
        print(run.stdout, run.stderr)
        assert run.returncode == 0, run.stdout + run.stderr

