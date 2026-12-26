#!/usr/bin/env python3
"""CPU test, no GPU: files the system keeps in memory count as free on a Spark when the full-width reading weights are made."""
import pathlib, subprocess as sp, sys, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
CUDA = r'''
#pragma once
#include "%s/tests/cpu_engine/fake_cuda.h"
enum { cudaHostRegisterDefault = 0 };
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
// Names of our own, so that fake_cuda.h may have them too
#define cudaDevAttrIntegrated 18
#define cudaGetDevice test_get_device
#define cudaDeviceGetAttribute test_get_attribute
inline cudaError_t test_get_device(int* d) { *d = 0; return cudaSuccess; }
cudaError_t test_get_attribute(int* v, int attr, int dev);
''' % root
MAIN = r'''
#define private public
#include "hy41_weights.h"
#include "hy41_comm.h"
#undef private
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
constexpr size_t GiB = 1ULL << 30;
static size_t gpu_free, available; static int integrated; static uint32_t vote;
cudaError_t fake_malloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = gpu_free; *t = 128 * GiB; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = integrated; return cudaSuccess; }
extern "C" FILE* __real_fopen(const char*, const char*);
extern "C" FILE* __wrap_fopen(const char* name, const char* mode) {
    if (std::string(name) != "/proc/meminfo") return __real_fopen(name, mode);
    FILE* f = std::tmpfile();
    std::fprintf(f, "MemTotal: 125000000 kB\nMemFree: 1000 kB\nMemAvailable: %zu kB\n", available >> 10);
    std::rewind(f);
    return f;
}
namespace hy41::comm {
DirectComm::~DirectComm() {}
// This rank's vote is all the test needs, so end here
bool DirectComm::allgather_small(const void* mine, void*, size_t) { vote = *static_cast<const uint32_t*>(mine); return false; }
}
static uint32_t votes(size_t free_gib, size_t available_gib, int unified) {
    static uint8_t w; std::string err;
    hy41::ModelWeights m; hy41::comm::DirectComm c;
    auto& a = m.layers[0].attn.qkvl_mx; a.w_fp8 = a.sc_raw = &w; a.N = a.K = 32;
    m.tp_world_ = 2; gpu_free = free_gib * GiB; available = available_gib * GiB; integrated = unified; vote = 9;
    m.build_dp_prefill_weights(c, &err);
    return vote;
}
int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); bad += !ok; };
    check(votes(6, 20, 1) == 1, "Spark with 6 GiB free and 14 GiB of cached files: room");
    check(votes(6, 9, 1) == 0, "Spark with 9 GiB in all: no room");
    check(votes(20, 5, 1) == 1, "Spark with 20 GiB free: room");
    check(votes(6, 100, 0) == 0, "a card with its own memory: the computer's memory doesn't count");
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    for h in ("cuda_runtime.h", "cuda_bf16.h", "cublas_v2.h", "cublasLt.h"):
        (t / h).write_text(CUDA)
    (t / "main.cpp").write_text(MAIN)
    # The loader's kernels are never reached, so they may stay undefined
    sp.run(["g++", "-std=c++17", "-O1", "-w", "-DHY41_WITH_CUDA=1", "-I", t, "-I", root / "include", t / "main.cpp", root / "src/weights/hy41_weights.cpp",
            "-o", t / "test", "-lpthread", "-Wl,--wrap=fopen", "-Wl,--unresolved-symbols=ignore-all"], check=True)
    sys.exit(sp.run([t / "test"]).returncode)
