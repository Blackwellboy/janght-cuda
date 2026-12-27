#!/usr/bin/env python3
"""run_on_cpu.py TEST.cpp : builds a kernel test for the CPU and runs it. Needs g++ only, no GPU and no CUDA.
The test includes the engine's own .cu files (#include "kernels/hy41_mla_index.cu"); see cuda_on_cpu.h for how they run."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src", "kernels")


def closing(text, i):
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] in "({") - (text[j] in ")}")
        if not depth: return j
    sys.exit("run_on_cpu.py: unbalanced brackets")


# 8-bit and ldmatrix code cannot run here: a function that uses it stops the test when it is called
GPU_ONLY = re.compile(r"mma_fp8|ldmatrix|ld\.global\.cs\.v2|(?<!__nv_fp8)_e4m3|pack_e4m3|float2_to_fp8x2")


def without_gpu_only(text):
    out, at = [], 0
    for m in re.finditer(r"^(?:__global__|__device__)[^;{]*?\b(\w+)\([^)]*\)\s*{", text, re.M):
        if m.start() < at: continue
        end = closing(text, m.end() - 1)
        if GPU_ONLY.search(text, m.end(), end):
            out += [text[at:m.end()], f' std::printf("{m[1]} cannot run on a CPU\\n"); std::_Exit(3); }}']
            at = end + 1
    return "".join(out) + text[at:]


def convert(text):
    text = without_gpu_only(text)
    m = re.search(r"void mma_bf16_m16n8k16\([^)]*\)\s*{", text)     # the one asm block a CPU cannot skip
    if m:
        text = text[:m.end()] + " cpu_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1); }" + text[closing(text, m.end() - 1) + 1:]
    m = re.search(r"void mma_nvfp4_m16n8k64\([^)]*\)\s*{", text)
    if m:
        text = text[:m.end()] + " cpu_mma_nvfp4_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb); }" + text[closing(text, m.end() - 1) + 1:]
    m = re.search(r"uint32_t prmt_b32\([^)]*\)\s*{", text)
    if m:
        text = text[:m.end()] + " return cpu_prmt_b32(a, b, sel); }" + text[closing(text, m.end() - 1) + 1:]
    text = text.replace("extern __shared__ uint8_t smem_raw[];", "")
    text = text.replace("__shared__ alignas(16)", "alignas(16) __shared__")
    while m := re.search(r'asm volatile\(\s*"mma\.', text):            # the 8-bit products stop the test when they are reached
        text = text[:m.start()] + "cpu_no_asm()" + text[closing(text, text.index("(", m.start())) + 1:]
    out, at = [], 0
    for m in re.finditer(r"(\bk_\w+(?:<[^<>]*>)?)<<<(.*?)>>>\(", text, re.S):
        args, cut, depth = [], 0, 0
        for i, c in enumerate(m[2] + ","):
            depth += (c in "({") - (c in ")}")
            if c == "," and not depth: args.append(m[2][cut:i].strip()); cut = i + 1
        end = closing(text, m.end() - 1)
        out += [text[at:m.start()], f"cpu_launch({args[0]}, {args[1]}, [&] {{ {m[1]}{text[m.end() - 1:end + 1]}; }})"]
        at = end + 1
    return "".join(out) + text[at:]


def main():
    if len(sys.argv) != 2: sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as tmp:
        os.mkdir(f"{tmp}/kernels")
        for h in ("cublasLt.h", "cublas_v2.h", "cuda_bf16.h", "cuda_fp16.h", "cuda_fp4.h", "cuda_fp8.h", "cuda_runtime.h"):
            with open(f"{tmp}/{h}", "w") as f: f.write('#include "cuda_on_cpu.h"\n')
        for n in os.listdir(SRC):
            with open(f"{SRC}/{n}") as f, open(f"{tmp}/kernels/{n}", "w") as g: g.write(convert(f.read()))
        exe = f"{tmp}/test"
        cmd = ["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-w", "-U_FORTIFY_SOURCE", f"-I{tmp}", f"-I{HERE}", f"-I{HERE}/../include", sys.argv[1], "-o", exe]
        if subprocess.run(cmd).returncode: sys.exit(2)
        sys.exit(subprocess.run([exe]).returncode)


if __name__ == "__main__": main()
