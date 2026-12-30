"""Builds the real hy41_engine.cu, hy41_dfly2.cu and hy41_engram.cpp for the CPU with g++, no CUDA and no model needed."""
import pathlib, re, subprocess as sp

here = pathlib.Path(__file__).resolve().parent
root = here.parents[1]


def build(out, main, extra=()):
    """main: C++ source text or a path. Returns the program."""
    out = pathlib.Path(out)
    inc = out / "inc"
    inc.mkdir(exist_ok=True)
    for h in ("cuda_runtime.h", "cuda_bf16.h", "cublas_v2.h", "cublasLt.h"):
        (inc / h).write_text(f'#include "{here}/fake_cuda.h"\n')
    text = re.sub(r"//[^\n]*", "", (root / "include/hy41_kernels.h").read_text())
    have = (here / "fake_engine_parts.cpp").read_text()
    stubs = [f"void {n}({re.sub(r'= *[^,)]+', '', a)}) {{}}" for n, a in re.findall(r"^void ((?:launch|prewarm)_\w+)\((.*?)\);", text, re.M | re.S)
             if f"void {n}(" not in have]
    if "mxfp8_swz_scale_bytes" in text: stubs.append("size_t mxfp8_swz_scale_bytes(int N, int K) noexcept { return size_t(N) * K; }")
    code = '#include "hy41_engine.h"\n#include "hy41_kernels.h"\nnamespace hy41::kernels {\n' + "\n".join(stubs) + "\n}\n"
    if "struct JanghtMoeScratch" in text:   # experts smaller than NVFP4: none here
        code += "namespace hy41::kernels { void JanghtMoeScratch::init(int, int) {} void JanghtMoeScratch::destroy() {} }\n"
    if "build_runtime_shadows" in (root / "include/hy41_weights.h").read_text():   # 8-bit copies of the weights: none here
        code += "bool hy41::ModelWeights::build_runtime_shadows(bool, bool, std::string*) { return true; }\n"
    (out / "stubs.cpp").write_text(code)
    if not isinstance(main, pathlib.Path):
        (out / "main.cpp").write_text(main)
        main = out / "main.cpp"
    exe = out / "test"
    sp.run(["g++", "-std=c++17", "-O1", "-g", "-w", "-DHY41_WITH_CUDA=1", "-DMLA_MORE=" + (", const int32_t*" if "d_topk_ptr" in text else ""), "-I", inc, "-I", root / "include", "-I", here,
            "-x", "c++", main, *extra, root / "src/model/hy41_engine.cu", root / "src/model/hy41_dfly2.cu", root / "src/engram/hy41_engram.cpp",
            root / "src/server/hy41_image.cpp", here / "fake_engine_parts.cpp", out / "stubs.cpp", "-o", exe, "-lpthread"], check=True)
    return exe
