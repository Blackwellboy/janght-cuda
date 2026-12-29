"""A tokenizer saved with sorted JSON keys must give the same prompt IDs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "engines"
DRIVER = """
#include "ENGINE_server.h"
#include <cstdio>
int main(int argc, char** argv) {
    TOKENIZER tok;
    if (!tok.load(argv[1])) return 1;
    for (auto id : tok.encode("hello hello!")) std::printf("%d ", id);
}
"""


def test_tokenizer_order():
    keep = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    vocab = {chr(i if i in keep else next(extra)): i for i in range(256)}
    pairs = [["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o"], ["Ġ", "hello"]]
    # Rule operands can look like a field name or the start of an object.
    pairs += [["v", "o"], ["vo", "c"], ["a", "b"], ["voc", "ab"], ["vocab", "s"], ["{", "{"]]
    for a, b in pairs:
        vocab[a + b] = len(vocab)
    # A token called "merges" is just a vocabulary entry.
    vocab["merges"] = len(vocab)
    want = [vocab["hello"], vocab["Ġhello"], vocab["!"]]
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name, decl in {"cuda_runtime": "using cudaStream_t = void*; using cudaEvent_t = void*; struct float2 { float x, y; };",
                           "cuda_bf16": "struct __nv_bfloat16 { unsigned short x; };", "cuda_fp16": "",
                           "cublas_v2": "using cublasHandle_t = void*;", "cublasLt": "using cublasLtHandle_t = void*;"}.items():
            (d / (name + ".h")).write_text("#pragma once\n" + decl)
        for engine, cls in [("hy41", "hy41::server::Hy41Tokenizer"), ("ling33", "ling33::Tokenizer")]:
            root = ROOT / engine
            exe, path = d / engine, d / "tokenizer.json"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", f"-D{engine.upper()}_WITH_CUDA=1",
                            "-I", d, "-I", root / "include", root / "src/server" / f"{engine}_tokenizer.cpp",
                            "-x", "c++", "-", "-o", exe], check=True, text=True,
                           input=DRIVER.replace("ENGINE", engine).replace("TOKENIZER", cls))
            for merges in (pairs, [" ".join(p) for p in pairs]):
                model = dict(type="BPE", vocab=vocab, merges=merges)
                for sort in (False, True):
                    path.write_text(json.dumps(dict(added_tokens=[], model=model), sort_keys=sort))
                    got = subprocess.check_output([exe, path], text=True)
                    if list(map(int, got.split())) != want:
                        failures.append((engine, sort, got, want))
    assert not failures, failures


if __name__ == "__main__":
    test_tokenizer_order()
