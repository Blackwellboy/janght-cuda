"""Exercise ModelWeights::load_pack with host memory and tiny tensor payloads."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CUDA = """
#pragma once
#include <cstdlib>
#include <cstring>
enum { cudaSuccess, cudaHostAllocDefault, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
template<class T> int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(malloc(n)); return !*p; }
template<class T> int cudaHostAlloc(T** p, size_t n, int) { return cudaMalloc(p,n); }
inline void cudaFree(void* p) { free(p); }
inline void cudaFreeHost(void* p) { free(p); }
inline int cudaMemcpy(void* p, const void* q, size_t n, int) { memcpy(p,q,n); return cudaSuccess; }
"""
PROBE = """
#include "ling33_weights.h"
#include <cstdlib>
#include <iostream>
int main(int argc, char** argv) {
    ling33::ModelWeights model;
    std::string err;
    if (argc == 5) {
        // Reload a JANGT pack without the channel scales of the previous pack.
        for (int i : {3, 4}) {
            if (!model.load_pack(argv[i], std::stoi(argv[1]), std::stoi(argv[2]), true, &err)) {
                std::cerr << err;
                return 1;
            }
            for (const auto& layer : model.dspark.layers)
                for (auto* w : {&layer.exp_gate, &layer.exp_up, &layer.exp_down})
                    if (bool(w->meta.has_cs) != (i == 3) || bool(w->cs) != (i == 3)) {
                        std::cerr << "Wrong channel scales after load " << i - 2 << std::endl;
                        return 2;
                    }
        }
        return 0;
    }
    bool ok = model.load_pack(".", std::stoi(argv[1]), std::atoi(argv[2]), true, argc > 3 ? nullptr : &err);
    std::cout << err;
    return ok ? 0 : 1;
}
"""


def names(draft):
    yield from "embed_tokens final_norm lm_head.q8 lm_head.sc moe.proj_meta".split()
    if draft:
        yield from "ds.target_proj.fp8 ds.target_proj.sc ds.target_norm ds.final_norm ds.markov_w1 ds.markov_w2 ds.conf_proj ds.conf_bias ds.proj_meta".split()
    for i in range(72 + 3 * draft):
        prefix = f"L{i}." if i < 72 else f"ds.L{i-72}."
        tensors = ["input_norm", "post_attn_norm"]
        linear = ["mlp.gu", "mlp.dn"] if i < 72 else ["sh.gu", "sh.dn"]
        if i >= 72 or i % 8 == 7:
            linear += ["mla.qkvg", "mla.q_b", "mla.dense"]
            tensors += ["mla.q_a_norm", "mla.kv_a_norm", "mla.w_kc", "mla.w_vc"]
            if i < 72:
                linear.append("idx.wq_b")
                tensors += "idx.wk idx.wk_gate idx.ape idx.k_norm_w idx.k_norm_b idx.weights_p".split()
        else:
            linear += ["kda.qkvfgb", "kda.o_proj"]
            tensors += "kda.q_conv kda.k_conv kda.v_conv kda.a_log kda.dt_bias kda.o_norm".split()
        tensors += [f"{w}.{ext}" for w in linear for ext in ("fp8", "sc")]
        if i >= 4:
            tensors += ["moe.router_w", "moe.router_b"]
            tensors += [f"moe.{w}.{ext}" for w in ("gate", "up", "down") for ext in ("packed", "scale", "su")]
        yield from (prefix + t for t in tensors)


def test_missing():
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        (tmp / "cuda_runtime.h").write_text(CUDA)
        (tmp / "ling33_kernels.h").touch()
        (tmp / "probe.cpp").write_text(PROBE)
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-I", tmp,
                        "-I", ROOT / "include", ROOT / "src/weights/ling33_weights.cpp",
                        tmp / "probe.cpp", "-o", tmp / "probe"], check=True)
        # The server, worker and benchmark read --tp with atoi.
        for value in ("0", "two", "-1"):
            r = subprocess.run(["./probe", "0", value], cwd=tmp, capture_output=True)
            assert r.returncode == 1 and b"--tp" in r.stdout, (value, r.returncode, r.stdout)
        for tp, rank in [(1, 0), (2, 0), (2, 1)]:
            for missing in ("", "L0.kda.q_conv", "L7.mla.w_kc", "L4.moe.router_w",
                            "with-draft", "ds.markov_w2", "ds.L2.mla.w_vc", "ds.proj_meta"):
                draft = missing == "with-draft" or missing.startswith("ds.")
                keys = [k for k in names(draft) if k != missing]
                payload = 1 << 20
                size = len(keys) * 4096
                with (tmp / f"rank{rank}.ling33").open("wb") as f:
                    f.write(struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, rank, tp, draft,
                                        len(keys), 0, payload, size, payload + size))
                    f.seek(4096)
                    for j, key in enumerate(keys):
                        f.write(struct.pack("<96sQQ24x", key.encode(), payload + j*4096, 4096))
                    f.truncate(payload + size)
                for flags in ([], ["no-error-string"]):
                    r = subprocess.run(["./probe", str(rank), str(tp), *flags], cwd=tmp, capture_output=True)
                    bad = missing not in ("", "with-draft")
                    assert r.returncode == int(bad), (tp, rank, missing, r.stdout)
                    if bad and not flags:
                        assert missing.encode() in r.stdout


if __name__ == "__main__":
    test_missing()
