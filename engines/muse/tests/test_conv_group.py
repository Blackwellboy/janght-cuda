"""Load a one-layer bundled DFlash2 drafter using only host memory."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
#include "muse_safetensors.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "unexpected error"; }
}
int main() {
    muse::DFlash2Weights draft;
    std::string error;
    bool ok = muse::load_dflash2_weights(".", "", {}, 0, 1, draft, &error);
    if (!ok) std::fprintf(stderr, "%s\n", error.c_str());
    bool loaded = draft.cfg.present && draft.layers.size() == 1;
    draft.destroy();
    return !ok ? 1 : !loaded ? 2 : 0;
}
'''


def test_conv_group():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        subprocess.run(["g++", "-std=c++17", "-O1", "-I", ROOT / "include", "-I", cuda / "include",
                        ROOT / "src/muse_safetensors.cpp", "-x", "c++", "-", "-o", exe],
                       input=PROBE, text=True, check=True)
        folder = Path(tmp) / "dflash2"
        folder.mkdir()
        config = dict(hidden_size=64, intermediate_size=64, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=32, num_hidden_layers=1, vocab_size=8)
        for kernel, group in [(2, 16), (2, None), (0, 0), (2, 0)]:
            dc = dict(target_layer_ids=[0], conv_kernel_size=kernel)
            if group is not None:
                dc["conv_group_size"] = group
            (folder / "config.json").write_text(json.dumps(dict(config, dflash_config=dc)))
            tensors = {"fc.weight": [64, 64], "hidden_norm.weight": [64], "norm.weight": [64]}
            for name in ("input_layernorm", "post_attention_layernorm"):
                tensors[f"layers.0.{name}.weight"] = [64]
            for name in ("q", "k"):
                tensors[f"layers.0.self_attn.{name}_norm.weight"] = [32]
            for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.up", "mlp.gate", "mlp.down"):
                tensors[f"layers.0.{name}_proj.weight"] = [64, 64]
            if kernel:
                for name in ("attention_conv", "mlp_conv"):
                    tensors[f"layers.0.{name}.base_kernel"] = [2, 2, 64]
                    tensors[f"layers.0.{name}.kernel_projection.weight"] = [16, 64]
            header, size = {}, 0
            for name, shape in tensors.items():
                end = size + math.prod(shape) * 2
                header[name] = dict(dtype="BF16", shape=shape, data_offsets=[size, end])
                size = end
            data = json.dumps(header).encode()
            data += b" " * (-len(data) % 8)
            (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + bytes(size))
            run = subprocess.run([exe], cwd=tmp, capture_output=True, text=True)
            if kernel and group == 0:
                assert run.returncode == 1 and "conv_group_size" in run.stderr, run
            else:
                assert run.returncode == 0, run


if __name__ == "__main__":
    test_conv_group()
