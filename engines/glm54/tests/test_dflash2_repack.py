"""CPU test: replacing a draft must not expose ranks from two different packs."""
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def draft(folder, value):
    shapes = {"fc.weight": [128, 256], "hidden_norm.weight": [128], "norm.weight": [128],
              "candidate_selector.hidden_projection.weight": [32, 128],
              "candidate_selector.predecessor_codebook": [128, 32],
              "candidate_selector.successor_codebook": [128, 32]}
    for key in ("input_layernorm", "post_attention_layernorm"):
        shapes[f"layers.0.{key}.weight"] = [128]
    for op in ("attention_conv", "mlp_conv"):
        shapes[f"layers.0.{op}.base_kernel"] = [2, 2, 128]
        shapes[f"layers.0.{op}.kernel_projection.weight"] = [32, 128]
    for proj in "qk":
        shapes[f"layers.0.self_attn.{proj}_norm.weight"] = [32]
    for proj in "qkvo":
        shapes[f"layers.0.self_attn.{proj}_proj.weight"] = [128, 128]
    for proj in ("gate", "up", "down"):
        shapes[f"layers.0.mlp.{proj}_proj.weight"] = [128, 256] if proj == "down" else [256, 128]
    header, data = {}, bytearray()
    for key, shape in shapes.items():
        start = len(data)
        data += bytes([value, 63]) * math.prod(shape)
        header[key] = dict(dtype="BF16", shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def test_repack():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        sizes = {"glm54_config.h": dict(kHiddenSize=128, kVocabSize=128),
                 "glm54_pack.h": dict(kDf2NumLayers=1, kDf2NumTaps=2, kDf2QHeads=4,
                                      kDf2KvHeads=4, kDf2HeadDim=32, kDf2InterSize=256, kDf2SelRank=32)}
        for file, fields in sizes.items():
            text = (ROOT / "include" / file).read_text()
            for key, value in fields.items():
                text, n = re.subn(rf"({key}\s*=\s*)\d+;", rf"\g<1>{value};", text)
                assert n == 1
            (t / file).write_text(text)

        # Stop just before opening a later rank, without racing the packer.
        stop = t / "stop.cpp"
        stop.write_text("""
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
extern "C" int __real_open(const char*, int, ...);
extern "C" int __wrap_open(const char* path, int flags, ...) {
    const char* target = std::getenv("STOP_BEFORE_RANK");
    if (target && (flags & O_TRUNC) && !std::strcmp(path, target)) std::raise(SIGKILL);
    return __real_open(path, flags, 0644);
}
""")
        sp.run(["g++", "-std=c++17", "-pthread", "-I", t, ROOT / "src/packer/glm54_pack.cpp",
                stop, "-Wl,--wrap=open", "-o", t / "pack"], check=True)
        out = t / "out"
        cmd = [t / "pack", "--dflash2-dir", t, "--out-dir", out]
        ranks = [out / f"dflash2_rank{r}.glm54" for r in range(4)]
        draft(t, 2)
        sp.run(cmd, check=True)
        expected = [p.read_bytes() for p in ranks]
        assert all(data.startswith(b"GLM54PK1") for data in expected)
        for target in ranks[1:]:
            draft(t, 1)
            sp.run(cmd, check=True)
            assert all(p.read_bytes() != clean for p, clean in zip(ranks, expected))
            draft(t, 2)
            run = sp.run(cmd, env=dict(os.environ, STOP_BEFORE_RANK=str(target)))
            assert run.returncode == -signal.SIGKILL
            assert not ranks[0].exists(), "launcher would select an incomplete draft"
            # Stopped again before rank 0 is written: the space of the first try is free by then.
            run = sp.run(cmd, env=dict(os.environ, STOP_BEFORE_RANK=str(ranks[0])))
            assert run.returncode == -signal.SIGKILL
            assert not list(out.glob(".*")), "the hidden file of the killed run is still there"
            sp.run(cmd, check=True)
            assert [p.read_bytes() for p in ranks] == expected
            assert sorted(out.iterdir()) == ranks

        # The files can still be writable in a directory that forbids renames.
        out.chmod(0o555)
        try:
            if not os.access(out, os.W_OK):
                draft(t, 1)
                sp.run(cmd, check=True)
                draft(t, 2)
                run = sp.run(cmd, env=dict(os.environ, STOP_BEFORE_RANK=str(ranks[1])))
                assert run.returncode == -signal.SIGKILL
                assert not ranks[0].read_bytes().startswith(b"GLM54PK1")
                sp.run(cmd, check=True)
                assert [p.read_bytes() for p in ranks] == expected
        finally:
            out.chmod(0o755)


if __name__ == "__main__":
    test_repack()
