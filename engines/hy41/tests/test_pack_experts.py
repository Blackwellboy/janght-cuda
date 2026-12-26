"""Exercise real JANG sharding with two experts and two routed layers, no GPU or model."""
import json
import re
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]


def checkpoint(folder, change):
    tensors = {}
    for layer, proj, rows, wc, gc in [(1, "gate_up", 3072, 192, 24), (1, "down", 1536, 288, 24),
                                      (2, "gate_up", 3072, 96, 0), (2, "down", 1536, 144, 0)]:
        base = f"model.layers.{layer}.mlp.experts.{proj}_proj."
        if gc:
            tensors[base + "weight"] = ("U32", [2, rows, wc])
            for field in ("scales", "biases"):
                tensors[base + field] = ("BF16", [2, rows, gc])
        else:
            tensors[base + "tq2_packed"] = ("U32", [2, rows, wc])
            tensors[base + "tq2_scales"] = ("F16", [2, rows])
    change(tensors)
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = 4 if dtype == "U32" else 2
        for n in shape:
            size *= n
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size
    raw = json.dumps(header).encode()
    with (folder / "w.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        start = f.tell()
        f.truncate(start + offset)
        # Tag each quarter of the second expert's gate, up and down projections.
        for r in range(4):
            for half in range(2):
                row = 3072 + 1536 * half + 384 * r
                f.seek(start + row * 192 * 4)
                f.write(bytes([1 + r + 4 * half]))
            down = header["model.layers.2.mlp.experts.down_proj.tq2_packed"]["data_offsets"][0]
            f.seek(start + down + (1536 * 144 + 36 * r) * 4)
            f.write(bytes([20 + r]))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "w.safetensors")}))


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    cfg = (root / "include/hy41_config.h").read_text()
    for field, value in [("kNumLayers", 3), ("kNumRoutedExperts", 2)]:
        cfg, n = re.subn(rf"({field}\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
        assert n == 1
    (d / "hy41_config.h").write_text(cfg)
    subprocess.run(["g++", "-std=c++17", "-pthread", "-I", d, "-I", root / "include",
                    root / "src/packer/hy41_pack.cpp", "-o", d / "pack"], check=True)
    (d / "config.json").write_text(json.dumps({"engram_layer_head_vocab_sizes": {str(i): [101]*16 for i in (2,12,22,32)}}))

    def pack(tp, change=None):
        checkpoint(d, change or (lambda t: None))
        out = d / "out"
        p = subprocess.run([d / "pack", "--model", d, "--out", out, "--tp", str(tp),
                            "--threads", "1", "--skip-engram"], capture_output=True, text=True)
        if change:
            assert p.returncode > 0 and "SUCCESS" not in p.stderr, p.stderr
            return
        assert p.returncode == 0, p.stderr
        for rank in range(tp):
            with (out / f"rank{rank}.hy41").open("rb") as f:
                magic, version, r, w = struct.unpack("<QIII", f.read(20))
                assert (magic, version, r, w) == (0x31345948474E414A, 2, rank, tp)

                f.seek(24)
                count, = struct.unpack("<I", f.read(4))
                f.seek(4096)
                offsets = {}
                for _ in range(count):
                    name, off = struct.unpack("<96sQ32x", f.read(136))
                    offsets[name.rstrip(b"\0").decode()] = off
                first = rank * (4 // tp)
                for half in range(2):
                    f.seek(offsets["L1.moe.exp_gu_u32"] + ((3072 + half * 1536) // tp) * 192 * 4)
                    assert f.read(1) == bytes([1 + first + 4 * half])
                f.seek(offsets["L2.moe.exp_dn_u32"] + 1536 * (144 // tp) * 4)
                assert f.read(1) == bytes([20 + first])

    for tp in (1, 2, 4):
        pack(tp)
    a = "model.layers.1.mlp.experts.gate_up_proj."
    b = "model.layers.2.mlp.experts.down_proj."
    pack(2, lambda t: t.pop(a + "biases"))
    pack(2, lambda t: t.pop(b + "tq2_scales"))
    pack(2, lambda t: t.update({a + "scales": ("BF16", [2, 3071, 24])}))
    pack(2, lambda t: t.update({b + "tq2_scales": ("BF16", [2, 1536])}))
    pack(2, lambda t: t.update({a + "tq2_packed": ("U32", [2, 3072, 96])}))
    print("ok: complete affine and JANGH projections, missing and mixed fields")
