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
    tensors["model.norm.weight"] = ("BF16", [3072])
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
        f.seek(start + header["model.norm.weight"]["data_offsets"][0])
        f.write(b"\x80\x3f" * 3072)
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
    for field, value in [("kNumLayers", 3), ("kNumRoutedExperts", 2), ("kVocab", 8)]:
        cfg, n = re.subn(rf"({field}\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
        assert n == 1
    (d / "hy41_config.h").write_text(cfg)
    subprocess.run(["g++", "-std=c++17", "-pthread", "-I", d, "-I", root / "include",
                    root / "src/packer/hy41_pack.cpp", "-o", d / "pack"], check=True)
    (d / "tokenizer.json").write_text('{"model":{"vocab":{"a":0}}}')
    (d / "config.json").write_text(json.dumps({"engram_layer_head_vocab_sizes": {str(i): [101]*16 for i in (2,12,22,32)}}))

    # Stacked experts select the JANG path. Use a separate shard for the head's
    # scale and bias, with different values for every row and group.
    def head(group, dtype, bad=False, width=3072):
        rows = 8
        codes = bytes(range(256)) * (rows * width // 256)
        index = d / "model.safetensors.index.json"
        weight_map = json.loads(index.read_text())["weight_map"]

        def shard(file, fields):
            hdr, data = {}, bytearray()
            for name, typ, shape, raw in fields:
                key = "lm_head." + name
                weight_map[key] = file
                hdr[key] = dict(dtype=typ, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
                data.extend(raw)
            raw = json.dumps(hdr).encode()
            (d / file).write_bytes(struct.pack("<Q", len(raw)) + raw + data)

        def encode(values):
            return b"".join(struct.pack("<e", x) if dtype == "F16" else struct.pack("<f", x)[2:] for x in values)

        groups = rows * width // group
        scales = [1 + i % 3 for i in range(groups)]
        biases = [i % 17 - 8 for i in range(groups)]
        shape = [rows, width // group]
        shard("codes.safetensors", [("weight", "U32", [rows, width // 4], codes)])
        shard("params.safetensors", [("scales", dtype, shape, encode(scales)),
                                     ("biases", dtype, shape[::-1] if bad else shape, encode(biases))])
        index.write_text(json.dumps({"weight_map": weight_map}))
        # Exact integer arithmetic, then round the result to BF16, ties to even.
        expected = bytearray()
        for i, code in enumerate(codes):
            value = code * scales[i // group] + biases[i // group]
            lo, hi = struct.unpack("<HH", struct.pack("<f", value))
            expected.extend(struct.pack("<H", hi + (lo > 32768 or (lo == 32768 and hi % 2))))
        return expected

    def pack(tp, change=None, group=64, dtype="BF16", bad=False, width=3072):
        checkpoint(d, change or (lambda t: None))
        expected = head(group, dtype, bad, width)
        out = d / "out"
        p = subprocess.run([d / "pack", "--model", d, "--out", out, "--tp", str(tp),
                            "--threads", "1", "--skip-engram"], capture_output=True, text=True)
        if change or bad or width != 3072:
            assert p.returncode > 0 and "SUCCESS" not in p.stderr, p.stderr
            return
        assert p.returncode == 0, p.stderr
        norms = {}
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
                norms[out / f"rank{rank}.hy41"] = offsets["final_norm"]
                f.seek(offsets["final_norm"])
                assert f.read(2) == b"\x80\x3f"
                size = len(expected) // tp
                f.seek(offsets["lm_head"])
                assert f.read(size) == expected[rank * size:(rank + 1) * size], (group, dtype, tp, rank)
                first = rank * (4 // tp)
                for half in range(2):
                    f.seek(offsets["L1.moe.exp_gu_u32"] + ((3072 + half * 1536) // tp) * 192 * 4)
                    assert f.read(1) == bytes([1 + first + 4 * half])
                f.seek(offsets["L2.moe.exp_dn_u32"] + 1536 * (144 // tp) * 4)
                assert f.read(1) == bytes([20 + first])

        return norms

    for tp in (1, 2, 4):
        norms = pack(tp)

    # The download can stop after all experts but before the final norm.
    index = d / "model.safetensors.index.json"
    prefix = index.read_text().split('"model.norm.weight"')[0]
    for broken in (prefix, prefix.rstrip(", "), prefix + '"model.norm.weight": null}}'):
        index.write_text(broken)
        p = subprocess.run([d / "pack", "--model", d, "--out", d / "out", "--skip-engram"],
                           capture_output=True, text=True, timeout=5)
        assert p.returncode > 0 and "weight_map" in p.stderr, p.stderr
        for rank, offset in norms.items():
            with rank.open("rb") as f:
                f.seek(offset)
                assert f.read(2) == b"\x80\x3f"
    print("ok: bad index refused before overwriting the previous ranks")

    for tp in (1, 2):
        pack(tp, group=32, dtype="F16")
        pack(tp, group=128)
    pack(2, group=32, bad=True)
    # 4-bit codes in groups of 64: the same shapes as half the width in 8 bits.
    pack(2, group=32, width=1536)
    a = "model.layers.1.mlp.experts.gate_up_proj."
    b = "model.layers.2.mlp.experts.down_proj."
    pack(2, lambda t: t.pop(a + "biases"))
    pack(2, lambda t: t.pop(b + "tq2_scales"))
    pack(2, lambda t: t.update({a + "scales": ("BF16", [2, 3071, 24])}))
    pack(2, lambda t: t.update({b + "tq2_scales": ("BF16", [2, 1536])}))
    pack(2, lambda t: t.update({a + "tq2_packed": ("U32", [2, 3072, 96])}))
    print("ok: complete affine and JANGH projections, missing and mixed fields")
