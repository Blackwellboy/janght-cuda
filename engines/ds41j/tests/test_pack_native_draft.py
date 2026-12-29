"""CPU round trip for a native DSpark alongside a JANGH backbone."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INTER = 2304
EXPERTS = 3


def write(path, tensors):
    header, data = {}, bytearray()
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def read(path):
    raw = path.read_bytes()
    count, = struct.unpack_from("<I", raw, 20)
    assert struct.unpack_from("<I", raw, 32) == (1,)
    toc, data = struct.unpack_from("<QQ", raw, 48)
    result = {}
    for i in range(count):
        name, _, _, ndim, _, *dims, offset, size = struct.unpack_from("<128s4I6Q", raw, toc + i * 192)
        result[name.rstrip(b"\0").decode()] = (dims[:ndim], raw[data + offset:data + offset + size])
    return result


def round_trip(indexed):
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp)
        subprocess.run(["g++", "-std=c++17", "-I", ROOT / "include", ROOT / "src/packer/ds41j_pack.cpp",
                        "-o", model / "pack"], check=True)
        (model / "config.json").write_text("{}")
        main = "layers.0.ffn.experts.gate_proj"
        tensors = {main + ".tq2_packed": ("U32", [EXPERTS, INTER, 4], bytes(EXPERTS * INTER * 16)),
                   main + ".tq2_scales": ("F16", [EXPERTS, INTER], b"\x00\x3c" * (EXPERTS * INTER))}
        write(model / "main.safetensors", tensors)
        (model / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": dict.fromkeys(tensors, "main.safetensors")}))
        (model / "dspark").mkdir()
        draft = {"mtp.0.main_proj.weight": ("F8_E4M3", [64, 64], bytes([56]) * 4096),
                 "mtp.0.main_proj.scale": ("F8_E8M0", [2, 2], bytes([124, 125, 126, 127]))}
        projections = {"w1": "gate", "w2": "down", "w3": "up"}
        for e in range(EXPERTS):
            for proj in projections:
                n, k = (64, INTER) if proj == "w2" else (INTER, 64)
                for field, div in (("weight", 2), ("scale", 32)):
                    data = bytes((i + e * 31 + int(proj[1])) % 251 for i in range(n * (k // div)))
                    draft[f"mtp.0.ffn.experts.{e}.{proj}.{field}"] = ("U8", [n, k // div], data)
        if indexed:
            weights = {k: v for k, v in draft.items() if k.endswith(".weight")}
            scales = {k: v for k, v in draft.items() if k.endswith(".scale")}
            index = {**dict.fromkeys(weights, "a.safetensors"), **dict.fromkeys(scales, "b.safetensors")}
            write(model / "dspark/a.safetensors", weights)
            write(model / "dspark/b.safetensors", scales)
            path = model / "dspark/model.safetensors.index.json"
            path.write_text(json.dumps({"weight_map": index}))
        else:
            write(model / "dspark/dspark.safetensors", draft)

        for bounds in ([0, INTER], [0, 1152, INTER], [0, 640, 1280, 1792, INTER]):
            out = model / "out"
            subprocess.run([model / "pack", "--model", model, "--out", out, "--tp", str(len(bounds) - 1)],
                           check=True, capture_output=True)
            for rank, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                got = read(out / f"rank{rank}.ds41j")
                assert got[main + ".tq2_packed"][0] == [EXPERTS, hi - lo, 4]
                assert got["mtp.0.main_proj.scales"] == ([64, 2], bytes([124, 125]) * 32 + bytes([126, 127]) * 32)
                for proj, name in projections.items():
                    for field, div, suffix in (("weight", 2, "weight"), ("scale", 32, "scales")):
                        want = bytearray()
                        for e in range(EXPERTS):
                            _, (rows, cols), data = draft[f"mtp.0.ffn.experts.{e}.{proj}.{field}"]
                            if proj == "w2":
                                for r in range(rows):
                                    want.extend(data[r * cols + lo // div:r * cols + hi // div])
                                shape = [EXPERTS, rows, (hi - lo) // div]
                            else:
                                want.extend(data[lo * cols:hi * cols])
                                shape = [EXPERTS, hi - lo, cols]
                        assert got[f"mtp.0.ffn.experts.{name}_proj.mxfp4_{suffix}"] == (shape, want)

        if indexed:
            # The scale exists, but not in the file the index names.
            cmd = [model / "pack", "--model", model, "--out", out, "--tp", "1"]
            for shard in ("a.safetensors", "missing.safetensors"):
                index["mtp.0.main_proj.scale"] = shard
                path.write_text(json.dumps({"weight_map": index}))
                run = subprocess.run(cmd, text=True, capture_output=True)
                assert run.returncode == 1 and shard in run.stderr, run.stderr
                if shard == "a.safetensors":
                    assert "mtp.0.main_proj.scale" in run.stderr
            path.write_text(json.dumps({"weight_map": {}}))
            run = subprocess.run(cmd, text=True, capture_output=True)
            assert run.returncode == 1 and "mtp.0.main_proj.weight" in run.stderr


def test_native_draft():
    round_trip(False)


def test_indexed_draft():
    round_trip(True)


if __name__ == "__main__":
    test_indexed_draft()
    test_native_draft()
