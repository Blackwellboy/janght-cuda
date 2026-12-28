"""CPU check for native MXFP4 and the separate INT8-direct representation."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def checkpoint(folder, direct):
    header, data = {}, bytearray()

    def add(field, dtype, shape, raw):
        header[prefix + field] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)

    for e in range(3):
        for proj in ("w1", "w2", "w3"):
            prefix = f"layers.0.ffn.experts.{e}.{proj}."
            rows, cols = (128, 2304) if proj == "w2" else (2304, 128)
            codes = bytes([0x21 + e]) * (rows * cols // 2)
            if direct:
                add("mxfp4_packed", "U8", [rows, cols // 2], codes)
                add("mxfp4_shifts", "U8", [rows, cols // 128], bytes([255]) * (rows * cols // 128))
                add("mxfp4_row_scale", "F32", [rows], struct.pack("<f", 1 / 16) * rows)
            else:
                add("weight", "U8", [rows, cols // 2], codes)
                add("scale", "F8_E8M0", [rows, cols // 32], bytes([127]) * (rows * cols // 32))
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (folder / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(header, "model.safetensors")}))


def test_mxfp4_experts():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        subprocess.run(["g++", "-std=c++17", "-I", ROOT / "include", ROOT / "src/packer/ds41j_pack.cpp",
                        "-o", d / "pack"], check=True)
        (d / "config.json").write_text(json.dumps({"n_routed_experts": 3}))
        for tp in (1, 2, 4):
            out = d / f"out{tp}"
            cmd = [d / "pack", "--model", d, "--out", out, "--tp", str(tp)]
            checkpoint(d, direct=False)
            subprocess.run(cmd, check=True, capture_output=True)
            saved = {path: path.read_bytes() for path in out.glob("rank*.ds41j")}
            assert len(saved) == tp
            for raw in saved.values():
                for proj in ("gate", "up", "down"):
                    for field in ("weight", "scales"):
                        assert f"layers.0.ffn.experts.{proj}_proj.mxfp4_{field}".encode() in raw

            checkpoint(d, direct=True)
            run = subprocess.run(cmd, capture_output=True, text=True)
            assert run.returncode == 1, run.stdout + run.stderr
            assert "MXFP4" in run.stderr and "mxfp4_packed" in run.stderr and "preserve-fp4-int8" in run.stderr
            assert all(path.read_bytes() == raw for path, raw in saved.items())


if __name__ == "__main__":
    test_mxfp4_experts()
