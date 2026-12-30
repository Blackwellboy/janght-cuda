"""Run the CPU packer with three experts and split the scales into a second file."""
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(folder):
    inc = ROOT / "include"
    cfg = (inc / "glm54_config.h").read_text()
    for key, value in dict(kHiddenSize=128, kMoeInterSize=128, kNumRoutedExperts=3, kNumPhysicalLayers=4,
                           kVocabSize=64, kNumHeads=4, kDenseInterSize=256, kQLoraRank=64, kKvLoraRank=32).items():
        cfg, n = re.subn(rf"({key}\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
        assert n == 1
    (folder / "glm54_config.h").write_text(cfg)
    (folder / "glm54_pack.h").write_bytes((inc / "glm54_pack.h").read_bytes())
    subprocess.run(["g++", "-std=c++17", "-pthread", "-I", folder, ROOT / "src/packer/glm54_pack.cpp",
                    "-o", folder / "pack"], check=True)


def checkpoint(folder, mode):
    weights, scales, index = {}, {}, {}
    prefix = "model.language_model.layers.3.mlp.experts."
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if mode == "jangh":
            base = prefix + proj
            weights[base + ".tq2_packed"] = ("U32", [3, 128, 12], bytes([3]) * (3 * 128 * 48))
            scales[base + ".tq2_scales"] = ("F16", [3, 128], struct.pack("<e", .25) * (3 * 128))
            continue
        for e in range(3):
            base = f"{prefix}{e}.{proj}"
            data = bytes([0x21 + e]) * (128 * 64)
            if mode == "affine":
                weights[base + ".weight"] = ("U32", [128, 16], data)
                for field in ("scales", "biases"):
                    scales[base + "." + field] = ("F16", [128, 2], struct.pack("<e", .5) * 256)
            else:
                weights[base + ".weight"] = ("U8", [128, 64], data)
                scales[base + ".weight_scale"] = ("F8_E4M3", [128, 8], bytes([56]) * 1024)
                for field in ("weight_scale_2", "input_scale"):
                    scales[base + "." + field] = ("F32", [1], struct.pack("<f", .25))
    for file, tensors in (("codes.safetensors", weights), ("params.safetensors", scales)):
        header, data = {}, bytearray()
        for name, (dtype, shape, raw) in tensors.items():
            index[name] = file
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
            data.extend(raw)
        raw = json.dumps(header).encode()
        (folder / file).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def test_pack_formats():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(folder)
        for mode in ("nvfp4", "affine", "jangh"):
            checkpoint(folder, mode)
            for tp in (1, 2, 4):
                out = folder / f"{mode}-{tp}"
                proc = subprocess.run([folder / "pack", "--model-dir", folder, "--out-dir", out,
                                       "--tp", str(tp), "--no-vision", "--no-mtp"], capture_output=True, text=True)
                accepted = mode == "nvfp4"
                assert (proc.returncode == 0) == accepted, (mode, tp, proc.stdout, proc.stderr)
                if not accepted:
                    assert "NVFP4" in proc.stderr
                for rank in range(tp):
                    path = out / f"rank{rank}.glm54"
                    if path.exists() or accepted:
                        with path.open("rb") as f:
                            assert (f.read(8) == b"GLM54PK1") == accepted


if __name__ == "__main__":
    test_pack_formats()
