"""CPU pack of a small DFlash2 with original or affine projections."""
import json
from math import prod
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(folder):
    sizes = {"glm54_config.h": dict(kHiddenSize=128, kVocabSize=1024),
             "glm54_pack.h": dict(kDf2NumLayers=2, kDf2NumTaps=2, kDf2QHeads=8,
                                  kDf2KvHeads=4, kDf2HeadDim=32, kDf2InterSize=256, kDf2SelRank=32)}
    for file, fields in sizes.items():
        text = (ROOT / "include" / file).read_text()
        for key, value in fields.items():
            text, n = re.subn(rf"({key}\s*=\s*)\d+;", rf"\g<1>{value};", text)
            assert n == 1
        (folder / file).write_text(text)
    subprocess.run(["g++", "-std=c++17", "-pthread", "-I", folder, ROOT / "src/packer/glm54_pack.cpp",
                    "-o", folder / "pack"], check=True)


def draft(folder, bits):
    header, data = {}, bytearray()

    def add(name, shape, dtype="BF16"):
        size = prod(shape) * (4 if dtype == "U32" else 2)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + size])
        data.extend(bytes(range(256)) * (size // 256) + bytes(range(size % 256)))

    def linear(name, rows, cols):
        if bits == 16:
            add(name + ".weight", [rows, cols])
        else:
            add(name + ".weight", [rows, cols * bits // 32], "U32")
            for field in (".scales", ".biases"):
                add(name + field, [rows, cols // 64], "F16")

    linear("fc", 128, 256)
    add("hidden_norm.weight", [128])
    add("norm.weight", [128])
    linear("candidate_selector.hidden_projection", 32, 128)
    for i in range(2):
        p = f"layers.{i}."
        add(p + "input_layernorm.weight", [128])
        add(p + "post_attention_layernorm.weight", [128])
        for part in ("attention_conv", "mlp_conv"):
            add(p + part + ".base_kernel", [2, 2, 128])
            linear(p + part + ".kernel_projection", 32, 128)
        for proj in ("q", "k"):
            add(p + f"self_attn.{proj}_norm.weight", [32])
        for proj in ("q", "k", "v"):
            linear(p + f"self_attn.{proj}_proj", 256 if proj == "q" else 128, 128)
        linear(p + "self_attn.o_proj", 128, 256)
        for proj in ("gate", "up"):
            linear(p + f"mlp.{proj}_proj", 256, 128)
        linear(p + "mlp.down_proj", 128, 256)
    # The converter leaves the two codebooks in BF16.
    for name in ("predecessor", "successor"):
        add(f"candidate_selector.{name}_codebook", [1024, 32])
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def test_dflash2():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(folder)
        errors = []
        for bits in (16, 4, 8):
            draft(folder, bits)
            for tp in (1, 2, 4):
                out = folder / f"{bits}-{tp}"
                run = subprocess.run([folder / "pack", "--dflash2-dir", folder, "--out-dir", out,
                                      "--tp", str(tp)], capture_output=True, text=True)
                if bits == 16:
                    assert run.returncode == 0, run.stderr
                    for rank in range(tp):
                        raw = (out / f"dflash2_rank{rank}.glm54").read_bytes()
                        assert struct.unpack_from("<I", raw, 24) == (32,)
                        key, off, size = struct.unpack_from("<112sQQ", raw, 4096)
                        assert key.rstrip(b"\0") == b"df2.fc_w"
                        assert raw[off:off + size] == bytes(range(256)) * (256 // tp)
                elif (run.returncode != 1 or list(out.glob("*.glm54")) or
                      not all(s in run.stderr for s in ("DFlash2", "fc.weight", "BF16"))):
                    errors.append((bits, tp, run.returncode, run.stderr))
        assert not errors, errors


if __name__ == "__main__":
    test_dflash2()
