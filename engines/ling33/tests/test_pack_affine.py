"""Read back the same tiny embeddings packed from four affine layouts."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from test_pack_publish import ROOT


def test_affine():
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        config = (ROOT / "include/ling33_config.h").read_text()
        for name, value in dict(kNumLayers=0, kFirstKDense=0, kHidden=128, kVocab=8).items():
            config, n = re.subn(r"(\b" + name + r"\s*=\s*)\d+;", rf"\g<1>{value};", config)
            assert n == 1
        (tmp / "ling33_config.h").write_text(config)
        exe = tmp / "pack"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-I", tmp,
                        ROOT / "src/packer/ling33_pack.cpp", "-o", exe], check=True)
        out = tmp / "out"
        (tmp / "tokenizer.json").write_text("{}")
        for bits, group in [(8, 64), (6, 64), (4, 64), (8, 32)]:
            header, data, expected = {}, bytearray(), bytearray()

            def add(name, dtype, shape, raw):
                start = len(data)
                data.extend(raw)
                header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

            words, scales, biases = bytearray(), bytearray(), bytearray()
            for g in range(8 * 128 // group):
                scale, bias = 2 ** -(g % 4), -(g % 7)
                scales.extend(struct.pack("<e", scale))
                biases.extend(struct.pack("<e", bias))
                values = [(g + i * 13) % (1 << bits) for i in range(group)]
                packed = sum(v << (i * bits) for i, v in enumerate(values))
                words.extend(packed.to_bytes(group * bits // 8, "little"))
                for v in values:
                    expected.extend(struct.pack("<f", scale * v + bias)[2:])
            add("model.word_embeddings.weight", "U32", [8, 128 * bits // 32], words)
            add("model.word_embeddings.scales", "F16", [8, 128 // group], scales)
            add("model.word_embeddings.biases", "F16", [8, 128 // group], biases)
            add("model.norm.weight", "BF16", [128], b"\x80\x3f" * 128)
            add("lm_head.weight", "BF16", [8, 128], expected)
            raw = json.dumps(header).encode()
            (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
            subprocess.run([exe, "--model", tmp, "--out", out], check=True)
            blob = (out / "rank0.ling33").read_bytes()
            name, offset, size = struct.unpack_from("<96sQQ", blob, 4096)
            assert name.rstrip(b"\0") == b"embed_tokens"
            assert blob[offset:offset + size] == expected, (bits, group, size, len(expected))


if __name__ == "__main__":
    test_affine()
