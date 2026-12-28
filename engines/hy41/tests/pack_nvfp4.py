"""Small NVFP4 source for the CPU pack tests."""
import json
from pathlib import Path
import re
import struct

VOCAB, HIDDEN = 128, 128


def nvfp4(folder, model):
    root = Path(__file__).resolve().parents[1]
    cfg = (root / "include/hy41_config.h").read_text()
    for field, value in [("kNumLayers", 3), ("kNumRoutedExperts", 3), ("kVocab", VOCAB),
                         ("kLatentDim", 128), ("kMoeInter", 256), ("kHidden", HIDDEN),
                         ("kDsaHeads", 2), ("kSwaHeads", 4), ("kDenseInter", 256)]:
        cfg, n = re.subn(rf"({field}\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
        assert n == 1
    (folder / "hy41_config.h").write_text(cfg)

    header, data = {}, bytearray()

    def add(field, dtype, shape, raw):
        header[prefix + field] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)

    for layer in (1, 2):
        for expert in range(3):
            for proj in ("gate", "up", "down"):
                prefix = f"model.layers.{layer}.mlp.experts.{expert}.{proj}_proj."
                rows, cols = (128, 256) if proj == "down" else (256, 128)
                add("weight_packed", "U8", [rows, cols // 2], bytes([expert + (4 if proj == "up" else 1)]) * (rows * cols // 2))
                add("weight_scale", "F8_E4M3", [rows, cols // 16], bytes([56]) * (rows * cols // 16))
                for field in ("weight_global_scale", "input_global_scale"):
                    add(field, "F32", [1], struct.pack("<f", 2.0))
    raw = json.dumps(header).encode()
    (model / "experts.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return dict.fromkeys(header, "experts.safetensors")
