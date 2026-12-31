"""Pack a preserved DFly2 next to a tiny JANGH model on CPU."""
import json
from math import prod
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def shard(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return dict.fromkeys(header, path.name)


def test_dfly2():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cfg = (ROOT / "include/hy41_config.h").read_text()
        for field, value in dict(kHidden=128, kNumLayers=2, kNumRoutedExperts=2, kLatentDim=128,
                                 kMoeInter=128, kVocab=128, kDflyNumLayers=1, kDflyInter=256,
                                 kDflyHeads=4, kDflyLcInter=128, kDflyLcRank=32).items():
            cfg, n = re.subn(rf"({field}\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
            assert n == 1
        (d / "hy41_config.h").write_text(cfg)
        subprocess.run(["g++", "-std=c++17", "-pthread", "-I", d, "-I", ROOT / "include",
                        ROOT / "src/packer/hy41_pack.cpp", "-o", d / "pack"], check=True)
        (d / "tokenizer.json").write_text('{"model":{"vocab":{"a":0}}}')
        (d / "config.json").write_text(json.dumps({
            "engram_layer_head_vocab_sizes": {str(i): [101] * 16 for i in (2, 12, 22, 32)}}))
        main = {}
        for proj, rows in (("gate_up", 256), ("down", 128)):
            key = f"model.layers.1.mlp.experts.{proj}_proj."
            main[key + "tq2_packed"] = ("U32", [2, rows, 12], bytes(2 * rows * 48))
            main[key + "tq2_scales"] = ("F16", [2, rows], b"\x00\x3c" * (2 * rows))
        index = "model.safetensors.index.json"
        (d / index).write_text(json.dumps({"weight_map": shard(d / "a.safetensors", main)}))
        draft = d / "dfly2"
        draft.mkdir()
        prefix = "model.dfly_layers.0."
        norm = b"\x80\x3f" * 128
        norms = {prefix + "input_layernorm.weight": ("BF16", [128], norm)}
        mlp = {}
        for i, proj in enumerate(("gate", "up", "down")):
            shape = [128, 256] if proj == "down" else [256, 128]
            raw = b"".join(struct.pack("<H", 0x3f00 + i * 256 + j % 251) for j in range(128 * 256))
            mlp[prefix + "mlp." + proj + "_proj.weight"] = ("BF16", shape, raw)
        shapes = {"mtp_fusion.eh_proj.weight": [128, 256], "confidence_head.proj.weight": [160],
                  "confidence_head.proj.bias": [1], "logit_correction.slot_scale": [7]}
        for name in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2"):
            shapes["mtp_fusion." + name] = [128]
        for name in ("final_norm", "logit_correction.hidden_norm", "logit_correction.embed_norm"):
            shapes[name + ".weight"] = [128]
        for proj, shape in dict(gate=[128, 256], up=[128, 256], down=[32, 128], out=[128, 32]).items():
            shapes[f"logit_correction.{proj}_proj.weight"] = shape
        attn = {"q_a_proj.weight": [1024, 128], "kv_a_proj_with_mqa.weight": [576, 128],
                "linear_gate.weight": [1024, 128], "q_a_layernorm.weight": [1024], "q_b_proj.weight": [1024, 1024],
                "kv_a_layernorm.weight": [512], "kv_b_proj.weight": [1792, 512], "learnable_sink_param": [4],
                "o_proj.weight": [128, 1024], "post_proj_norm.weight": [128]}
        shapes["0.post_attention_layernorm.weight"] = [128]
        shapes.update({"0.self_attn." + name: shape for name, shape in attn.items()})
        for name, shape in shapes.items():
            norms["model.dfly_layers." + name] = ("BF16", shape, bytes(2 * prod(shape)))
        wm = shard(draft / "a.safetensors", norms)
        wm.update(shard(draft / "b.safetensors", mlp))
        (draft / index).write_text(json.dumps({"weight_map": wm}))
        cmd = [d / "pack", "--model", d, "--out", d / "out", "--skip-engram", "--threads", "2", "--tp"]
        for tp in (1, 2, 4):
            subprocess.run(cmd + [str(tp)], capture_output=True, check=True)
            for rank in range(tp):
                with (d / f"out/rank{rank}.hy41").open("rb") as f:
                    f.seek(20)
                    flag, count = struct.unpack("<II", f.read(8))
                    assert flag == 1
                    f.seek(4096)
                    offsets = {}
                    for _ in range(count):
                        name, off = struct.unpack("<96sQ32x", f.read(136))
                        offsets[name.rstrip(b"\0").decode()] = off
                    f.seek(offsets["dfly.L0.input_norm"])
                    assert f.read(len(norm)) == norm
                    gate, up, down = [v[2] for v in mlp.values()]
                    size = len(gate) // tp
                    sl = slice(rank * size, (rank + 1) * size)
                    f.seek(offsets["dfly.L0.mlp_gu_w"])
                    assert f.read(2 * size) == gate[sl] + up[sl]
                    f.seek(offsets["dfly.L0.mlp_dn_w"])
                    for row in range(128):
                        start = row * 512 + rank * (512 // tp)
                        assert f.read(512 // tp) == down[start:start + 512 // tp]

        # One unindexed file is also a valid preserved draft.
        (draft / index).unlink()
        shard(draft / "model.safetensors", {**norms, **mlp})
        subprocess.run(cmd + ["1"], capture_output=True, check=True)
        with (d / "out/rank0.hy41").open("rb") as f:
            f.seek(20)
            assert struct.unpack("<I", f.read(4)) == (1,)

        # Prefer the index over a leftover single file.
        (draft / index).write_text(json.dumps({"weight_map": wm}))
        # Every weight is needed. Without one of them, the pack must not claim a draft.
        for name in wm:
            (draft / index).write_text(json.dumps({"weight_map": {k: v for k, v in wm.items() if k != name}}))
            run = subprocess.run(cmd + ["1"], capture_output=True, text=True, check=True)
            assert "no draft model" in run.stderr, name
            with (d / "out/rank0.hy41").open("rb") as f:
                f.seek(20)
                assert struct.unpack("<I", f.read(4)) == (0,), name
        (draft / index).write_text(json.dumps({"weight_map": wm}))
        # A quantized sidecar must not be copied as floating-point weights.
        mlp[prefix + "mlp.up_proj.weight"] = ("U32", [256, 16], bytes(256 * 64))
        shard(draft / "b.safetensors", mlp)
        run = subprocess.run(cmd + ["1"], capture_output=True, text=True, check=True)
        assert "dfly2/" in run.stderr and "no draft model" in run.stderr
        with (d / "out/rank0.hy41").open("rb") as f:
            f.seek(20)
            assert struct.unpack("<I", f.read(4)) == (0,)


if __name__ == "__main__":
    test_dfly2()
