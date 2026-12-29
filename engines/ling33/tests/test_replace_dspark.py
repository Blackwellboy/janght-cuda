"""Repack a small BF16 drafter with the production packer and compare every byte."""
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile

from test_missing_tensor import CUDA, PROBE
from test_pack_publish import ROOT, model


def draft(file, value, *, packed=False, channel_scales=False, short_norm=False, holes=None):
    header, data = {}, bytearray()

    def add(key, *shape, dtype="BF16"):
        start = len(data)
        data.extend(bytes([value, 63]) * (math.prod(shape) * (2 if dtype == "U32" else 1)))
        header["dspark." + key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    add("target_proj.weight", 128, 384)
    for key in ("target_norm", "final_layernorm"):
        add(key + ".weight", 127 if short_norm else 128)
    for i in (1, 2):
        add(f"markov_head.markov_w{i}.weight", 8, 32)
    add("confidence_head.proj.weight", 160)
    add("confidence_head.proj.bias", 1)
    for layer in range(3):
        prefix = f"layers.{layer}."
        for key in ("input_layernorm", "post_attention_layernorm"):
            add(prefix + key + ".weight", 128)
        for key, shape in dict(q_a_proj=(128, 128), kv_a_proj_with_mqa=(192, 128),
                               g_proj=(2, 128), q_a_layernorm=(128,), kv_a_layernorm=(128,),
                               q_b_proj=(384, 128), kv_b_proj=(512, 128), dense=(128, 256)).items():
            add(prefix + "attention." + key + ".weight", *shape)
        add(prefix + "mlp.gate.weight", 3, 128)
        add(prefix + "mlp.gate.expert_bias", 3)
        for expert in ("shared_experts", "experts.0", "experts.1", "experts.2"):
            for proj in ("gate", "up", "down"):
                if packed and expert != "shared_experts":
                    if expert != "experts.0":
                        continue
                    name = prefix + f"mlp.experts.{proj}_proj."
                    if packed == "jt":
                        add(name + "jt_packed", 3, 128, 6, dtype="U32")
                        add(name + "jt_scale", 3, 128)
                        add(name + "jt_su", 128)
                        if channel_scales:
                            add(name + "jt_cs", 3, 128)
                    else:
                        add(name + "tq2_packed", 3, 128, 8, dtype="U32")
                        add(name + "tq2_scales", 3, 128, dtype="F16")
                else:
                    add(prefix + f"mlp.{expert}.{proj}_proj.weight", 128, 128)
    if holes:  # Zeros in 13 of 128 places, just over the packer's 10%.
        at = header[f"dspark.{holes}.weight"]["data_offsets"][0]
        data[at:at + 26] = bytes(26)
    raw = json.dumps(header).encode()
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


# Interrupt the actual packer's system calls. A successful sync separates
# the invalid marker, payload, metadata and publication phases.
FAULTS = r"""
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
extern "C" int __real_fsync(int);
extern "C" ssize_t __real_pwrite(int, const void*, size_t, off_t);
static int synced;
static bool fail(const char* kind) {
    const char* s = getenv("FAIL_PATCH");
    return s && !strcmp(s, kind);
}
extern "C" int __wrap_fsync(int fd) {
    if (synced == 1 && fail("sync")) { errno = ENOSPC; return -1; }
    int rc = __real_fsync(fd);
    if (!rc) ++synced;
    return rc;
}
extern "C" ssize_t __wrap_pwrite(int fd, const void* p, size_t n, off_t off) {
    if (synced == 1 && fail("full")) { errno = ENOSPC; return -1; }
    if ((synced == 1 && fail("data")) ||
        (synced == 2 && fail(off >= 4096 ? "table" : "header"))) {
        size_t partial = fail("table") ? 100 : (fail("header") ? 5 : n / 2);
        if (__real_pwrite(fd, p, partial, off) != ssize_t(partial)) _exit(98);
        _exit(77);
    }
    if (synced == 3 && fail("publish")) _exit(77);
    return __real_pwrite(fd, p, n, off);
}
"""


def test_replace_dspark():
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        cfg = (ROOT / "include/ling33_config.h").read_text()
        for key, value in dict(kNumLayers=0, kFirstKDense=0, kHidden=128, kVocab=8, kDsparkMarkovRank=32,
                               kNumHeads=2, kQLoraRank=128, kKvLoraRank=128, kMoeInter=128, kDsparkExperts=3).items():
            cfg, n = re.subn(r"(\b" + key + r"\s*=\s*)\d+;", rf"\g<1>{value};", cfg)
            assert n == 1
        (tmp / "ling33_config.h").write_text(cfg)
        exe, src, ds = tmp / "pack", tmp / "src", tmp / "draft.safetensors"
        (tmp / "faults.cpp").write_text(FAULTS)
        build = [os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-I", tmp]
        subprocess.run(build + [ROOT / "src/packer/ling33_pack.cpp", tmp / "faults.cpp",
                                "-Wl,--wrap=pwrite,--wrap=fsync", "-o", exe], check=True)
        (tmp / "cuda_runtime.h").write_text(CUDA)
        (tmp / "ling33_kernels.h").touch()
        (tmp / "ling33_weights.h").write_bytes((ROOT / "include/ling33_weights.h").read_bytes())
        (tmp / "probe.cpp").write_text(PROBE)
        subprocess.run(build + [ROOT / "src/weights/ling33_weights.cpp", tmp / "probe.cpp",
                                "-o", tmp / "probe"], check=True)
        # Some network drives have no file locks.
        (tmp / "nolock.cpp").write_text(
            '#include <cerrno>\nextern "C" int flock(int, int) { errno = ENOLCK; return -1; }\n')
        subprocess.run(build + ["-shared", "-fPIC", tmp / "nolock.cpp", "-o", tmp / "nolock.so"], check=True)
        nolock = dict(os.environ, LD_PRELOAD=str(tmp / "nolock.so"))
        model(src, 1)
        for tp in (1, 2):
            out, fresh = tmp / str(tp), tmp / f"fresh{tp}"
            pack = [exe, "--model", src, "--dspark", ds, "--tp", str(tp), "--out"]
            bare, jt = tmp / f"bare{tp}", tmp / f"jt{tp}"
            subprocess.run([exe, "--model", src, "--tp", str(tp), "--out", bare], check=True)
            scaled = tmp / f"scaled{tp}"
            draft(ds, 8, packed="jt", channel_scales=True)
            subprocess.run(pack + [scaled], check=True)
            draft(ds, 8, packed="jt")
            subprocess.run(pack + [jt], check=True)
            trellis = ds.read_bytes()
            draft(ds, 1)
            subprocess.run(pack + [out], check=True)
            # A mistyped draft path must not replace a working pack with a bare one.
            saved = {p.name: p.read_bytes() for p in out.iterdir()}
            missing = tmp / "missing.safetensors"
            result = subprocess.run([exe, "--model", src, "--out", out, "--tp", str(tp),
                                     "--dspark", missing], capture_output=True)
            assert result.returncode and missing.name.encode() in result.stderr, result.stderr
            assert {p.name: p.read_bytes() for p in out.iterdir()} == saved
            packed = tmp / f"packed{tp}"
            draft(ds, 7, packed=True)
            subprocess.run(pack + [packed], check=True)
            prequantized = ds.read_bytes()
            draft(ds, 5)
            subprocess.run(pack + [fresh], check=True)
            good = ds.read_bytes()
            for rank in range(tp):
                subprocess.run([tmp / "probe", str(rank), str(tp), scaled, jt], check=True)
                path = out / f"rank{rank}.ling33"
                old = path.read_bytes()
                cmd = [exe, "--replace-dspark", path, "--dspark", ds]
                expected = (fresh / path.name).read_bytes()
                inode = path.stat().st_ino

                def load(ok):
                    r = subprocess.run([tmp / "probe", str(rank), str(tp)], cwd=out, capture_output=True)
                    assert r.returncode == (0 if ok else 1), r
                    if not ok:
                        assert b"--replace-dspark" in r.stdout, r.stdout

                load(True)
                ds.write_bytes(good[:-1])  # Last expert fails after converting the preceding layers.
                result = subprocess.run(cmd, capture_output=True)
                assert result.returncode and b"Short pread" in result.stderr, result.stderr
                assert path.read_bytes() == old, "failed replacement changed the original pack"
                draft(ds, 5, short_norm=True)
                assert subprocess.run(cmd, capture_output=True).returncode, "accepted a short norm"
                assert path.read_bytes() == old
                for norm in ("target_norm", "final_layernorm", "layers.2.input_layernorm",
                             "layers.1.post_attention_layernorm", "layers.0.attention.q_a_layernorm",
                             "layers.0.attention.kv_a_layernorm"):
                    draft(ds, 5, holes=norm)
                    result = subprocess.run(cmd, capture_output=True)
                    assert result.returncode == 1 and b"drafter is damaged" in result.stderr, (norm, result)
                    assert path.read_bytes() == old
                ds.write_bytes(good)
                with path.open("rb") as reader:
                    fcntl.flock(reader, fcntl.LOCK_SH)
                    assert subprocess.run(cmd, capture_output=True).returncode
                    assert path.read_bytes() == old
                    fcntl.flock(reader, fcntl.LOCK_EX)
                    assert subprocess.run([tmp / "probe", str(rank), str(tp)], cwd=out,
                                          capture_output=True).returncode == 1

                subprocess.run(cmd, env=nolock, check=True, capture_output=True)
                assert path.read_bytes() == expected
                subprocess.run([tmp / "probe", str(rank), str(tp)], cwd=out, env=nolock, check=True, capture_output=True)

                for fault in ("", "full", "data", "sync", "table", "header", "publish"):
                    path.write_bytes(old)
                    if fault:
                        run = subprocess.run(cmd, env=dict(os.environ, FAIL_PATCH=fault), capture_output=True)
                        assert run.returncode == (1 if fault in ("full", "sync") else 77), (fault, run)
                        load(False)
                    run = subprocess.run(cmd, check=True, capture_output=True)
                    assert (b"both rank packs" in run.stdout) == (tp == 2)
                    load(True)
                    assert path.stat().st_ino == inode
                    assert path.read_bytes() == expected != old

                # Adding a draft and then changing its format changes both
                # the file length and the number of live descriptors.
                path.write_bytes((bare / path.name).read_bytes())
                ds.write_bytes(trellis)
                run = subprocess.run(cmd, env=dict(os.environ, FAIL_PATCH="header"), capture_output=True)
                assert run.returncode == 77
                load(False)
                subprocess.run(cmd, check=True, capture_output=True)
                load(True)
                assert path.read_bytes() == (jt / path.name).read_bytes()

                ds.write_bytes(prequantized)
                subprocess.run(cmd, check=True, capture_output=True)
                load(True)
                assert path.read_bytes() == (packed / path.name).read_bytes()
                ds.write_bytes(trellis)
                result = subprocess.run(cmd, env=dict(os.environ, FAIL_PATCH="table"), capture_output=True)
                assert result.returncode == 77
                load(False)
                # Recovery can use a different draft from the failed one.
                ds.write_bytes(prequantized)
                subprocess.run(cmd, check=True, capture_output=True)
                assert path.read_bytes() == (packed / path.name).read_bytes()
                ds.write_bytes(good)
                subprocess.run(cmd, check=True, capture_output=True)
                assert path.read_bytes() == expected

            if tp == 2:
                # Run the README upgrade on both TP=2 ranks and compare with a fresh pack.
                (tmp / "packs").mkdir()
                (tmp / "packs/ling33_janght30_tp2").symlink_to(out)
                source = tmp / "models/Ling-3.3-flash-dspark"
                source.mkdir(parents=True)
                (source / "draft_model.safetensors").write_bytes(prequantized)
                readme = (ROOT / "README.md").read_text().replace("\\\n", " ")
                for line in readme.splitlines():
                    if line.startswith("./build/ling33_pack --replace-dspark "):
                        args = [arg.replace("~/", f"{tmp}/") for arg in shlex.split(line)[1:]]
                        subprocess.run([exe, *args], check=True)
                for rank in (0, 1):
                    name = f"rank{rank}.ling33"
                    assert (out / name).read_bytes() == (packed / name).read_bytes()


if __name__ == "__main__":
    test_replace_dspark()
