"""CPU test: kill the packer as it starts the last rank's tensor table."""
import json
import os
from pathlib import Path
import signal
import struct
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    stop = tmp / "stop.cpp"
    stop.write_text("""
#include "ds41j_pack.h"
#include <csignal>
#include <cstdlib>
#include <unistd.h>
extern "C" ssize_t __real_write(int, const void*, size_t);
extern "C" ssize_t __wrap_write(int fd, const void* data, size_t size) {
    static int tables = 0;
    if (std::getenv("STOP_AT_TABLE") && lseek(fd, 0, SEEK_CUR) == sizeof(ds41j::PackHeader)
        && ++tables == 2) std::raise(SIGKILL);
    return __real_write(fd, data, size);
}
""")
    packer = tmp / "pack"
    sp.run(["g++", "-std=c++17", "-I", root / "include", root / "src/packer/ds41j_pack.cpp",
            stop, "-Wl,--wrap=write", "-o", packer], check=True)
    (tmp / "config.json").write_text("{}")
    (tmp / "tokenizer.json").write_text("{}")
    names = ["layers.0.attn_norm.weight", "norm.weight"]
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(names, "a.safetensors")}))
    header = json.dumps({key: dict(dtype="BF16", shape=[128], data_offsets=[i*256, (i+1)*256])
                         for i, key in enumerate(names)}).encode()
    (tmp / "a.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\x80\x3f" * 256)
    out = tmp / "ranks"
    cmd = [packer, "--model", tmp, "--out", out, "--tp", "2"]
    sp.run(cmd, check=True)
    first, last = out / "rank0.ds41j", out / "rank1.ds41j"
    expected = [p.read_bytes() for p in (first, last)]
    assert all(data.startswith(b"DS41JHT1") and b"\0norm.weight\0" in data for data in expected)
    result = sp.run(cmd, env=dict(os.environ, STOP_AT_TABLE="1"))
    assert result.returncode == -signal.SIGKILL
    assert first.read_bytes() == expected[0]
    assert not last.read_bytes().startswith(b"DS41JHT1"), "unfinished table has a valid header"
    sp.run(cmd, check=True)
    assert [first.read_bytes(), last.read_bytes()] == expected
print("interrupted table and retry passed")
