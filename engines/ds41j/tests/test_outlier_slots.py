"""CPU-only. Compile the real loader up to the first payload read."""

import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
import outlier_slots as slots

source = (root / "src/weights/ds41j_loader.cpp").read_text()
prefix = source[source.index("    int fd_hdr = ::open") : source.index("    auto read_host =")]
fixture = (
    r"""
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <unordered_map>
#include <iostream>
using namespace ds41j;
bool accepted(const std::string& pack_path, std::string* err) {
    int rank, world_size, i_start, i_rank;
    uint8_t model_hash[32];
"""
    + prefix
    + r"""
    ::close(fd_hdr);
    return true;
}
int main(int argc, char** argv) {
    std::string err;
    if (argc == 2) {
        if (accepted(argv[1], &err)) return 0;
        std::cerr << err << '\n';
        return 1;
    }
    PackHeader header{};
    std::memcpy(header.magic, kPackMagic, 8);
    header.version = kPackVersion;
    header.rank = std::atoi(argv[2]);
    header.world_size = 4;
    header.num_entries = 2;
    header.toc_offset = sizeof(header);
    header.data_offset = header.data_bytes = 4096;
    header.total_file_bytes = 8192;
    PackEntry table[2]{};
    for (int i=0;i<2;++i) {
        auto& e=table[i];
        std::strcpy(e.name, i ? argv[3] : "layers.0.ffn.experts.gate_proj.jt_ocol");
        e.ndim=2;
        e.dtype=uint32_t(TensorDType::I32);
        e.shape[0]=2;
        e.shape[1]=i ? std::strtoull(argv[4],nullptr,10) : 4;
        e.nbytes=8*e.shape[1];
        e.offset=i*256;
    }
    // Zero-filled column IDs are nonnegative, so the original loader uses every slot.
    int fd=::open(argv[1], O_WRONLY|O_CREAT|O_EXCL, 0600);
    if (fd<0 || ::write(fd,&header,sizeof(header)) != sizeof(header) ||
        ::write(fd,table,sizeof(table)) != sizeof(table) || ::ftruncate(fd,8192)) return 2;
    return ::close(fd);
}
"""
)

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    exe = d / "fixture"
    sp.run(
        ["g++", "-std=c++17", "-I", root / "include", "-x", "c++", "-", "-o", exe],
        check=True,
        input=fixture,
        text=True,
        timeout=30,
    )
    cases = []
    for rank, proj, n in [(0, "gate", 8), (1, "up", 9), (2, "down", 19), (3, "gate", 4)]:
        case = d / f"rank{rank}.ds41j"
        name = ("mtp.1" if rank == 3 else "layers.9") + f".ffn.experts.{proj}_proj.jt_ocol"
        sp.run([exe, case, str(rank), name, str(n)], check=True, timeout=3)
        cases.append(case)
        with patch.object(os, "pread", wraps=os.pread) as reads:
            assert slots.scan(case)[:3] == (rank, n, 2)
            assert [(c.args[2], c.args[1]) for c in reads.call_args_list] == [(0, 144), (144, 384)]
    cli = sp.run(
        [sys.executable, "-B", slots.__file__, *cases], capture_output=True, text=True, timeout=5
    )
    print(cli.stdout, end="")
    assert (
        cli.returncode == 1
        and cli.stdout.count("OVER_LIMIT") == 2
        and cli.stdout.count("max_slots=") == 4
    )
    for i, case in enumerate(cases):
        test = sp.run([exe, case], capture_output=True, text=True, timeout=3)
        if i in (1, 2):
            assert (
                test.returncode == 1 and "outlier columns" in test.stderr
            ), f"{case.name} did not reject unsupported width"
        else:
            assert test.returncode == 0, test.stderr
    for i, width in enumerate((*range(18), 2**32 + 1)):
        p = d / f"extra{i}"
        sp.run([exe, p, "0", "layers.9.ffn.experts.gate_proj.jt_ocol", str(width)], check=True)
        assert sp.run([exe, p], capture_output=True, timeout=3).returncode == int(width > 8)
    cases[0].write_bytes(cases[0].read_bytes()[:172])
    assert (
        sp.run(
            [sys.executable, "-B", slots.__file__, cases[0]], capture_output=True, timeout=3
        ).returncode
        == 1
    )
    print("OK: read 528 bytes per file, accepted 0..8, blocked over-width before payload")
