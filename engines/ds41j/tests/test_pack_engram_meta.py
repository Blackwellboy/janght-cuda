"""CPU test of the rank loader's optional Engram metadata reads."""
from pathlib import Path
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
loader = (root / "src/weights/ds41j_loader.cpp").read_text()
start = loader.index("    // Read Engram hash metadata")
reads = loader[start:loader.index("    // Determine GPU VRAM budget", start)]

code = r'''
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>
using namespace ds41j;

enum Read { full, partial, interrupted, eof, error };
Read mode;
ssize_t read_part(int fd, void* dst, size_t n, off_t off) {
    if (off >= 4096) {
        if (mode == interrupted) { mode = full; errno = EINTR; return -1; }
        if (mode == error) { errno = EIO; return -1; }
        if (mode == eof) return 0;
        if (mode == partial && n > 4093) n = 4093;
    }
    return ::pread(fd, dst, n, off);
}

bool load(const std::string& pack_path, EngramHashMeta& engram_meta, std::string* err, bool present) {
    const int fd_hdr = ::open(pack_path.c_str(), O_RDONLY);
    const int rank = 0;
    PackHeader hdr{};
    std::vector<PackEntry> entries;
    auto add = [&](const char* name, size_t offset, size_t bytes) {
        PackEntry e{};
        std::strcpy(e.name, name);
        e.offset = offset;
        e.nbytes = bytes;
        entries.push_back(e);
    };
    if (present) {
        add("engram_aux.pad_id", 0, 8);
        add("engram_aux.multipliers", 256, 64);
        add("engram_aux.primes", 512, 384);
        add("engram_aux.offsets", 1024, 384);
        add("engram_aux.token_map", 4096, kVocabSize * 4);
    }
''' + reads.replace("::pread(", "::read_part(") + r'''
    return true;
}

int main(int, char** argv) {
    for (Read r : {full, partial, interrupted, eof, error}) {
        for (bool present : {false, true}) {
            mode = r;
            EngramHashMeta meta;
            std::string err;
            bool ok = load(argv[1], meta, &err, present);
            assert(ok == (!present || (r != eof && r != error)));
            assert(meta.valid == (ok && present));
            if (meta.valid)
                for (int i = 0; i < kVocabSize; ++i) assert(meta.token_map[i] == i);
            if (!ok) assert(err.find("engram_aux.token_map") != std::string::npos);
        }
    }
}
'''
with tempfile.TemporaryDirectory() as folder:
    d = Path(folder)
    sp.run(["g++", "-std=c++17", "-I", root / "include", "-x", "c++", "-", "-o", d / "test"],
           input=code, text=True, check=True)
    data = d / "metadata"
    data.write_bytes(bytes(4096) + b"".join(i.to_bytes(4, "little") for i in range(129280)))
    sp.run([d / "test", data], check=True, timeout=10)
