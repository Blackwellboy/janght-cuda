#!/usr/bin/env python3
"""CPU test, no GPU: takes the Engram row picking out of ds41j_engine.cu and checks it.
When every Spark has the tables, each fetches only its share of the rows. They must be the rows it used to pick out of the
full fetch, for two and four Sparks and a range of chunk sizes."""
import pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()


def cut(a, b):
    i = s.index(a)
    return s[i:s.index(b, i) + len(b)]


pick = cut("    auto begin_engram = [&](", "\n    };")
code = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
constexpr int kEngramRowsPerTok = 24;
std::vector<int64_t> got;
struct { void begin_prefetch_packed_fp8(int, const int64_t* r, int m, uint8_t*) { got.assign(r, r + size_t(m) * kEngramRowsPerTok); } } engram_;
int main() {
    long n = 0;
    for (int W : {2, 4}) for (int M = 512; M <= 32768; M += (M < 4096 ? 16 : 1040)) for (int rank = 0; rank < W; ++rank) {
        std::vector<int64_t> rows(size_t(M) * kEngramRowsPerTok), all;
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = int64_t(i) * 7 + 1;
        all = rows;
        auto own_engram = [&](int) { return true; };
''' + pick + r'''
        begin_engram(0, rows, M, nullptr);
        const size_t M_h = M / 2, loc = M_h / W, R = kEngramRowsPerTok;   // what the copy to the GPU picked before
        assert(got.size() == 2 * loc * R);
        for (int h = 0; h < 2; ++h)
            assert(std::equal(got.begin() + h * loc * R, got.begin() + (h + 1) * loc * R, all.begin() + (h * M_h + rank * loc) * R));
        ++n;
    }
    printf("%ld shares: same rows as before, 1/W of the fetch\n", n);
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)
    sp.run([exe], check=True, timeout=120)
