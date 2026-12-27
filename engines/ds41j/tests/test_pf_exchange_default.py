#!/usr/bin/env python3
"""CPU test, no GPU: takes the choice between the 8-bit and the 16-bit exchange out of ds41j_engine.cu.
On two Sparks a prompt must be exchanged the same way whatever the length of its pieces, unless DS41J_PF_RS_FP8 says otherwise."""
import os, pathlib, re, subprocess as sp, tempfile

eng = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()
helper = re.search(r"^static bool pf_rs_fp8\(.*?^}\n", eng, re.S | re.M)
overlap = eng[eng.index("            static const bool pf_rs_fp8_en" if "static const bool pf_rs_fp8_en" in eng else "            const bool pf_rs_fp8_en"):]
overlap = overlap[:overlap.index("            const size_t sh_g_n")]
rows = re.findall(r"            const bool dec_use_rs_fp8 = .*?;\n", eng, re.S)
assert len(rows) == 2

code = r'''
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
constexpr int kHiddenSize = 5120;
struct { bool is_uma = true; } weights_;
struct { int w; bool is_roce_tp4() { return w == 4; } bool ring_active() { return true; } } comm_;
''' + (helper.group(0) if helper else "") + r'''
int main() {
    for (int W : {2, 4}) {
        comm_.w = W;
        int eight = 0, sixteen = 0;
        for (int M = 512; M <= 4096; M += 8) {
            const int M_h_loc = M / 2 / W, M_cur_loc = M / W;
            {
''' + overlap + "(use_rs_fp8 ? eight : sixteen)++; if (W == 2) (use_ag_fp8 ? eight : sixteen)++;\n            }\n" + "".join(
    "{\n" + r + "(dec_use_rs_fp8 ? eight : sixteen)++;\n}\n" for r in rows) + r'''
        }
        printf("%s%d", W == 2 ? "" : " ", eight == 0 ? 16 : sixteen == 0 ? 8 : 0);   // 0: depends on the length
    }
}
'''
bad = 0
with tempfile.TemporaryDirectory() as d:
    src, exe = pathlib.Path(d, "t.cpp"), pathlib.Path(d, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-o", exe, src], check=True)
    for value, two in ((None, "16"), ("", "16"), ("0", "16"), ("1", "!16")):
        env = {k: v for k, v in os.environ.items() if k != "DS41J_PF_RS_FP8"}
        if value is not None:
            env["DS41J_PF_RS_FP8"] = value
        got = sp.run([exe], env=env, check=True, capture_output=True, text=True).stdout.split()
        ok = (got[0] == "16") == (two == "16") and (got[1] == "16") == (value == "0")
        bad += not ok
        print(f"DS41J_PF_RS_FP8={value!r}: two Sparks {got[0]}, four Sparks {got[1]} (0: depends on the length)", "ok" if ok else "FAIL")
raise SystemExit(bad != 0)
