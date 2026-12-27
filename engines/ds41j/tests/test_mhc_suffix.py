"""Exercise the real prefill dispatcher and both mHC paths on the CPU."""
from pathlib import Path
import re
import subprocess
import tempfile

from test_split_merge import function

HERE = Path(__file__).resolve().parent


def test_mhc_suffix():
    src = (HERE.parent / "src/kernels/ds41j_attn_csa2.cu").read_text()
    names = """warp_sum_f32 warp_max_f32 pack_bf16x2 ceil_pow2_u8 swz128x4_offset_mhc
        k_pad_swz128x4_scales_mhc quant_warp32_to_i8_eo k_mhc_collapse_rsqrt
        warp_mhc_sinkhorn_one_row k_mhc_sinkhorn_warp k_mhc_fn_gemm_pf_tc_sk4
        k_mhc_post_combine_fn_sinkhorn_pf_tc"""
    kernels = "".join(function(src, name) for name in names.split())
    kernels = kernels.replace("__shared__ alignas(16)", "alignas(16) __shared__")
    # The host copies each 16-byte transfer immediately.
    kernels = re.sub(r'^\s*asm volatile\("cp\.async\..*$', '', kernels, flags=re.M)
    start = src.index("void mhc_pre_and_norm(")
    dispatch = src[start:src.index("\n}", start) + 2]
    dispatch = re.sub(r"(k_\w+(?:<false>)?)<<<(.*?), 0, s>>>([^;]+);",
                      r"launch(\2, [&] { \1\3; });", dispatch)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernels.inc").write_text(kernels)
        (Path(tmp) / "dispatch.inc").write_text(dispatch)
        exe = Path(tmp) / "suffix"
        subprocess.run(["g++", "-std=c++17", "-O2", "-U_FORTIFY_SOURCE", "-ffp-contract=off",
                        "-fno-strict-aliasing", "-I", tmp, "-I", HERE.parent / "include",
                        HERE / "test_mhc_suffix.cpp", "-o", exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_mhc_suffix()
