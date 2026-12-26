"""Replay the real short-read and verification attention paths without CUDA."""
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def test_attention_splits():
    src = (HERE.parent / 'src/muse_kernels_ops.cu').read_text()
    engine = (HERE.parent / 'src/muse_engine.cpp').read_text()

    def function(name):
        i = src.index(name + '(')
        return src[src.rindex('\n', 0, i):src.index('\n}', i) + 2] + '\n'

    kernels = ''.join(function(n) for n in (
        'swz128_bf16', 'pack_bf16_pair', 'k_gqa16_tc_splitkv_part_d128',
        'k_gqa8_tc_splitkv_part_d128', 'k_gqa_splitkv_merge_d128',
        'k_gqa16_tc_flash_prefill_d128', 'k_gqa8_tc_flash_prefill_d128'))
    kernels = kernels.replace('static __device__', '__device__').replace('__align__(16)', '')
    start = engine.index('const int kv_len = start_pos + M;')
    graph = engine[start:engine.index('\n\n', start)]
    # Include the actual eager and captured call arguments.
    for marker, name in [('d_start_pos_', 'captured'), ('nullptr', 'eager')]:
        m = re.search(r'h_tree_mask != nullptr,\s+' + marker + r', ([^,]+), ([^;]+)\);', engine)
        graph += f'\nint {name} = window ? {m[1]} : {m[2]};'
    start = src.index('void gated_gqa_attention(')
    choice = src[start:src.index('    if (gqa == 4', start)] + '\n    abort();\n}\n'
    choice = re.sub(r'const int h_groups = .*?return;', 'abort();', choice, flags=re.S)
    choice = re.sub(r'(k_\w+)<<<(.*?), (\d+), 0, stream>>>([^;]+);',
                    r'cpu_launch(\2, \3, [&] { \1\4; });', choice)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'attention.inc').write_text(kernels + choice)
        (Path(tmp) / 'graph.inc').write_text(graph)
        exe = Path(tmp) / 'splits'
        subprocess.run(['g++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-ffp-contract=off',
                        '-U_FORTIFY_SOURCE', '-I', tmp, HERE / 'test_attention_splits.cpp', '-o', exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == '__main__':
    test_attention_splits()
