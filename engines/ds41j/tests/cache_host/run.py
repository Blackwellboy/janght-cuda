"""Run a cache case against this checkout's host logic with CPU KV sentinels."""
import os, subprocess as sp, sys, tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
s=(root/'src/model/ds41j_engine.cu').read_text()
h=(root/'include/ds41j_engine.h').read_text()
def part(a,b,src=s):
    start=src.index(a)
    return src[start:src.index(b,start)]
def method(key):return part(key,'\n}')+'\n}\n'
src=part('static int& short_prompt_most()', 'static double plan_rate()')+method('static uint64_t hash_f32_patches(')
src+='struct Engine {\n'+part('    enum class SlotState','    // Control plane opcodes',h)+'\n#include "state.h"\n'
if 'void Engine::trim_checkpoints()' in s:
    src+='std::atomic<uint64_t> saved_points_{0};\n'
    for key in ['void Engine::count_checkpoints','void Engine::trim_checkpoints']:
        src+=method(key).replace('Engine::','')
for key in ['bool Engine::demote_parked_slot_to_pool','int Engine::allocate_slot','void Engine::maybe_capture_checkpoint','void Engine::park_or_free_slot','ds41_status_t Engine::submit_impl','ds41_status_t Engine::cancel_impl']:
    src+=method(key).replace('Engine::','').replace('int slot_idx, bool capture_tip)', 'int slot_idx, bool capture_tip=true)').replace('allocate_slot(int protect_slot)', 'allocate_slot(int protect_slot=-1)')
src+='''
int skip(int M,int prompt_total_len,int start_pos,int l){
    const auto logits_mode=LogitsMode::None;
'''+part('    static const bool disable_dec_pyr','    const int cap_rows =')+'''
    return dec_layer_row_off(l);
}
uint64_t image_id(const Img& im){
    VlSpanMeta vl_metas[1];int i=0;
'''+part('            vl_metas[i].span_start = im.', '            vl_metas[i].d_embeds = nullptr;')+'''
    return vl_metas[0].content_hash;
}
int probe(const std::vector<int32_t>& input,const std::vector<VlSpanMeta>& vl_metas,ds41_submit_opts_t sopts={}){
    auto prompt_tokens=input.data();size_t prompt_len=input.size();
'''+part('        int expected_cached = 0;', '        for (size_t i = 0; i < num_images; ++i) {')+'''
    return expected_cached;
}
};\n'''

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp)/'methods.h').write_text(src)
    exe=tmp+'/case'
    sp.run(['g++','-std=c++17','-O0','-no-pie','-fsanitize=address,undefined',
            '-fno-sanitize-recover=all','-I'+str(here),'-I'+tmp,str(here/sys.argv[1]),'-o',exe],
           timeout=40,check=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('DS41')}
    raise SystemExit(sp.run([exe],env=env,timeout=15).returncode)
