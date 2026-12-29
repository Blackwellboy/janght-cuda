"""Run Muse's prefix selection on CPU with a fake control link."""
import subprocess
import tempfile
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "src/muse_engine.cpp").read_text()
start = source.index("if (comm_.is_distributed() && !comm_.alive()) return lost_peer();", source.index("auto lost_peer ="))
start = source.index("\n", start)
stop = source.index("const bool has_penalty", start)
cpp = """
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <vector>
enum class CtrlOp { ResetKv, TruncateKv };
struct Comm {
    bool two;
    int resets=0;
    bool is_distributed(){ return two; }
    bool send_step(uint32_t op){ resets+=op==uint32_t(CtrlOp::ResetKv); return true; }
    bool bcast_step(void*,int){ return true; }
};
struct Draft {
    int n;
    bool active(){ return true; }
    int kv_len(){ return n; }
    void reset_kv(){ n=0; }
    void reset_active_vocab(){}
    void truncate_kv(int k){ n=k; }
    void note_tokens(const int*, int){}
};
void run(bool two, bool mask, int saved, int common, int want) {
    struct {bool enable_prefix=true, enable_dflash2=true;} opts_;
    struct {struct {int sliding_window=2048;} cfg;} weights_, dflash_weights_;
    struct {bool logit_mask_fn;} params{mask};
    struct {int cached_tokens;} res{};
    auto control_error=[](){assert(false);};
    Comm comm_{two};
    Draft dflash2_{saved};
    std::vector<int> cached_seq_(4096);
    std::iota(cached_seq_.begin(), cached_seq_.end(), 1);
    auto prompt_tokens = cached_seq_;
    prompt_tokens.resize(common);
    prompt_tokens.resize(4104, -1);
""" + source[start:stop] + """
    assert(res.cached_tokens==want);
    assert(pos==want && int(cached_seq_.size())==want);
    assert(comm_.resets==int(two && !want));
    assert(use_df==!mask);
    assert(dflash2_.kv_len()==(want?saved:0));
}
int main() {
    for(bool two : {false,true}) {
        run(two,true,0,4096,4096);     // second constrained turn
        run(two,false,0,4096,0);       // enabling draft requires real taps
        run(two,false,4096,4096,4096);
        run(two,true,0,4095,0);        // wrapped edit still misses
        run(two,true,0,0,0);
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "test"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe], input=cpp, text=True, check=True)
    subprocess.run([exe], cwd=tmp, check=True)
