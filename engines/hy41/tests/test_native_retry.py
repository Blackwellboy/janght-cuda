#!/usr/bin/env python3
"""Retry an interrupted append through the native API, without a server."""
import pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cassert>
#include <cstdio>
using namespace hy41;

int main() {
    EngineConfig cfg;
    cfg.enable_engram = cfg.enable_graphs = false;
    cfg.max_seq_len = 16384;
    fake::target_logits = [](const int32_t* text, int n, float* logits, int vocab) {
        std::fill(logits, logits + vocab, -10.f);
        logits[fake::next_word(text[n - 1])] = 10.f;
    };
    int bad = 0;
    for (bool saved : {false, true}) for (bool penalties : {false, true}) {
        fake::memory = 100ULL << 30;
        cfg.chat_cache_mb = saved ? 4096 : 0;
        SamplingParams sp;
        sp.max_tokens = 16;
        if (penalties) sp.presence_penalty = 0.1f; // use the saved scores
        Hy41Engine e;
        assert(e.init(cfg));
        std::vector<int32_t> chat(1024, 31), first, out;
        assert(e.generate(chat, sp, first));
        chat.insert(chat.end(), first.begin(), first.end());
        chat.insert(chat.end(), cfg.prefill_chunk + 37, 52);
        int chunks = 0;
        sp.cancel_prefill = [&] { return ++chunks == 2; };
        assert(!e.generate(chat, sp, out) && chunks == 2 && out.empty());
        sp.cancel_prefill = {};
        if (saved) {
            // Switching chats saves the interrupted one. Reset only clears the active chat.
            std::vector<int32_t> other(700, 87);
            assert(e.generate(other, sp, out));
            e.reset_sequence();
            fake::text = chat;
        }

        StepTiming tm;
        assert(e.generate(chat, sp, out, &tm));
        assert(tm.cached_tokens >= int(chat.size()) - 4);
        std::vector<int32_t> again, edited, reset, fresh, fresh_edit;
        assert(e.generate(chat, sp, again, &tm) && tm.cached_tokens == int(chat.size()));
        auto edit = chat;
        edit.back() = 73;
        assert(e.generate(edit, sp, edited));
        e.reset_sequence();
        assert(e.generate(chat, sp, reset, &tm) && tm.cached_tokens == 0);
        Hy41Engine cold;
        assert(cold.init(cfg) && cold.generate(chat, sp, fresh));
        cold.reset_sequence();
        assert(cold.generate(edit, sp, fresh_edit));
        assert(fresh.size() == 16 && fresh != fresh_edit && fresh.front() != first.front());
        std::printf("%s saved %d, first %d, retry %d, fresh %d, replay %d, edit %d, reset %d\n",
                    penalties ? "scores" : "greedy", saved, first.front(), out.front(), fresh.front(),
                    again == fresh, edited == fresh_edit, reset == fresh);
        bad += out != fresh || again != fresh || edited != fresh_edit || reset != fresh;
    }
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    sys.exit(sp.run([build(t, code)]).returncode)
