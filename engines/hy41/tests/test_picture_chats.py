#!/usr/bin/env python3
"""CPU test, no GPU: a prompt with a picture must not cost the text chats around it their saved memory (chat_cache_mb)."""
import pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#define private public
#include "fake_engine_parts.h"
#undef private
#include <cstdio>
#include <cstdlib>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace hy41;
using Words = std::vector<int32_t>;
constexpr size_t GiB = 1ULL << 30;
static int bad = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); bad += !ok; }

static std::unique_ptr<Hy41Engine> engine(int cache_mb, int rank = 0, int world = 1) {
    EngineConfig cfg; cfg.max_seq_len = 32768; cfg.enable_engram = false; cfg.enable_graphs = false;
    cfg.chat_cache_mb = cache_mb; cfg.rank = rank; cfg.world_size = world;
    auto e = std::make_unique<Hy41Engine>(); std::string err;
    if (!e->init(cfg, &err)) std::exit(2);
    e->vision_loaded_ = e->vision_.valid_ = rank == 0;
    return e;
}

static bool right = true;
// One turn of a text chat; returns how many words were reused
static int say(Hy41Engine& e, Words& chat, int id, int n) {
    for (int i = 0; i < n; ++i) chat.push_back(60000 + id * 1000 + int(chat.size()) % 977);
    SamplingParams p; p.max_tokens = 20; Words out; StepTiming tm;
    fake::count = {}; fake::draft_calls = 0; fake::text = chat;
    if (!e.generate(chat, p, out, &tm)) std::exit(3);
    int32_t w = chat.back(); right = right && out.size() == 20 && !fake::count.kv_rows_of_other_text && !fake::count.kv_rows_outside && !fake::count.copies_outside;
    for (int32_t o : out) { w = fake::next_word(w); right = right && o == w; }
    right = right && e.state_.mrope_delta == 0;
    chat.insert(chat.end(), out.begin(), out.end());
    return tm.cached_tokens;
}
static void picture(Hy41Engine& e) {
    vision::PreprocessedImage im; im.grid_h = im.grid_w = 8; im.rows = 4; im.cols = 5;
    Words p(700, 61234); p.push_back(vision::kImageStartTokId); p.insert(p.end(), im.num_tokens(), kImageTokId); p.push_back(vision::kImageEndTokId); p.insert(p.end(), 9, 61235);
    SamplingParams s; s.max_tokens = 1; Words out;
    fake::count = {}; fake::draft_calls = 0; fake::text = p;
    if (!e.generate_vl(p, {im}, s, out)) std::exit(5);
}

static void run(Hy41Engine& e, const char* saved, const char* current) {
    Words a, b;
    say(e, a, 1, 3000); say(e, b, 2, 4000);   // a is saved, b is the current chat
    picture(e);
    check(say(e, a, 1, 40) > 2900, saved);
    check(say(e, b, 2, 40) > 3900, current);
    picture(e); picture(e);
    check(say(e, b, 2, 40) > 3900 && say(e, a, 1, 40) > 2900 && right, "again after two pictures, all replies right");
}

int main() {
    fake::memory = 100 * GiB; fake::peer_fd = -1;
    { auto e = engine(4096); run(*e, "a saved chat goes on after a picture without being read again", "so does the chat right before the picture"); }
    { auto e = engine(0); Words a; say(*e, a, 1, 3000); picture(*e); check(say(*e, a, 1, 40) == 0 && right && e->saved_chats_.empty(), "nothing is saved when that is off"); }

    int s[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, s)) return 4;
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        alarm(40);
        auto e = engine(0, 1, 2);
        fake::peer_fd = s[1];
        const int rc = e->run_worker_loop();
        const uint64_t n = e->saved_chats_.size() * 1000 + (e->state_.mrope_delta == 0);
        std::_Exit(rc == 0 && write(s[1], &n, 8) == 8 ? 0 : 1);
    }
    alarm(40);
    auto e = engine(4096, 0, 2);
    fake::peer_fd = s[0];
    run(*e, "two ranks: a saved chat", "two ranks: the chat right before");
    e->stop_workers();
    uint64_t theirs = 0; const bool got = recv(s[0], &theirs, 8, MSG_WAITALL) == 8; int st = 1; waitpid(pid, &st, 0); fake::peer_fd = -1;
    check(got && st == 0 && theirs == e->saved_chats_.size() * 1000 + 1, "two ranks: both keep the same chats");
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    sys.exit(sp.run([build(t, code)]).returncode)
