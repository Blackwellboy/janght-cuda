#!/usr/bin/env python3
"""CPU test, no GPU: a prompt longer than --max-seq must be refused before it reaches the KV cache.
First the engine alone, then the real server with a small made-up tokenizer (one word per character)."""
import json, pathlib, socket, subprocess as sp, sys, tempfile, time, urllib.error, urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build, root

code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
using namespace hy41;
int main() {
    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false;
    Hy41Engine e; std::string err;
    if (!e.init(cfg, &err)) return 2;
    SamplingParams sp; sp.max_tokens = 100;
    struct { int prompt, words; } cases[] = {{4090, 1}, {4096, 1}, {4097, 0}, {9000, 0}, {4000, 88}};
    int bad = 0;
    for (auto c : cases) {
        std::vector<int32_t> out;
        fake::count = {};
        e.generate(std::vector<int32_t>(c.prompt, 100 + c.prompt), sp, out);
        const bool ok = (c.words == 88 ? out.size() >= 80 : (int)out.size() == c.words) && !fake::count.kv_rows_outside;
        std::printf("%s prompt %d of 4096: %zu words back, %ld KV rows written past the end\n", ok ? "PASS" : "FAIL", c.prompt, out.size(), fake::count.kv_rows_outside);
        bad += !ok;
    }
    return bad != 0;
}
'''


def ask(port, path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as a: return a.status, a.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()


with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    bad = sp.run([build(t, code)]).returncode
    (t / "tokenizer.json").write_text(json.dumps({"added_tokens": [], "model": {"vocab": {chr(c): c for c in range(33, 127)}, "merges": []}}))
    exe = build(t, root / "src/server/hy41_server.cpp", [root / "src/server/hy41_tokenizer.cpp"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = sp.Popen([exe, "--pack", t, "--host", "127.0.0.1", "--port", str(port), "--max-seq", "4096", "--no-engram"], stderr=sp.DEVNULL)
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", port), 1).close(); break
            except OSError: time.sleep(0.1)
        for stream in (False, True):
            for path, body in (("/v1/completions", {"prompt": "a" * 5000}), ("/v1/chat/completions", {"messages": [{"role": "user", "content": "a" * 5000}]}),
                               ("/v1/messages", {"messages": [{"role": "user", "content": "a" * 5000}]})):
                code, text = ask(port, path, {**body, "max_tokens": 4, "stream": stream})
                ok = code == 400 and "4096" in json.loads(text)["error"]["message"]
                print("PASS" if ok else "FAIL", path, "stream" if stream else "whole", code, text[:160].replace("\n", " "))
                bad |= not ok
        code, text = ask(port, "/v1/completions", {"prompt": "a" * 50, "max_tokens": 4})
        ok = code == 200 and json.loads(text)["usage"]["completion_tokens"] == 4
        print("PASS" if ok else "FAIL", "a short prompt after that", code)
        bad |= not ok
    finally:
        p.kill(); p.wait()
sys.exit(bad)
