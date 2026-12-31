"""Exercise real prompt chunks with CPU kernels, and stop with stand-in process tools."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from cpu_server import ROOT, TMP, Server, run
from test_concurrent_clients import send_only

sys.path.insert(0, str(ROOT / "tests/cpu_engine"))
from build import build

# Hold the first large chunk until the socket is closed. The real forward
# still completes, so an immediate retry can reuse its prefix.
embed = "_ZN4hy417kernels25launch_embed_broadcast_hcEPKiPK13__nv_bfloat16PS3_iiPv"
hook = r'''
#include "fake_engine_parts.h"
#include <fstream>
#include <unistd.h>
#define ARGS const int32_t* ids, const __nv_bfloat16* w, __nv_bfloat16* out, int n, int d, cudaStream_t s
extern "C" void __real_EMBED(ARGS);
extern "C" void __wrap_EMBED(ARGS) {
    std::string log = getenv("FAKE_PROMPTS");
    std::ofstream(log, std::ios::app) << n << std::endl;
    if (n == 8192)
        for (int i = 0; i < 500 && access((log + ".go").c_str(), F_OK); ++i) usleep(10000);
    __real_EMBED(ids, w, out, n, d, s);
}
'''


def test_disconnect_or_stop_during_prompt():
    old = Server.binary
    src = ROOT / "src/server"
    Server.binary = build(TMP, hook.replace("EMBED", embed),
                          (src / "hy41_server.cpp", src / "hy41_tokenizer.cpp", "-Wl,--wrap=" + embed))
    try:
        for stream, stop in ((False, False), (True, False), (False, True)):
            ask = {"messages": [{"role": "user", "content": "x" * 18000}], "max_tokens": 1}
            with Server(args=("--no-engram", "--no-dfly2", "--max-seq", "24576")) as s:
                gate = Path(str(s.prompts_file) + ".go")
                gate.unlink(missing_ok=True)
                with send_only(s.port, dict(ask, stream=stream)) as client:
                    if stream:
                        assert b"200" in client.recv(4096)
                    for _ in range(300):
                        if s.prompts_file.read_text().strip():
                            break
                        time.sleep(.01)
                    assert s.prompts_file.read_text().split() == ["8192"]
                    if stop:
                        s.proc.terminate()
                        gate.touch()
                        assert s.proc.wait(timeout=5) == 0
                        assert s.prompts_file.read_text().split() == ["8192"]
                        continue
                gate.touch()
                path = "/v1/chat/completions"
                small = dict(ask, messages=[{"role": "user", "content": "hello"}])
                assert s.post(path, small)["choices"]
                rows = list(map(int, s.prompts_file.read_text().split()))
                assert len(rows) == 2 and rows[1] < 100, rows
                answer = s.post(path, ask)
                assert answer["choices"] == s.post(path, ask)["choices"]
    finally:
        Server.binary = old


def test_retry_after_last_chunk():
    # The CPU shims cannot replay graphs. Give the scheduler room for the
    # default slots and make the first token depend on the length of the chat.
    src = ROOT / "src/server"
    server = (src / "hy41_server.cpp").read_text()
    init = "hy41::EngineConfig ecfg;"
    assert server.count(init) == 1
    server = server.replace(init, init + """
    ecfg.enable_graphs = false;
    fake::memory = 100ULL << 30;
    fake::best_word = [](int32_t) { return fake::text.size() > 6000 ? 'B' : 'A'; };
    """)
    # Hold the final chunk of the follow-up until the client closes.
    code = hook.replace("n == 8192", "n > 3000 && n < 5000").replace("EMBED", embed)
    old = Server.binary
    Server.binary = build(TMP, code + server, ("-I" + str(src), src / "hy41_tokenizer.cpp", "-Wl,--wrap=" + embed))
    path = "/v1/chat/completions"
    first = dict(messages=[dict(role="user", content="x" * 5000)], max_tokens=8,
                 temperature=0, reasoning_effort="no_think")
    try:
        for args in [("--no-engram",), ("--no-engram", "--max-batch", "1")]:
            for stream in (False, True):
                with Server(args=args) as s:
                    msg = s.post(path, first)["choices"][0]["message"]
                    assert msg["content"].startswith("A"), msg
                    follow = dict(first, messages=first["messages"] + [msg, dict(role="user", content="y" * 4000)])
                    gate = Path(str(s.prompts_file) + ".go")
                    gate.unlink(missing_ok=True)
                    s.prompts_file.write_text("")
                    with send_only(s.port, dict(follow, stream=stream)) as client:
                        if stream:
                            assert b"200" in client.recv(4096)
                        for _ in range(500):
                            if s.prompts_file.read_text().strip():
                                break
                            time.sleep(.01)
                        assert 3000 < int(s.prompts_file.read_text()) < 5000
                    # Let the close reach the server before completing that chunk.
                    assert s.request("/health")[0] == 200
                    gate.touch()
                    retry = s.post(path, follow)
                with Server(args=args) as fresh:
                    full = fresh.post(path, follow)
                assert full["choices"][0]["message"]["content"].startswith("B"), full
                assert retry["choices"] == full["choices"], (retry, full)
                assert retry["usage"]["prompt_tokens_details"]["cached_tokens"] > 9000
    finally:
        Server.binary = old


def test_half_closed_stream_keeps_its_answer():
    # This client has only finished sending. It still reads its answer.
    old = Server.binary
    src = ROOT / "src/server"
    Server.binary = build(TMP, hook.replace("EMBED", embed),
                          (src / "hy41_server.cpp", src / "hy41_tokenizer.cpp", "-Wl,--wrap=" + embed))
    try:
        with Server(args=("--no-engram", "--no-dfly2", "--max-seq", "24576")) as s:
            gate = Path(str(s.prompts_file) + ".go")
            gate.unlink(missing_ok=True)
            ask = {"messages": [{"role": "user", "content": "x" * 18000}], "max_tokens": 1, "stream": True}
            with send_only(s.port, ask) as client:
                got = client.recv(4096)
                for _ in range(300):
                    if s.prompts_file.read_text().strip():
                        break
                    time.sleep(.01)
                client.shutdown(socket.SHUT_WR)
                gate.touch()
                client.settimeout(20)
                while part := client.recv(4096):
                    got += part
            assert b"[DONE]" in got, got[-300:]
            assert len(s.prompts_file.read_text().split()) == 3
    finally:
        Server.binary = old


def test_stop_waits_for_exit():
    # Never signal any real process. A rank needs over a second to exit.
    for name, body in {
        "pkill": "echo 12 > ticks",
        "pgrep": 'n=$(cat ticks); [ "$n" -gt 0 ] || exit 1; echo $((n-1)) > ticks',
        "ssh": 'bash -c "$3"',
    }.items():
        cmd = TMP / name
        cmd.write_text("#!/bin/sh\n" + body + "\n")
        cmd.chmod(0o755)
    with patch.dict(os.environ, PATH=str(TMP) + os.pathsep + os.environ["PATH"]):
        for ranks in (1, 2):
            subprocess.run(["bash", ROOT / "scripts/hy41spark", "stop", "--tp", str(ranks)],
                           cwd=TMP, timeout=8, check=True)
            assert (TMP / "ticks").read_text().strip() == "0", "reported stopped before exit"
        # A process still there at the deadline must not be reported as stopped.
        (TMP / "pgrep").write_text("#!/bin/sh\nexit 0\n")
        (TMP / "sleep").write_text("#!/bin/sh\nexit 0\n")
        (TMP / "sleep").chmod(0o755)
        r = subprocess.run(["bash", ROOT / "scripts/hy41spark", "stop", "--tp", "1"],
                           cwd=TMP, timeout=5, capture_output=True)
        assert r.returncode and b"Stopped all" not in r.stdout


if __name__ == "__main__":
    run(globals())
