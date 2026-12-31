"""The real scheduler and sampler should keep the next draw when a second chat joins."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from unittest.mock import patch

from cpu_engine.build import build
from cpu_server import ROOT, TMP, Server
from test_concurrent_clients import send_only

# Every position has the same seven candidate bytes, alone and in a batch.
# Leave time for the short chat to start and finish during the long one.
MODEL = """
    hy41::EngineConfig ecfg;
    ecfg.enable_graphs = false;
    fake::memory = 128ULL << 30;
    fake::target_logits = [](const int32_t*, int, float* row, int n) {
        usleep(6000);
        std::fill(row, row + n, -100.0f);
        for (int i = 0; i < 7; ++i) row['A' + i] = 3.5f - 0.18f * i;
    };
"""


def test_seed_handoff():
    src = ROOT / "src/server"
    server = (src / "hy41_server.cpp").read_text()
    main = '#include "fake_engine_parts.h"\n' + server.replace("hy41::EngineConfig ecfg;", MODEL)
    binary = build(TMP, main, (src / "hy41_tokenizer.cpp", "-I", src))
    path = "/v1/chat/completions"
    long = dict(messages=[dict(role="user", content="Count.")], reasoning_effort="no_think",
                temperature=0.9, top_k=6, top_p=0.96, seed=12345, max_tokens=64)
    short = dict(long, messages=[dict(role="user", content="Short.")], seed=17, max_tokens=4)
    options = ("--no-engram", "--no-dfly2", "--max-batch", "2", "--max-seq", "4096")
    with patch.object(Server, "binary", binary), patch.dict(os.environ, HY41_SSE_PACE_MS="0"), Server(args=options) as s:
        def answer(body):
            return s.post(path, body)["choices"][0]["message"]["content"]

        expected, other = answer(long), answer(short)
        assert len(expected) == 64 and len(set(expected)) > 1
        with send_only(s.port, dict(long, stream=True)) as client:
            client.settimeout(15)
            with http.client.HTTPResponse(client) as response, ThreadPoolExecutor(1) as pool:
                response.begin()
                assert response.status == 200
                text = ""
                peer = None
                for line in response:
                    if not line.startswith(b"data: {"):
                        continue
                    text += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                    if len(text) >= 16 and peer is None:
                        peer = pool.submit(answer, short)
                    if len(text) >= 60:
                        assert peer.done(), "the two chats did not overlap"
                assert peer.result() == other
                assert text == expected, (text, expected)
        assert answer(long) == expected


if __name__ == "__main__":
    test_seed_handoff()
