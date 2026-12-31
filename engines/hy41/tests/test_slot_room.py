"""Run the real engine and scheduler with a tiny CPU model across the slot limit."""
import http.client
import json
import os
from unittest.mock import patch

from cpu_engine.build import build
from cpu_server import ROOT, TMP, Server
from test_concurrent_clients import send_only

# Scores depend on the last input byte. Prefer JSON punctuation over whitespace
# where the schema disallows the seven usual candidates.
MODEL = """
    hy41::EngineConfig ecfg;
    ecfg.enable_graphs = false;
    fake::memory = 128ULL << 30;
    fake::target_logits = [](const int32_t* text, int n, float* row, int vocab) {
        usleep(2500);
        std::fill(row, row + vocab, -100.0f);
        const int last = n > 0 ? text[n - 1] : 0;
        for (int i = 0; i < 7; ++i) row['A' + (i + last) % 7] = 3.5f - 0.18f * i;
        for (char c : std::string("{}\\":x")) row[c] = -12.0f;
        row[hy41::kEosTokId] = -10.0f;
    };
"""


def test_sampling_across_slot_limit():
    src = ROOT / "src/server"
    server = (src / "hy41_server.cpp").read_text()
    main = '#include "fake_engine_parts.h"\n' + server.replace("hy41::EngineConfig ecfg;", MODEL)
    binary = build(TMP, main, (src / "hy41_tokenizer.cpp", "-I", src))
    path = "/v1/chat/completions"
    peer = dict(messages=[dict(role="user", content="Count.")], reasoning_effort="no_think",
                temperature=0.9, top_k=6, top_p=0.96, seed=17, max_tokens=96)
    ask = dict(peer, messages=[dict(role="user", content="x" * 924)], seed=12345,
               repetition_penalty=1.18, presence_penalty=0.22, frequency_penalty=0.08)
    schema = dict(type="object", properties={"x": {"type": "string", "enum": ["A" * 80]}},
                  required=["x"], additionalProperties=False)
    masked = dict(ask, temperature=0, response_format=dict(type="json_schema",
                  json_schema=dict(name="reply", schema=schema)))
    options = ("--no-engram", "--no-dfly2", "--max-batch", "2", "--max-seq", "4096", "--batch-ctx", "1024")
    with patch.object(Server, "binary", binary), patch.dict(os.environ, HY41_SSE_PACE_MS="0"), Server(args=options) as s:
        for body in (ask, masked):
            alone = s.post(path, body)
            text = alone["choices"][0]["message"]["content"]
            assert alone["usage"]["prompt_tokens"] < 1024 < alone["usage"]["total_tokens"]
            assert alone["choices"][0]["finish_reason"] == ("stop" if body is masked else "length")
            if body is masked:
                assert json.loads(text) == {"x": "A" * 80}
            else:
                assert len(text) == 96 and len(set(text)) > 1
            # Start the tested request in a batch. Its peer finishes first.
            with send_only(s.port, dict(peer, stream=True)) as client:
                client.settimeout(15)
                with http.client.HTTPResponse(client) as events:
                    events.begin()
                    assert events.status == 200
                    assert any(line.startswith(b"data: {") for line in events)
                    together = s.post(path, body)
                    assert b"[DONE]" in events.read()
            assert together["choices"] == alone["choices"]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                assert together["usage"][key] == alone["usage"][key]


if __name__ == "__main__":
    test_sampling_across_slot_limit()
