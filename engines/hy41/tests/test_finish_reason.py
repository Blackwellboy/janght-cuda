"""Clients decide from finish_reason whether an answer is complete, so a cut answer must say so."""
import json

from cpu_server import EOS, THINK_END, Server, run

ASK = {"messages": [{"role": "user", "content": "q"}], "prompt": "q"}
REPLY = [THINK_END, *b"answer", EOS]


def test_every_endpoint():
    with Server(REPLY) as s:
        for limit, openai, anthropic in ((3, "length", "max_tokens"), (7, "length", "max_tokens"),
                                         (8, "stop", "end_turn"), (100, "stop", "end_turn")):
            ask = dict(ASK, max_tokens=limit)
            for path in "/v1/chat/completions", "/v1/completions":
                assert s.post(path, ask)["choices"][0]["finish_reason"] == openai, (path, limit)
                events = s.stream(path, ask)
                assert events[-1]["choices"][0]["finish_reason"] == openai, (path, limit)
                assert all(e["choices"][0]["finish_reason"] is None for e in events[:-1])
            assert s.post("/v1/messages", ask)["stop_reason"] == anthropic, limit
            last = [e for e in s.stream("/v1/messages", ask) if e["type"] == "message_delta"]
            assert last[0]["delta"]["stop_reason"] == anthropic, limit


def test_echo_with_generation():
    path = "/v1/completions"
    prompt = 'Say "END" '
    with Server([*"caféEND".encode(), EOS]) as s:
        for echo in (False, True):
            body = dict(prompt=prompt, echo=echo, stop="END")
            want = (prompt if echo else "") + "café"
            whole = s.post(path, body)
            frames = s.stream(path, body)
            streamed = "".join(f["choices"][0]["text"] for f in frames)
            assert (whole["choices"][0]["text"], streamed) == (want, want)
            assert all(f["choices"][0]["index"] == 0 for f in frames)
            assert frames[-1]["choices"][0]["finish_reason"] == "stop"
            assert frames[-1]["usage"] == whole["usage"]
            assert whole["usage"]["completion_tokens"] == len("caféEND".encode())


def test_zero_token_completion():
    path = "/v1/completions"
    with Server([*b"ok", EOS]) as s:
        for echo in (False, True):
            body = {"prompt": "Say ok", "max_tokens": 0, "echo": echo}
            reply = s.post(path, body)
            assert reply["choices"] == [{"index": 0, "text": "Say ok" if echo else "", "finish_reason": "length"}]
            assert reply["usage"] == {"prompt_tokens": 6, "completion_tokens": 0, "total_tokens": 6}
            status, raw = s.request(path, dict(body, stream=True))
            assert status == 200 and raw.endswith(b"data: [DONE]\n\n"), raw
            frames = [json.loads(line[6:]) for line in raw.splitlines()
                      if line.startswith(b"data: ") and line != b"data: [DONE]"]
            assert "".join(f["choices"][0]["text"] for f in frames) == reply["choices"][0]["text"]
            assert frames[-1]["choices"][0]["finish_reason"] == "length"
            assert frames[-1]["usage"] == reply["usage"]
        assert s.prompts() == []
        assert s.post(path, dict(prompt="Say ok", max_tokens=-1))["choices"][0]["text"] == "ok"
        assert s.post(path, dict(prompt="Say ok", max_tokens=1))["choices"][0]["text"] == "o"


def test_zero_chat_limit():
    path = "/v1/chat/completions"
    with Server([*b"ok", EOS]) as s:
        for key in ("max_tokens", "max_completion_tokens"):
            for stream in (False, True):
                status, raw = s.request(path, {"messages": ASK["messages"], key: 0, "stream": stream})
                assert status == 400 and key in json.loads(raw)["error"]["message"], raw
        assert s.prompts() == []
        for limit, text in ((1, "o"), (-1, "ok"), (None, "ok")):
            reply = s.post(path, dict(messages=ASK["messages"], reasoning_effort="none", max_tokens=limit))
            assert reply["choices"][0]["message"]["content"] == text, limit


def test_last_completions_chunk_has_text():
    with Server(REPLY) as s:
        for e in s.stream("/v1/completions", ASK):
            assert isinstance(e["choices"][0].get("text"), str), e


if __name__ == "__main__":
    run(globals())
