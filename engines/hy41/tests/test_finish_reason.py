"""Clients decide from finish_reason whether an answer is complete, so a cut answer must say so."""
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


def test_last_completions_chunk_has_text():
    with Server(REPLY) as s:
        for e in s.stream("/v1/completions", ASK):
            assert isinstance(e["choices"][0].get("text"), str), e


if __name__ == "__main__":
    run(globals())
