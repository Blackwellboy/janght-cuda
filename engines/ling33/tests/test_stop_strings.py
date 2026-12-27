"""A stop may span several tokens or end inside one."""
from cpu_server import EOS, server


def test_stops():
    msg = {"messages": [{"role": "user", "content": "Hi"}]}
    routes = {"completions": {"prompt": "Hi"}, "responses": {"input": "Hi"},
              "chat/completions": msg, "messages": msg}
    cases = [
        ([*b"hiSTOPbye", EOS], ["END", "STOP"], "hi", "STOP"),
        ([*b"hi", 258, EOS], ["B", "AB"], "hi", "AB"),  # ABCD in one token
        ([*b"hiSTOne", EOS], ["STOP"], "hiSTOne", None),
        ([*b"hiSTO", EOS], ["STOP"], "hiSTO", None),
        ([*"hi你好!".encode(), EOS], ["你好"], "hi", "你好"),
        ([*b"hiSTOPbye", EOS], [], "hiSTOPbye", None),
    ]
    jobs = [(r, stream, *case) for r in routes for stream in (False, True) for case in cases]
    with server(*(job[2] for job in jobs), merges=[("A", "B"), ("AB", "C"), ("ABC", "D")]) as srv:
        for r, stream, ids, stops, expected, match in jobs:
            body = dict(routes[r], stream=stream, enable_thinking=False)
            body["stop_sequences" if r == "messages" else "stop"] = stops
            if r == "completions":
                body["echo"] = True
            data = srv.request("/v1/" + r, body)
            if r == "completions":
                assert isinstance(data, list) == stream
                text = "".join(e["choices"][0]["text"] for e in data) if stream else data["choices"][0]["text"]
                expected = "Hi" + expected
            elif r == "responses":
                final = data[-1]["response"] if stream else data
                text = final["output"][0]["content"][0]["text"]
                if stream:
                    assert text == "".join(e["delta"] for e in data if e["type"] == "response.output_text.delta")
            elif r == "messages":
                if stream:
                    text = "".join(e["delta"]["text"] for e in data if e["type"] == "content_block_delta")
                    end = data[-2]["delta"]
                else:
                    text = data["content"][0]["text"]
                    end = data
                assert end["stop_sequence"] == match
            elif stream:
                text = "".join(e["choices"][0]["delta"].get("content", "") for e in data)
            else:
                text = data["choices"][0]["message"]["content"]
            assert text == expected, (r, stream, text, expected)


def test_long_stop():
    # Each request has five seconds. An unfinished match may not be searched again on every token.
    text = "a" * 15000 + "b" + "a" * 15000
    msg = {"messages": [{"role": "user", "content": "Hi"}]}
    with server(*([[*text.encode(), EOS]] * 3)) as srv:
        body = dict(max_tokens=40000, stop="a" * 45000 + "c", enable_thinking=False)
        assert srv.request("/v1/completions", dict(body, prompt="Hi"))["choices"][0]["text"] == text
        assert srv.request("/v1/chat/completions", dict(body, **msg))["choices"][0]["message"]["content"] == text
        data = srv.request("/v1/chat/completions", dict(body, **msg, stream=True))
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in data) == text


if __name__ == "__main__":
    test_stops()
    test_long_stop()
