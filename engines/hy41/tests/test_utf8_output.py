"""One character is often split over two or more tokens. The client must still get the character."""
from cpu_server import EOS, THINK_END, Server, run

TEXT = "caf\u00e9 \u4f60\u597d \U0001f600!"
REPLY = [*TEXT.encode(), THINK_END, *TEXT.encode(), EOS]  # one token per byte
ASK = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 200}


def test_streams():
    with Server(REPLY, [*TEXT.encode(), EOS]) as s:
        deltas = [d["choices"][0]["delta"] for d in s.stream("/v1/chat/completions", ASK)]
        assert deltas[0].get("role") == "assistant"
        assert "".join(d.get("reasoning_content", "") for d in deltas) == TEXT, deltas
        assert "".join(d.get("content", "") for d in deltas) == TEXT, deltas
        got = s.stream("/v1/completions", {"prompt": "q"})
        assert "".join(d["choices"][0].get("text", "") for d in got) == TEXT, got
        got = s.stream("/v1/messages", dict(ASK, reasoning_effort="no_think"))
        assert "".join(d["delta"].get("text", "") for d in got if d["type"] == "content_block_delta") == TEXT, got


def test_cut_inside_a_character():
    with Server([*"ok\U0001f600".encode()]) as s:
        for n, want in ((2, "ok"), (3, "ok\ufffd"), (5, "ok\ufffd\ufffd\ufffd"), (6, "ok\U0001f600")):
            ask = {"prompt": "q", "max_tokens": n}
            text = s.post("/v1/completions", ask)["choices"][0]["text"]
            assert text == want, (n, text)
            got = "".join(d["choices"][0].get("text", "") for d in s.stream("/v1/completions", ask))
            assert got == text, (n, got, text)


def test_thinking_that_ends_inside_a_character():
    with Server([*b"a", 0xF0, 0x9F, THINK_END, *b"b", EOS]) as s:
        deltas = [d["choices"][0]["delta"] for d in s.stream("/v1/chat/completions", ASK)]
        assert "".join(d.get("content", "") for d in deltas) == "b", deltas


def test_bytes_that_are_not_text():
    with Server([0xFF, *b"a", 0xC3, *b"b", 0xED, 0xA0, 0x80, *b"c", 0xF0, 0x9F, EOS]) as s:
        whole = s.post("/v1/completions", {"prompt": "q"})["choices"][0]["text"]
        got = "".join(d["choices"][0].get("text", "") for d in s.stream("/v1/completions", {"prompt": "q"}))
        assert whole.replace("\ufffd", "") == got.replace("\ufffd", "") == "abc", (whole, got)


if __name__ == "__main__":
    run(globals())
