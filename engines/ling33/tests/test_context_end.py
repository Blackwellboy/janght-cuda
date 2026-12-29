"""A reply can use the whole context, and says so when that cut it off."""
from cpu_engine import run_check
from cpu_server import EOS, server


def test_engine():
    run_check("context-end")


def test_server():
    reply = [*b"1234567", EOS]
    with server(reply, reply) as srv:
        def ask(n):
            r = srv.request("/v1/chat/completions", dict(messages=[dict(role="user", content="x" * n)], max_tokens=50))
            return r["choices"][0], r["usage"]["prompt_tokens"]
        around = ask(1)[1] - 1
        choice, used = ask(65536 - 6 - around)
        assert used == 65536 - 6
        assert choice["message"]["reasoning_content"] == "123456" and choice["finish_reason"] == "length", choice


def test_large_limits():
    reply = [*b"answer", EOS]
    cases = [({}, "answer", "stop"), ({"max_tokens": 2}, "an", "length"),
             ({"max_tokens": 2**32}, "answer", "stop"),
             ({"max_completion_tokens": 2**32 + 1}, "answer", "stop")]
    with server(*[reply] * (len(cases) + 1)) as srv:
        for limits, text, reason in cases:
            body = dict(messages=[dict(role="user", content="Hi")], enable_thinking=False, **limits)
            result = srv.request("/v1/chat/completions", body)
            choice = result["choices"][0]
            assert (choice["message"]["content"], choice["finish_reason"]) == (text, reason), (limits, choice)

        # Only two tokens fit, regardless of the requested output limit.
        result = srv.request("/v1/completions", dict(prompt="x" * (65536 - 2), max_tokens=2**32 + 1))
        assert result["choices"][0]["text"] == "an"
        assert result["choices"][0]["finish_reason"] == "length"
        assert result["usage"]["total_tokens"] == 65536


if __name__ == "__main__":
    test_engine()
    test_server()
    test_large_limits()
