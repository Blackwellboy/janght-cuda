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


if __name__ == "__main__":
    test_engine()
    test_server()
