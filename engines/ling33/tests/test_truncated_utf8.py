"""Token limits may land in the middle of a UTF-8 character."""
from cpu_server import EOS, SPECIAL, server


def text(route, result):
    if route == "completions":
        if isinstance(result, list):
            return "".join(e["choices"][0]["text"] for e in result)
        return result["choices"][0]["text"]
    if isinstance(result, list):
        if route == "chat/completions":
            return "".join(e["choices"][0]["delta"].get("content", "") for e in result)
        if route == "messages":
            return "".join(e["delta"]["text"] for e in result if e["type"] == "content_block_delta")
        return "".join(e["delta"] for e in result if e["type"] == "response.output_text.delta")
    if route == "responses":
        return result["output"][0]["content"][0]["text"]
    if route == "messages":
        return result["content"][0]["text"]
    return result["choices"][0]["message"]["content"]


def test_truncated_utf8():
    raw = "aé日🙂z".encode()
    msg = {"messages": [{"role": "user", "content": "Hi"}]}
    cases = [(route, body, stream, n)
             for route, body in (("chat/completions", msg), ("messages", msg),
                                 ("responses", {"input": "Hi"}), ("completions", {"prompt": "Hi"}))
             for stream in (False, True) for n in range(1, len(raw) + 2)]
    thinking = [ord("x"), 0xe6, SPECIAL["</think>"], ord("y"), EOS]
    with server(*([[*raw, EOS]] * len(cases)), thinking, thinking) as srv:
        for route, body, stream, n in cases:
            result = srv.request("/v1/" + route, dict(body, stream=stream, enable_thinking=False, max_tokens=n))
            expect = raw[:n].decode(errors="ignore")
            assert text(route, result) == expect, (route, stream, n, result)
            if route == "responses":
                final = result[-1]["response"] if stream else result
                assert text(route, srv.request("/v1/responses/" + final["id"])) == expect
        for stream in (False, True):
            result = srv.request("/v1/chat/completions", dict(msg, stream=stream))
            assert text("chat/completions", result) == "y"


if __name__ == "__main__":
    test_truncated_utf8()
