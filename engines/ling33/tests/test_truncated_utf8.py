"""Token limits may land in the middle of a UTF-8 character."""
import json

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
        return result["output"][0]["content"][0]["text"] if result["output"] else ""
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


def test_stray_bytes():
    """A token can hold part of a character and the next one something else. Every reply must stay UTF-8."""
    raw = b"a\xe6b \x97" + "日".encode() + b"c"
    expect = raw.decode(errors="replace")
    params = {"type": "object", "properties": {"city": {"type": "string"}, "tags": {"type": "array"}}}
    fn = {"name": "weather", "parameters": params}
    msg = {"messages": [{"role": "user", "content": "Hi"}]}
    routes = {"chat/completions": dict(msg, tools=[{"type": "function", "function": fn}]),
              "messages": dict(msg, tools=[{"name": "weather", "input_schema": params}]),
              "responses": {"input": "Hi", "tools": [dict(fn, type="function")]}, "completions": {"prompt": "Hi"}}
    call = [SPECIAL["<tool_call>"], *b"weather\n<arg_key>city</arg_key>\n<arg_value>", *raw, *b"</arg_value>\n<arg_key>tags</arg_key>\n",
            *b'<arg_value>["', *raw, *b'"]</arg_value>\n', SPECIAL["</tool_call>"], EOS]
    want = {"city": expect, "tags": [expect]}
    wrong = []
    with server(*([[*raw, EOS]] * 13), *([call] * 6)) as srv:
        for use_call in (False, True):
            for route, body in routes.items():
                bare = {k: v for k, v in body.items() if k != "tools"}
                for request in ([body] if use_call else [bare, body][:1 + ("tools" in body)]):
                    if use_call and route == "completions":
                        continue
                    for stream in (False, True):
                        if route == "completions" and stream:
                            continue
                        try:
                            r = srv.request("/v1/" + route, dict(request, stream=stream, enable_thinking=False))
                        except UnicodeDecodeError as e:
                            wrong.append((route, use_call, stream, str(e)))
                            continue
                        if not use_call:
                            if text(route, r) != expect:
                                wrong.append((route, stream, text(route, r)))
                        elif route == "chat/completions":
                            m = r["choices"][0]["message"] if not stream else next(
                                e["choices"][0]["delta"] for e in r if "tool_calls" in e["choices"][0]["delta"])
                            assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == want
                        elif route == "messages":
                            got = r["content"][0]["input"] if not stream else json.loads(
                                "".join(e["delta"].get("partial_json", "") for e in r if e["type"] == "content_block_delta"))
                            assert got == want
                        else:
                            final = r[-1]["response"] if stream else r
                            assert json.loads(final["output"][0]["arguments"]) == want
    assert not wrong, wrong


if __name__ == "__main__":
    test_truncated_utf8()
    test_stray_bytes()
