"""Calls without arguments can end after the name or a stray brace."""
from itertools import product
import json
from cpu_server import EOS, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END

FNS = [{"name": n, "parameters": {"type": "object", "properties": {}, "additionalProperties": False}} for n in ("ping", "list")]
USER = {"role": "user", "content": "Use the tool."}
CHAT = [{"type": "function", "function": f} for f in FNS]
FLAT = [{"type": "function", **f} for f in FNS]
CLAUDE = [{"name": f["name"], "input_schema": f["parameters"]} for f in FNS]


def read(route, r, stream):
    """The calls, the text and the reason for the end."""
    if route == "chat/completions":
        items = [e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]]
        calls = [c["function"] for m in items for c in m.get("tool_calls") or []]
        end = (r[-1] if stream else r)["choices"][0]["finish_reason"]
        return [(c["name"], c["arguments"]) for c in calls], "".join(m.get("content") or "" for m in items), end == "tool_calls"
    if route == "responses":
        if stream:
            done = [e["item"] for e in r if e["type"] == "response.output_item.done"]
            assert done == r[-1]["response"]["output"]
            r = r[-1]["response"]
        items = r["output"]
        calls = [(i["name"], i["arguments"]) for i in items if i["type"] == "function_call"]
        return calls, "".join(c["text"] for i in items if i["type"] == "message" for c in i["content"]), bool(calls)
    if stream:
        blocks = [dict(e["content_block"]) for e in r if e["type"] == "content_block_start"]
        for e in r:
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta":
                blocks[e["index"]]["text"] += e["delta"]["text"]
        reason = next(e["delta"]["stop_reason"] for e in r if e["type"] == "message_delta")
    else:
        blocks, reason = r["content"], r["stop_reason"]
    return ([(b["name"], json.dumps(b["input"])) for b in blocks if b["type"] == "tool_use"],
            "".join(b["text"] for b in blocks if b["type"] == "text"), reason == "tool_use")


def test_stray_brace():
    ping = [("ping", "{}")]
    named = {"chat/completions": {"type": "function", "function": {"name": "ping"}},
             "responses": {"type": "function", "name": "ping"}, "messages": {"type": "tool", "name": "ping"}}
    for (route, tools), (text, tail) in product(
            (("chat/completions", CHAT), ("responses", FLAT), ("messages", CLAUDE)),
            ((b"ping}", [CLOSE, EOS]), (b"ping}", [EOS]), (b"ping}\n", [EOS]), (b"ping", [CLOSE, EOS]))):
        reply = [THINK_END, OPEN, *text, *tail]
        with server(*[reply] * 4) as s:
            for stream, choice in product((False, True), (None, named[route])):
                body = dict(messages=[USER], input="Use the tool.", tools=tools, stream=stream, max_tokens=100)
                if choice:
                    body["tool_choice"] = choice
                assert read(route, s.request("/v1/" + route, body), stream) == (ping, "", True), (route, text, tail, stream, choice)


def test_name_at_end():
    call = [THINK_END, OPEN, *b"ping", EOS]
    spaced = [THINK_END, OPEN, *b"\n ping\n", EOS]
    quoted = [THINK_END, *b"<tool_call>ping", EOS]
    routes = (("chat/completions", CHAT), ("responses", FLAT), ("messages", CLAUDE))
    with server(*([call, spaced, quoted] * 6)) as s:
        for (route, tools), stream in product(routes, (False, True)):
            body = dict(messages=[USER], input="Use the tool.", tools=tools, stream=stream, max_tokens=100)
            for _ in (call, spaced):
                assert read(route, s.request("/v1/" + route, body), stream) == ([("ping", "{}")], "", True)
            assert read(route, s.request("/v1/" + route, body), stream) == ([], "<tool_call>ping", False)


def test_other_text_stays():
    needs_host = [{"type": "function", "function": {"name": "ping", "parameters": {
        "type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]}}}]
    for text, limit, tools, calls in (
            (b"ping", 6, CHAT, []), (b"ping", 100, needs_host, []), (b"ping first", 100, CHAT, []),
            (b"pong}", 100, CHAT, []), (b"pin", 100, CHAT, []), (b"ping}", 7, CHAT, []),
            (b"ping}", 100, CHAT + [{"type": "function", "function": {"name": "ping}"}}], [])):
        with server(*[[THINK_END, OPEN, *text, EOS]] * 2) as s:
            for stream in (False, True):
                got = read("chat/completions", s.request("/v1/chat/completions", dict(
                    messages=[USER], tools=tools, stream=stream, max_tokens=limit)), stream)
                assert got == (calls, "<tool_call>" + text.decode(), False), (text, got)
    one = [THINK_END, OPEN, *b"ping}", CLOSE, OPEN, *b"list}", EOS]
    with server(one, one) as s:
        for parallel, names in ((True, ["ping", "list"]), (False, ["ping"])):
            calls, _, _ = read("chat/completions", s.request("/v1/chat/completions", dict(
                messages=[USER], tools=CHAT, max_tokens=100, parallel_tool_calls=parallel)), False)
            assert [c[0] for c in calls] == names


if __name__ == "__main__":
    test_stray_brace()
    test_name_at_end()
    test_other_text_stays()
