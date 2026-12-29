"""A tag in a string belongs to the argument, even if it has its own token."""
import json

from cpu_server import EOS, SPECIAL, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END
from test_message_calls import unpack
from test_tool_schema import FN, USER


def check(srv, route, stream, expected, text=""):
    body = dict(stream=stream, messages=[USER])
    if route == "chat/completions":
        body["tools"] = [{"type": "function", "function": FN}]
    elif route == "messages":
        body["tools"] = [{"name": FN["name"], "input_schema": FN["parameters"]}]
    else:
        body["input"] = body.pop("messages")
        body["tools"] = [{"type": "function", **FN}]
    r = srv.request("/v1/" + route, body)
    if route == "chat/completions":
        parts = [e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]]
        calls = [json.loads(tc["function"]["arguments"]) for p in parts for tc in p.get("tool_calls", [])]
        content = "".join(p.get("content") or "" for p in parts)
    elif route == "messages":
        parts, _ = unpack(r)
        calls = [p["input"] for p in parts if p["type"] == "tool_use"]
        content = "".join(p["text"] for p in parts if p["type"] == "text")
    else:
        parts = (r[-1]["response"] if stream else r)["output"]
        calls = [json.loads(p["arguments"]) for p in parts if p["type"] == "function_call"]
        content = "".join(c["text"] for p in parts if p["type"] == "message" for c in p["content"])
    assert (calls, content) == (expected, text), (route, stream, calls, content)


BEFORE = "add\n<arg_key>id</arg_key>\n<arg_value>A"
AFTER = "B</arg_value>\n<arg_key>n</arg_key>\n<arg_value>3</arg_value>\n"


def test_markers():
    cases = []
    for marker in ("</tool_call>", "<think>", "</think>", "<tool_call>"):
        args = {"id": "A" + marker + "B", "n": 3}
        cases.append(([*BEFORE.encode(), SPECIAL[marker], *AFTER.encode()], [args], ""))
        raw = json.dumps({"name": "add", "arguments": dict(args, id='A"' + marker + "B")})
        a, b = raw.split(marker)
        cases.append(([*a.encode(), SPECIAL[marker], *b.encode()], [json.loads(raw)["arguments"]], ""))
    cases.append((list(b"add\n"), [{}], ""))
    for cut in (BEFORE, "add\n<arg_key>id</arg_key>", "add\n<arg_value>no key</arg_value>",
                BEFORE + AFTER.split("3</arg_value>")[0]):
        cases.append((list(cut.encode()), [], "<tool_call>" + cut + "</tool_call>"))
    routes = ("chat/completions", "messages", "responses")
    with server(*([THINK_END, OPEN, *tokens, CLOSE, EOS] for tokens, _, _ in cases for _ in range(6))) as srv:
        for _, calls, text in cases:
            for route in routes:
                for stream in (False, True):
                    check(srv, route, stream, calls, text)


def test_all_splits():
    # Put the closing tag in ordinary vocabulary pieces too, including
    # pieces spanning a tag boundary and a second argument.
    markers = ("</tool_call>", "<think>")
    pieces = {}

    def token(t):
        if not t:
            return []
        if len(t) == 1:
            return [ord(t)]
        t = "".join(chr(256 + ord(c)) if ord(c) <= 32 else c for c in t)
        return [pieces.setdefault(t, 256 + len(pieces))]

    replies = []
    for marker in markers:
        args = {"id": "A" + marker + "B", "n": 3}
        for s in (BEFORE + marker + AFTER, json.dumps({"name": "add", "arguments": args})):
            for i in range(len(s) + 1):
                ids = [THINK_END, OPEN, *token(s[:i]), *token(s[i:]), CLOSE, EOS]
                replies.append((ids, args))
    with server(*(r for r, _ in replies for _ in range(2)), merges=[(t[0], t[1:]) for t in pieces]) as srv:
        for _, args in replies:
            for stream in (False, True):
                check(srv, "chat/completions", stream, [args])


if __name__ == "__main__":
    test_markers()
    test_all_splits()
