"""Chat tools with the real HTTP server, a byte vocabulary and replayed output."""
import hashlib
import json
import os
from pathlib import Path

from cpu_server import EOS, THINK_END, Server, run

PATH = "/v1/chat/completions"
ARGS = {"code": "003", "text": 'café "x"\n雪 \\ end', "n": 3, "score": 1.25,
        "yes": True, "no": False, "items": [False, "é"], "meta": {"x": [1, 2]}}
TYPES = ["string", "string", "integer", "number", "boolean", "boolean", "array", "object"]
FN = {"name": "lookup", "description": 'Read "雪"\nnext', "strict": False,
      "parameters": {"type": "object", "properties": {k: {"type": t} for k, t in zip(ARGS, TYPES)}}}
TOOLS = [{"type": "function", "function": FN},
         {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
BODY = {"tools": TOOLS, "messages": [{"role": "system", "content": "Use care."},
                                     {"role": "user", "content": "Check"}], "max_tokens": 4096}
BEGIN, END = "<tool_calls:opensource>", "</tool_calls:opensource>"


def call(name, args):
    text = "<tool_call:opensource>" + name
    for key, value in args.items():
        text += "<arg_key:opensource>" + key + "</arg_key:opensource><arg_value:opensource>"
        text += value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        text += "</arg_value:opensource>"
    return text + "</tool_call:opensource>"


PING = call("ping", {})
NOT_A_CALL = BEGIN + "not a call" + END
BOTH = BEGIN + call("lookup", ARGS) + PING + END
REPLY = [*("think " + BEGIN + PING + END).encode(), THINK_END, *BOTH.encode(), EOS]


def events(server, body):
    status, raw = server.request(PATH, dict(body, stream=True))
    assert status == 200 and raw.endswith(b"data: [DONE]\n\n")
    return [json.loads(line[6:])["choices"][0] for line in raw.splitlines()
            if line.startswith(b"data: ") and line != b"data: [DONE]"]


def test_offer_and_reply():
    # SHA-256 of tencent/Hy4.1-flash chat_template.jinja outputs at
    # e08355106a4203e212bc512c809912a28d2509ff, with and without a leading system.
    digests = ("83edbd79172dfa79d2317c2339c40b404d0e67e197c3aa22f7ca74f58a2daf4d", "084636c375c5b19735284edc06b591d9c694a81972b5662a23cb39980a810e23")
    with Server(REPLY) as s:
        for i, digest in enumerate(digests):
            body = dict(BODY, messages=BODY["messages"][i:])
            choice = s.post(PATH, body)["choices"][0]
            prompt = s.prompts()[-1]
            if os.getenv("HY41_TEST_TEMPLATE"):
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                env.filters["tojson"] = json.dumps
                t = env.from_string(Path(os.environ["HY41_TEST_TEMPLATE"]).read_text(encoding="utf-8"))
                assert prompt == t.render(**body, add_generation_prompt=True)
            assert hashlib.sha256(prompt.encode()).hexdigest() == digest, prompt
            assert choice["finish_reason"] == "tool_calls"
            assert choice["message"]["content"] is None
            calls = choice["message"]["tool_calls"]
            assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
            assert [c["function"]["name"] for c in calls] == ["lookup", "ping"]
            assert [json.loads(c["function"]["arguments"]) for c in calls] == [ARGS, {}]
            chunks = events(s, dict(body, tool_choice="auto"))
            assert chunks[0]["delta"]["role"] == "assistant"
            assert all(c["finish_reason"] is None for c in chunks[:-1])
            assert chunks[-1]["finish_reason"] == "tool_calls"
            assert not any(c["delta"].get("content") for c in chunks)
            streamed = [t for c in chunks for t in c["delta"].get("tool_calls", [])]
            assert [t["index"] for t in streamed] == [0, 1]
            assert [t["function"] for t in streamed] == [t["function"] for t in calls]
            assert "".join(c["delta"].get("reasoning_content", "") for c in chunks) == choice["message"]["reasoning_content"]

        # Feed the actual returned calls back, with their results out of order.
        turns = [*BODY["messages"], choice["message"],
                 {"role": "tool", "tool_call_id": calls[1]["id"], "content": "second"},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": "first"}]
        s.post(PATH, dict(BODY, messages=turns))
        assert BOTH in s.prompts()[-1]
        assert s.prompts()[-1].index(">first<") < s.prompts()[-1].index(">second<")


def test_choice_and_no_tools():
    solo = BEGIN + PING + END
    named = {"type": "function", "function": {"name": "ping"}}
    with Server([*solo.encode(), EOS]) as s:
        plain = dict(messages=BODY["messages"], reasoning_effort="no_think")
        for b in (plain, dict(plain, tools=TOOLS, tool_choice="none")):
            c = s.post(PATH, b)["choices"][0]
            assert c["finish_reason"] == "stop" and c["message"]["content"] == solo
            assert "<tools>" not in s.prompts()[-1]
            chunks = events(s, b)
            assert "".join(x["delta"].get("content", "") for x in chunks) == solo
        for mode in ("auto", "required", named):
            b = dict(plain, tools=TOOLS, tool_choice=mode)
            c = s.post(PATH, b)["choices"][0]
            assert c["finish_reason"] == "tool_calls"
            assert c["message"]["tool_calls"][0]["function"] == {"name": "ping", "arguments": "{}"}
            assert ("lookup" in s.prompts()[-1]) == (mode != named)
            assert ("You MUST call" in s.prompts()[-1]) == (mode != "auto")
            if mode == "auto":
                auto = s.prompts()[-1]
            elif mode == "required": # said last: the saved chat before it can be reused
                chat = auto.rpartition("<｜hy_start:opensource｜>assistant")[0]
                assert s.prompts()[-1].startswith(chat)
            assert events(s, b)[-1]["finish_reason"] == "tool_calls"
        n = len(s.prompts())
        for bad in (dict(plain, tool_choice="required"), dict(plain, tools=TOOLS[:1], tool_choice=named),
                    dict(plain, tools=TOOLS, tool_choice="sometimes")):
            for stream in (False, True):
                code, raw = s.request(PATH, dict(bad, stream=stream))
                assert code == 400 and json.loads(raw)["error"]["message"]
        assert len(s.prompts()) == n


def test_text_and_truncation():
    body = dict(BODY, reasoning_effort="no_think")
    text = "The syntax starts with " + BEGIN + " and ends with " + END
    with Server([*text.encode(), EOS]) as s:
        choice = s.post(PATH, body)["choices"][0]
        assert choice["message"]["content"] == text and choice["finish_reason"] == "stop"
        chunks = events(s, body)
        assert "".join(e["delta"].get("content", "") for e in chunks) == text
        assert not any("tool_calls" in e["delta"] for e in chunks)
    with Server([*BOTH.encode(), EOS]) as s:
        # Even a complete inner call cannot be acted on if a stop word or
        # the token limit ended generation, including at a tag boundary. Its text is returned.
        for stream in (False, True):
            check_reply(s, dict(body, stop=END), stream, BOTH[:-len(END)], [])
        for limit in (1, len(BOTH.encode()) - len(END), len(BOTH.encode())):
            cut = dict(body, max_tokens=limit)
            choice = s.post(PATH, cut)["choices"][0]
            assert choice["finish_reason"] == "length" and not choice["message"].get("tool_calls")
            shown = BOTH.encode()[:limit].decode()
            assert choice["message"]["content"] == shown
            chunks = events(s, cut)
            assert chunks[-1]["finish_reason"] == "length"
            assert not any(e["delta"].get("tool_calls") for e in chunks)
            assert "".join(e["delta"].get("content", "") for e in chunks) == shown


def test_text_after_a_call():
    # The call waits for the end, so the text after it does too: at a limit both come back in their order.
    text = "Start." + BEGIN + PING + END + "\nMore."
    with Server([*text.encode(), *b"STOP", EOS]) as s:
        body = dict(BODY, reasoning_effort="no_think")
        for stream in (False, True):
            check_reply(s, dict(body, stop="STOP"), stream, text, [])


def replies():
    # The same examples must work in a single reply and in one-byte deltas.
    ping = BEGIN + PING + END
    lead = "I'll check that.\n"
    named = {"type": "function", "function": {"name": "ping"}}
    hidden = [*ping.encode(), THINK_END]
    yield "after text", lead + ping, {}, lead, [("ping", {})], hidden
    yield "without thinking", lead + ping, {}, lead, [("ping", {})], []
    yield "two blocks", ping + ping, {}, "", [("ping", {})] * 2, []
    yield "two after text", lead + ping + "\n" + ping, {}, lead, [("ping", {})] * 2, hidden
    yield "parallel off", BOTH, {"parallel_tool_calls": False}, "", [("lookup", ARGS)], []
    yield "required", "plain", {"tool_choice": "required"}, "plain", [], []
    yield "named", "plain", {"tool_choice": named}, "plain", [], []
    yield "named in a group", BOTH, {"tool_choice": named}, "", [("ping", {})], hidden
    other = BEGIN + call("lookup", ARGS) + END
    yield "only the other tool", other, {"tool_choice": named}, other, [], []
    yield "unknown", BEGIN + call("other", {}) + END, {}, "", [("other", {})], []
    yield "hidden only", "plain", {}, "plain", [], hidden
    broken = "<tool_call:opensource>lookup<arg_key:opensource>n"
    yield "no outer close", BEGIN + PING, {}, "", [("ping", {})], []
    yield "partial outer close", lead + ping[:-1], {}, lead, [("ping", {})], []
    yield "broken second", BEGIN + PING + broken + END, {}, "", [("ping", {})], []
    yield "unfinished second", BEGIN + PING + broken, {}, "", [("ping", {})], []
    yield "trailing text", ping + "Done, wait.", {}, "Done, wait.", [("ping", {})], []
    yield "between calls", ping + " Wait. " + PING, {}, " Wait. ", [("ping", {})] * 2, []
    yield "bare", lead + call("lookup", ARGS) + "Done.", {}, lead + "Done.", [("lookup", ARGS)], []
    yield "unreadable", BEGIN + broken + END, {}, BEGIN + broken + END, [], []
    yield "unfinished", broken, {}, broken, [], []
    yield "text after unreadable", "A" + NOT_A_CALL + " B", {}, "A" + NOT_A_CALL + " B", [], []
    yield "call and unreadable", "A" + ping + "\n" + NOT_A_CALL + "B" + ping + "C", {}, "A\n" + NOT_A_CALL + "BC", [("ping", {})] * 2, []
    # What the model writes in ordinary letters
    group = "<tool_calls>\n{}\n</tool_calls>"
    few = {"code": "003", "n": 3}
    for case, inner in [("tags", "lookup<code>003</code><n>3</n>"), ("open tags", "lookup<code>003<n>3"),
                        ("tags on lines", "lookup\n<code>003</code>\n<n>3</n>\n"), ("json", 'lookup\n{"code": "003", "n": 3}\n'),
                        ("json space", 'lookup {"code": "003", "n": 3}'), ("named json", '\n{"name": "lookup", "arguments": {"code": "003", "n": 3}}\n'),
                        ("keys", "lookup<arg_key>code</arg_key><arg_value>003</arg_value>\n<arg_key>n</arg_key><arg_value>3</arg_value>")]:
        one = "<tool_call>" + inner + "</tool_call>"
        yield "plain " + case, lead + group.format(one), {}, lead, [("lookup", few)], hidden
        yield "plain bare " + case, one + "Done.", {}, "Done.", [("lookup", few)], []
    ping2 = "<tool_call>ping</tool_call>"
    yield "plain two", group.format(ping2 + "\n" + ping2), {}, "", [("ping", {})] * 2, []
    yield "plain html value", "<tool_call>lookup<text><b>1 < 2</b></text></tool_call>", {}, "", [("lookup", {"text": "<b>1 < 2</b>"})], []
    for case, reply in [("unknown name", "<tool_call>other</tool_call>"), ("unknown argument", "<tool_call>lookup<size>3</size></tool_call>"),
                        ("unknown named json", '<tool_call>{"name": "other", "arguments": {}}</tool_call>'), ("wrong close", "<tool_call>ping</tool_calls>"),
                        ("twice", "<tool_call>lookup<n>3</n><n>4</n></tool_call>"), ("python", '<tool_call>lookup(code="003")</tool_call>'),
                        ("bad json", "<tool_call>lookup {code}</tool_call>"), ("words", "Put <tool_call> around it, <tool_calls> around all <tool_call><b>")]:
        yield "plain " + case, reply, {}, reply, [], []
    for kind in ["json_object", "json_schema"]:
        fmt = {"type": kind}
        if kind == "json_schema":
            fmt["json_schema"] = {"name": "answer", "schema": {"type": "object",
                                  "properties": {"n": {"type": "integer"}}, "required": ["n"]}}
        yield kind, '{"n":3}', {"response_format": fmt}, '{"n":3}', [], []
    props = {"n": {"type": "integer"}}
    for key, rule in [("anyOf", {"anyOf": [{"type": "integer"}, {"type": "null"}]}),
                      ("types", {"type": ["null", "number"]}),
                      ("ref", {"$ref": "#/$defs/Int"}), ("enum", {"enum": [3]}),
                      ("const", {"const": 3}), ("untyped", {})]:
        props[key] = rule
    props["object"] = {}
    props["label"] = {"type": ["integer", "string"]}
    params = {"properties": props, "$defs": {"Int": props["n"]}, "required": ["n"]}
    values = {**dict.fromkeys(props, 3), "object": {"x": [True]}, "label": "123"}
    for case, args in [("missing", {}), ("integer", {"n": 3.0}), ("wrong", {"n": "wrong"}),
                       ("strict", {"n": 3}), ("schemas", values)]:
        fn = dict(FN, parameters=params, strict=case == "strict")
        body = {"tools": [{"type": "function", "function": fn}]}
        yield case, BEGIN + call("lookup", args) + END, body, "", [("lookup", args)], []


def check_reply(s, body, stream, text, expected):
    reason = "tool_calls" if expected else "stop"
    if stream:
        chunks = events(s, body)
        assert chunks[-1]["finish_reason"] == reason
        assert all(c["finish_reason"] is None for c in chunks[:-1])
        assert "".join(c["delta"].get("content", "") for c in chunks) == text
        if text and expected:
            first_call = next(i for i, c in enumerate(chunks) if "tool_calls" in c["delta"])
            assert "".join(c["delta"].get("content", "") for c in chunks[:first_call]) == text
        calls = [t for c in chunks for t in c["delta"].get("tool_calls", [])]
        assert [c["index"] for c in calls] == list(range(len(expected)))
    else:
        c = s.post(PATH, body)["choices"][0]
        assert c["finish_reason"] == reason
        assert (c["message"]["content"] or "") == text
        calls = c["message"].get("tool_calls", [])
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == expected


def test_allowed_tools():
    ping = {"type": "function", "function": {"name": "ping"}}
    for stream in (False, True):
        with Server([THINK_END, *b"OK", EOS], [THINK_END, *BOTH.encode(), EOS]) as s:
            for mode, text, calls in (("auto", "OK", []), ("required", "", [("ping", {})])):
                choice = {"type": "allowed_tools", "allowed_tools": {"mode": mode, "tools": [ping]}}
                check_reply(s, dict(BODY, tool_choice=choice), stream, text, calls)
                prompt = s.prompts()[-1]
                assert '"ping"' in prompt and '"lookup"' not in prompt
                assert ("You MUST call" in prompt) == (mode == "required")


def test_referenced_parameters():
    params = {"$ref": "#/$defs/Lookup", "$defs": {
        "Lookup": {"type": "object", "properties": {
            "code": {"type": "string"}, "n": {"$ref": "#/$defs/Count"}}},
        "Count": {"type": "integer"}}}
    body = dict(BODY, tools=[{"type": "function", "function": dict(FN, parameters=params)}])
    args = {"code": "123", "n": 3}
    for text in (BEGIN + call("lookup", args) + END,
                 "<tool_call>lookup<code>123</code><n>3</n></tool_call>"):
        with Server([THINK_END, *text.encode(), EOS]) as s:
            for stream in (False, True):
                check_reply(s, body, stream, "", [("lookup", args)])


def test_text_about_tags_streams_on():
    text = "<tool_call> is a tag"
    with Server([*text.encode(), *b" and this follows it", EOS]) as s:
        chunks = [c["delta"].get("content", "") for c in events(s, dict(BODY, reasoning_effort="no_think"))]
        assert "".join(chunks) == text + " and this follows it"
        assert next(i for i, c in enumerate(chunks) if "<tool_call> i" in c) < chunks.index("t")


def test_model_replies():
    for case, reply, opts, text, expected, hidden in replies():
        body = dict(BODY, reasoning_effort="high" if hidden else "no_think")
        body.update(opts)
        with Server([*hidden, *reply.encode(), EOS]) as s:
            for stream in (False, True):
                check_reply(s, body, stream, text, expected)
                if case == "strict":
                    assert '"strict"' not in s.prompts()[-1]
                if case.startswith("json_"):
                    assert "<tools>" not in s.prompts()[-1]


if __name__ == "__main__":
    run(globals())
