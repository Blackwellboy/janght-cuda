"""Responses function calls with the real CPU server and replayed tokens."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from cpu_server import EOS, THINK_END, Server, run
from test_chat_tools import TOOLS as CHAT_TOOLS
from test_chat_tools import ARGS, BEGIN, BOTH, END, FN, NOT_A_CALL, PING, call

PATH = "/v1/responses"
LOOKUP = dict(type="function", **FN)
PING_FN = {"type": "function", "name": "ping", "parameters": {"type": "object"}, "strict": True}
TOOLS = [LOOKUP, PING_FN]
ASK = {"input": "Check", "tools": TOOLS, "reasoning": {"effort": "none"}, "max_output_tokens": 4096}
NAMED = {"type": "function", "name": "ping"}
BUILTINS = [{"type": "web_search"}, {"type": "custom", "name": "run"}]


def streamed(s, body):
    code, raw = s.request(PATH, dict(body, stream=True))
    assert code == 200
    events = []
    for frame in raw.decode().strip().split("\n\n"):
        if frame.startswith(":"):
            continue
        kind, data = frame.splitlines()
        event = json.loads(data[len("data: "):])
        assert kind == "event: " + event["type"]
        events.append(event)
    reply = events[-1]["response"]
    assert events[0]["type"] == "response.created" and events[0]["response"]["id"] == reply["id"]
    assert events[-1]["type"] == "response." + reply["status"]
    if "sequence_number" in events[0]:
        assert [e["sequence_number"] for e in events] == list(range(len(events)))
    rest = iter(events[1:-1])
    for index, item in enumerate(reply["output"]):
        def take(kind):
            e = next(rest)
            assert e["type"] == "response." + kind and e["output_index"] == index
            assert e.get("item", e).get("id", e.get("item_id")) == item["id"]
            return e
        added = take("output_item.added")["item"]
        assert added["status"] == "in_progress"
        if item["type"] == "function_call":
            assert added == dict(item, arguments="", status="in_progress")
            args = take("function_call_arguments.delta")["delta"]
            done = take("function_call_arguments.done")
            assert args == done["arguments"] == item["arguments"] and done["name"] == item["name"]
        else:
            assert added["content"] == []
            part = take("content_part.added")
            assert part["content_index"] == 0 and part["part"]["text"] == ""
            text = ""
            while len(text) < len(item["content"][0]["text"]):
                e = take("output_text.delta")
                assert e["content_index"] == 0 and e["delta"]
                text += e["delta"]
            assert take("output_text.done")["text"] == text == item["content"][0]["text"]
            assert take("content_part.done")["part"] == item["content"][0]
        assert take("output_item.done")["item"] == item
    assert next(rest, None) is None
    return reply


def request(s, body, stream):
    reply = streamed(s, body) if stream else s.post(PATH, body)
    code, data = s.request(PATH + "/" + reply["id"])
    assert code == 200 and json.loads(data) == reply
    return reply


def check(reply, expected):
    items = reply["output"]
    assert len({i["id"] for i in items}) == len(items)
    ids, result = set(), []
    for item in items:
        assert item["status"] == reply["status"]
        if item["type"] == "function_call":
            assert item["call_id"] and item["call_id"] != item["id"] and item["call_id"] not in ids
            ids.add(item["call_id"])
            result.append((item["name"], json.loads(item["arguments"])))
        else:
            assert item["type"] == "message" and item["role"] == "assistant"
            result.append(item["content"][0]["text"])
    assert result == expected, result
    assert reply["output_text"] == "".join(s for s in expected if isinstance(s, str))


def test_items_and_choice():
    ping = ("ping", {})
    lookup = ("lookup", ARGS)
    for text, opts, expected in [
            (BOTH, {}, [lookup, ping]),
            ("Before." + BOTH + " After." + PING, {"tool_choice": "auto"}, ["Before.", lookup, ping, " After.", ping]),
            (BOTH, {"parallel_tool_calls": False}, [lookup]),
            (PING, {"tool_choice": NAMED, "tools": BUILTINS + TOOLS}, [ping]),
            (BOTH, {"tool_choice": NAMED}, [ping]),
            ("plain", {"tool_choice": "required"}, ["plain"]),
            ("plain", {"tool_choice": NAMED}, ["plain"]),
            ("A" + NOT_A_CALL + "B", {}, ["A" + NOT_A_CALL + "B"]),
            ("A" + NOT_A_CALL + "B" + PING, {}, ["A" + NOT_A_CALL + "B", ping]),
            (PING, {"tools": [PING_FN, *BUILTINS]}, [ping]),
            (BEGIN + PING, {}, [ping]),
            (PING, {"tool_choice": "none"}, [PING]),
            ("plain", {"tools": BUILTINS, "tool_choice": "required"}, ["plain"]),
            ("plain", {"tools": BUILTINS, "tool_choice": BUILTINS[0]}, ["plain"]),
            ('{"n":3}', {"text": {"format": {"type": "json_object"}}}, ['{"n":3}']),
            ('{"n":3}', {"text": {"format": {"type": "json_schema", "name": "answer", "schema": {
                "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}}, ['{"n":3}'])]:
        with Server([*text.encode(), EOS]) as s:
            for stream in (False, True):
                reply = request(s, dict(ASK, **opts), stream)
                check(reply, expected)
                prompt = s.prompts()[-1]
                assert "web_search" not in prompt and '"strict"' not in prompt
                if opts.get("tool_choice") == NAMED:
                    assert '"ping"' in prompt and '"lookup"' not in prompt
                assert ("You MUST call" in prompt) == ("<tools>" in prompt and opts.get("tool_choice") in ("required", NAMED))
                if opts.get("tools") == BUILTINS or "text" in opts or opts.get("tool_choice") == "none":
                    assert "<tools>" not in prompt
    with Server([EOS]) as s:
        for stream in (False, True):
            assert s.request(PATH, dict(ASK, stream=stream, tool_choice=dict(NAMED, name="missing")))[0] == 400


def test_same_functions_as_chat():
    with Server([*PING.encode(), EOS]) as s:
        for stream in (False, True):
            reply = request(s, ASK, stream)
            assert [t["type"] for t in reply["tools"]] == ["function", "function"]
            s.post("/v1/chat/completions", {"messages": [{"role": "user", "content": ASK["input"]}],
                                            "tools": CHAT_TOOLS, "reasoning_effort": "no_think"})
            assert s.prompts()[-2] == s.prompts()[-1]


def test_allowed_tools():
    with Server([*BOTH.encode(), EOS]) as s:
        for stream in (False, True):
            for mode in ("auto", "required"):
                choice = {"type": "allowed_tools", "mode": mode, "tools": [NAMED, BUILTINS[0]]}
                reply = request(s, dict(ASK, tools=TOOLS + BUILTINS, tool_choice=choice), stream)
                check(reply, [("ping", {})])
                assert reply["tool_choice"] == choice
                assert [(t["type"], t["name"]) for t in reply["tools"]] == [("function", "ping")]
                request(s, dict(ASK, tools=[PING_FN], tool_choice=mode), stream)
                assert s.prompts()[-2] == s.prompts()[-1]


def test_hidden_and_cut():
    with Server([*PING.encode(), THINK_END, *b"OK", *BOTH.encode(), EOS]) as s:
        for stream in (False, True):
            ask = dict(ASK, reasoning={"effort": "high"})
            whole = request(s, ask, stream)
            check(whole, ["OK", ("lookup", ARGS), ("ping", {})])
            assert whole["usage"]["output_tokens_details"]["reasoning_tokens"] == len(PING)
            cut = dict(ask, max_output_tokens=len(PING) + 3 + len(BOTH.encode()) - len(END))
            reply = request(s, cut, stream)
            assert reply["status"] == "incomplete" and reply["incomplete_details"]["reason"] == "max_output_tokens"
            shown = "OK" + BOTH[:-len(END)]                  # a call that was cut off comes back as text
            check(reply, [shown])
            check(request(s, dict(ask, stop=END), stream), [shown])


def test_message_needs_answer_text():
    thought = b"check the sum"
    reply = [*thought, *b" twice", THINK_END, *b"Done", EOS]
    for tokens, options, status, expected in [
            (reply, {}, "completed", ["Done"]),
            (reply, {"max_output_tokens": len(reply) - 3}, "incomplete", ["Do"]),
            ([THINK_END, *PING.encode(), EOS], {"tools": TOOLS}, "completed", [("ping", {})]),
            (reply, {"max_output_tokens": len(thought)}, "incomplete", []),
            (reply, {"max_output_tokens": len(thought), "tools": TOOLS}, "incomplete", []),
            ([EOS], {}, "completed", [])]:
        with Server(tokens, tokens, [EOS]) as s:
            body = dict(input="Check", **options)
            results = [request(s, body, stream) for stream in (False, True)]
            assert [len(r["output"]) for r in results] == [len(expected)] * 2
            for result in results:
                check(result, expected)
                assert result["status"] == status and thought.decode() not in json.dumps(result)
                if expected:
                    continue
                follow = dict(input="Continue", previous_response_id=result["id"])
                s.post(PATH, follow)
                assert s.prompts()[-1].count("<think:opensource>") == 1
                s.post(PATH, dict(follow, chat_template_kwargs={"preserved_thinking": True}))
                kept = int(status == "incomplete")
                assert s.prompts()[-1].count("<think:opensource>") == 1 + kept
                assert s.prompts()[-1].count(thought.decode()) == kept


def test_string_labels():
    # Only the record number has a fixed key. All label values are strings.
    params = {"type": "object", "properties": {"record": {"type": "integer"}},
              "additionalProperties": {"type": "string"}}
    check_string_labels(params)
    check_string_labels({"$ref": "#/$defs/Labels", "$defs": {"Labels": params}})
    # A pattern next to the reference may cover the key, so its type isn't known.
    # The same holds for an object in the middle of a chain of references.
    for rule in ({"patternProperties": {"^x": {"type": "integer"}}}, {"additionalProperties": {"type": "integer"}}):
        near = {"$ref": "#/$defs/Labels", **rule}
        for schema in ({**near, "$defs": {"Labels": params}},
                       {"$ref": "#/$defs/Near", "$defs": {"Near": near, "Labels": params}}):
            tool = {"type": "function", "name": "set_labels", "parameters": schema}
            with Server([*(BEGIN + call("set_labels", {"x1": 3}) + END).encode(), EOS]) as s:
                check(request(s, dict(ASK, input="Set x1.", tools=[tool]), False), [("set_labels", {"x1": 3})])


def test_fields_along_a_reference():
    # A field that a referenced object declares is not an extra one, also when both objects have properties.
    base = {"type": "object", "properties": {"count": {"type": "integer"}}, "additionalProperties": {"type": "string"}}
    params = {"$ref": "#/$defs/Base", "properties": {"label": {"type": "string"}}, "$defs": {"Base": base}}
    tool = {"type": "function", "name": "set_labels", "parameters": params}
    args = {"label": "12", "count": 7, "other": "true"}
    plain = "<tool_calls><tool_call>set_labels<label>12</label><count>7</count></tool_call></tool_calls>"
    for text, expected in ((BEGIN + call("set_labels", args) + END, args), (plain, {"label": "12", "count": 7})):
        with Server([*text.encode(), EOS]) as s:
            check(request(s, dict(ASK, input="Set them.", tools=[tool]), False), [("set_labels", expected)])


def check_string_labels(params):
    tool = {"type": "function", "name": "set_labels", "parameters": params}
    ask = dict(ASK, input="Set the labels on record 7.", tools=[tool])
    args = {"record": 7, "code": "123", "ready": "false", "note": "null", "bins": "[1,2]"}
    text = BEGIN + call("set_labels", args) + END
    for stream in (False, True):
        with Server([*text.encode(), EOS], [*b"Done.", EOS]) as s:
            first = request(s, ask, stream)
            check(first, [("set_labels", args)])
            result = {"type": "function_call_output", "call_id": first["output"][0]["call_id"], "output": "OK"}
            check(request(s, dict(ask, input=[result], previous_response_id=first["id"]), stream), ["Done."])
            assert text in s.prompts()[-1]  # The string "[1,2]" would be reformatted as an array.


def test_follow_up():
    for stream in (False, True):
        with Server([*("Checking." + BOTH).encode(), EOS], [*b"OK", EOS]) as s:
            first = request(s, ASK, stream)
            check(first, ["Checking.", ("lookup", ARGS), ("ping", {})])
            one, two = first["output"][1:]
            results = [{"type": "function_call_output", "call_id": two["call_id"], "output": ""},
                       {"type": "function_call_output", "call_id": one["call_id"], "output": '雪\n"yes"'}]
            user = {"role": "user", "content": ASK["input"]}
            history = [user, *first["output"], *results]
            check(request(s, dict(ASK, input=results, previous_response_id=first["id"]), stream), ["OK"])
            check(request(s, dict(ASK, input=history), stream), ["OK"])
            initial, stored, replayed = s.prompts()
            assert stored == replayed
            # Hashes of the model template used by test_chat_tools, with the same function definitions as Chat.
            digests = ("3807860bad97f1471df0a37778ee8f153e1ba728e786e03df80ac635257ca7c6", "e5c87c251abf3dc1005abd4a994ff90d995feb2455ce308ff25013816fbc4a86")
            if os.getenv("HY41_TEST_TEMPLATE"):
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                env.filters["tojson"] = json.dumps
                template = env.from_string(Path(os.environ["HY41_TEST_TEMPLATE"]).read_text(encoding="utf-8"))
                calls = [{"id": i["call_id"], "function": {"name": i["name"], "arguments": json.loads(i["arguments"])}}
                         for i in (one, two)]
                turns = [user, {"role": "assistant", "content": "Checking.", "tool_calls": calls}]
                turns += [{"role": "tool", "tool_call_id": r["call_id"], "content": r["output"]} for r in results]
                for prompt, chat in ((initial, [user]), (stored, turns)):
                    assert prompt == template.render(messages=chat, tools=CHAT_TOOLS, reasoning_effort="no_think",
                                                     add_generation_prompt=True)
            assert tuple(hashlib.sha256(p.encode()).hexdigest() for p in (initial, stored)) == digests


def test_replayed_reasoning_between_calls():
    thought = {"type": "reasoning", "summary": [],
               "content": [{"type": "reasoning_text", "text": "Check both."}]}
    user = {"role": "user", "content": "Check"}
    for stream in (False, True):
        calls = BEGIN + call("lookup", {"code": "003"}) + PING + END
        with Server([*b"Check both.", THINK_END, *("Checking." + calls).encode(), EOS], [EOS]) as s:
            first = request(s, dict(input="Check", tools=TOOLS), stream)
            text, one, two = first["output"]
            # The second call finished first. Only the first one failed.
            results = [dict(type="function_call_output", call_id=two["call_id"], output="Online"),
                       dict(type="function_call_output", call_id=one["call_id"], output="Lookup failed")]
            follow = dict(input=results, tools=TOOLS, previous_response_id=first["id"])
            request(s, follow, stream)
            saved = s.prompts()[-1]
            assert "<think:opensource>Check both.</think:opensource>Checking." in saved
            assert saved.index("Lookup failed") < saved.index("Online")
            for items in ([text, one, thought, two], [thought, text, one, two]):
                body = dict(input=[user, *items, *results], tools=TOOLS)
                request(s, body, stream)
                assert s.prompts()[-1] == saved, s.prompts()[-1]
                request(s, dict(body, reasoning={"effort": "none"}), stream)
                prompt = s.prompts()[-1]
                assert "Check both." not in prompt and prompt.index("Lookup failed") < prompt.index("Online")


def test_replay_incomplete_call():
    for stream in (False, True):
        with Server([*("Checking." + BOTH).encode(), EOS], [EOS]) as s:
            text, one, two = request(s, ASK, stream)["output"]
            cut = dict(two, status="incomplete")
            result = dict(type="function_call_output", call_id=one["call_id"], output="Found")
            error = dict(result, call_id=two["call_id"], output="Ping failed")
            user = dict(role="user", content=ASK["input"])

            def replay(*items):
                return request(s, dict(ASK, input=[user, text, one, *items]), stream)

            replay(result)
            replay(dict(cut, arguments="{"), result)
            replay(cut, result)
            clean, partial, actual = s.prompts()[-3:]
            assert "Checking." in clean and call("lookup", ARGS) in clean and "Found" in clean
            assert partial == actual == clean

            # Keep a call with an error result, and a finished call still waiting for its result.
            replay(cut, error, result)
            answered = s.prompts()[-1]
            assert BOTH in answered and answered.index("Found") < answered.index("Ping failed")
            pending = replay(two, result)
            request(s, dict(ASK, input=[error], previous_response_id=pending["id"]), stream)
            assert BOTH in s.prompts()[-1] and "Ping failed" in s.prompts()[-1]


def test_saved_thinking():
    thought = "check the stock"
    for stream in (False, True):
        for use_tool in (True, False):
            text = BEGIN + call("lookup", {"code": "003"}) + END if use_tool else "In stock."
            reply = [*thought.encode(), THINK_END, *text.encode(), EOS]
            with Server(reply, reply, [EOS]) as s:
                first = request(s, dict(input="Check", tools=TOOLS, instructions="First rule"), stream)
                check(first, [("lookup", {"code": "003"})] if use_tool else [text])
                assert thought not in json.dumps(first)
                user = dict(role="user", content="Check")
                chat = s.post("/v1/chat/completions", dict(messages=[user], tools=CHAT_TOOLS))
                answer = chat["choices"][0]["message"]
                follow = dict(role="user", content="Explain")
                next_input = "Explain"
                if use_tool:
                    follow = dict(role="tool", tool_call_id=answer["tool_calls"][0]["id"], content="OK")
                    call_id = first["output"][0]["call_id"]
                    next_input = [dict(type="function_call_output", call_id=call_id, output="OK")]
                ask = dict(input=next_input, previous_response_id=first["id"], tools=TOOLS)
                for rule in ({}, {"instructions": "New rule"}):
                    s.post(PATH, dict(ask, **rule))
                    messages = [dict(role="system", content=rule["instructions"])] if rule else []
                    messages += [user, answer, follow]
                    s.post("/v1/chat/completions", dict(messages=messages, tools=CHAT_TOOLS))
                    saved, replayed = s.prompts()[-2:]
                    assert saved == replayed
                    assert saved.count(thought) == 1
                # A result still belongs to the current question, even when older thoughts are dropped.
                for opts in ({"tools": []}, {"chat_template_kwargs": {"preserved_thinking": False}}):
                    s.post(PATH, dict(ask, **opts))
                    assert s.prompts()[-1].count(thought) == int(use_tool)
                keep = {"preserved_thinking": True}
                s.post(PATH, dict(ask, tools=[], chat_template_kwargs=keep))
                assert s.prompts()[-1].count(thought) == 1
                s.post(PATH, dict(ask, reasoning={"effort": "none"}, chat_template_kwargs=keep))
                assert thought not in s.prompts()[-1]


def test_saved_thinking_at_context_limit():
    reply = [*b"check the stock", THINK_END, *b"In stock.", EOS]
    with Server(reply, [EOS], args=("--max-seq", "2048")) as s:
        first = s.post(PATH, dict(input="Check"))
        ask = dict(input="Why", tools=TOOLS, previous_response_id=first["id"])
        short = s.post(PATH, dict(ask, chat_template_kwargs={"preserved_thinking": False}))
        # Each added byte takes one token. Hy4.1 accepts a prompt exactly at the limit.
        full = dict(ask, input="Why" + "?" * (2048 - short["usage"]["input_tokens"]))
        assert s.post(PATH, full)["usage"]["input_tokens"] == 2048
        assert "<think:opensource></think:opensource>In stock." in s.prompts()[-1]
        assert s.request(PATH, dict(full, input=full["input"] + "?"))[0] == 400
        s.post(PATH, ask)
        assert "<think:opensource>check the stock</think:opensource>In stock." in s.prompts()[-1]
        # The thought (15 tokens) only stays if the answer keeps its room, a quarter of the context at most.
        # The engine stops 16 tokens before the end, so an answer of n tokens needs room for n + 15.
        for limit, room, kept in ((100, 129, False), (100, 130, True), (1, 14, False), (1, 15, True),
                                  (None, 541, False), (None, 542, True), (2000, 541, False), (2000, 542, True)):
            more = dict(ask, input="Why" + "?" * (2048 - short["usage"]["input_tokens"] - room))
            result = s.post(PATH, dict(more, max_output_tokens=limit) if limit else more)
            assert result["usage"]["input_tokens"] == 2048 - room + (15 if kept else 0), (limit, room)


def test_two_clients():
    # Same bytes, different schemas. Neither client can borrow the other's
    # argument type, call ID or stored turn, whichever is admitted first.
    reply = [*call("lookup", {"n": 3}).encode(), EOS]
    with Server(reply, reply, [*b"ok", EOS], delay_ms=1) as s:
        def send(stream):
            kind = "integer" if stream else "string"
            tool = dict(LOOKUP, parameters={"type": "object", "properties": {"n": {"type": kind}}})
            return request(s, dict(ASK, input=kind, tools=[tool]), stream)

        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(send, [False, True])
        check(a, [("lookup", {"n": "3"})])
        check(b, [("lookup", {"n": 3})])
        assert a["id"] != b["id"]
        assert a["output"][0]["call_id"] != b["output"][0]["call_id"]
        for reply, kind in [(a, "string"), (b, "integer")]:
            result = {"type": "function_call_output", "call_id": reply["output"][0]["call_id"], "output": "ok"}
            s.post(PATH, dict(ASK, previous_response_id=reply["id"], input=[result]))
            assert ">" + kind + "<" in s.prompts()[-1]


if __name__ == "__main__":
    run(globals())
