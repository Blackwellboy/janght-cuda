"""Responses tools, event identity and replay from saved items."""
import json
import hashlib
from cpu_server import EOS, server
from test_tool_schema import FN, USER, THINK_END, call

TOOLS = [{"type": "function", **FN}, {"type": "web_search"}]
ROUTE = "/v1/responses"


def test_response_calls():
    args = {"id": "123", "n": 3}
    reply = [*call(args), THINK_END, *"一".encode(), *call(args), *b"ok", *call({}), EOS]
    single = [THINK_END, *call(args), *call({}), EOS]
    with server(*([reply, [EOS], [EOS], single, single, [*b"yes", EOS]] * 2)) as s:
        for stream in (False, True):
            body = dict(input=[USER], tools=TOOLS, stream=stream, max_output_tokens=1024)
            r = s.request(ROUTE, body)
            result = r[-1]["response"] if stream else r
            out = result["output"]
            assert [it["type"] for it in out] == ["message", "function_call"] * 2
            assert [m["content"][0]["text"] for m in out[::2]] == ["一", "ok"]
            assert [json.loads(c["arguments"]) for c in out[1::2]] == [args, {}]
            assert len({c["call_id"] for c in out[1::2]}) == 2
            assert result == s.request(ROUTE + "/" + result["id"])
            assert result["tools"] == TOOLS
            prompt = s.prompts()[-1]
            assert "web_search" not in prompt and json.dumps(
                {"type": "function", "function": FN}, ensure_ascii=False) in prompt
            if stream:
                assert [e["sequence_number"] for e in r] == list(range(len(r)))
                assert r[-1]["type"] == "response.completed"
                for i, item in enumerate(out):
                    events = [e for e in r if e.get("output_index") == i]
                    assert events[0]["item"]["id"] == item["id"]
                    assert events[-1]["item"] == item
                    assert all(e["item_id"] == item["id"] for e in events[1:-1])
                    if i % 2:
                        assert [e["type"] for e in events[1:-1]] == [
                            "response.function_call_arguments.delta", "response.function_call_arguments.done"]
                        assert events[1]["delta"] == events[2]["arguments"] == item["arguments"]
            results = [dict(type="function_call_output", call_id=c["call_id"], output=c["arguments"])
                       for c in reversed(out[1::2])]
            s.request(ROUTE, dict(body, input=results, previous_response_id=result["id"]))
            s.request(ROUTE, dict(body, input=[USER] + out + results))
            # The first call was inside thinking. Only the saved turn has its text.
            saved, replayed = s.prompts()[-2:]
            thought = bytes(call(args)[1:-1]).decode().strip()
            assert saved == replayed.replace("<think></think>", f"<think>{thought}</think>", 1)
            # The template takes one assistant turn followed by both results.
            assert hashlib.sha256(s.prompts()[-1].encode()).hexdigest() == "6f40db21c24325fba173d20479756b2b1e2bde9259fbe6ed0b0f16e9a906aecf"
            one = s.request(ROUTE, dict(body, parallel_tool_calls=False, tool_choice={
                "type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "add"}]}))
            items = (one[-1]["response"] if stream else one)["output"]
            assert len(items) == 1 and items[0]["type"] == "function_call"
            cut = s.request(ROUTE, dict(body, max_output_tokens=4))
            if stream:
                assert cut[-1]["type"] == "response.incomplete"
                cut = cut[-1]["response"]
            assert cut["status"] == "incomplete" and [i["type"] for i in cut["output"]] == ["message"]
            assert cut["output"][0]["content"][0]["text"].startswith("<tool_call>")
            s.request(ROUTE, dict(body, tool_choice="none", enable_thinking=False))
            assert "<tools>" not in s.prompts()[-1]


def test_message_needs_answer_text():
    thought = b"check the sum"
    reply = [*thought, *b" twice", THINK_END, *b"Done", EOS]
    for tokens, options, status, text in [
            (reply, {"max_output_tokens": len(thought)}, "incomplete", ""),
            (reply, {"max_output_tokens": len(reply) - 3}, "incomplete", "Do"),
            (reply, {}, "completed", "Done"),
            ([THINK_END, *b"\n\nDone", EOS], {"max_output_tokens": 3}, "incomplete", "\n\n"),
            ([EOS], {}, "completed", "")]:
        with server(tokens, tokens, *[[EOS]] * 4) as s:
            body = dict(input="Check", **options)
            whole = s.request(ROUTE, body)
            events = s.request(ROUTE, dict(body, stream=True))
            final = events[-1]["response"]
            items = final["output"]
            assert [len(whole["output"]), len(items)] == [int(bool(text))] * 2
            assert events[-1]["type"] == "response." + status
            added = [(e["output_index"], e["item"]["id"]) for e in events if e["type"] == "response.output_item.added"]
            done = [(e["output_index"], e["item"]) for e in events if e["type"] == "response.output_item.done"]
            assert added == [(i, item["id"]) for i, item in enumerate(items)]
            assert done == list(enumerate(items))
            assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == text
            for result in (whole, final):
                assert result["status"] == status and thought.decode() not in json.dumps(result)
                assert s.request(ROUTE + "/" + result["id"]) == result
                if text:
                    item, = result["output"]
                    assert item == dict(items[0], id="msg_" + result["id"] + "_0")
                    assert item["status"] == status and item["content"][0]["text"] == text
                    continue
                follow = dict(input="Continue", previous_response_id=result["id"])
                s.request(ROUTE, dict(follow, chat_template_kwargs={"preserve_thinking": False}))
                s.request(ROUTE, follow)
                short, kept = s.prompts()[-2:]
                assert short.count("<role>ASSISTANT</role>") == 1
                present = int(status == "incomplete")
                assert kept.count("<role>ASSISTANT</role>") == 1 + present
                assert kept.count(thought.decode()) == present


def test_replay_incomplete_call():
    first = dict(type="function_call", name="add", call_id="a", status="completed", arguments='{"id":"123"}')
    second = dict(first, call_id="b", arguments='{"id":"456"}')
    cut = dict(second, status="incomplete")
    result = dict(type="function_call_output", call_id="a", output="Added")
    error = dict(result, call_id="b", output="Bad arguments")
    for stream in (False, True):
        with server(*[[EOS]] * 6) as s:
            def replay(*items):
                r = s.request(ROUTE, dict(input=[USER, first, *items], tools=TOOLS, stream=stream))
                return r[-1]["response"] if stream else r

            replay(result)
            replay(dict(cut, arguments='{"id":"4'), result)
            replay(cut, result)
            clean, partial, actual = s.prompts()[-3:]
            assert "<arg_value>123</arg_value>" in clean and "Added" in clean
            assert partial == actual == clean

            # An error result still needs its call. A finished call can be answered later.
            replay(cut, result, error)
            answered = s.prompts()[-1]
            assert "<arg_value>456</arg_value>" in answered and "Bad arguments" in answered
            pending = replay(second, result)
            s.request(ROUTE, dict(previous_response_id=pending["id"], input=[error], tools=TOOLS))
            assert s.prompts()[-1] == answered


def test_saved_thinking_with_tools():
    reply = [*b"check the stock", THINK_END, *b"Checking.", *call({"id": "123"}), EOS]
    plain = [*b"check the stock", THINK_END, *b"Checking.", EOS]
    missing = []
    for stream in (False, True):
        with server(reply, [EOS], [EOS], plain, [EOS], [EOS]) as s:
            for use_tool in (True, False):
                body = dict(input="Check item 123.", instructions="First rule", tools=TOOLS, stream=stream)
                r = s.request(ROUTE, body)
                first = r[-1]["response"] if stream else r
                assert "check the stock" not in json.dumps(r)
                assert s.request(ROUTE + "/" + first["id"]) == first
                follow = dict(body, previous_response_id=first["id"], instructions="New rule", input="Again")
                if use_tool:
                    item = first["output"][1]
                    assert json.loads(item["arguments"]) == {"id": "123"}
                    follow["input"] = [dict(type="function_call_output", call_id=item["call_id"], output="In stock")]
                for keep in ({}, {"preserve_thinking": False}):
                    s.request(ROUTE, dict(follow, chat_template_kwargs=keep))
                    prompt = s.prompts()[-1]
                    assert "First rule" not in prompt and "New rule" in prompt
                    if use_tool:
                        assert "<tool_call>add" in prompt and "In stock" in prompt
                    # A tool result continues the current query even if old thoughts are dropped.
                    thought = "check the stock" if use_tool or not keep else ""
                    if f"<think>{thought}</think>Checking." not in prompt:
                        missing.append((stream, use_tool, keep))
    assert not missing, missing


def test_saved_thinking_before_first_item():
    thought = "check the stock"
    reply = [*thought.encode(), *b" then add", THINK_END, *call({"id": "123"}), EOS]
    missing = []
    for stream in (False, True):
        for opts, status in (({"max_output_tokens": len(thought)}, "incomplete"), ({"stop": " then"}, "completed")):
            with server(reply, [EOS], [EOS], [EOS]) as s:
                r = s.request(ROUTE, dict(input="Check", tools=TOOLS, stream=stream, **opts))
                first = r[-1]["response"] if stream else r
                assert first["status"] == status and first["output"] == []
                assert thought not in json.dumps(r)
                assert s.request(ROUTE + "/" + first["id"]) == first
                follow = dict(input="Continue", previous_response_id=first["id"], tools=TOOLS, stream=stream)
                short = s.request(ROUTE, dict(follow, chat_template_kwargs={"preserve_thinking": False}))
                assert s.prompts()[-1].count("<role>ASSISTANT</role>") == 1
                # Dropping a private turn must leave no empty assistant message at the limit.
                used = (short[-1]["response"] if stream else short)["usage"]["input_tokens"]
                s.request(ROUTE, dict(follow, input="Continue" + "x" * (65535 - used)))
                assert thought not in s.prompts()[-1]
                s.request(ROUTE, follow)
                if s.prompts()[-1].count(f"<think>{thought}</think>") != 1:
                    missing.append((stream, opts))
    assert not missing, missing


def test_saved_thinking_near_context_limit():
    reply = [*b"check the stock", THINK_END, *b"Checking.", EOS]
    with server(reply, *[[EOS]] * 6) as s:
        first = s.request(ROUTE, dict(input="Check", tools=TOOLS))
        follow = dict(input="Next", previous_response_id=first["id"])
        short = s.request(ROUTE, dict(follow, chat_template_kwargs={"preserve_thinking": False}))
        # Leave one token for the answer with the byte tokenizer.
        extra = 65536 - short["usage"]["input_tokens"] - 1
        result = s.request(ROUTE, dict(follow, input="Next" + "x" * extra))
        assert result["usage"]["input_tokens"] == 65535
        assert "<think></think>Checking." in s.prompts()[-1]
        # The thought (15 tokens) only stays if the answer keeps its room, a quarter of the context at most.
        for limit, room, kept in ((100, 114, False), (100, 115, True), (None, 16384 + 14, False), (None, 16384 + 15, True)):
            more = dict(follow, input="Next" + "x" * (extra + 1 - room))
            result = s.request(ROUTE, dict(more, max_output_tokens=limit) if limit else more)
            assert result["usage"]["input_tokens"] == 65536 - room + (15 if kept else 0)
            assert ("<think>check the stock</think>Checking." in s.prompts()[-1]) == kept


def test_add_string_labels():
    params = {"type": "object", "properties": {"record": {"type": "integer"}},
              "additionalProperties": {"type": "string"}}
    tool = {"type": "function", "name": "add", "parameters": params}
    args = {"record": 7, "code": "123", "ready": "false", "note": "null", "bins": "[1,2]"}
    reply = [THINK_END, *call(args), EOS]
    with server(reply, [EOS], reply, [EOS]) as s:
        for stream in (False, True):
            body = dict(input="Add labels to record 7.", tools=[tool], stream=stream)
            r = s.request(ROUTE, body)
            result = r[-1]["response"] if stream else r
            item, = result["output"]
            assert json.loads(item["arguments"]) == args
            output = dict(type="function_call_output", call_id=item["call_id"], output="OK")
            s.request(ROUTE, dict(body, input=[output], previous_response_id=result["id"]))
            # An array would be written back with a space after the comma.
            assert "<arg_value>[1,2]</arg_value>" in s.prompts()[-1]


if __name__ == "__main__":
    test_response_calls()
    test_message_needs_answer_text()
    test_replay_incomplete_call()
    test_add_string_labels()
    test_saved_thinking_with_tools()
    test_saved_thinking_before_first_item()
    test_saved_thinking_near_context_limit()
