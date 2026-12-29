"""Hy4.1 Messages tool blocks, using the CPU server and synthetic tokens."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from cpu_server import EOS, THINK_END, Server, run
from test_chat_tools import ARGS, BEGIN, BOTH, END, FN, NOT_A_CALL, PING, call

PATH = "/v1/messages"
USER = {"role": "user", "content": "Check"}
TOOLS = [{"name": "lookup", "description": FN["description"], "input_schema": FN["parameters"]},
         {"name": "ping", "input_schema": {"type": "object"}}]
HOSTED = [{"type": "web_search_20250305", "name": "web_search"}, {"type": "bash_20250124", "name": "bash"}]
ASK = {"messages": [USER], "thinking": {"type": "disabled"}, "tools": TOOLS, "max_tokens": 4096}


def streamed(s, body):
    code, raw = s.request(PATH, dict(body, stream=True))
    assert code == 200
    frames = []
    for frame in raw.decode().strip().split("\n\n"):
        if frame.startswith(":"):
            continue
        label, data = frame.splitlines()
        event = json.loads(data[len("data: "):])
        assert label == "event: " + event["type"]
        frames.append(event)
    assert frames[0]["type"] == "message_start"
    assert [e["type"] for e in frames[-2:]] == ["message_delta", "message_stop"]
    msg = frames[0]["message"]
    assert msg["content"] == []
    active = None
    for e in frames[1:-2]:
        assert e["index"] == len(msg["content"])
        if e["type"] == "content_block_start":
            assert active is None
            active = e["content_block"]
            if active["type"] == "tool_use":
                assert active["input"] == {}
                args = ""
        elif e["type"] == "content_block_delta":
            delta = e["delta"]
            if active["type"] == "tool_use":
                assert delta["type"] == "input_json_delta"
                args += delta["partial_json"]
            else:
                key = active["type"]
                assert key in ("text", "thinking") and delta["type"] == key + "_delta"
                active[key] += delta[key]
        else:
            assert e["type"] == "content_block_stop" and active is not None
            if active["type"] == "tool_use":
                active["input"] = json.loads(args)
            msg["content"].append(active)
            active = None
    assert active is None
    msg.update(frames[-2]["delta"])
    return msg


def request(s, body, stream):
    return streamed(s, body) if stream else s.post(PATH, body)


def check(msg, expected, reason="tool_use", stop=None):
    assert msg["stop_reason"] == reason and msg["stop_sequence"] == stop
    result, ids = [], set()
    for b in msg["content"]:
        if b["type"] == "tool_use":
            assert b["id"] and b["id"] not in ids and isinstance(b["input"], dict)
            ids.add(b["id"])
            result.append((b["name"], b["input"]))
        else:
            result.append((b["type"], b[b["type"]]))
    assert result == expected, result


def test_blocks_and_choices():
    ping, lookup = ("ping", {}), ("lookup", ARGS)
    named = {"type": "tool", "name": "ping"}
    for reply, mode, expected in [
            (BOTH, {"type": "auto"}, [lookup, ping]),
            (PING, named, [ping]),
            (BOTH, named, [ping]),
            ("Before." + BOTH + " After." + PING, {"type": "any"},
             [("text", "Before."), lookup, ping, ("text", " After."), ping]),
            (BOTH, {"type": "auto", "disable_parallel_tool_use": True}, [lookup]),
            (PING, {"type": "none"}, [("text", PING)]),
            ("plain", named, [("text", "plain")]),
            ("A" + NOT_A_CALL + "B", {"type": "auto"}, [("text", "A" + NOT_A_CALL + "B")]),
            ("A" + NOT_A_CALL + "B" + PING, {"type": "auto"}, [("text", "A" + NOT_A_CALL + "B"), ping]),
            ("plain", {"type": "any"}, [("text", "plain")])]:
        with Server([*reply.encode(), EOS]) as s:
            for stream in (False, True):
                msg = request(s, dict(ASK, tool_choice=mode, tools=HOSTED + TOOLS), stream)
                check(msg, expected, "end_turn" if len(expected) == 1 and expected[0][0] == "text" else "tool_use")
                prompt = s.prompts()[-1]
                assert "web_search" not in prompt and "bash" not in prompt and "input_schema" not in prompt
                assert ('"lookup"' in prompt) == (mode["type"] in ("auto", "any"))
                assert ('"ping"' in prompt) == (mode["type"] != "none")
                assert ("You MUST call" in prompt) == (mode["type"] in ("any", "tool"))


def test_server_tools():
    with Server([*b"ok", EOS]) as s:
        for stream in (False, True):
            for choice in [{"type": "any"}, {"type": "tool", "name": "bash"}]:
                check(request(s, dict(ASK, tools=HOSTED, tool_choice=choice), stream), [("text", "ok")], "end_turn")
                assert "<tools>" not in s.prompts()[-1]


def test_thinking_without_tools():
    ask = dict(messages=[USER], max_tokens=100)
    with Server([*b"plan", THINK_END, *b"answer", EOS]) as s:
        for stream in (True, False):
            first = request(s, ask, stream)
            check(first, [("thinking", "plan"), ("text", "answer")], "end_turn")
            # Like the model's chat template: without tools, a new question drops old thinking.
            turns = [USER, {"role": "assistant", "content": first["content"]},
                     {"role": "user", "content": "Explain"}]
            s.post(PATH, dict(ask, messages=turns))
            assert "<think:opensource></think:opensource>answer" in s.prompts()[-1]


def test_thinking_then_tool():
    with Server([*PING.encode(), THINK_END, *PING.encode(), EOS]) as s:
        for stream in (False, True):
            ask = dict(ASK, thinking={"type": "enabled", "budget_tokens": 1024},
                       tools=[dict(TOOLS[1], type="custom")])
            check(request(s, ask, stream), [("thinking", PING), ("ping", {})])
            invalid = dict(ask, stream=stream, tool_choice={"type": "tool", "name": "missing"})
            assert s.request(PATH, invalid)[0] == 400


def test_cutoffs():
    text = "Start." + BOTH + "STOP"
    with Server([*text.encode(), EOS]) as s:
        for stream in (False, True):
            for n in [len(text.encode()) - len(END) - 4, len(text.encode()) - 4]:
                check(request(s, dict(ASK, max_tokens=n), stream), [("text", text.encode()[:n].decode())], "max_tokens")
            check(request(s, dict(ASK, stop_sequences=["STOP"]), stream), [("text", "Start." + BOTH)], "stop_sequence", "STOP")
    text = "Start." + BOTH + "\nMore."
    with Server([*text.encode(), *b"STOP", EOS]) as s:
        for stream in (False, True):
            check(request(s, dict(ASK, stop_sequences=["STOP"]), stream), [("text", text)], "stop_sequence", "STOP")


def test_broken_character():
    reply = call("lookup", {"code": "a?b"}).encode().replace(b"?", b"\xff")
    with Server([*reply, EOS]) as s:
        for stream in (False, True):
            check(request(s, ASK, stream), [("lookup", {"code": "a\ufffdb"})])


def test_plain_letters():
    reply = "Start.<tool_calls>\n<tool_call>lookup<code>003</code><n>3</tool_call>\n</tool_calls>"
    with Server([*reply.encode(), EOS]) as s:
        for stream in (False, True):
            check(request(s, ASK, stream), [("text", "Start."), ("lookup", {"code": "003", "n": 3})])


def test_round_trip():
    for stream in (False, True):
        with Server([*b"Think", THINK_END, *("Checking." + BOTH).encode(), EOS], [THINK_END, *b"OK", EOS]) as s:
            body = dict(ASK, thinking={"type": "enabled", "budget_tokens": 1024})
            msg = request(s, body, stream)
            check(msg, [("thinking", "Think"), ("text", "Checking."), ("lookup", ARGS), ("ping", {})])
            one, two = msg["content"][2:]
            reply = [{"type": "tool_result", "tool_use_id": two["id"], "is_error": True, "content": "failed"},
                     {"type": "tool_result", "tool_use_id": one["id"], "content": [
                         {"type": "text", "text": "雪\n"}, {"type": "text", "text": 'a"b'}]},
                     {"type": "text", "text": "Explain"}]
            turns = [USER, {"role": "assistant", "content": msg["content"]}, {"role": "user", "content": reply}]
            check(request(s, dict(body, messages=turns), stream), [("text", "OK")], "end_turn")
            # Official template used in test_chat_tools, after converting Messages blocks.
            digests = ("084636c375c5b19735284edc06b591d9c694a81972b5662a23cb39980a810e23",
                       "cc3b633fb089af82d0749ca387c1734aff3b1c5b9b4948945e65d0aaf4b77869")
            if os.getenv("HY41_TEST_TEMPLATE"):
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                env.filters["tojson"] = json.dumps
                template = env.from_string(Path(os.environ["HY41_TEST_TEMPLATE"]).read_text(encoding="utf-8"))
                calls = [{"id": b["id"], "function": {"name": b["name"], "arguments": b["input"]}} for b in (one, two)]
                history = [USER, {"role": "assistant", "reasoning_content": "Think", "content": "Checking.", "tool_calls": calls}]
                history.extend({"role": "tool", "tool_call_id": r["tool_use_id"], "content": r["content"],
                                "is_error": r.get("is_error", False)} for r in reply[:2])
                history.append({"role": "user", "content": "Explain"})
                tools = [FN, {"name": "ping", "parameters": {"type": "object"}}]
                for prompt, chat in zip(s.prompts(), ([USER], history)):
                    assert prompt == template.render(messages=chat, tools=tools, reasoning_effort="high",
                                                     add_generation_prompt=True)
            assert tuple(hashlib.sha256(p.encode()).hexdigest() for p in s.prompts()) == digests


def test_two_clients():
    with Server([*call("lookup", {"n": 3}).encode(), EOS], delay_ms=1) as s:
        def send(stream):
            schema = {"type": "object", "properties": {"n": {"type": "integer" if stream else "string"}}}
            return request(s, dict(ASK, tools=[dict(TOOLS[0], input_schema=schema)]), stream)

        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(send, [False, True])
        check(a, [("lookup", {"n": "3"})])
        check(b, [("lookup", {"n": 3})])
        assert a["content"][0]["id"] != b["content"][0]["id"]


if __name__ == "__main__":
    run(globals())
