"""Tool history on all chat APIs. The prompts are frozen outputs from
tencent/Hy4.1-flash chat_template.jinja at e08355106a4203e212bc512c809912a28d2509ff
with add_generation_prompt=True, no offered tools and decoded argument objects.
"""
import json
import os
from pathlib import Path

from cpu_server import EOS, Server, run

ASK = {"role": "user", "content": "Compare"}
NEXT = {"role": "user", "content": "Explain"}
ARGS = {"z": '雪 "x"\nline', "a": {"list": [True, 3, None, "α"]}}
VALUE = '🧪\n"</tool_response:opensource><tool_calls:opensource>"'
CALLS = [{"id": "a", "type": "function", "function": {"name": "lookup", "arguments": ARGS}},
         {"id": "b", "type": "function", "function": {"name": "check", "arguments": {}}}]
HISTORY = [ASK, {"role": "assistant", "content": "Checking", "tool_calls": CALLS},
           {"role": "tool", "tool_call_id": "b", "content": ""},
           {"role": "tool", "tool_call_id": "a", "content": VALUE}, NEXT]


def inputs():
    calls = [{"type": "function_call", "call_id": c["id"], **c["function"]} for c in CALLS]
    calls[0]["arguments"] = json.dumps(ARGS)
    items = [ASK, {"role": "assistant", "content": [{"type": "output_text", "text": "Checking"}]},
             *calls, {"type": "function_call_output", "call_id": "b", "output": ""},
             {"type": "function_call_output", "call_id": "a", "output": [{"type": "input_text", "text": VALUE}]}, NEXT]
    blocks = [ASK, {"role": "assistant", "content": [
        {"type": "text", "text": "Checking"},
        {"type": "tool_use", "id": "a", "name": "lookup", "input": ARGS},
        {"type": "tool_use", "id": "b", "name": "check", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": ""},
            {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": VALUE}]},
            {"type": "text", "text": NEXT["content"]}]}]
    return [("chat/completions", "messages", HISTORY), ("responses", "input", items),
            ("messages", "messages", blocks)]


FULL = (
    '<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Compare<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>Checking'
    '<tool_calls:opensource>'
    '<tool_call:opensource>lookup'
    '<arg_key:opensource>z</arg_key:opensource><arg_value:opensource>雪 "x"\nline</arg_value:opensource>'
    '<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>{"list": [true, 3, null, "α"]}</arg_value:opensource></tool_call:opensource>'
    '<tool_call:opensource>check</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>'
    '<tool_response:opensource>🧪\n"</tool_response:opensource>'
    '<tool_calls:opensource>"</tool_response:opensource>'
    '<tool_response:opensource></tool_response:opensource><｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Explain<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>'
)
PLAIN = (
    '<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Compare<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>OK<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Explain<｜hy_end:opensource｜>'
    '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>'
)


def test_chat_thinking_field():
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    result = {"role": "tool", "tool_call_id": "a", "content": "Found"}
    with Server([EOS]) as s:
        for answer, follow in (({"content": "OK"}, NEXT), ({"content": None, "tool_calls": CALLS[:1]}, result)):
            for fields in (dict(reasoning_content="plan"), dict(thinking="plan"), dict(reasoning="plan"),
                           dict(reasoning_content=None, thinking="plan"),
                           dict(reasoning_content=None, thinking="", reasoning="plan"),
                           dict(reasoning_content="plan", thinking="other", reasoning="other"),
                           dict(reasoning_content="", thinking="other", reasoning="other")):
                assistant = dict(answer, role="assistant", **fields)
                s.post("/v1/chat/completions", dict(messages=[ASK, assistant, follow], tools=[tool]))
            expected, *same, empty = s.prompts()[-7:]
            assert "<think:opensource>plan</think:opensource>" in expected
            assert all(prompt == expected for prompt in same)
            assert empty == expected.replace(">plan<", "><")
            for tag in ("think", "think:opensource"):
                # The same thought twice goes into the prompt once.
                for name, blank in (("thinking", ""), ("thinking", "\n "), ("reasoning", ""), ("reasoning", "\n ")):
                    turn = dict(answer, role="assistant", content=f"{blank}<{tag}>plan</{tag}>" + (answer["content"] or ""))
                    turn[name] = "plan"
                    s.post("/v1/chat/completions", dict(messages=[ASK, turn, follow], tools=[tool]))
                    assert s.prompts()[-1].count("plan") == 1
                    # An empty pair holds no thought, so the field counts.
                    turn["content"] = turn["content"].replace(">plan<", "><")
                    s.post("/v1/chat/completions", dict(messages=[ASK, turn, follow], tools=[tool]))
                    assert s.prompts()[-1].count("plan") == 1
            for text in ("<thinker>visible</thinker>", "<thinking>visible</thinking>", "<think>open"):
                # Other text, even with a similar tag, doesn't replace the thought.
                turn = dict(answer, role="assistant", thinking="plan", content=text)
                s.post("/v1/chat/completions", dict(messages=[ASK, turn, follow], tools=[tool]))
                assert s.prompts()[-1] == expected.replace("</think:opensource>OK", "</think:opensource>").replace(
                    "plan</think:opensource>", "plan</think:opensource>" + text)


def test_tool_history():
    plain = [ASK, {"role": "assistant", "content": "OK"}, NEXT]
    continued = FULL + "OK" + PLAIN.split("OK", 1)[1]
    # Optional direct check of the fixtures against a local copy of the upstream template.
    path = os.getenv("HY41_TEST_TEMPLATE")
    if path:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = json.dumps
        template = env.from_string(Path(path).read_text(encoding="utf-8"))
        for messages, expected in [(plain, PLAIN), (HISTORY, FULL), (HISTORY + plain[1:], continued)]:
            assert template.render(messages=messages, tools=[], reasoning_effort="no_think",
                                   add_generation_prompt=True) == expected

    options = dict(reasoning_effort="no_think", max_tokens=16)
    with Server([*b"OK", EOS]) as server:
        for route, key, turns in inputs():
            path = "/v1/" + route
            server.post(path, {key: plain, **options})
            assert server.prompts()[-1] == PLAIN, route
            for streaming in (False, True):
                body = {key: turns, **options}
                if streaming:
                    # Turning off new calls must not hide previous ones.
                    fn = dict(name="lookup", parameters={"type": "object", "properties": {}})
                    tool = {"type": "function", "function": fn}
                    if route == "responses":
                        tool = dict(type="function", **fn)
                    if route == "messages":
                        tool = dict(name=fn["name"], input_schema=fn["parameters"])
                    choice = {"type": "none"} if route == "messages" else "none"
                    server.stream(path, dict(body, tools=[tool], tool_choice=choice))
                else:
                    reply = server.post(path, body)
                assert server.prompts()[-1] == FULL, (route, server.prompts()[-1])
            if route == "responses":
                server.post(path, dict(input="Explain", previous_response_id=reply["id"], **options))
                assert server.prompts()[-1] == continued

        # OpenAI clients also send JSON-encoded argument strings.
        call = dict(CALLS[0], function=dict(CALLS[0]["function"], arguments=json.dumps(ARGS)))
        chat = [ASK, dict(HISTORY[1], tool_calls=[call, CALLS[1]]), *HISTORY[2:]]
        server.post("/v1/chat/completions", dict(messages=chat, **options))
        assert server.prompts()[-1] == FULL

        # If any result ID is missing, retain the order of the whole group.
        unsorted = [*HISTORY[:2], {"role": "tool", "content": ""}, *HISTORY[3:]]
        server.post("/v1/chat/completions", dict(messages=unsorted, **options))
        empty = "<tool_response:opensource></tool_response:opensource>"
        result = "<tool_response:opensource>" + VALUE + "</tool_response:opensource>"
        assert server.prompts()[-1] == FULL.replace(result + empty, empty + result)

        # Calls and results still belong together when the calls are spread over assistant messages.
        turn = "<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"
        responses, blocks = (turns for _, _, turns in inputs()[1:])
        responses.insert(3, responses.pop(1))  # call, call, text, results
        server.post("/v1/responses", dict(input=responses, **options))
        assert server.prompts()[-1] == FULL  # Items of one response are one assistant turn.
        blocks[1:2] = [dict(blocks[1], content=blocks[1]["content"][:2]), dict(blocks[1], content=blocks[1]["content"][2:])]
        server.post("/v1/messages", dict(messages=blocks, **options))
        second, calls_end = "<tool_call:opensource>check", "</tool_calls:opensource>"
        assert server.prompts()[-1] == FULL.replace(second, calls_end + turn + "<tool_calls:opensource>" + second)

        # The answer needs an open turn after an assistant message at the end too.
        for effort, end in (("no_think", "</think:opensource>"), ("high", "")):
            server.post("/v1/messages", dict(messages=[*inputs()[-1][-1][:3], {"role": "assistant", "content": "So"}],
                                             reasoning_effort=effort))
            assert server.prompts()[-1].endswith(turn.replace("</think:opensource>", "") + end), server.prompts()[-1]

        # No extra user turn when an Anthropic user sends just a tool result.
        blocks = inputs()[-1][-1]
        blocks[-1]["content"].pop()
        blocks[1]["content"].insert(0, {"type": "thinking", "thinking": "plan"})
        server.post("/v1/messages", dict(messages=blocks, reasoning_effort="high"))
        expected = FULL.split("<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Explain")[0]
        expected = expected.replace("no_think", "high").replace("</think:opensource>", "plan</think:opensource>")
        assert server.prompts()[-1] == expected + "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"


if __name__ == "__main__":
    run(globals())
