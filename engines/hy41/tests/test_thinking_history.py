"""Replay an ordinary answer on the CPU server, with and without tools available."""
import json

from cpu_server import EOS, THINK_END, Server, run


def check_history(path, tool):
    first = {"role": "user", "content": "Check"}
    follow = {"role": "user", "content": "Explain"}
    for tools in ([tool], []):
        reply = [*b"plan", THINK_END, *b"OK", EOS]
        with Server(reply) as s:
            ask = dict(messages=[first], tools=tools, max_tokens=32)
            result = s.post(path, ask)
            if "choices" in result:
                answer = result["choices"][0]["message"]
            else:
                answer = {"role": "assistant", "content": result["content"]}
            ask["messages"] = [first, answer, follow]
            s.post(path, ask)
            # Tools offered, even if unused, make the full turn reusable.
            before, after = [list(map(int, row.split())) for row in s.prompts_file.read_text().splitlines()]
            expected = reply if tools else [THINK_END, *b"OK", EOS]
            assert after[:len(before) + len(expected)] == before + expected, tools
            for keep in (False, True, None):
                body = dict(ask, reasoning_effort="high", chat_template_kwargs={"preserved_thinking": keep})
                s.post(path, json.dumps(body).replace("}", "\t}").encode())  # any JSON whitespace may follow the value
                retain = bool(tools) if keep is None else keep
                expected = reply if retain else [THINK_END, *b"OK", EOS]
                ids = list(map(int, s.prompts_file.read_text().splitlines()[-1].split()))
                assert ids[:len(before) + len(expected)] == before + expected, (tools, keep)
            s.post(path, dict(ask, reasoning_effort="no_think", chat_template_kwargs={"preserved_thinking": True}))
            assert "<think:opensource></think:opensource>OK" in s.prompts()[-1]


def test_current_tool_call_keeps_thinking():
    fn = {"name": "lookup", "parameters": {"type": "object"}}
    call = {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "reasoning_content": "old", "content": "OK"},
        {"role": "user", "content": "Check"},
        {"role": "assistant", "reasoning_content": "current", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "a", "content": "Found"},
    ]
    with Server([EOS]) as s:
        s.post("/v1/chat/completions", dict(messages=messages, tools=[{"type": "function", "function": fn}],
                                           chat_template_kwargs={"preserved_thinking": False}))
        prompt = s.prompts()[-1]
        assert "<think:opensource></think:opensource>OK" in prompt
        assert "<think:opensource>current</think:opensource>" in prompt


def test_chat_history():
    fn = {"name": "lookup", "parameters": {"type": "object"}}
    check_history("/v1/chat/completions", {"type": "function", "function": fn})


def test_message_history():
    check_history("/v1/messages", {"name": "lookup", "input_schema": {"type": "object"}})


if __name__ == "__main__":
    run(globals())
