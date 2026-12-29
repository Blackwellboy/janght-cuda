"""An explicit history setting keeps thinking only in the current turn."""
from cpu_server import EOS, SPECIAL, server


def test_preserve_thinking():
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "reasoning_content": "old", "content": "One"},
        {"role": "user", "content": "Second"},
        {"role": "assistant", "content": "<think>older</think>\nTwo"},
        {"role": "user", "content": [{"type": "text", "text": "Check"}]},
        {"role": "assistant", "reasoning_content": "current", "content": "Looking",
         "tool_calls": [{"type": "function", "id": "a", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Found"},
    ]
    with server(*([[EOS]] * 5)) as s:
        for opts in ({}, {"preserve_thinking": True}, {"preserve_thinking": False}):
            s.request("/v1/chat/completions", dict(messages=messages, chat_template_kwargs=opts))
        default, keep, clear = s.prompts()
        assert default == keep
        assert "<think>old</think>One" in keep and "<think>older</think>Two" in keep
        assert "<think>current</think>Looking" in keep
        assert clear == keep.replace(">old<", "><").replace(">older<", "><")
        for text in ("<tool_response>Found</tool_response>", "Next"):
            s.request("/v1/chat/completions", {
                "messages": messages[:6] + [{"role": "user", "content": text}],
                "chat_template_kwargs": {"preserve_thinking": False},
            })
        wrapped, follow = s.prompts()[-2:]
        assert "<think>current</think>Looking" in wrapped
        assert "<think></think>Looking" in follow


def test_saved_response():
    reply = [*b"plan", SPECIAL["</think>"], *b"OK", EOS]
    with server(reply, reply, reply) as s:
        first = s.request("/v1/responses", {"input": "Start"})
        body = {"previous_response_id": first["id"], "input": "Next"}
        s.request("/v1/responses", dict(body, chat_template_kwargs={"preserve_thinking": False}))
        s.request("/v1/responses", body)
        _, clear, keep = s.prompts()
        assert "<think></think>OK" in clear
        assert "<think>plan</think>OK" in keep


if __name__ == "__main__":
    test_preserve_thinking()
    test_saved_response()
