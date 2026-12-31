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


def test_plain_saved_thinking_leaves_room_for_the_next_answer():
    route = "/v1/responses"
    thought = b"check the arithmetic"
    first = [*thought, SPECIAL["</think>"], *b"42", EOS]
    reply = [SPECIAL["</think>"], *b"Six times seven.", EOS]
    for stream in (False, True):
        with server(first, reply, reply, reply, reply, options=["--max-ctx", "4096"]) as s:
            def ask(**body):
                r = s.request(route, dict(body, stream=stream))
                return r[-1]["response"] if stream else r

            parent = ask(input="What is six times seven?")
            follow = dict(previous_response_id=parent["id"], max_output_tokens=len(reply))
            short = ask(input="Why?", **follow)
            # The byte tokenizer uses one position for each added letter.
            room = 4096 - short["usage"]["input_tokens"]
            near = ask(input="Why?" + "x" * (room - 2), **follow)
            assert near["status"] == "completed"
            assert near["output"][0]["content"][0]["text"] == "Six times seven."
            full = "Why?" + "x" * (room + len(thought))
            last = ask(input=full[:-1], **follow)
            assert (last["usage"]["input_tokens"], last["status"]) == (4095, "incomplete")
            s.request(route, dict(follow, input=full, stream=stream), expected_status=400)
            ask(input="Why?", **follow)
            _, before, clipped, final, again = s.prompts()
            assert "<think></think>42" in clipped and "<think></think>42" in final
            assert before == again and "<think>check the arithmetic</think>42" in again


def test_replayed_reasoning():
    first, follow = ({"role": "user", "content": s} for s in ("Start", "Next"))
    thought = {"type": "reasoning", "id": "rs_1", "summary": [],
               "content": [{"type": "reasoning_text", "text": t} for t in ("pl", "an")]}
    call = {"type": "function_call", "call_id": "a", "name": "lookup", "arguments": "{}"}
    other = dict(call, call_id="b", name="next")
    result = {"type": "function_call_output", "call_id": "a", "output": "First"}
    opaque = {"type": "reasoning", "summary": [], "encrypted_content": "hidden"}
    reply = [*b"plan", SPECIAL["</think>"], *b"OK", EOS]
    for stream in (False, True):
        with server(reply, *([[EOS]] * 5)) as s:
            def ask(items, **kw):
                r = s.request("/v1/responses", dict(input=items, stream=stream, **kw))
                return r[-1]["response"] if stream else r

            parent = ask([first])
            ask([follow], previous_response_id=parent["id"])
            replay = [first, thought, *parent["output"], follow]
            ask(replay)
            ask(replay, chat_template_kwargs={"preserve_thinking": False})
            results = [dict(result, call_id="b", output="Second"), result]
            more = dict(thought, id="rs_2", content=[{"type": "reasoning_text", "text": " more"}])
            ask([first, thought, call, opaque, more, other, *results])
            ask([first, dict(role="assistant", content="", reasoning_content="plan more"),
                 call, other, *results])
            _, saved, explicit, cleared, calls, expected = s.prompts()
            assert "<think>plan</think>OK" in saved
            assert explicit == saved
            assert cleared == saved.replace(">plan<", "><")
            assert "<think>plan more</think>" in calls
            assert calls == expected and calls.index("First") < calls.index("Second")


if __name__ == "__main__":
    test_preserve_thinking()
    test_saved_response()
    test_replayed_reasoning()
    test_plain_saved_thinking_leaves_room_for_the_next_answer()
