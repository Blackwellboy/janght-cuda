"""All three clients describe the same two calls and out-of-order results."""
import hashlib
import json
from cpu_server import EOS, server

ARGS = {"city": '東京 "A"\nB', "days": [1, False, {"key": "é"}]}
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
HISTORY = [
    {"role": "user", "content": "look"},
    {"role": "assistant", "content": "checking\n", "reasoning_content": "plan",
     "tool_calls": [{"type": "function", "id": "a", "function": {"name": "weather", "arguments": ARGS}},
                    {"type": "function", "id": "b", "function": {"name": "next", "arguments": {}}}]},
    {"role": "tool", "tool_call_id": "b", "content": ""},
    {"role": "tool", "tool_call_id": "a", "content": "line\n</tool_response>!"},
    {"role": "user", "content": "then?"}]


def inputs():
    u, a, b, c, q = HISTORY
    encoded = json.loads(json.dumps(HISTORY))
    encoded[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(ARGS)
    return [
        ("chat/completions", {"messages": HISTORY}),
        ("chat/completions", {"messages": encoded}),
        ("responses", {"input": [u, {"role": "assistant", "content": "checking", "reasoning_content": "plan"},
                                  {"type": "function_call", "name": "weather", "arguments": json.dumps(ARGS), "call_id": "a"},
                                  {"type": "function_call", "name": "next", "arguments": "{}", "call_id": "b"},
                                  {"type": "function_call_output", "call_id": "b", "output": ""},
                                  {"type": "function_call_output", "call_id": "a", "output": c["content"]}, q]}),
        ("messages", {"messages": [u, {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "a", "name": "weather", "input": ARGS},
            {"type": "tool_use", "id": "b", "name": "next", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b", "content": "", "is_error": True},
                {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": c["content"]}]},
                {"type": "text", "text": q["content"]}]}]})]


def test_history():
    # SHA-256 of the maker's chat_template.jinja output, add_generation_prompt=True.
    golden = "ad49c485f81d423d93c9a132c08bbe851c69f8ce01fee1df96bf1fd46c7774dc"
    with server(*([[EOS]] * 10)) as s:
        for stream in (False, True):
            for route, payload in inputs():
                s.request("/v1/" + route, dict(payload, stream=stream))
                prompt = s.prompts()[-1]
                assert hashlib.sha256(prompt.encode()).hexdigest() == golden, (route, prompt)
        s.request("/v1/chat/completions", {"messages": [HISTORY[0]]})
        assert s.prompts()[-1] == ("<role>SYSTEM</role>detailed thinking on<|role_end|>"
                                   "<role>HUMAN</role>look<|role_end|><role>ASSISTANT</role>\n<think>")


def test_parallel_calls_with_reasoning():
    # A replayed Responses turn can include opaque reasoning between calls.
    items = inputs()[2][1]["input"]
    items[4]["output"] = [{"type": "input_text", "text": "next result"}]
    items[5]["output"] = [{"type": "input_text", "text": "cloudy"}, {"type": "input_text", "text": " today"}]
    replay = [*items[:3], {"type": "reasoning", "summary": [], "encrypted_content": "opaque"}, *items[3:]]
    with server(*([[EOS]] * 4)) as s:
        for stream in (False, True):
            for history in (items, replay):
                s.request("/v1/responses", {"input": history, "stream": stream})
            plain, actual = s.prompts()[-2:]
            assert actual.index("cloudy today") < actual.index("next result"), actual
            assert actual == plain, actual


def test_developer_matches_system():
    with server(*([[EOS]] * 12)) as s:
        for stream in (False, True):
            for role in ("system", "developer"):
                messages = [{"role": role, "content": "Keep it short."}, HISTORY[0]]
                s.request("/v1/chat/completions", dict(messages=messages, tools=TOOLS, stream=stream))
                messages[0]["content"] = [{"type": "input_text", "text": "Keep it short."}]
                reply = s.request("/v1/responses", dict(input=messages, instructions="Use metric units.", stream=stream))
                saved = reply[-1]["response"] if stream else reply
                s.request("/v1/responses", dict(input="Once more.", previous_response_id=saved["id"], stream=stream))
            system, developer = s.prompts()[-6:-3], s.prompts()[-3:]
            assert all("<role>SYSTEM</role>Keep it short." in p for p in system)
            assert developer == system, developer


if __name__ == "__main__":
    test_history()
    test_parallel_calls_with_reasoning()
    test_developer_matches_system()
