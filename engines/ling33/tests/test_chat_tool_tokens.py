"""The tokenizer marks both tool delimiters special. Keep them for the parser."""
import json
from cpu_server import EOS, SPECIAL, server

OPEN, CLOSE = SPECIAL["<tool_call>"], SPECIAL["</tool_call>"]
THINK_END = SPECIAL["</think>"]
ROUTE = "/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}]


def weather(city):
    return [OPEN, *f"weather\n<arg_key>city</arg_key>\n<arg_value>{city}</arg_value>\n".encode(), CLOSE]


def test_tools():
    first, second = weather("東京"), weather("Oslo")
    unfinished = "<tool_call>" + bytes(first[1:-1]).decode()
    cases = [
        ([*b"Fine", EOS], False, {}, "Fine", [], "stop"),
        ([*b"Sure", *first, EOS], False, {}, "Sure", ["東京"], "tool_calls"),
        ([*b"plan", THINK_END, *first, *second, EOS], True, {}, "", ["東京", "Oslo"], "tool_calls"),
        ([*first, THINK_END, *b"Done", EOS], True, {}, "Done", [], "stop"),
        ([*first, EOS], False, {"max_tokens": len(first) - 1}, unfinished, [], "length"),
        ([*first, *second, EOS], False, {"max_tokens": len(first) + 20}, "<tool_call>weather\n<arg_key>ci", ["東京"], "length"),
        ([*first, EOS], False, {"max_tokens": len(first) + 1}, "", ["東京"], "tool_calls"),
        ([*b"Fine", EOS], False, {"tool_choice": "none"}, "Fine", [], "stop"),
        ([*b"Fine", EOS], False, {"tools": []}, "Fine", [], "stop"),
    ]
    with server(*(row[0] for row in cases for _ in range(2))) as srv:
        for _, thinking, options, expected, cities, reason in cases:
            for stream in (False, True):
                body = dict(messages=[{"role": "user", "content": "Forecast"}],
                            enable_thinking=thinking, tools=TOOLS, stream=stream)
                result = srv.request(ROUTE, {**body, **options})
                if stream:
                    choices = [e["choices"][0] for e in result]
                    assert choices[0]["delta"].get("role") == "assistant"
                    text = "".join(c["delta"].get("content", "") for c in choices)
                    calls = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
                    assert [tc["index"] for tc in calls] == list(range(len(calls)))
                    assert all(c["finish_reason"] is None for c in choices[:-1])
                    final = choices[-1]
                else:
                    final = result["choices"][0]
                    text = final["message"]["content"]
                    calls = final["message"].get("tool_calls", [])
                assert text == expected, text
                assert final["finish_reason"] == reason
                assert len({tc["id"] for tc in calls}) == len(cities)
                assert all(tc["type"] == "function" and tc["function"]["name"] == "weather" for tc in calls)
                assert [json.loads(tc["function"]["arguments"]) for tc in calls] == [{"city": c} for c in cities]


if __name__ == "__main__":
    test_tools()
