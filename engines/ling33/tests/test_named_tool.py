"""A named choice also applies to calls in the reply."""
from cpu_server import EOS, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END, weather
from test_call_stream import ROUTES
from test_message_calls import unpack
from test_truncated_utf8 import text


def names(route, reply, stream):
    if route == "messages":
        return [b["name"] for b in unpack(reply)[0] if b["type"] == "tool_use"]
    if route == "responses":
        result = reply[-1]["response"] if stream else reply
        return [i["name"] for i in result["output"] if i["type"] == "function_call"]
    rows = [e["choices"][0]["delta"] for e in reply] if stream else [reply["choices"][0]["message"]]
    return [c["function"]["name"] for row in rows for c in row.get("tool_calls", [])]


def test_named_tool():
    choice = {"chat/completions": {"type": "function", "function": {"name": "weather"}},
              "responses": {"type": "function", "name": "weather"},
              "messages": {"type": "tool", "name": "weather"}}
    other = {"chat/completions": {"type": "function", "function": {"name": "clock"}},
             "responses": {"type": "function", "name": "clock"},
             "messages": {"name": "clock", "input_schema": {"type": "object"}}}
    # Both the native form and the JSON fallback precede the selected call.
    reply = [THINK_END, OPEN, *b"clock\n", CLOSE, OPEN, *b'{"name":"clock","arguments":{}}', CLOSE,
             *weather("Oslo"), EOS]
    alone = [THINK_END, OPEN, *b"clock\n", CLOSE, EOS]
    with server(*([reply, reply, alone, reply] * 6)) as srv:
        for route, base in ROUTES.items():
            for stream in (False, True):
                body = dict(base, tools=[other[route], *base["tools"]], stream=stream)
                for parallel in (True, False):
                    request = dict(body, tool_choice=choice[route], parallel_tool_calls=parallel)
                    if route == "messages":
                        del request["parallel_tool_calls"]
                        request["tool_choice"] = dict(choice[route], disable_parallel_tool_use=not parallel)
                    got = srv.request("/v1/" + route, request)
                    assert "clock" not in srv.prompts()[-1]
                    assert names(route, got, stream) == ["weather"], (route, stream, parallel)
                got = srv.request("/v1/" + route, dict(body, tool_choice=choice[route]))
                assert names(route, got, stream) == []
                assert text(route, got) == "<tool_call>clock\n</tool_call>"
                got = srv.request("/v1/" + route, body)
                assert names(route, got, stream) == ["clock", "clock", "weather"]


if __name__ == "__main__":
    test_named_tool()
