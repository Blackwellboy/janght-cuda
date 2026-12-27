"""Only the special closing token ends thinking. Quoted tags can be ordinary text."""
import json

from cpu_server import EOS, server
from test_chat_tool_tokens import ROUTE, THINK_END, TOOLS, weather
from test_truncated_utf8 import text


def test_thinking_tags():
    user = {"role": "user", "content": "Show the tags in the example."}
    routes = {"chat/completions": {"messages": [user]}, "responses": {"input": [user]},
              "messages": {"messages": [user]}}
    plan = "Explain </think> after checking the example."
    answer = "Use <think>例</think>."
    cases = [
        ([*b"check", THINK_END, *b"OK", EOS], {}, "check", "OK"),
        ([*plan.encode(), THINK_END, *answer.encode(), *b"STOPmore", EOS], {"stop": "STOP"}, plan, answer),
        ([*plan.encode(), THINK_END, EOS], {"max_tokens": len(plan)}, plan, ""),
        ([*answer.encode(), EOS], {"enable_thinking": False}, "", answer),
    ]
    with server(*(ids for ids, *_ in cases for _ in range(len(routes) * 2))) as srv:
        for _, options, reasoning, expected in cases:
            for route, body in routes.items():
                for stream in (False, True):
                    r = srv.request("/v1/" + route, dict(body, stream=stream, **options))
                    if route == "messages" and not stream:
                        assert "".join(b.get("thinking", "") for b in r["content"]) == reasoning
                        actual = "".join(b.get("text", "") for b in r["content"])
                    else:
                        actual = text(route, r)
                    assert actual == expected, (route, stream, actual)
                    if route == "chat/completions":
                        messages = ([e["choices"][0]["delta"] for e in r] if stream
                                    else [r["choices"][0]["message"]])
                        assert "".join(m.get("reasoning_content", "") for m in messages) == reasoning
                    if route == "responses":
                        final = r[-1]["response"] if stream else r
                        assert text(route, final) == expected
                        assert text(route, srv.request("/v1/responses/" + final["id"])) == expected


def test_closing_token_in_the_answer():
    """After thinking, or without it, the closing token is a tag the model quotes."""
    user = {"role": "user", "content": "Repeat: Use </think> here."}
    routes = {"chat/completions": {"messages": [user]}, "responses": {"input": [user]},
              "messages": {"messages": [user]}}
    function = TOOLS[0]["function"]
    tools = {"chat/completions": TOOLS, "responses": [dict(function, type="function")],
             "messages": [{"name": "weather", "input_schema": function["parameters"]}]}
    said = [*b"Use ", THINK_END, *b" here, ", THINK_END, *b" too."]
    answer = "Use </think> here, </think> too."
    cases = [([*said, EOS], {"enable_thinking": False}, answer),
             ([*b"check", THINK_END, *said, EOS], {}, answer),
             ([*said, EOS], {"enable_thinking": False, "stop": "k> h"}, "Use </thin")]
    lost = []
    with server(*(ids for ids, *_ in cases for _ in range(len(routes) * 4))) as srv:
        for _, options, expected in cases:
            for route, body in routes.items():
                for extra in ({}, {"tools": tools[route]}):
                    for stream in (False, True):
                        r = srv.request("/v1/" + route, {**body, **options, **extra, "stream": stream})
                        if route == "messages":
                            blocks = ([e["delta"] for e in r if e["type"] == "content_block_delta"] if stream
                                      else r["content"])
                            actual = "".join(b.get("text", "") for b in blocks)
                        elif route == "responses" and not stream:
                            actual = "".join(p["text"] for item in r["output"] if item["type"] == "message"
                                             for p in item["content"])
                        else:
                            actual = text(route, r)
                        if actual != expected:
                            lost.append((route, bool(extra), stream, options, actual))
    assert not lost, lost


def test_closing_token_in_argument():
    call = weather("A#B")
    at = call.index(ord("#"))
    call[at] = THINK_END
    with server([*call, EOS], [*call, EOS]) as srv:
        for stream in (False, True):
            r = srv.request(ROUTE, dict(messages=[dict(role="user", content="Forecast")], tools=TOOLS,
                                        enable_thinking=False, stream=stream))
            messages = ([e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]])
            calls = [tc for m in messages for tc in m.get("tool_calls", [])]
            assert [json.loads(tc["function"]["arguments"]) for tc in calls] == [{"city": "A</think>B"}]


def test_tag_in_argument():
    city = "London <think>UK</think>"
    reply = [*b"check", THINK_END, *weather(city), EOS]
    with server(reply, reply) as srv:
        for stream in (False, True):
            r = srv.request(ROUTE, dict(messages=[dict(role="user", content="Forecast")],
                                        tools=TOOLS, stream=stream))
            messages = ([e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]])
            calls = [tc for m in messages for tc in m.get("tool_calls", [])]
            assert [json.loads(tc["function"]["arguments"]) for tc in calls] == [{"city": city}]


if __name__ == "__main__":
    test_thinking_tags()
    test_closing_token_in_the_answer()
    test_closing_token_in_argument()
    test_tag_in_argument()
