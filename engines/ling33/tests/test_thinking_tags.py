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
    test_tag_in_argument()
