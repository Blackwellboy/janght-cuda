"""Chat and Responses restrict both the prompt and the calls in the answer."""
from cpu_server import EOS, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END, weather
from test_truncated_utf8 import text


def test_allowed_tools():
    user = [{"role": "user", "content": "Check the forecast."}]
    functions = [{"name": "clock"}, {"name": "weather", "parameters": {"type": "object"}}, {"name": "ping"}]
    hosted = {"type": "web_search"}
    reply = [THINK_END, *b"Checking.", OPEN, *b"clock\n", CLOSE, *weather("Oslo"),
             OPEN, *b'{"name":"ping","arguments":{}}', CLOSE, EOS]
    for route in ("chat/completions", "responses"):
        chat = route == "chat/completions"

        def function(fn):
            return dict(type="function", function=fn) if chat else dict(type="function", **fn)

        def choice(names, mode="auto"):
            subset = dict(mode=mode, tools=[function({"name": n}) for n in names] + [hosted])
            return dict(type="allowed_tools", **({"allowed_tools": subset} if chat else subset))

        body = dict(messages=user) if chat else dict(input=user)
        body["tools"] = [function(f) for f in functions] + [hosted]
        cases = [(choice(["weather", "ping", "absent"]), ["weather", "ping"]),
                 (choice(["weather"], "required"), ["weather"]),
                 (choice(["absent"], "required"), []), (choice([]), []),
                 ({"type": "future"}, ["clock", "weather", "ping"])]
        alone = [THINK_END, OPEN, *b"clock\n", CLOSE, EOS]
        with server(*(([reply] * len(cases) + [alone]) * 2)) as srv:
            for stream in (False, True):
                for mode, expected in cases:
                    r = srv.request("/v1/" + route, dict(body, tool_choice=mode, stream=stream))
                    if chat:
                        rows = [e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]]
                        names = [c["function"]["name"] for row in rows for c in row.get("tool_calls", [])]
                    else:
                        result = r[-1]["response"] if stream else r
                        names = [i["name"] for i in result["output"] if i["type"] == "function_call"]
                        if mode["type"] == "allowed_tools":
                            assert [f["name"] for f in result.get("tools", [])] == expected
                    assert names == expected, (route, stream, mode, names)
                    assert text(route, r).startswith("Checking.")
                    prompt = srv.prompts()[-1]
                    for n in ("clock", "weather", "ping"):
                        assert (f'"name": "{n}"' in prompt) == (n in expected), prompt
                r = srv.request("/v1/" + route, dict(body, tool_choice=choice(["weather"]), stream=stream))
                assert text(route, r) == "<tool_call>clock\n</tool_call>"


if __name__ == "__main__":
    test_allowed_tools()
