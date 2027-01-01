"""Only the special closing token ends thinking. Quoted tags can be ordinary text."""
import json

from cpu_server import EOS, server
from test_chat_tool_tokens import ROUTE, THINK_END, TOOLS, weather
from test_message_calls import unpack
from test_truncated_utf8 import text


def test_thinking_tags():
    user = {"role": "user", "content": "Show the tags in the example."}
    routes = {"chat/completions": {"messages": [user]}, "responses": {"input": [user]},
              "messages": {"messages": [user]}}
    plan = "Explain </think> after checking the example."
    answer = "Use <think>例</think>."
    cases = [
        ([*b"check", THINK_END, *b"OK", EOS], {}, "check", "OK"),
        ([*"確認".encode(), THINK_END, *b"OK", EOS],
         {"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 2048}, "確認", "OK"),
        ([*plan.encode(), THINK_END, *answer.encode(), *b"STOPmore", EOS], {"stop": "STOP"}, plan, answer),
        ([*plan.encode(), THINK_END, EOS], {"max_tokens": len(plan)}, plan, ""),
        ([*answer.encode(), EOS], {"enable_thinking": False}, "", answer),
    ]
    with server(*(ids for ids, *_ in cases for _ in range(len(routes) * 2))) as srv:
        for _, options, reasoning, expected in cases:
            for route, body in routes.items():
                for stream in (False, True):
                    r = srv.request("/v1/" + route, dict(body, stream=stream, **options))
                    if route == "messages":
                        blocks, _ = unpack(r)
                        want = ([("thinking", reasoning)] if reasoning else []) + [("text", expected)]
                        assert [(b["type"], b[b["type"]]) for b in blocks] == want, (stream, blocks)
                        continue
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


def test_chat_history_thinking_names():
    user = {"role": "user", "content": "Forecast?"}
    reply = [*b"check", THINK_END, *weather("A"), EOS]
    with server(reply, *([[EOS]] * 9)) as srv:
        result = srv.request(ROUTE, dict(messages=[user], tools=TOOLS))
        answer = result["choices"][0]["message"]
        call, = answer["tool_calls"]
        tool = {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}
        thought = answer.pop("reasoning_content")
        for fields in (dict(reasoning_content=thought), dict(thinking=thought), dict(reasoning=thought),
                       dict(reasoning_content=None, thinking=thought),
                       # The same thought twice goes into the prompt once.
                       dict(reasoning=thought, content=f"<think>{thought}</think>"),
                       dict(thinking=thought, content=f"<think>{thought}</think>"),
                       dict(thinking=thought, content=f"\n <think>{thought}</think>"),
                       dict(reasoning_content=thought, thinking="other", reasoning="other"),
                       dict(reasoning_content="", thinking="other")):
            srv.request(ROUTE, dict(messages=[user, dict(answer, **fields), tool], tools=TOOLS))
        _, expected, *others, empty = srv.prompts()
        assert "<think>check</think>" in expected
        assert all(prompt == expected for prompt in others)
        assert empty == expected.replace("<think>check</think>", "<think></think>")


def test_thought_sent_twice_keeps_the_whole_answer():
    said = "Use </think> here, </think> too."
    with server(*([[EOS]] * 12)) as srv:
        for thought in ("check", ""):
            for blank in ("", "\n "):
                for name in ("thinking", "reasoning", None):
                    answer = {"role": "assistant", "content": f"{blank}<think>{thought}</think>\n{said}"}
                    if name:
                        answer[name] = "check"
                    srv.request(ROUTE, dict(messages=[{"role": "user", "content": "How?"}, answer,
                                                      {"role": "user", "content": "And now?"}]))
                    assert f"<think>{thought}</think>{said}<" in srv.prompts()[-1]


def test_replayed_answer_keeps_a_quoted_thought():
    user = {"role": "user", "content": "Show the tags."}
    follow = {"role": "user", "content": "Repeat the line."}
    said = "Use <think>example</think> in the file."
    for route in ("chat/completions", "messages", "responses"):
        path = "/v1/" + route
        key = "input" if route == "responses" else "messages"
        with server([THINK_END, *said.encode(), EOS], [EOS], [EOS]) as srv:
            reply = srv.request(path, {key: [user]})
            if route == "chat/completions":
                answer = reply["choices"][0]["message"]
            elif route == "messages":
                answer = {"role": "assistant", "content": reply["content"]}
            else:
                answer, = reply["output"]
            for keep in (True, False):
                srv.request(path, {key: [user, answer, follow], "chat_template_kwargs": {"preserve_thinking": keep}})
                assert "<think></think>" + said + "<|role_end|>" in srv.prompts()[-1], (route, keep)


def test_quoted_tag_in_a_saved_reply():
    """The next question must see the reply as it was, not as thinking."""
    said = [*b"Use ", THINK_END, *b" here, ", THINK_END, *b" too."]
    answer = "Use </think> here, </think> too."
    tools = [dict(TOOLS[0]["function"], type="function")]
    cases = [([*said, EOS], {"enable_thinking": False}, "<think></think>" + answer),
             ([*answer.encode(), EOS], {"enable_thinking": False}, "<think></think>" + answer),
             ([*b"check", THINK_END, *said, EOS], {}, "</think>" + answer)]
    wrong = []
    with server(*(ids for first, *_ in cases for _ in range(4) for ids in (first, [*b"ok", EOS]))) as srv:
        for _, options, expected in cases:
            for extra in ({}, {"tools": tools}):
                for stream in (False, True):
                    body = dict(options, stream=stream, **extra)
                    r = srv.request("/v1/responses", dict(body, input="Repeat it"))
                    saved = r[-1]["response"] if stream else r
                    srv.request("/v1/responses", dict(body, input="Again", previous_response_id=saved["id"]))
                    if expected + "<|role_end|>" not in srv.prompts()[-1]:
                        wrong.append((options, bool(extra), stream, srv.prompts()[-1][-160:]))
    assert not wrong, wrong


def test_stop_string_in_a_quoted_tag():
    call = weather("A#B")
    call[call.index(ord("#"))] = THINK_END
    user = {"role": "user", "content": "Forecast"}
    function = TOOLS[0]["function"]
    routes = {"chat/completions": {"messages": [user], "tools": TOOLS},
              "responses": {"input": [user], "tools": [dict(function, type="function")]},
              "messages": {"messages": [user], "tools": [{"name": "weather", "input_schema": function["parameters"]}]}}
    with server(*[[*call, EOS]] * 6) as srv:
        for route, body in routes.items():
            for stream in (False, True):
                r = srv.request("/v1/" + route, dict(body, stop=["</think>"], enable_thinking=False, stream=stream))
                assert '"weather"' not in json.dumps(r).replace(json.dumps(body["tools"]), ""), (route, stream)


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
    test_chat_history_thinking_names()
    test_thought_sent_twice_keeps_the_whole_answer()
    test_replayed_answer_keeps_a_quoted_thought()
    test_quoted_tag_in_a_saved_reply()
    test_stop_string_in_a_quoted_tag()
    test_tag_in_argument()
