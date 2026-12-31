"""Messages tool blocks, stop reasons and replay with results and text."""
import json
import hashlib
from cpu_server import EOS, server
from test_tool_schema import FN, USER, THINK_END, call

TOOLS = [{"name": FN["name"], "description": FN["description"], "input_schema": FN["parameters"]},
         {"type": "web_search_20250305", "name": "web_search"}]
ROUTE = "/v1/messages"


def unpack(r):
    if isinstance(r, dict):
        return r["content"], r
    assert [e["type"] for e in (r[0], r[-2], r[-1])] == ["message_start", "message_delta", "message_stop"]
    blocks = []
    active = False
    for e in r[1:-2]:
        if e["type"] == "content_block_start":
            assert not active and e["index"] == len(blocks)
            active = True
            blocks.append(e["content_block"])
            args = ""
        elif e["type"] == "content_block_delta":
            d = e["delta"]
            if d["type"] == "input_json_delta":
                args += d["partial_json"]
            else:
                k = blocks[-1]["type"]
                blocks[-1][k] += d[k]
        else:
            assert active and e["type"] == "content_block_stop"
            if args:
                blocks[-1]["input"] = json.loads(args)
            active = False
        assert e["index"] == len(blocks) - 1
    assert not active
    return blocks, r[-2]["delta"]


def test_message_calls():
    args = {"id": "123", "n": 3}
    reply = [*b"plan", THINK_END, *"一".encode(), *call(args), *b"ok", *call({}), EOS]
    pair = [*call(args), *call({}), EOS]
    with server(*([reply, [EOS], pair, pair, [*b"go!end", EOS], [*b"fine", EOS]] * 2)) as s:
        for stream in (False, True):
            body = dict(messages=[USER], tools=TOOLS, stream=stream, max_tokens=1024)
            blocks, end = unpack(s.request(ROUTE, body))
            assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use", "text", "tool_use"]
            assert end["stop_reason"] == "tool_use"
            assert [b["input"] for b in blocks[2::2]] == [args, {}]
            assert blocks[0]["thinking"] == "plan" and blocks[1]["text"] == "一"
            assert "web_search" not in s.prompts()[-1] and json.dumps(
                {"type": "function", "function": FN}, ensure_ascii=False) in s.prompts()[-1]
            results = [dict(type="tool_result", tool_use_id=blocks[4]["id"], content="", is_error=True),
                       dict(type="tool_result", tool_use_id=blocks[2]["id"], content=[dict(type="text", text="猫")]),
                       dict(type="text", text="next")]
            history = [USER, dict(role="assistant", content=blocks), dict(role="user", content=results)]
            s.request(ROUTE, dict(body, messages=history))
            assert "<tool_response>\n猫\n</tool_response>\n<tool_response>\n\n</tool_response>" in s.prompts()[-1]
            # The same turn and results rendered by the model template.
            assert hashlib.sha256(s.prompts()[-1].encode()).hexdigest() == "7aff62583124ef78cc62f11d523f02bf655716793304de8cf7a5de9871c1dd27"
            body["enable_thinking"] = False
            one, _ = unpack(s.request(ROUTE, dict(body, tool_choice=dict(
                type="tool", name="add", disable_parallel_tool_use=True))))
            assert len(one) == 1 and one[0]["type"] == "tool_use"
            cut, end = unpack(s.request(ROUTE, dict(body, max_tokens=4)))
            assert cut == [dict(type="text", text="<tool_call>add")] and end["stop_reason"] == "max_tokens"
            stop, end = unpack(s.request(ROUTE, dict(body, stop_sequences=["!end"], tool_choice={"type": "any"})))
            assert stop[0]["text"] == "go" and end["stop_reason"] == "stop_sequence"
            assert end["stop_sequence"] == "!end"
            s.request(ROUTE, dict(body, tool_choice={"type": "none"}))
            assert "<tools>" not in s.prompts()[-1]


def test_message_usage():
    plain = [*b"plan", THINK_END, *b"answer", EOS]
    tool = [*b"plan", THINK_END, *call({}), EOS]
    routes = (ROUTE, ROUTE + "/", "/anthropic" + ROUTE, "/anthropic" + ROUTE + "/")
    with server(*([plain, plain] * len(routes) + [tool, tool] * len(routes))) as s:
        for extra in ({}, {"tools": TOOLS}):
            body = dict(messages=[USER], system="Be brief", max_tokens=1024, **extra)
            for route in routes:
                answer = s.request(route, body)
                assert answer.get("type") == "message", route
                if route == ROUTE:
                    prompt, usage = s.prompts()[-1], answer["usage"]
                events = s.request(route, dict(body, stream=True))
                blocks, end = unpack(events)
                assert [b["type"] for b in blocks] == ["thinking", "tool_use" if extra else "text"]
                assert end["stop_reason"] == answer["stop_reason"]
                assert events[0]["message"]["usage"]["input_tokens"] == usage["input_tokens"] > 0
                assert events[-2]["usage"] == answer["usage"] == usage
                assert s.prompts()[-2:] == [prompt, prompt]


def test_count_tokens():
    reply = [THINK_END, *b"ok", EOS]
    plain = dict(model="test", messages=[USER])
    agent = dict(plain, system=[dict(type="text", text="Check the results", cache_control={"type": "ephemeral"})],
                 tools=TOOLS, thinking={"type": "enabled", "budget_tokens": 1024})
    with server(reply, reply) as s:
        for i, body in enumerate((plain, agent)):
            answer = s.request(ROUTE, dict(body, max_tokens=2048))
            for suffix in ("/count_tokens", "/count_tokens/"):
                for route in (ROUTE, "/anthropic" + ROUTE):
                    count = s.request(route + suffix, body)
                    assert count == {"input_tokens": answer["usage"]["input_tokens"]}, (route + suffix, count)
            assert len(s.prompts()) == i + 1  # Only the answer used the engine.


if __name__ == "__main__":
    test_message_calls()
    test_message_usage()
    test_count_tokens()
