"""Responses tools, event identity and replay from saved items."""
import json
import hashlib
from cpu_server import EOS, server
from test_tool_schema import FN, USER, THINK_END, call

TOOLS = [{"type": "function", **FN}, {"type": "web_search"}]
ROUTE = "/v1/responses"


def test_response_calls():
    args = {"id": "123", "n": 3}
    reply = [*call(args), THINK_END, *"一".encode(), *call(args), *b"ok", *call({}), EOS]
    single = [THINK_END, *call(args), *call({}), EOS]
    with server(*([reply, [EOS], [EOS], single, single, [*b"yes", EOS]] * 2)) as s:
        for stream in (False, True):
            body = dict(input=[USER], tools=TOOLS, stream=stream, max_output_tokens=1024)
            r = s.request(ROUTE, body)
            result = r[-1]["response"] if stream else r
            out = result["output"]
            assert [it["type"] for it in out] == ["message", "function_call"] * 2
            assert [m["content"][0]["text"] for m in out[::2]] == ["一", "ok"]
            assert [json.loads(c["arguments"]) for c in out[1::2]] == [args, {}]
            assert len({c["call_id"] for c in out[1::2]}) == 2
            assert result == s.request(ROUTE + "/" + result["id"])
            assert result["tools"] == TOOLS
            prompt = s.prompts()[-1]
            assert "web_search" not in prompt and json.dumps(
                {"type": "function", "function": FN}, ensure_ascii=False) in prompt
            if stream:
                assert [e["sequence_number"] for e in r] == list(range(len(r)))
                assert r[-1]["type"] == "response.completed"
                for i, item in enumerate(out):
                    events = [e for e in r if e.get("output_index") == i]
                    assert events[0]["item"]["id"] == item["id"]
                    assert events[-1]["item"] == item
                    assert all(e["item_id"] == item["id"] for e in events[1:-1])
                    if i % 2:
                        assert [e["type"] for e in events[1:-1]] == [
                            "response.function_call_arguments.delta", "response.function_call_arguments.done"]
                        assert events[1]["delta"] == events[2]["arguments"] == item["arguments"]
            results = [dict(type="function_call_output", call_id=c["call_id"], output=c["arguments"])
                       for c in reversed(out[1::2])]
            s.request(ROUTE, dict(body, input=results, previous_response_id=result["id"]))
            s.request(ROUTE, dict(body, input=[USER] + out + results))
            assert s.prompts()[-2] == s.prompts()[-1]
            # The template takes one assistant turn followed by both results.
            assert hashlib.sha256(s.prompts()[-1].encode()).hexdigest() == "6f40db21c24325fba173d20479756b2b1e2bde9259fbe6ed0b0f16e9a906aecf"
            one = s.request(ROUTE, dict(body, parallel_tool_calls=False, tool_choice={
                "type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "add"}]}))
            items = (one[-1]["response"] if stream else one)["output"]
            assert len(items) == 1 and items[0]["type"] == "function_call"
            cut = s.request(ROUTE, dict(body, max_output_tokens=4))
            if stream:
                assert cut[-1]["type"] == "response.incomplete"
                cut = cut[-1]["response"]
            assert cut["status"] == "incomplete" and [i["type"] for i in cut["output"]] == ["message"]
            assert cut["output"][0]["content"][0]["text"].startswith("<tool_call>")
            s.request(ROUTE, dict(body, tool_choice="none", enable_thinking=False))
            assert "<tools>" not in s.prompts()[-1]


def test_add_string_labels():
    params = {"type": "object", "properties": {"record": {"type": "integer"}},
              "additionalProperties": {"type": "string"}}
    tool = {"type": "function", "name": "add", "parameters": params}
    args = {"record": 7, "code": "123", "ready": "false", "note": "null", "bins": "[1,2]"}
    reply = [THINK_END, *call(args), EOS]
    with server(reply, [EOS], reply, [EOS]) as s:
        for stream in (False, True):
            body = dict(input="Add labels to record 7.", tools=[tool], stream=stream)
            r = s.request(ROUTE, body)
            result = r[-1]["response"] if stream else r
            item, = result["output"]
            assert json.loads(item["arguments"]) == args
            output = dict(type="function_call_output", call_id=item["call_id"], output="OK")
            s.request(ROUTE, dict(body, input=[output], previous_response_id=result["id"]))
            # An array would be written back with a space after the comma.
            assert "<arg_value>[1,2]</arg_value>" in s.prompts()[-1]


if __name__ == "__main__":
    test_response_calls()
    test_add_string_labels()
