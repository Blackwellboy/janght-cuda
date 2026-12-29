"""Tool declarations and schema-aware arguments on the chat route."""
import hashlib
from itertools import product
import json
from cpu_server import EOS, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END, ROUTE

FN = {"name": "add", "description": "合計", "parameters": {
    "type": "object", "$defs": {"number": {"type": "integer"}},
    "properties": {"id": {"type": "string"}, "n": {"$ref": "#/$defs/number"},
                   "x": {"type": ["string", "null"]}, "a": {"anyOf": [{"type": "array"}]},
                   "enabled": {"enum": [True, False]}, "test": {"const": False},
                   "json": {"type": "object"}, "s": {"type": "string"}}}}
TOOLS = [{"type": "function", "function": FN}]
VALUES = {"id": "123", "n": 3, "x": "true", "a": [1, "猫"], "enabled": True,
          "test": False, "json": {"x": 5}, "s": 'a\n"β"', "raw": {"b": 1}}
USER = {"role": "user", "content": "count"}


def call(args=VALUES):
    raw = "add\n"
    for k, v in args.items():
        raw += f"<arg_key>{k}</arg_key>\n<arg_value>"
        raw += v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        raw += "</arg_value>\n"
    return [OPEN, *raw.encode(), CLOSE]


def test_tool_types():
    reply = [*b"plan", THINK_END, *b"ok", *call(), *call({"n": "oops"}), EOS]
    with server(*([reply] * 4)) as s:
        for stream in (False, True):
            for parallel in (True, False):
                body = dict(max_tokens=1024, messages=[USER], tools=TOOLS, stream=stream, parallel_tool_calls=parallel)
                r = s.request(ROUTE, body)
                items = ([e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]])
                calls = [tc for m in items for tc in m.get("tool_calls", [])]
                assert "".join(m.get("content", "") for m in items) == "ok"
                assert [json.loads(c["function"]["arguments"]) for c in calls] == (
                    [VALUES, {"n": "oops"}] if parallel else [VALUES]), calls
                # Maker's chat template, with the declarations above.
                assert hashlib.sha256(s.prompts()[-1].encode()).hexdigest() == "a5ef65431d4b05b9cf7a2929caa448318ff2e2cde6d8a9d9f62856ee85f613b8"


def test_referenced_parameters():
    params = {"$ref": "#/$defs/Fields", "$defs": {
        "Fields": {"type": "object", "properties": {
            "id": {"type": "string"}, "n": {"$ref": "#/$defs/Count"}},
            "additionalProperties": {"type": "string"}},
        "Count": {"type": "integer"}}}
    tool = {"type": "function", "function": dict(FN, parameters=params)}
    args = {"id": "123", "n": 3, "label": "true", "bins": "[1,2]"}
    reply = [*b"plan", THINK_END, *call(args), EOS]
    # Adding a local field must keep the shared ID as text and the count numeric.
    extended = dict(params, properties={"label": {"type": "string"}})
    with server(*([reply, [EOS]] * 4)) as s:
        for stream, schema in product((False, True), (params, extended)):
            tool["function"]["parameters"] = schema
            body = dict(messages=[USER], tools=[tool], stream=stream, max_tokens=512)
            r = s.request(ROUTE, body)
            parts = [e["choices"][0]["delta"] for e in r] if stream else [r["choices"][0]["message"]]
            tc, = [c for part in parts for c in part.get("tool_calls", [])]
            assert json.loads(tc["function"]["arguments"]) == args, tc
            result = dict(role="tool", tool_call_id=tc["id"], content="ok")
            history = [USER, dict(role="assistant", tool_calls=[tc]), result]
            s.request(ROUTE, dict(body, messages=history, stream=False))
            assert "<arg_value>[1,2]</arg_value>" in s.prompts()[-1]

    # A pattern next to the reference may cover the key, so its type isn't known.
    tool["function"]["parameters"] = dict(params, patternProperties={"^x": {"type": "integer"}})
    args = {"x1": 3}
    with server([*b"plan", THINK_END, *call(args), EOS]) as s:
        r = s.request(ROUTE, dict(messages=[USER], tools=[tool], max_tokens=512))
        tc, = r["choices"][0]["message"]["tool_calls"]
        assert json.loads(tc["function"]["arguments"]) == args, tc


if __name__ == "__main__":
    test_tool_types()
    test_referenced_parameters()
