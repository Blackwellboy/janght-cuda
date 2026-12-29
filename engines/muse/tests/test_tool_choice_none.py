"""An explicit tool choice must hold even if the model emits another call."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL


class TestToolChoice(AgentApiTestCase):
    def test_json_tool_choice_reaches_token_server(self):
        fmt = {"type": "json_object"}
        fn = {"name": "lookup", "parameters": {"type": "object"}}
        chat = dict(messages=[{"role": "user", "content": "Look it up"}], response_format=fmt,
                    tools=[{"type": "function", "function": fn}])
        responses = dict(input="Look it up", text={"format": fmt}, tools=[{"type": "function", **fn}])
        self.TOKENS = [SPECIAL["<|message|>"], *b'{"v":1}', SPECIAL["<|eot|>"]]
        for route, request in [("chat/completions", chat), ("responses", responses)]:
            for stream in (False, True):
                for mode in ("none", "auto"):
                    with self.subTest(route=route, stream=stream, mode=mode):
                        status, raw = self.request("POST", "/v1/" + route,
                                                   dict(request, tool_choice=mode, stream=stream))
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(self.payload.get("allow_tool_calls", False), mode == "auto")

    @staticmethod
    def names(raw, stream):
        found = set()

        def collect(obj):
            if "name" in obj:
                found.add(obj["name"])
            return obj

        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")] if stream else [raw]
        for line in lines:
            if line != "[DONE]":
                json.loads(line, object_hook=collect)
        return found

    def test_allowed_tools(self):
        hosted = {"type": "web_search"}
        messages = [{"role": "user", "content": "Read the note"}]
        calls = (b'<atem:function_calls><atem:invoke name="list"></atem:invoke>'
                 b'<atem:invoke name="read"><atem:parameter name="key">note</atem:parameter></atem:invoke>'
                 b'<atem:invoke name="ping"></atem:invoke></atem:function_calls>')
        for route in ("chat/completions", "responses"):
            chat = route == "chat/completions"

            def function(name, **kw):
                fn = dict(name=name, **kw)
                return dict(type="function", function=fn) if chat else dict(type="function", **fn)

            def choice(names, mode="auto"):
                subset = dict(mode=mode, tools=[function(n) for n in names] + [hosted])
                return dict(type="allowed_tools", **({"allowed_tools": subset} if chat else subset))

            body = dict(messages=messages) if chat else dict(input=messages)
            body["tools"] = [function("list"), function("read", parameters={"type": "object"}), function("ping"), hosted]
            cases = [(choice(["ping", "read"]), {"read", "ping"}), (choice(["read"], "required"), {"read"}),
                     (choice(["missing"], "required"), set()), (choice([]), set()),
                     ({"type": "future"}, {"list", "read", "ping"})]
            for stream in (False, True):
                for mode, expected in cases:
                    with self.subTest(route=route, stream=stream, mode=mode):
                        self.TOKENS = [SPECIAL["<|message|>"], *calls, SPECIAL["<|eot|>"]]
                        request = dict(body, tool_choice=mode, stream=stream)
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(self.names(raw, stream), expected)
                        offered = RecordingByteTokenizer.last_kwargs.get("tools", [])
                        self.assertEqual({t["function"]["name"] for t in offered if "function" in t}, expected)
                        if mode["type"] == "allowed_tools":
                            self.assertEqual(len(offered), len(expected))
                            self.assertIn("list", raw)  # The unwanted invocation survives as text.
                            self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"note"}', SPECIAL["<|eot|>"]]
                            status, raw = self.request("POST", "/v1/" + route, request)
                            self.assertEqual(status, 200, raw)
                            self.assertEqual(self.names(raw, stream), set())
                            self.assertIn("note", raw)

    def test_parallel_calls_off(self):
        messages = [{"role": "user", "content": "Read the note and check its date."}]
        schema = {"type": "object", "properties": {"key": {"type": "string"}}}
        functions = [dict(name=n, parameters=schema) for n in ("read", "date")]
        chat = dict(messages=messages, tools=[dict(type="function", function=f) for f in functions])
        responses = dict(input=messages, tools=[dict(type="function", **f) for f in functions])
        anthropic = dict(messages=messages, tools=[dict(name=f["name"], input_schema=schema) for f in functions])
        # Two calls in one block, then the same function again in a new message.
        calls = (b'<atem:function_calls><atem:invoke name="read"><atem:parameter name="key">note</atem:parameter>'
                 b'</atem:invoke><atem:invoke name="date"></atem:invoke></atem:function_calls>')
        msg, end, start, done = [SPECIAL[f"<|{k}|>"] for k in ("message", "eom", "start", "eot")]
        self.TOKENS = [msg, *calls, end, start, *b"assistant to=read", msg, *b'{"key":"again"}', done]
        for route, body in [("chat/completions", chat), ("responses", responses), ("messages", anthropic)]:
            for stream in (False, True):
                for parallel in (False, True, None):
                    with self.subTest(route=route, stream=stream, parallel=parallel):
                        request = dict(body, stream=stream)
                        if route == "messages":
                            disable = None if parallel is None else not parallel
                            request["tool_choice"] = dict(type="auto", disable_parallel_tool_use=disable)
                        else:
                            request["parallel_tool_calls"] = parallel
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200, raw)
                        expected = {"read"} if parallel is False else {"read", "date"}
                        self.assertEqual(self.names(raw, stream), expected)
                        self.assertIn("note", raw)
                        self.assertEqual("again" in raw, parallel is not False)
                        if route == "responses":
                            reply = self.sse_events(raw)[-1][1]["response"] if stream else json.loads(raw)
                            status, saved = self.request("GET", "/v1/responses/" + reply["id"])
                            self.assertEqual(status, 200)
                            self.assertEqual(self.names(saved, False), expected)

    def test_named_tool(self):
        messages = [{"role": "user", "content": "Read the note"}]
        schema = {"type": "object", "properties": {"key": {"type": "string"}}}
        functions = [{"name": name, "parameters": schema} for name in ("list", "read")]
        chat = dict(messages=messages, tools=[dict(type="function", function=f) for f in functions])
        responses = dict(input=messages, tools=[dict(type="function", **f) for f in functions])
        anthropic = dict(messages=messages, tools=[dict(name=f["name"], input_schema=schema) for f in functions])
        calls = (b'<atem:function_calls><atem:invoke name="list"></atem:invoke>'
                 b'<atem:invoke name="read"><atem:parameter name="key">note</atem:parameter>'
                 b'</atem:invoke></atem:function_calls>')
        for route, body, choice in [
            ("chat/completions", chat, {"type": "function", "function": {"name": "read"}}),
            ("responses", responses, {"type": "function", "name": "read"}),
            ("messages", anthropic, {"type": "tool", "name": "read"}),
        ]:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.TOKENS = [SPECIAL["<|message|>"], *calls, SPECIAL["<|eot|>"]]
                    request = dict(body, tool_choice=choice, stream=stream)
                    status, raw = self.request("POST", "/v1/" + route, request)
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), {"read"})
                    offered = RecordingByteTokenizer.last_kwargs["tools"]
                    self.assertEqual([t["function"]["name"] for t in offered], ["read"])

                    # The model can also send JSON directly to a recipient.
                    self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"note"}', SPECIAL["<|eot|>"]]
                    status, raw = self.request("POST", "/v1/" + route, request)
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), set())
                    status, raw = self.request("POST", "/v1/" + route, dict(body, stream=stream))
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), {"list"})
                    self.assertEqual(len(RecordingByteTokenizer.last_kwargs["tools"]), 2)

                    # JSON that mentions a call is still sent once, as text or as arguments.
                    if not stream:
                        self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"<atem:invoke"}', SPECIAL["<|eot|>"]]
                        for named in (True, False):
                            _, raw = self.request("POST", "/v1/" + route, request if named else body)
                            reply = json.loads(raw)
                            reply.pop("output_text", None)  # Responses repeats the whole text here
                            self.assertEqual(json.dumps(reply).count("<atem:invoke"), 1, raw)

                    # No matching tool still permits a text answer.
                    status, raw = self.request("POST", "/v1/" + route, dict(request, tools=body["tools"][:1]))
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), set())
                    self.assertFalse(RecordingByteTokenizer.last_kwargs.get("tools"))

    def test_none_and_auto(self):
        messages = [{"role": "user", "content": "Explain how lookup works."}]
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        fn = {"name": "lookup", "parameters": schema}
        chat = dict(messages=messages, tools=[{"type": "function", "function": fn}])
        responses = dict(input=messages, tools=[{"type": "function", **fn}])
        anthropic = dict(messages=messages, tools=[{"name": "lookup", "input_schema": schema}])
        call = (b'<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="x">'
                b'example</atem:parameter></atem:invoke></atem:function_calls>')
        self.TOKENS = [*b" to=lookup", SPECIAL["<|message|>"], *call, SPECIAL["<|eot|>"]]
        for route, request, field in [("chat/completions", chat, "tool_calls"),
                                      ("responses", responses, "function_call"),
                                      ("messages", anthropic, "tool_use")]:
            for stream in (False, True):
                for mode in ("none", "auto"):
                    with self.subTest(route=route, stream=stream, mode=mode):
                        choice = {"type": mode} if route == "messages" else mode
                        status, raw = self.request("POST", "/v1/" + route,
                                                   dict(request, tool_choice=choice, stream=stream))
                        self.assertEqual(status, 200, raw)
                        self.assertEqual('"' + field + '"' in raw, mode == "auto")
                        self.assertEqual(bool(RecordingByteTokenizer.last_kwargs.get("tools")), mode == "auto")
                        if mode == "none" and not stream:
                            self.assertIn("example", raw)


if __name__ == "__main__":
    unittest.main()
