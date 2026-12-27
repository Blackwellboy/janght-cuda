"""A call that the token limit cuts off comes back as text, not as a call and not as nothing."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, SPECIAL

FULL = '<atem:invoke name="save"><atem:parameter name="text">one</atem:parameter></atem:invoke>'
CUT = '<atem:invoke name="save"><atem:parameter name="text">a long unfinished file'


class TestCutToolCall(AgentApiTestCase):
    def texts_and_calls(self, value):
        """All answer text in a reply or its events, and whether a tool call is in it."""
        texts = []

        def walk(v):
            if isinstance(v, dict):
                for key, item in v.items():
                    if key in ("content", "text") and isinstance(item, str):
                        texts.append(item)
                    walk(item)
            elif isinstance(v, list):
                for item in v:
                    walk(item)

        walk(value)
        raw = json.dumps(value)
        return "".join(texts), any(f'"type": "{t}"' in raw for t in ("function", "function_call", "tool_use"))

    def test_cut_call(self):
        messages = [{"role": "user", "content": "Write a file"}]
        schema = {"type": "object", "properties": {"text": {"type": "string"}}}
        fn = {"name": "save", "parameters": schema}
        routes = {
            "chat/completions": dict(messages=messages, tools=[{"type": "function", "function": fn}]),
            "responses": dict(input=messages, tools=[{"type": "function", **fn}]),
            "messages": dict(messages=messages, tools=[{"name": "save", "input_schema": schema}]),
        }
        opened = "<atem:function_calls>"
        cases = [  # recipient, reply, has a finished call, text shown
            ("save", opened + CUT, False, CUT),
            ("save", opened + FULL + CUT, True, CUT),
            ("save", '{"text": "a long unf', False, '{"text": "a long unf'),
            ("save", opened + FULL, True, ""),
        ]
        for recipient, reply, has_call, shown in cases:
            self.TOKENS = [*f" to={recipient}".encode(), SPECIAL["<|message|>"], *reply.encode()]
            for route, request in routes.items():
                for stream in (False, True):
                    with self.subTest(reply=reply, to=recipient, route=route, stream=stream):
                        limit = "max_output_tokens" if route == "responses" else "max_tokens"
                        status, raw = self.request("POST", "/v1/" + route,
                                                   {**request, "stream": stream, limit: len(self.TOKENS)})
                        self.assertEqual(status, 200, raw)
                        got = [e for _, e in self.sse_events(raw)] if stream else json.loads(raw)
                        text, call = self.texts_and_calls(got)
                        self.assertEqual(call, has_call, raw)
                        self.assertIn(shown, text)
                        if not shown:
                            self.assertNotIn("atem", text)
                        if not has_call:
                            self.assertRegex(raw, '"(length|incomplete|max_tokens)"')


if __name__ == "__main__":
    unittest.main()
