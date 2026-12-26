"""An explicit tool opt-out must hold even if the model emits a call."""
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL


class TestToolChoice(AgentApiTestCase):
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
