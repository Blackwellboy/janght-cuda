"""Each Responses stream numbers its events from zero, including the last event."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, SPECIAL, chat_tokens


class TestResponseSequence(AgentApiTestCase):
    def stream(self, last, **options):
        body = dict(input="Check stock", stream=True, **options)
        code, raw = self.request("POST", "/v1/responses", body)
        self.assertEqual(code, 200)
        events = self.sse_events(raw)
        self.assertEqual(events[0][0], "response.created")
        self.assertEqual(events[-1][0], last)
        for n, (name, data) in enumerate(events):
            self.assertEqual(data["type"], name)
            self.assertEqual(data.get("sequence_number"), n, name)
            self.assertNotIn("sequence_number", data.get("response", {}))
        return events

    def test_plain(self):
        self.TOKENS = chat_tokens("Three left")
        events = self.stream("response.completed")
        self.assertIn("response.output_text.delta", [name for name, _ in events])
        reply = events[-1][1]["response"]
        code, saved = self.request("GET", "/v1/responses/" + reply["id"])
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(saved), reply)

    def test_cut(self):
        self.TOKENS = chat_tokens("Three left")[:4]
        self.stream("response.incomplete", max_output_tokens=4)

    def test_reasoning_and_tool(self):
        self.TOKENS = [*b" to=self", SPECIAL["<|message|>"], *b"check", SPECIAL["<|eom|>"],
                       SPECIAL["<|start|>"], *b"assistant to=user"]
        self.TOKENS += chat_tokens('Checking.<atem:function_calls><atem:invoke name="stock">'
                                   '<atem:parameter name="item">lamp</atem:parameter>'
                                   '</atem:invoke></atem:function_calls>')
        events = self.stream("response.completed", tools=[{"type": "function", "name": "stock"}])
        self.assertEqual([d["item"]["type"] for name, d in events if name == "response.output_item.done"],
                         ["reasoning", "message", "function_call"])
        self.assertIn("response.function_call_arguments.done", [name for name, _ in events])

    def test_messages_error_is_unchanged(self):
        self.BACKEND_ERROR = (503, "busy")
        body = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}
        code, raw = self.request("POST", "/v1/messages", body)
        self.assertEqual(code, 200)
        self.assertEqual(self.sse_events(raw)[-1][0], "error")
        self.assertNotIn("sequence_number", raw)

    def test_errors(self):
        for early in (True, False):
            with self.subTest(early=early):
                self.BACKEND_ERROR = (503, "busy") if early else None
                self.TOKENS = chat_tokens("Part")[:-1]
                self.FINISH = False
                events = self.stream("error")
                self.assertEqual(any(name == "response.output_text.delta" for name, _ in events), not early)


if __name__ == "__main__":
    unittest.main()
