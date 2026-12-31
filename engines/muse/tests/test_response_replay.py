"""Replay Responses tool calls through the HTTP server and compare the actual prompts."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, chat_tokens


class TestResponseReplay(AgentApiTestCase):
    def test_unanswered_cut_call(self):
        user = {"role": "user", "content": "Check stock for the lamp and desk."}
        tool = {"type": "function", "name": "stock", "parameters": {
            "type": "object", "properties": {"item": {"type": "string"}}}}

        def ask(items, **options):
            body = dict(input=items, tools=[tool], **options)
            code, raw = self.request("POST", "/v1/responses", body)
            self.assertEqual(code, 200, raw)
            reply = self.sse_events(raw)[-1][1]["response"] if body.get("stream") else json.loads(raw)
            return reply, self.payload["prompt_tokens"]

        calls = "".join(f'<atem:invoke name="stock"><atem:parameter name="item">{item}'
                        '</atem:parameter></atem:invoke>' for item in ("lamp", "desk"))
        self.TOKENS = chat_tokens(f"<atem:function_calls>{calls}</atem:function_calls>")
        reply, _ = ask([user], stream=True)
        first, second = reply["output"]
        self.assertEqual([first["status"], second["status"]], ["completed", "completed"])
        result = {"type": "function_call_output", "call_id": first["call_id"], "output": "3"}
        error = {"type": "function_call_output", "call_id": second["call_id"], "output": "Lookup failed"}
        self.TOKENS = chat_tokens("OK")
        for stream in (False, True):
            _, clean = ask([user, first, result], stream=stream)
            self.assertEqual(RecordingByteTokenizer.last_messages[1]["tool_calls"][0]["id"], first["call_id"])
            for args in ('{"item":"de', second["arguments"]):
                with self.subTest(stream=stream, args=args):
                    cut = dict(second, status="incomplete", arguments=args)
                    _, replayed = ask([user, first, cut, result], stream=stream)
                    self.assertEqual(replayed, clean)

            # An error still answers the call, even when results arrive in reverse order.
            _, answered = ask([user, first, second, error, result], stream=stream)
            _, replayed = ask([user, first, dict(second, status="incomplete"), error, result], stream=stream)
            self.assertEqual(replayed, answered)

            # A completed call can get its result in a later request.
            saved, _ = ask([user, first, second, result], stream=stream)
            ask([error], previous_response_id=saved["id"])
            messages = RecordingByteTokenizer.last_messages
            self.assertEqual(messages[2]["tool_calls"][0]["id"], messages[-1]["tool_call_id"])


if __name__ == "__main__":
    unittest.main()
