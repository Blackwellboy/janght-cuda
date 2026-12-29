"""A quoted tag in one parameter must not cut off that parameter or the next."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL, front

OPEN = "<atem:function_calls>"
CLOSE = "</atem:function_calls>"
START = '<atem:invoke name="save"><atem:parameter name="text">'
END = '</atem:parameter><atem:parameter name="n">3</atem:parameter></atem:invoke>'
EMPTY = '<atem:invoke name="save"></atem:invoke>'
VALUE = "write </atem:invoke> here"
ARGS = {"text": VALUE, "n": 3}
SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}, "n": {"type": "integer"}}}


class TestArgumentTags(AgentApiTestCase):
    def test_all_splits(self):
        ids = self.front.muse_state.special_ids

        class Pieces(RecordingByteTokenizer):
            def decode(self, tokens, **kw):
                return "".join(pieces[i] for i in tokens)

        for recipient in ("save", "user"):
            for value in (VALUE, "example " + CLOSE + " and " + VALUE):
                block = OPEN + START + value + END + EMPTY + CLOSE
                for split in range(len(block) + 1):
                    pieces = [" to=" + recipient, block[:split], block[split:]]
                    parser = front.MuseChannelParser(Pieces(), ids, {"save": SCHEMA})
                    events = []
                    for token in (0, ids["message"], 1, 2, ids["eot"]):
                        events.extend(parser.feed(token))
                    self.assertEqual([kind for kind, _ in events], ["tool_call", "tool_call"], split)
                    self.assertEqual([call["arguments"] for _, call in events], [dict(ARGS, text=value), {}], split)

    def test_chat(self):
        req = dict(messages=[{"role": "user", "content": "Save this text"}],
                   tools=[{"type": "function", "function": {"name": "save", "parameters": SCHEMA}}])
        for recipient in ("save", "user"):
            for body, expected in [(START + VALUE + END, [ARGS]), (EMPTY, [{}]),
                                   (START + VALUE, []), (EMPTY + START + VALUE, [{}])]:
                block = OPEN + body + CLOSE
                self.TOKENS = [*f" to={recipient}".encode(), SPECIAL["<|message|>"], *block.encode(), SPECIAL["<|eot|>"]]
                for stream in (False, True):
                    status, raw = self.request("POST", "/v1/chat/completions", dict(req, stream=stream))
                    self.assertEqual(status, 200)
                    if stream:
                        parts = [e["choices"][0]["delta"] for _, e in self.sse_events(raw) if e.get("choices")]
                    else:
                        parts = [json.loads(raw)["choices"][0]["message"]]
                    args = [json.loads(c["function"]["arguments"]) for p in parts for c in p.get("tool_calls", [])]
                    self.assertEqual(args, expected)
                    text = "".join(p.get("content") or "" for p in parts)
                    if body.endswith(VALUE):
                        self.assertIn(START + VALUE, text)
                    else:
                        self.assertEqual(text, "")

    def test_other_routes(self):
        block = OPEN + START + VALUE + END + CLOSE
        self.TOKENS = [*b" to=save", SPECIAL["<|message|>"], *block.encode(), SPECIAL["<|eot|>"]]
        for stream in (False, True):
            req = dict(stream=stream, input="Save", tools=[dict(type="function", name="save", parameters=SCHEMA)])
            status, raw = self.request("POST", "/v1/responses", req)
            self.assertEqual(status, 200)
            if stream:
                args = "".join(e["delta"] for t, e in self.sse_events(raw) if t == "response.function_call_arguments.delta")
            else:
                args = json.loads(raw)["output"][0]["arguments"]
            self.assertEqual(json.loads(args), ARGS)

            req = dict(stream=stream, messages=[dict(role="user", content="Save")],
                       tools=[dict(name="save", input_schema=SCHEMA)])
            status, raw = self.request("POST", "/v1/messages", req)
            self.assertEqual(status, 200)
            if stream:
                args = "".join(e["delta"].get("partial_json", "") for t, e in self.sse_events(raw)
                               if t == "content_block_delta")
                self.assertEqual(json.loads(args), ARGS)
            else:
                self.assertEqual(json.loads(raw)["content"][0]["input"], ARGS)


if __name__ == "__main__":
    unittest.main()
