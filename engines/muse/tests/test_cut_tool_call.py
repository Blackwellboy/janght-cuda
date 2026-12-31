"""A call that the token limit cuts off comes back as text, not as a call and not as nothing."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL, front

FULL = '<atem:invoke name="save"><atem:parameter name="text">one</atem:parameter></atem:invoke>'
CUT = '<atem:invoke name="save"><atem:parameter name="text">a long unfinished file'


class TestCutToolCall(AgentApiTestCase):
    def answer_text(self, value):
        """All answer text in a reply or its events."""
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
        return "".join(texts)

    def test_inline_tag_boundaries(self):
        opening = "<atem:function_calls>"
        tail = FULL + "</atem:function_calls>"
        ids = self.front.muse_state.special_ids

        class Pieces(RecordingByteTokenizer):
            def decode(self, ids, **kw):
                return "".join(pieces[i] for i in ids)

        for split in range(len(opening) + 1):
            with self.subTest(split=split):
                pieces = ["Before " + opening[:split], opening[split:] + tail + " after"]
                parser = front.MuseChannelParser(Pieces(), ids, {"save": {}})
                events = []
                for token in (ids["message"], 0, 1, ids["eot"]):
                    events.extend(parser.feed(token))
                self.assertEqual([kind for kind, _ in events], ["text", "tool_call", "text"])
                self.assertEqual(events[0][1], "Before ")
                self.assertEqual(events[1][1]["name"], "save")
                self.assertEqual(events[1][1]["arguments"], {"text": "one"})
                self.assertEqual(events[2][1], " after")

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
        # Calls can also come in separate messages to the same recipient.
        first = [*b" to=save", SPECIAL["<|message|>"], *(opened + FULL + "</atem:function_calls>").encode(),
                 SPECIAL["<|eom|>"], SPECIAL["<|start|>"], *b"assistant"]
        cases = [  # recipient, reply, has a finished call, text shown, previous message
            ("save", opened + CUT, False, CUT, []),
            ("save", opened + FULL + CUT, True, CUT, []),
            ("save", '{"text": "a long unf', False, '{"text": "a long unf', []),
            ("save", opened + FULL, True, "", []),
            ("user", opened + FULL + "</atem:function_calls>", True, "", []),
            ("user", opened + CUT, False, CUT, []),
            ("user", "Use <atem:example> or <atem:func", False, "Use <atem:example> or <atem:func", []),
            ("save", opened + CUT, True, CUT, first),
        ]
        for recipient, reply, has_call, shown, prefix in cases:
            self.TOKENS = prefix + [*f" to={recipient}".encode(), SPECIAL["<|message|>"], *reply.encode()]
            if reply.endswith("</atem:function_calls>"):
                self.TOKENS.append(SPECIAL["<|eot|>"])
            for route, request in routes.items():
                for stream in (False, True):
                    with self.subTest(reply=reply, to=recipient, route=route, stream=stream):
                        limit = "max_output_tokens" if route == "responses" else "max_tokens"
                        status, raw = self.request("POST", "/v1/" + route,
                                                   {**request, "stream": stream, limit: len(self.TOKENS)})
                        self.assertEqual(status, 200, raw)
                        got = [e for _, e in self.sse_events(raw)] if stream else json.loads(raw)
                        text = self.answer_text(got)
                        self.assertIn(shown, text)
                        if not shown:
                            self.assertNotIn("atem", text)
                        cut = self.TOKENS[-1] != SPECIAL["<|eot|>"]
                        if route == "chat/completions":
                            rows = [e["choices"][0]["delta"] for e in got] if stream else [got["choices"][0]["message"]]
                            args = [json.loads(c["function"]["arguments"]) for r in rows for c in r.get("tool_calls", [])]
                            reason = (got[-1] if stream else got)["choices"][0]["finish_reason"]
                            self.assertEqual(reason, "length" if cut else "tool_calls")
                        elif route == "responses":
                            response = got[-1]["response"] if stream else got
                            args = [json.loads(i["arguments"]) for i in response["output"] if i["type"] == "function_call"]
                            self.assertEqual(response["status"], "incomplete" if cut else "completed")
                            if cut:
                                self.assertEqual(response["incomplete_details"]["reason"], "max_output_tokens")
                            if stream:
                                self.assertEqual(got[-1]["type"], "response." + response["status"])
                        else:
                            if stream:
                                args = [json.loads(e["delta"]["partial_json"]) for e in got
                                        if "partial_json" in e.get("delta", {})]
                                reason = got[-2]["delta"]["stop_reason"]
                            else:
                                args = [b["input"] for b in got["content"] if b["type"] == "tool_use"]
                                reason = got["stop_reason"]
                            self.assertEqual(reason, "max_tokens" if cut else "tool_use")
                        self.assertEqual(args, [{"text": "one"}] if has_call else [])


if __name__ == "__main__":
    unittest.main()
