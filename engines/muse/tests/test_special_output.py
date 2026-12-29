"""A padding ID is invisible. The same spelling in plain text is visible."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL

PAD = 1006
NAME = b"<|finetune_right_pad|>"


class WithPadding(RecordingByteTokenizer):
    pad_token_id = PAD

    def decode(self, ids, skip_special_tokens=False):
        raw = b"".join(NAME if i == PAD else bytes([i]) for i in ids
                       if not skip_special_tokens or i not in (*SPECIAL.values(), PAD))
        return raw.decode("utf-8", errors="replace")


class TestSpecialOutput(AgentApiTestCase):
    def test_generated_text(self):
        self.front.muse_state.tokenizer = WithPadding()
        emoji = "🙂".encode()
        answer = [*b"Use ", PAD, *NAME, *b" ", *emoji[:2], PAD, *emoji[2:], PAD]
        for chat, padding in ((False, 0), (True, 0), (True, 13)):
            route = "/v1/chat/completions" if chat else "/v1/completions"
            body = {"messages": [{"role": "user", "content": "Show the marker"}]} if chat else {"prompt": "Show"}
            # Padding must not count toward the parser's fallback to plain text.
            header = [PAD] * padding + [*b" to=user", SPECIAL["<|message|>"]] if chat else []
            self.TOKENS = [*header, *answer, SPECIAL["<|eot|>"]]
            for stream in (False, True):
                with self.subTest(chat=chat, padding=padding, stream=stream):
                    status, raw = self.request("POST", route, dict(body, stream=stream))
                    self.assertEqual(status, 200, raw)
                    events = [e for _, e in self.sse_events(raw)] if stream else [json.loads(raw)]
                    choices = [e["choices"][0] for e in events if e.get("choices")]
                    if chat:
                        text = "".join(c["delta" if stream else "message"].get("content", "") for c in choices)
                    else:
                        text = "".join(c["text"] for c in choices)
                    self.assertEqual(text, "Use <|finetune_right_pad|> 🙂")


if __name__ == "__main__":
    unittest.main()
