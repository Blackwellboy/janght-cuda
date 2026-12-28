"""CPU only. A /v1/responses stream cut off by the length limit must not end with response.completed."""
import http.client
import json
import os
import sys
import threading
import types
import unittest

SPECIAL = {"<|begin_of_text|>": 1000, "<|end_of_text|>": 1001, "<|start|>": 1002, "<|message|>": 1003,
           "<|eom|>": 1004, "<|eot|>": 1005}


class ByteTokenizer:
    bos_token_id, eos_token_id, unk_token_id = 1000, 1001, None

    @classmethod
    def from_pretrained(cls, _dir):
        return cls()

    def convert_tokens_to_ids(self, text):
        return SPECIAL.get(text)

    def apply_chat_template(self, messages, **_kw):
        return json.dumps(messages)

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


sys.modules.setdefault("transformers", types.SimpleNamespace(AutoTokenizer=ByteTokenizer))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import muse_http_server as front  # noqa: E402


class LengthEvent(unittest.TestCase):
    def test_last_event_matches_the_status(self):
        state = front.MuseFrontendState("m", "m", "127.0.0.1", 1, "", "medium", 0.0)
        reply = [SPECIAL["<|start|>"], *b"assistant to=user", SPECIAL["<|message|>"], *b"hello"]
        full = {}

        def stream_tokens(_payload, check_reader=None):
            yield from (("token", t) for t in reply)
            yield "stats", {"completion_tokens": len(reply), **full}

        state.backend.stream_tokens = stream_tokens
        srv = front.ThreadingHTTPServer(("127.0.0.1", 0), front.MuseHTTPHandler)
        srv.muse_state = state
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        for limit, context_full, want in ((len(reply), False, "incomplete"), (500, True, "incomplete"),
                                          (500, False, "completed")):
            with self.subTest(limit=limit, context_full=context_full):
                full["context_full"] = context_full
                conn = http.client.HTTPConnection(*srv.server_address, timeout=10)
                conn.request("POST", "/v1/responses",
                             json.dumps({"input": "hi", "stream": True, "max_output_tokens": limit}))
                text = conn.getresponse().read().decode()
                conn.close()
                blocks = [b for b in text.split("\n\n") if b.startswith("event: response.")]
                name, data = blocks[-1].split("\n", 1)
                last = json.loads(data[len("data: "):])
                self.assertEqual(last["response"]["status"], want)
                self.assertEqual((name, last["type"]), (f"event: response.{want}", f"response.{want}"))
                self.assertEqual("response.completed" in text, want == "completed")
        srv.shutdown()


if __name__ == "__main__":
    unittest.main()
