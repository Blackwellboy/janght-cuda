"""CPU-only: fake byte tokenizer + fake muse_server around the real front end."""
import http.client, json, os, sys, threading, types, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPECIAL = {"<|begin_of_text|>": 1000, "<|end_of_text|>": 1001, "<|start|>": 1002,
           "<|message|>": 1003, "<|eom|>": 1004, "<|eot|>": 1005}


class ByteTokenizer:
    bos_token_id, eos_token_id, unk_token_id = 1000, 1001, None

    @classmethod
    def from_pretrained(cls, _dir):
        return cls()

    def convert_tokens_to_ids(self, text):
        return SPECIAL.get(text)

    def apply_chat_template(self, messages, **_kw):
        return "hi"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


sys.modules.setdefault("transformers", types.SimpleNamespace(AutoTokenizer=ByteTokenizer))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import muse_http_server as front  # noqa: E402


class FrontEndCase(unittest.TestCase):
    TOKENS = []
    CACHED = 1
    FINISH = True  # False: the backend process dies before the "done" line

    def setUp(self):
        case = self

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                case.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.end_headers()
                for i, t in enumerate(case.TOKENS):
                    event = {"t": t}
                    if i == 0 and case.payload.get("include_prefill"):
                        event["cached_tokens"] = case.CACHED
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                if case.FINISH:
                    self.wfile.write(b'data: {"done":true,"cached_tokens":%d}\n\ndata: [DONE]\n\n' % case.CACHED)

        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.front = ThreadingHTTPServer(("127.0.0.1", 0), front.MuseHTTPHandler)
        self.front.muse_state = front.MuseFrontendState(
            "", "muse", "127.0.0.1", self.backend.server_port, "", "medium", 0.0)
        front.MuseHTTPHandler.log_message = lambda *_a: None
        for s in (self.backend, self.front):
            s.daemon_threads = True
            threading.Thread(target=s.serve_forever, daemon=True).start()

    def tearDown(self):
        for s in (self.front, self.backend):
            s.shutdown()
            s.server_close()

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read().decode()
        finally:
            conn.close()

    @staticmethod
    def events(raw):
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


def chat_tokens(text):
    return [SPECIAL["<|message|>"], *text.encode(), SPECIAL["<|eot|>"]]


class StopStrings(FrontEndCase):
    """Every byte is its own token, so each stop string arrives split."""

    def stream(self, path, text, stop):
        if path == "/v1/completions":
            self.TOKENS, body = list(text.encode()), {"prompt": "hi"}
        else:
            self.TOKENS, body = chat_tokens(text), {"messages": [{"role": "user", "content": "hi"}]}
        body.update(stream=True, **({"stop_sequences": stop} if path == "/v1/messages" else {"stop": stop}))
        _, raw = self.post(path, body)
        out = ""
        for ev in self.events(raw):
            if path == "/v1/messages":
                out += ev.get("delta", {}).get("text", "")
            else:
                for c in ev["choices"]:
                    out += c.get("text") or c.get("delta", {}).get("content") or ""
        return out

    def test_split_stop_string_is_not_sent(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
            with self.subTest(path=path):
                self.assertEqual(self.stream(path, "Answer: 4\n\nUser: next", ["\n\nUser:"]), "Answer: 4")

    def test_cached_prompt_with_and_without_a_stop(self):
        self.TOKENS = chat_tokens("OKSTOPmore")
        messages = [{"role": "user", "content": "hi"}]
        total = len(self.front.muse_state.render_chat_prompt(messages))
        for chat, cached in ((True, 1), (False, 0), (False, 1), (False, total)):
            self.CACHED = cached
            for stream in (False, True):
                for stop in ("STOP", "absent"):
                    with self.subTest(chat=chat, cached=cached, stream=stream, stop=stop):
                        body = {"messages": messages, "stream": stream}
                        body["stop" if chat else "stop_sequences"] = [stop]
                        if chat and stream:
                            body["stream_options"] = {"include_usage": True}
                        code, raw = self.post("/v1/chat/completions" if chat else "/v1/messages", body)
                        self.assertEqual(code, 200)
                        events = self.events(raw) if stream else []
                        prompt = len(self.payload["prompt_tokens"])
                        count = 1 + len("OKSTOP") if stop == "STOP" else len(self.TOKENS)
                        if chat:
                            usage = (next(e["usage"] for e in events if "usage" in e)
                                     if stream else json.loads(raw)["usage"])
                            self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 1)
                            self.assertEqual(usage["total_tokens"], prompt + count)
                        elif stream:
                            start = next(e["message"]["usage"] for e in events if e["type"] == "message_start")
                            usage = next(e["usage"] for e in events if e["type"] == "message_delta")
                            self.assertEqual(start, {"input_tokens": prompt, "output_tokens": 0})
                            self.assertEqual(usage, {"input_tokens": prompt, "output_tokens": count})
                        else:
                            self.assertEqual(json.loads(raw)["usage"], {
                                "input_tokens": prompt - cached, "cache_read_input_tokens": cached, "output_tokens": count,
                            })

    def test_near_misses_and_the_end_of_the_text_are_kept(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
            for text in ("a\n\nUsed\n\nUs", "h\u00e9\n\n\n\nUser", "plain"):
                with self.subTest(path=path, text=text):
                    self.assertEqual(self.stream(path, text, ["\n\nUser:", "zz"]), text)
                    self.assertEqual(self.stream(path, text, []), text)


if __name__ == "__main__":
    unittest.main()
