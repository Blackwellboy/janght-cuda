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
                for t in case.TOKENS:
                    self.wfile.write(b'data: {"t":%d}\n\n' % t)
                if case.FINISH:
                    self.wfile.write(b'data: {"done":true}\n\ndata: [DONE]\n\n')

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


CHAT = {"messages": [{"role": "user", "content": "hi"}]}
PATHS = {"/v1/chat/completions": CHAT, "/v1/messages": CHAT, "/v1/completions": {"prompt": "hi"}}


class BackendLost(FrontEndCase):
    TOKENS = [SPECIAL["<|message|>"], *b"half an ans"]

    def check_error(self):
        for path, body in PATHS.items():
            with self.subTest(path=path):
                self.assertEqual(self.post(path, body)[0], 502)
            with self.subTest(path=path, stream=True):
                last = self.events(self.post(path, {**body, "stream": True})[1])[-1]
                self.assertIn("error", last)

    def test_long_prompt(self):
        def refuse(payload, check_reader=None):
            yield "error", "Prompt has 4100 tokens, the maximum context length is 4096 (--max-ctx)"

        self.front.muse_state.backend.stream_tokens = refuse
        for path, body in PATHS.items():
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    code, raw = self.post(path, dict(body, stream=stream))
                    self.assertEqual(code, 200 if stream else 400)
                    error = (self.events(raw)[-1] if stream else json.loads(raw))["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertEqual(error["code"], "context_length_exceeded")

    def test_backend_dies_mid_answer(self):
        self.FINISH = False
        self.check_error()

    def test_backend_not_running(self):
        self.front.muse_state.backend.port = 1
        self.check_error()

    def test_finished_answer_is_not_an_error(self):
        for path, body in PATHS.items():
            with self.subTest(path=path):
                self.assertEqual(self.post(path, body)[0], 200)
                self.assertNotIn('"error"', self.post(path, {**body, "stream": True})[1])


if __name__ == "__main__":
    unittest.main()
