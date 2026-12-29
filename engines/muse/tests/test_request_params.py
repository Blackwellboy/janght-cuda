"""CPU-only: fake byte tokenizer + fake muse_server around the real front end."""
import http.client, json, os, socket, sys, threading, types, unittest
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
    STATS = {}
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
                    done = json.dumps({"done": True, **case.STATS}).encode()
                    self.wfile.write(b"data: " + done + b"\n\ndata: [DONE]\n\n")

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

    def test_request_larger_than_32_mib_is_refused(self):
        with socket.create_connection(("127.0.0.1", self.front.server_port), 5) as c:
            c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 300000000\r\n\r\n" + b" " * 100000)
            self.assertIn(b" 413 ", c.recv(100))

    @staticmethod
    def events(raw):
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


CHAT = {"messages": [{"role": "user", "content": "hi"}]}
PATHS = {"/v1/chat/completions": CHAT, "/v1/messages": CHAT, "/v1/completions": {"prompt": "hi"}}


class RequestParams(FrontEndCase):
    TOKENS = [SPECIAL["<|message|>"], *b"ok", SPECIAL["<|eot|>"]]

    def test_null_means_default(self):
        for path, body in PATHS.items():
            for key in ("top_p", "top_k", "min_p", "temperature", "seed", "max_tokens", "stop", "tools", "stream"):
                with self.subTest(path=path, key=key):
                    self.assertEqual(self.post(path, {**body, key: None})[0], 200)
                    self.assertEqual(self.payload["top_p"], 0.95)

    def test_bad_values_get_an_answer(self):
        for path, body in PATHS.items():
            for key in ("max_tokens", "temperature", "top_k"):
                with self.subTest(path=path, key=key):
                    self.assertEqual(self.post(path, {**body, key: "lots"})[0], 400)
            with self.subTest(path=path, body="not an object"):
                self.assertEqual(self.post(path, [body])[0], 400)

    def test_wrong_requests_get_a_400(self):
        nan = float("nan")
        every = [(k, v) for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") for v in (1.5, True, -5, "many", [9])]
        every += [("temperature", v) for v in (-1, nan, float("inf"), True, [1])]
        every += [("top_p", 1.5), ("top_p", -0.1), ("top_p", nan), ("min_p", 2), ("top_k", 1.5), ("top_k", -2)]
        every += [("stop", [5]), ("stop", 5), ("stop", {}), ("stop_sequences", 5), ("stop_sequences", ["a", None]), ("stream", "false")]
        messages = [("messages", "hi"), ("messages", ["hi"]), ("messages", {"role": "user"}), ("tools", "get"), ("tools", ["get"]),
                    ("messages", [{"role": "user", "content": ["hi"]}])]
        for path, body in {**PATHS, "/v1/responses": {"input": "hi"}}.items():
            for key, value in every + (messages if path == "/v1/messages" else []):
                for stream in (False, True):
                    with self.subTest(path=path, stream=stream, key=key, value=value):
                        status, raw = self.post(path, {**body, "stream": stream, key: value})
                        self.assertEqual(status, 400, raw)
                        self.assertIn(key, json.loads(raw)["error"]["message"])

        for body in ({}, {"prompt": None}, {"prompt": {"text": "hi"}}, {"prompt": 5}):
            self.assertEqual(self.post("/v1/completions", body)[0], 400)

    def test_good_values_are_kept(self):
        for path, body in {**PATHS, "/v1/responses": {"input": "hi"}}.items():
            for key, value, used in (("max_tokens", 16.0, 16), ("max_tokens", "16", 16), ("temperature", 0, 0), ("temperature", 3, 3),
                                     ("top_p", 0, 0), ("top_p", 1, 1), ("top_k", -1, -1), ("top_k", 0, 0), ("seed", -1, -1)):
                with self.subTest(path=path, key=key, value=value):
                    self.assertEqual(self.post(path, {**body, key: value})[0], 200)
                    self.assertEqual(self.payload[key], used)
        # One stop string is one stop string, not a list of letters.
        self.TOKENS = [SPECIAL["<|message|>"], *b"one END two", SPECIAL["<|eot|>"]]
        for stops in ("END", ["END"]):
            status, raw = self.post("/v1/messages", {**CHAT, "stop_sequences": stops})
            self.assertEqual((status, json.loads(raw)["content"][0]["text"]), (200, "one "), raw)

    def test_one_choice_per_prompt(self):
        for path in ("/v1/chat/completions", "/v1/completions"):
            for stream in (False, True):
                body = dict(PATHS[path], stream=stream)
                for n in (2, 0, "1", True, 1.5):
                    with self.subTest(path=path, stream=stream, n=n):
                        status, raw = self.post(path, dict(body, n=n))
                        self.assertEqual(status, 400, raw)
                        self.assertEqual(json.loads(raw)["error"]["message"], "Only n=1 is supported")
                for opts in ({}, {"n": 1}, {"n": None}):
                    status, raw = self.post(path, {**body, **opts})
                    self.assertEqual(status, 200, raw)
                    frames = self.events(raw) if stream else [json.loads(raw)]
                    choice, = [c for f in frames for c in f["choices"] if c["finish_reason"]]
                    self.assertEqual(choice["index"], 0)

    def test_completions_prompt_forms(self):
        text = list(b"hi")
        for prompt, ids in (("hi", text), (["hi"], text), ([5, 6, 7], [5, 6, 7]), ([[5, 6, 7]], [5, 6, 7])):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.post("/v1/completions", {"prompt": prompt})[0], 200)
                self.assertEqual(self.payload["prompt_tokens"], ids)
        for prompt in (["hi", "ho"], [[5, 6], [7]], [5, "ho"], []):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.post("/v1/completions", {"prompt": prompt})[0], 400)

    def test_echo_with_generation(self):
        path = "/v1/completions"
        text = 'Say "END" '
        self.TOKENS = list("caféEND".encode())
        for prompt in (text, [text], list(text.encode())):
            for echo in (False, True):
                with self.subTest(prompt=prompt, echo=echo):
                    ask = dict(prompt=prompt, echo=echo, stop="END")
                    want = (text if echo else "") + "café"
                    status, raw = self.post(path, ask)
                    self.assertEqual(status, 200)
                    whole = json.loads(raw)
                    self.assertEqual(whole["usage"]["completion_tokens"], len(self.TOKENS))
                    status, raw = self.post(path, dict(ask, stream=True))
                    self.assertEqual(status, 200)
                    events = self.events(raw)
                    streamed = "".join(e["choices"][0]["text"] for e in events)
                    self.assertEqual((whole["choices"][0]["text"], streamed), (want, want))
                    self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
                    self.assertTrue(all(e["choices"][0]["index"] == 0 for e in events))

    def test_zero_text_limit(self):
        path = "/v1/completions"
        self.payload = None
        for prompt in ('Say "ok"', ['Say "ok"'], list(b'Say "ok"')):
            for opts in ({}, {"echo": None}, {"echo": False}, {"echo": True}):
                ask = dict(prompt=prompt, max_tokens=0, **opts)
                status, raw = self.post(path, ask)
                self.assertEqual(status, 200)
                whole = json.loads(raw)
                choice, = whole["choices"]
                self.assertEqual(choice["text"], 'Say "ok"' if opts.get("echo") else "")
                self.assertEqual(choice["finish_reason"], "length")
                usage = whole["usage"]
                self.assertEqual([usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")], [8, 0, 8])
                status, raw = self.post(path, dict(ask, stream=True))
                self.assertEqual(status, 200)
                self.assertTrue(raw.endswith("data: [DONE]\n\n"))
                events = self.events(raw)
                self.assertEqual("".join(e["choices"][0]["text"] for e in events), choice["text"])
                self.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")
                self.assertEqual(events[-1]["usage"], usage)
        self.assertEqual(self.post(path, {"prompt": "hi", "max_tokens": -1})[0], 400)
        self.assertEqual(self.post(path, {"prompt": [], "max_tokens": 0})[0], 400)
        self.assertIsNone(self.payload)

    def test_text_stream_usage(self):
        path = "/v1/completions"
        for tokens, opts in [(list("café".encode()), {"max_tokens": 5}),
                             ([*b"ok", SPECIAL["<|eot|>"]], {}),
                             (list(b"okENDmore"), {"stop": "END"}), ([], {"max_tokens": 0, "echo": True})]:
            self.TOKENS = tokens
            self.STATS = {"prompt_tokens": 2, "completion_tokens": len(tokens), "cached_tokens": 1}
            ask = dict(prompt="go", **opts)
            whole = json.loads(self.post(path, ask)[1])
            status, raw = self.post(path, dict(ask, stream=True, stream_options={"include_usage": True}))
            self.assertEqual(status, 200)
            frames = self.events(raw)
            self.assertEqual(frames[-1]["choices"], [])
            self.assertEqual(frames[-1]["id"], frames[0]["id"])
            self.assertEqual(frames[-1]["object"], "text_completion")
            self.assertEqual([e["usage"] for e in frames if "usage" in e], [whole["usage"]])
            choices = [e["choices"][0] for e in frames[:-1]]
            self.assertEqual("".join(c["text"] for c in choices), whole["choices"][0]["text"])
            self.assertEqual(choices[-1]["finish_reason"], whole["choices"][0]["finish_reason"])
            self.assertTrue(raw.endswith("data: [DONE]\n\n") and raw.count("data: [DONE]") == 1)

        self.TOKENS = list(b"ok")
        for extra in ({}, {"stream_options": None}, {"stream_options": {"include_usage": False}}):
            _, raw = self.post(path, dict(prompt="go", stream=True, **extra))
            self.assertFalse(any("usage" in e for e in self.events(raw)))

    def test_zero_chat_limit(self):
        path = "/v1/chat/completions"
        self.payload = None
        for stream in (False, True):
            for fields in ({"max_tokens": 0}, {"max_tokens": -1}, {"max_completion_tokens": 0, "max_tokens": 7},
                           {"max_completion_tokens": None, "max_tokens": 0}):
                status, raw = self.post(path, dict(CHAT, stream=stream, **fields))
                self.assertEqual(status, 400)
                self.assertIn("max_tokens", json.loads(raw)["error"]["message"])
        self.assertIsNone(self.payload)

    def test_completion_limit_defaults(self):
        for path, default in (("/v1/completions", 512), ("/v1/chat/completions", 4096)):
            cases = [({}, default), ({"max_tokens": None}, default), ({"max_tokens": default}, default),
                     ({"max_completion_tokens": None}, default), ({"max_output_tokens": None}, default),
                     ({"max_completion_tokens": 1, "max_tokens": 0}, 1), ({"max_output_tokens": 1, "max_tokens": 0}, 1)]
            for fields, expected in cases:
                self.payload = None
                self.assertEqual(self.post(path, {**PATHS[path], **fields})[0], 200)
                self.assertEqual(self.payload["max_tokens"], expected)

    def test_values_still_reach_the_backend(self):
        self.assertEqual(self.post("/v1/chat/completions", {**CHAT, "top_p": 0.5, "top_k": 7, "max_tokens": 9})[0], 200)
        self.assertEqual([self.payload[k] for k in ("top_p", "top_k", "max_tokens")], [0.5, 7, 9])

    def test_penalties(self):
        names = ("repetition_penalty", "presence_penalty", "frequency_penalty")
        for path, body in PATHS.items():
            with self.subTest(path=path):
                self.assertEqual(self.post(path, {**body, **dict(zip(names, (1.25, 0.5, -2)))})[0], 200)
                self.assertEqual([self.payload[k] for k in names], [1.25, 0.5, -2])
                self.assertEqual(self.post(path, {**body, "presence_penalty": None})[0], 200)
                self.assertFalse(set(names) & set(self.payload))
                self.assertEqual(self.post(path, {**body, "repetition_penalty": 0})[0], 200) # off, as before
                for key, bad in (("repetition_penalty", -1), ("repetition_penalty", 0.005), ("repetition_penalty", 101), ("repetition_penalty", 1e-40),
                                 ("repetition_penalty", "1.3"), ("presence_penalty", True), ("presence_penalty", 2.00000001), ("presence_penalty", 2.5),
                                 ("frequency_penalty", -3), ("frequency_penalty", "lots")):
                    status, raw = self.post(path, {**body, key: bad})
                    self.assertEqual(status, 400)
                    self.assertIn(key, raw)


if __name__ == "__main__":
    unittest.main()
