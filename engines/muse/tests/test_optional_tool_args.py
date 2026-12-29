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


STR, NUL, INT = {"type": "string"}, {"type": "null"}, {"type": "integer"}


class OptionalToolArgs(FrontEndCase):
    def call(self, schema, raw):
        return self.lookup({"type": "object", "properties": {"x": schema}}, {"x": raw})["x"]

    def lookup(self, params, values):
        fields = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in values.items())
        self.TOKENS = [
            *b" to=lookup", SPECIAL["<|message|>"],
            *f'<atem:function_calls><atem:invoke name="lookup">{fields}</atem:invoke></atem:function_calls>'.encode(),
            SPECIAL["<|eot|>"]]
        tool = {"type": "function", "function": {
            "name": "lookup", "parameters": params}}
        _, out = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": [tool]})
        return json.loads(json.loads(out)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])

    def test_string_enum_and_map_values(self):
        values = {"code": "12345", "label": "true", "count": "7"}
        choices = {"enum": ["12345", "true", "other"]}
        for params in (
            {"type": "object", "properties": {"code": choices, "label": choices, "count": INT}},
            {"type": "object", "properties": {"count": INT}, "additionalProperties": STR},
        ):
            with self.subTest(params=params):
                self.assertEqual(self.lookup(params, values), dict(values, count=7))

    def test_untyped_map_and_mixed_enum(self):
        params = {"type": "object", "properties": {"code": {"enum": [12345, "other"]}, "flag": {}},
                  "additionalProperties": STR}
        self.assertEqual(self.lookup(params, {"code": "12345", "flag": "true"}), {"code": 12345, "flag": True})
        for extra in (True, False):
            self.assertEqual(self.lookup({"additionalProperties": extra}, {"flag": "true"}), {"flag": True})
        params = {"patternProperties": {"^count": INT}, "additionalProperties": STR}
        self.assertEqual(self.lookup(params, {"count": "7"}), {"count": 7})

    def test_free_keys_behind_references(self):
        labels = {"type": "object", "properties": {"count": INT}, "additionalProperties": STR}
        values = {"code": "12345", "count": "7"}
        params = {"$ref": "#/$defs/Labels", "$defs": {"Labels": labels}}
        self.assertEqual(self.lookup(params, values), {"code": "12345", "count": 7})
        # The nearest rule decides, also in the middle of a chain of references.
        for rule in ({"patternProperties": {"^code": INT}}, {"additionalProperties": INT}):
            near = {"$ref": "#/$defs/Labels", **rule}
            for params in ({**near, "$defs": {"Labels": labels}},
                           {"$ref": "#/$defs/Near", "$defs": {"Near": near, "Labels": labels}}):
                with self.subTest(params=params):
                    self.assertEqual(self.lookup(params, values), {"code": 12345, "count": 7})

    def test_fields_along_a_reference(self):
        # A field that a referenced object declares is not an extra one, also when both objects have properties.
        base = {"type": "object", "properties": {"count": INT}, "additionalProperties": STR}
        params = {"$ref": "#/$defs/Base", "properties": {"label": STR}, "$defs": {"Base": base}}
        self.assertEqual(self.lookup(params, {"label": "12", "count": "7", "other": "true"}),
                         {"label": "12", "count": 7, "other": "true"})

    def test_optional_string_stays_a_string(self):
        for schema in ({"anyOf": [STR, NUL]}, {"oneOf": [NUL, STR]}, {"type": ["string", "null"]}, STR):
            for raw in ("94107", "true", "1.50", '{"a": 1}', "plain"):
                with self.subTest(schema=schema, raw=raw):
                    self.assertEqual(self.call(schema, raw), raw)

    def test_other_types_are_unchanged(self):
        for schema, raw, want in (
            ({"anyOf": [STR, NUL]}, "null", None), ({"anyOf": [INT, NUL]}, "7", 7), (INT, "7", 7),
            ({"anyOf": [INT, STR]}, "7", 7), ({"anyOf": [STR, {"$ref": "#/x"}]}, "7", 7), ({}, "true", True),
            ({"type": "array"}, "[1]", [1]), (STR, "null", "null"),
        ):
            with self.subTest(schema=schema, raw=raw):
                self.assertEqual(self.call(schema, raw), want)


if __name__ == "__main__":
    unittest.main()
