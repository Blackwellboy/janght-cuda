"""CPU-only: the incremental decoder of the front end with a byte tokenizer."""
import os, random, sys, types, unittest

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


class PieceTokenizer(ByteTokenizer):
    """Token i is PIECES[i]; counts the tokens it is asked to decode."""
    PIECES = [bytes([b]) for b in range(256)] + [b" the", "\u00e9t".encode(), "\U0001f600".encode()[:3], b"\x80\x80 x"]
    decoded = 0

    def decode(self, ids, skip_special_tokens=False):
        self.decoded += len(ids)
        return b"".join(self.PIECES[i] for i in ids).decode("utf-8", errors="replace")


class DecodeCost(unittest.TestCase):
    def run_ids(self, ids):
        tok = PieceTokenizer()
        dec = front.IncrementalTextDecoder(tok)
        out = [dec.push(i) for i in ids]
        for piece in out:
            self.assertFalse(piece.endswith("\ufffd"))
        return "".join(out) + dec.flush(), tok

    def test_text_is_the_same(self):
        rnd = random.Random(1)
        alphabet = "ab \n\u00e9\u4f60\U0001f600"
        for _ in range(300):
            ids = [t for _ in range(20) for t in rnd.choice(
                [list(rnd.choice(alphabet).encode()), [256], [257], [258, 0x80], [rnd.randrange(260)]])]
            got, tok = self.run_ids(ids)
            self.assertEqual(got, tok.decode(ids))

    def test_a_long_answer_costs_the_same_per_token(self):
        n = 5000
        _, tok = self.run_ids([256] * n)
        self.assertLess(tok.decoded, 10 * n)


if __name__ == "__main__":
    unittest.main()
