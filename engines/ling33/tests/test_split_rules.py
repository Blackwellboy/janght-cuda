"""Expected pieces from Ling-3.3-flash tokenizer.json. No model files required."""
from cpu_server import EOS, SPECIAL, server

CASES = [
    ("I'll aren't I'VE we'd", ["I", "'ll", " aren", "'t", " I", "'VE", " we", "'d"]),
    ("abc123٤٥。你好，“好”！", ["abc", "1", "2", "3", "٤", "٥", "。你好", "，“", "好", "”！"]),
    ("Hi\n\n    if (x!=12) {\r\n\t  ++x;\n}",
     ["Hi", "\n\n", "   ", " if", " (", "x", "!=", "1", "2", ")", " {\r\n", "\t ", " ++", "x", ";\n", "}"]),
    ("e\u0301a 가 ㍿", ["éa", " 가", " ㍿"]),
    ("l’été, ‘next’ 🙂！\n   \tA", ["l", "’été", ",", " ‘", "next", "’", " 🙂！\n", "   ", "\tA"]),
    ("a!\U000105c2b8\n", ["a", "!\U000105c2b", "8", "\n"]),
]


def test_splits():
    # Make each expected piece, and each pair across a boundary, mergeable.
    # The boundary must come from the pre-tokenizer, not missing BPE rules.
    keep = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    chars = [chr(i if i in keep else next(extra)) for i in range(256)]
    vocab = {c: i for i, c in enumerate(chars)}
    merges = []

    def merge(a, b):
        merges.append((a, b))
        vocab[a+b] = len(vocab)

    cases = [(text, ["".join(chars[b] for b in p.encode()) for p in parts]) for text, parts in CASES]
    for _, pieces in cases:
        for piece in pieces:
            tokens = list(piece)
            for a, b in merges:
                while (a, b) in list(zip(tokens, tokens[1:])):
                    i = list(zip(tokens, tokens[1:])).index((a, b))
                    tokens[i:i+2] = [a+b]
            for i in range(1, len(tokens)):
                merge("".join(tokens[:i]), tokens[i])
    for _, pieces in cases:
        for a, b in zip(pieces, pieces[1:]):
            if a+b not in vocab:
                merge(a, b)
    with server(*([[EOS]] * (len(cases)+1)), merges=merges) as srv:
        for text, _ in cases:
            srv.request("/v1/completions", {"prompt": text})
        srv.request("/v1/completions", {"prompt": "e\u0301a<think>abc123"})
        rows = [list(map(int, line.split())) for line in (srv.path / "prompts").read_text().splitlines()]
        expected = [[vocab[p] for p in parts] for _, parts in cases]
        assert rows[:-1] == expected, (rows[:-1], expected)
        assert rows[-1] == [expected[3][0], SPECIAL["<think>"], *expected[1][:4]]


def test_normalization():
    # Singleton mappings, multiple compositions, blocked pairs, leading
    # marks, composition exclusions and both ways of building Hangul.
    cases = [
        ("\u212b A\u030a\u0301", "Å Ǻ"),
        ("a\u0301\u0323", "\u1ea1\u0301"),
        ("a\u0305\u0301", "a\u0305\u0301"),
        ("\u0301\u0323a", "\u0323\u0301a"),
        ("\u0344 \u0958", "\u0308\u0301 \u0915\u093c"),
        ("\u09c7\u09be", "\u09cb"),
        ("각 각", "각 각"),
        ("e<think>\u0301", "e<think>\u0301"),
    ]
    # Newer vowel signs and marks are inert in the reference NFC tables.
    tail = "\U00011935\U00011930 a\u0898\u0334"
    cases.append(("e\u0301 " + tail, "é " + tail))
    with server(*([[EOS]] * len(cases))) as srv:
        for text, _ in cases:
            srv.request("/v1/completions", {"prompt": text})
        assert srv.prompts() == [want for _, want in cases]


if __name__ == "__main__":
    test_splits()
    test_normalization()
