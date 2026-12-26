"""Prompts must be cut into pieces by the rules of the model's tokenizer.json, or the model gets other tokens."""
from cpu_server import EOS, TMP, Server, byte_chars, run, write_tokenizer

# Pieces of the official tokenizer for each text.
CASES = [
    ["Hello", "!", " How", " are", " you", "?\n\n", "I", "'d", " like", " it", ",", " please", ".\n"],
    ["add", "_numbers", "(a", ",", " b", "):\n", "   ", " return", " a", " +", " b", "\n"],
    ['{"', "name", '":', ' "', "look", "_up", '",', ' "', "n", '":', " ", "123", "45", "}}\n"],
    ["<arg", "-key", "-", "1", "></", "arg", ">\r\n", "x"],
    [" \n \n", " a", "  ", " b", "\t\t", "\tc", "  "],
    ["Gr\u00f6\u00dfe", " \u00fcber", " \u201e", "Sch\u00f6n", "\u201c", " \u2013", " l", "\u2019", "\u00e9t\u00e9", "."],
    ["\u041f\u0440\u0438\u0432\u0435\u0442", ",", " \u043c\u0438\u0440", "!"],
    ["\u4f60\u597d", ",", "\u4e16\u754c", "\u3002\n", "\u3053\u3093", "abc"],
    ["\u30b3\u30fc", "\u30fb", "\u30b5", "\u309b", "\u3042"],
    ["e\u0301a", " \U0001f600\U0001f44d", " ok", "\u00a0ok", "\u00b2", "x"],
]


def ids_of(server, text):
    server.post("/v1/completions", {"prompt": text})
    return [int(i) for i in server.prompts_file.read_text().splitlines()[-1].split()]


def bpe(text, merges):
    syms = list(text)
    while True:
        rank, i = min(((merges.index(p), i) for i, p in enumerate(zip(syms, syms[1:])) if p in merges), default=(0, None))
        if i is None:
            return syms
        syms[i:i + 2] = [syms[i] + syms[i + 1]]


def test_pieces():
    chars = byte_chars()
    cases = [["".join(chars[b] for b in p.encode()) for p in case] for case in CASES]
    merges = []
    # Every piece is one token ...
    for piece in (p for case in cases for p in case):
        while len(left := bpe(piece, merges)) > 1:
            merges.append((left[0], left[1]))
    # ... and a piece that runs on into the next one would be one token too.
    for case in cases:
        merges += [p for p in zip(case, case[1:]) if p not in merges]
    vocab = write_tokenizer(TMP / "pieces.json", merges)
    names = {i: t for t, i in vocab.items()}
    with Server([EOS], args=["--tokenizer", str(TMP / "pieces.json")]) as s:
        wrong = []
        for case, want in zip(CASES, cases):
            got = [names[i] for i in ids_of(s, "".join(case))]
            if got != want:
                wrong.append((got, want))
        assert not wrong, "\n".join(f"got  {g}\nwant {w}" for g, w in wrong)


if __name__ == "__main__":
    run(globals())
