"""Use a tiny BPE with a possible merge across each disputed boundary."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DRIVER = r"""
#define main serve_main
#include "glm54_serve.cpp"
#undef main
int main(int argc, char** argv) {
    glm54::serve::HfBpeTokenizer tok;
    if (!tok.load(argv[1])) return 1;
    for (int i = 2; i < argc; ++i) {
        auto ids = tok.encode(argv[i]);
        if (tok.decode(ids) != argv[i]) return 2;
        for (auto id : ids) std::printf("%d ", id);
        std::puts("");
    }
}
"""

# Each list gives the pieces from the tokenizer's Split expression.
CASES = [["hello", "'ll"], ["x", "”"], ["l", "’été"], ["你好", "。世界"],
         ["日本語", "、です"], ["「本", "」"], ["猫", "１２３", "４"],
         ["hi", "🙂！"], ["a", "\u00a0b"], ["e", "\u0301"], ["a\U000105c2b"]]


def test_unicode_pieces():
    extra = iter(range(256, 512))
    chars = [chr(b if 33 <= b <= 126 or b >= 161 and b != 173 else next(extra)) for b in range(256)]
    vocab = {c: i for i, c in enumerate(chars)}
    merges = []

    def merge(left, right):
        merges.append([left, right])
        vocab[left + right] = len(vocab)

    pieces = [["".join(chars[b] for b in p.encode()) for p in case] for case in CASES]
    # Merge inside all code points before building larger pieces, as
    # several characters can share the same leading bytes.
    singles = ["".join(chars[b] for b in c.encode()) for c in sorted(set("".join(map("".join, CASES))))]
    for row in [singles] + pieces:
        for piece in row:
            tokens = list(piece)
            for a, b in merges:
                while (a, b) in list(zip(tokens, tokens[1:])):
                    i = list(zip(tokens, tokens[1:])).index((a, b))
                    tokens[i:i+2] = [a+b]
            for i in range(1, len(tokens)):
                merge("".join(tokens[:i]), tokens[i])
    for row in pieces:
        for a, b in zip(row, row[1:]):
            if a+b not in vocab:
                merge(a, b)

    with tempfile.TemporaryDirectory() as tmp:
        exe, model = Path(tmp) / "check", Path(tmp) / "tokenizer.json"
        model.write_text(json.dumps(dict(added_tokens=[], model=dict(vocab=vocab, merges=merges))))
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-ffunction-sections",
                        "-fdata-sections", "-Wl,--gc-sections", "-I", ROOT / "include",
                        "-I", ROOT / "serve", "-x", "c++", "-", "-pthread", "-o", exe],
                       input=DRIVER, check=True, text=True)
        out = subprocess.check_output([exe, model, *map("".join, CASES)], text=True)
        rows = out.splitlines()[-len(CASES):]
        assert len(rows) == len(CASES)
        for case, row, expected in zip(CASES, rows, pieces):
            assert list(map(int, row.split())) == [vocab[p] for p in expected], case

        # Sorted keys put merges before vocab. Neither rule operands nor
        # vocabulary entries with these names are tokenizer settings.
        vocab = {c: i for i, c in enumerate(chars)}
        merges = []
        for a, b in [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "hello"),
                     ("v", "o"), ("vo", "c"), ("a", "b"), ("voc", "ab"), ("vocab", "s"), ("{", "{")]:
            merge(a, b)
        vocab["merges"] = len(vocab)
        for rules in ([" ".join(pair) for pair in merges], merges):
            bpe = dict(type="BPE", vocab=vocab, merges=rules)
            for sorted_keys in (False, True):
                model.write_text(json.dumps(dict(added_tokens=[], model=bpe), sort_keys=sorted_keys))
                out = subprocess.check_output([exe, model, "hello hello!"], text=True)
                ids = list(map(int, out.splitlines()[-1].split()))
                assert ids == [vocab["hello"], vocab["Ġhello"], vocab["!"]], ids

        # Keep supporting vocab and merges stored at the top level.
        for fields in [dict(vocab=vocab, merges=merges),
                       dict(model="BPE", vocab=vocab, merges=merges),
                       dict(model=dict(vocab=vocab), merges=merges)]:
            model.write_text(json.dumps(fields))
            out = subprocess.check_output([exe, model, "hello"], text=True)
            assert list(map(int, out.splitlines()[-1].split())) == [vocab["hello"]]

        # As in the model file, the space-prefixed character is in the
        # vocabulary even though no sequence of merges can produce it.
        word = "".join(chars[b] for b in " 好".encode())
        vocab = {c: i for i, c in enumerate(chars)}
        vocab.update({word[:2]: 256, word: 257, "ab": 258})
        bpe = dict(vocab=vocab, merges=[[word[0], word[1]], ["a", "b"]])
        for mode in (True, False, None):
            if mode is None:
                bpe.pop("ignore_merges")
            else:
                bpe["ignore_merges"] = mode
            # An unrelated field with the same name must have no effect.
            model.write_text(json.dumps(dict(added_tokens=[], metadata={"ignore_merges": not mode}, model=bpe)))
            out = subprocess.check_output([exe, model, " 好", "abc"], text=True)
            direct, fallback = [list(map(int, line.split())) for line in out.splitlines()[-2:]]
            assert direct == ([257] if mode else [256, 165, 189]), (mode, direct)
            assert fallback == [258, 99]


if __name__ == "__main__":
    test_unicode_pieces()
