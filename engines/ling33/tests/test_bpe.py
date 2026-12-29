"""Check long, unbroken words with the CPU tokenizer and a small byte vocabulary."""
import json
import subprocess

from cpu_server import ROOT, TMP, compile_cpp


def test_long_piece():
    keep = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    chars = [chr(b if b in keep else next(extra)) for b in range(256)]
    vocab = {c: i for i, c in enumerate(chars)}
    pairs = [("a", "a"), ("aa", "a"), ("b", "c"), ("a", "bc")]
    for ch in "山水林田":
        a, b, c = (chars[n] for n in ch.encode())
        pairs.extend([(a, b), (a+b, c)])
    merges = list(dict.fromkeys(pairs))
    for left, right in merges:
        vocab[left+right] = len(vocab)
    model = TMP / "bpe.json"
    model.write_text(json.dumps(dict(model=dict(vocab=vocab, merges=merges))))
    source = TMP / "long.cpp"
    source.write_text(r"""
#include "ling33_server.h"
#include <cassert>
#include <ctime>
#include <iostream>

int main(int argc, char** argv) {
    ling33::Tokenizer tok;
    assert(tok.load(argv[1]));
    std::string text;
    for (int i = 0; i < std::stoi(argv[2]); ++i) text += "山水林田";
    const auto start = std::clock();
    const auto ids = tok.encode(text);
    std::cout << std::clock() - start << "\n";
    assert(tok.decode(ids) == text);
    for (size_t i = 0; i < ids.size(); ++i) assert(ids[i] == std::stoi(argv[3 + i % 4]));
    assert(ids.size() == 4 * std::stoul(argv[2]));
    // Leftmost ties, overlapping pairs and a new pair on the left.
    for (auto id : tok.encode(std::string(40, 'x') + "aaaaabcxabc")) std::cout << id << " ";
}
""")
    exe = TMP / "long"
    compile_cpp(exe, source, ROOT / "src/server/ling33_tokenizer.cpp")

    expected = [str(vocab["".join(chars[b] for b in ch.encode())]) for ch in "山水林田"]

    def measure(n):
        ticks, *ids = map(int, subprocess.check_output([exe, model, str(n), *expected]).split())
        assert ids == [ord("x")] * 40 + [vocab["aa"], vocab["aaa"], vocab["bc"], ord("x"), vocab["abc"]]
        return ticks

    # Quadrupling the number of characters used to take 16 times the CPU.
    small, large = zip(*[(measure(256), measure(1024)) for _ in range(3)])
    assert sorted(large)[1] < 10 * sorted(small)[1], (small, large)


if __name__ == "__main__":
    test_long_piece()
