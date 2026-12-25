"""Long text without spaces must not take minutes to turn into tokens, and the tokens must stay the same."""
import random
import time

from cpu_server import EOS, TMP, Server, byte_chars, run, write_tokenizer

LETTERS = "abcde"


def random_merges(rng, count, first):
    """Merges built the way BPE training does: each side is a byte or the result of an earlier merge."""
    parts, merges = list(first), []
    while len(merges) < count:
        pair = (rng.choice(parts), rng.choice(parts))
        if pair not in merges and len(pair[0] + pair[1]) <= 12:
            merges.append(pair)
            if pair[0] + pair[1] not in parts:
                parts.append(pair[0] + pair[1])
    return merges


def plain_bpe(text, ranks):
    """The definition: merge the best-ranked pair, leftmost first, until none is left."""
    syms = list(text)
    while True:
        best = min(((ranks[p], i) for i, p in enumerate(zip(syms, syms[1:])) if p in ranks), default=None)
        if best is None:
            return syms
        i = best[1]
        syms[i:i + 2] = [syms[i] + syms[i + 1]]


def ids_of(server, text):
    server.post("/v1/completions", {"prompt": text})
    return [int(i) for i in server.prompts_file.read_text().splitlines()[-1].split()]


def test_same_tokens_as_plain_bpe():
    rng = random.Random(1)
    for _ in range(8):
        merges = random_merges(rng, 60, LETTERS)
        vocab = write_tokenizer(TMP / "merges.json", merges)
        ranks = {m: i for i, m in enumerate(merges)}
        with Server([EOS], args=["--tokenizer", str(TMP / "merges.json")]) as s:
            for _ in range(40):
                text = "".join(rng.choices(LETTERS, k=rng.randint(1, 60)))
                want = [vocab[t] for t in plain_bpe(text, ranks)]
                assert ids_of(s, text) == want, (text, merges)


def test_long_piece():
    chars = byte_chars()
    text = "\u4f60\u597d\u4e16\u754c" * 15000  # 60,000 characters with no break between them
    pairs = []
    for c in "\u4f60\u597d\u4e16\u754c":
        a, b, d = (chars[x] for x in c.encode())
        pairs += [(a, b), (a + b, d)]
    merges = list(dict.fromkeys(pairs))
    vocab = write_tokenizer(TMP / "long.json", merges)
    with Server([EOS], args=["--tokenizer", str(TMP / "long.json")]) as s:
        body = b'{"prompt":"' + text.encode() + b'"}'
        start = time.time()
        s.request("/v1/completions", body, timeout=20)
        assert time.time() - start < 5
        ids = [int(i) for i in s.prompts_file.read_text().split()]
        names = {i: t for t, i in vocab.items()}
        back = bytes(chars.index(c) for i in ids for c in names[i]).decode()
        assert back == text and len(ids) == len(text), len(ids)


if __name__ == "__main__":
    run(globals())
