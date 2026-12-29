"""top_k of a request must reach the engine."""
import json
import os

from cpu_server import EOS, TMP, Server, run


def sampling(*asks):
    log = TMP / "sampling"
    log.write_text("")
    os.environ["FAKE_SAMPLING"] = str(log)
    try:
        with Server([*b"ok", EOS]) as s:
            for ask in asks:
                s.post("/v1/completions", dict(ask, prompt="q", temperature=1.0))
    finally:
        del os.environ["FAKE_SAMPLING"]
    return [tuple(map(int, line.split())) for line in log.read_text().splitlines()]


def test_seed():
    large = 2**53 + 1
    seeds = [large, 0, 17, 42.0, large - 1, 2**64 - 1, -1, large]
    got = [seed for seed, _ in sampling({}, {"seed": None}, *({"seed": v} for v in seeds))]
    assert got == [42, 42] + [v % 2**64 for v in seeds], got


def test_top_k():
    assert [k for _, k in sampling({}, {"top_k": 1}, {"top_k": 40})] == [-1, 1, 40]


def test_wrong_numbers():
    chat = {"messages": [{"role": "user", "content": "q"}]}
    asks = {"/v1/chat/completions": chat, "/v1/messages": chat, "/v1/completions": {"prompt": "q"}, "/v1/responses": {"input": "q"}}
    bad = {"temperature": ["hot", -1, [1], True, float("nan")], "top_p": [1.5, -0.1, "0.5"], "top_k": ["all", 1.5],
           "max_tokens": ["many", -5, 1.5, True]}
    good = {"temperature": [None, 0, 0.7, 2, 1e-3, 1000], "top_p": [None, 0, 0.5, 1], "top_k": [None, -1, 0, 40],
            "max_tokens": [None, 1, 16.0, 10**12]}
    with Server([*b"ok", EOS]) as s:
        for path, ask in asks.items():
            limit = "max_output_tokens" if path.endswith("responses") else "max_tokens"
            for key in bad:
                name = limit if key == "max_tokens" else key
                for stream in (False, True):
                    for v in bad[key]:
                        code, raw = s.request(path, dict(ask, stream=stream, **{name: v}))
                        assert code == 400 and name + " must be" in json.loads(raw)["error"]["message"], (path, name, v)
                    for v in good[key]:
                        assert s.request(path, dict(ask, stream=stream, **{name: v}))[0] == 200, (path, name, v)
        assert s.request("/v1/chat/completions", dict(chat, max_completion_tokens="many"))[0] == 400


if __name__ == "__main__":
    run(globals())
