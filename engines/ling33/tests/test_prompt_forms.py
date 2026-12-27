"""/v1/completions takes the prompt as a text, a list with one text, or token IDs, and refuses what it can't answer."""
import http.client
import json

from cpu_server import EOS, server


def test_prompt_forms():
    ids = [72, 101, 108, 108, 111]
    good = ["Hello", ["Hello"], ids, [ids]]
    with server(*[[98, EOS]] * len(good)) as srv:
        for prompt in good:
            r = srv.request("/v1/completions", {"prompt": prompt, "max_tokens": 4, "echo": True})
            assert r["choices"][0]["text"] == "Hellob", prompt
        assert srv.prompts() == ["Hello"] * len(good)
        for prompt in (["Hello", "Bye"], [], [[]], [ids, ids], [1.5], [-1], [10**9], [72, "e"], 5, None, {"text": "Hello"}):
            c = http.client.HTTPConnection("localhost", srv.port, timeout=5)
            c.request("POST", "/v1/completions", json.dumps({"prompt": prompt}))
            assert c.getresponse().status == 400, prompt
            c.close()


def test_echo_of_broken_characters():
    # IDs cut out of a longer text can begin or end inside a character.
    rows = [([169], "\ufffdb"), ([*"né".encode()[:2]], "n\ufffdb"), ([0xA9, *"né😀".encode(), 0xF0, 0x9F, 65], "\ufffdné😀\ufffd\ufffdAb"),
            ([0xED, 0xA0, 0x80], "\ufffd" * 3 + "b"), ([0xC0, 0x80, 0xF4, 0x90], "\ufffd" * 4 + "b")]
    with server(*[[98, EOS]] * len(rows)) as srv:
        for ids, want in rows:
            r = srv.request("/v1/completions", {"prompt": ids, "max_tokens": 4, "echo": True})
            assert r["choices"][0]["text"] == want, ids


if __name__ == "__main__":
    test_prompt_forms()
    test_echo_of_broken_characters()
