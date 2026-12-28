"""A request the server can't read or can't answer as asked must get a 400, not an answer to something else."""
import json

from cpu_server import EOS, THINK_END, Server, run

MSGS = [{"role": "user", "content": "q"}]


def test_refused():
    with Server([THINK_END, *b"ok", EOS]) as s:
        for path, body in (
            ("/v1/chat/completions", b""), ("/v1/chat/completions", b"not json"), ("/v1/chat/completions", {"messages": []}),
            ("/v1/chat/completions", {"prompt": "q"}), ("/v1/messages", {"max_tokens": 5}), ("/v1/messages", {"system": "be brief"}),
            ("/v1/completions", {}), ("/v1/completions", {"prompt": []}), ("/v1/completions", {"prompt": ["one", "two"]}),
            ("/v1/completions", {"prompt": [104, 105]}), ("/v1/completions", {"prompt": [[104], [105]]}),
            ("/v1/responses", {}), ("/v1/responses", {"input": []}),
        ):
            status, raw = s.request(path, body)
            assert status == 400 and json.loads(raw)["error"]["message"], (path, body, status, raw)
        assert s.prompts() == [], s.prompts()


def test_one_choice_per_prompt():
    for path, body in (("/v1/completions", {"prompt": "Say ok"}),
                       ("/v1/chat/completions", {"messages": MSGS, "reasoning_effort": "none"})):
        with Server([*b"ok", EOS]) as s:
            for stream in (False, True):
                for n in (2, 0, "2"):
                    status, raw = s.request(path, dict(body, n=n, stream=stream))
                    assert status == 400 and "n=1" in json.loads(raw)["error"]["message"], raw
            assert s.prompts() == []
            for opts in ({}, {"n": 1}, {"n": None}):
                ask = {**body, **opts}
                for reply in (s.post(path, ask), s.stream(path, ask)[-1]):
                    choice, = reply["choices"]
                    assert choice["index"] == 0 and choice["finish_reason"] == "stop", reply


def test_still_answered():
    with Server([THINK_END, *b"ok", EOS]) as s:
        s.post("/v1/chat/completions", {"messages": MSGS})
        for prompt in "once", ["once"]:
            s.post("/v1/completions", {"prompt": prompt})
            assert s.prompts()[-1] == "once", s.prompts()
        s.post("/v1/completions", {"prompt": ""})
        s.post("/v1/responses", {"input": ["q"]})

if __name__ == "__main__":
    run(globals())
