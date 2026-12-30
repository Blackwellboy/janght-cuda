"""Every API says how many tokens of the prompt came from an earlier turn. CPU only."""
import os
from unittest import mock

from cpu_server import EOS, THINK_END, Server, run


def counts(usage):
    """(whole prompt, reused part, written)"""
    if "prompt_tokens" in usage:
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], usage["completion_tokens"]
    if "cache_read_input_tokens" in usage:  # Messages counts the reused part separately
        reused = usage["cache_read_input_tokens"]
        return usage["input_tokens"] + reused, reused, usage["output_tokens"]
    return usage["input_tokens"], usage["input_tokens_details"]["cached_tokens"], usage["output_tokens"]


def test_reused_count():
    chat = {"messages": [{"role": "user", "content": "And then?"}], "max_tokens": 9}
    schema = {"type": "object", "properties": {}}
    requests = [
        ("/v1/chat/completions", chat),
        ("/v1/chat/completions", dict(chat, tools=[{"type": "function", "function": {"name": "look", "parameters": schema}}])),
        ("/v1/completions", {"prompt": "Once upon a time", "max_tokens": 9}),
        ("/v1/messages", chat),
        ("/v1/messages", dict(chat, tools=[{"name": "look", "input_schema": schema}])),
        ("/v1/responses", {"input": "And then?"}),
        ("/v1/responses", {"input": "And then?", "tools": [{"type": "function", "name": "look", "parameters": schema}]}),
    ]
    for reused in (0, 7):
        with mock.patch.dict(os.environ, FAKE_REUSED=str(reused)), Server([THINK_END, *b"ok", EOS]) as s:
            for path, body in requests:
                whole = s.post(path, body)["usage"]
                prompt = len(s.prompts_file.read_text().splitlines()[-1].split())
                assert counts(whole) == (prompt, reused, 4), (path, whole)
                events = s.stream(path, dict(body, stream_options={"include_usage": True}))
                if path == "/v1/messages":  # the first event comes before the reuse is known: same count to the end
                    assert events[0]["message"]["usage"] == {"input_tokens": prompt, "output_tokens": 0}
                    assert events[-2]["usage"] == {"input_tokens": prompt, "output_tokens": 4}
                    continue
                last = [e for e in events if "usage" in e or "usage" in e.get("response", {})][-1]
                assert last.get("usage", last.get("response", {}).get("usage")) == whole, (path, last)


if __name__ == "__main__":
    run(globals())
