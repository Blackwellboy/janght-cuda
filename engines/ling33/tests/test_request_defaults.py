"""Fields a request leaves out come from the pack; a reply may use the whole context."""
from cpu_server import EOS, server


def test_defaults():
    reply = [*b"hi", EOS]
    body = {"messages": [{"role": "user", "content": "Hi"}]}
    for generation, want in ((dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20), ["1", "0.95", "20"]),
                             (dict(do_sample=True, top_p=0.95, top_k=20), ["1", "0.95", "20"]),
                             (dict(do_sample=False, temperature=1.0), ["0", "1", "-1"]), (None, ["0", "1", "-1"])):
        with server(reply, reply, generation=generation) as srv:
            srv.request("/v1/chat/completions", body)
            srv.request("/v1/chat/completions", dict(body, temperature=0.5, top_p=0.9, top_k=7, max_tokens=9))
            left_out, given = ((srv.path / "sampling").read_text().splitlines())
        assert left_out.split()[:3] == want, (generation, left_out)
        assert int(left_out.split()[3]) > 1000
        assert given.split() == ["0.5", "0.9", "7", "9"]

    with server(reply, generation={"temperature": 0.75}, separate_tokenizer=True) as srv:
        srv.request("/v1/chat/completions", body)
        assert (srv.path / "sampling").read_text().split()[0] == "0.75"


def test_sampling_seed():
    high = 1 << 63
    seeds = [0, 37, high - 1, high, high + 1, 2**64 - 1]
    body = {"messages": [{"role": "user", "content": "Hi"}], "temperature": 0.8}
    with server(*[[*b"hi", EOS]] * (len(seeds) + 4)) as srv:
        srv.request("/v1/chat/completions", body)
        for seed in [*seeds, -1, 2**64, 1.5]:
            srv.request("/v1/chat/completions", dict(body, seed=seed))
        got = list(map(int, (srv.path / "seeds").read_text().split()))
        assert got == [42, *seeds, 2**64 - 1, high - 1, 42]

    with server([*b"hi", EOS], generation={"seed": high + 2, "temperature": 0.8}) as srv:
        srv.request("/v1/completions", {"prompt": "Hello"})
        assert int((srv.path / "seeds").read_text()) == high + 2


def test_stream_usage():
    path = "/v1/chat/completions"
    body = {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False}
    cases = [({}, True), ({"stream_options": None}, True), ({"stream_options": {}}, True),
             ({"stream_options": {"include_usage": None}}, True),
             ({"stream_options": {"include_usage": True}}, True),
             ({"stream_options": {"include_usage": False}}, False)]
    with server(*[[*b"hi", EOS]] * (2 * len(cases))) as s:
        for opts, include in cases:
            ask = {**body, **opts}
            whole = s.request(path, ask)
            events = s.request(path, dict(ask, stream=True))
            assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == "hi"
            assert events[-1]["choices"][0]["finish_reason"] == "stop"
            counts = [e["usage"] for e in events if "usage" in e]
            assert whole["usage"]["completion_tokens"] == 3
            assert counts == ([whole["usage"]] if include else []), opts


def test_null_response_format_keeps_responses_text_format():
    body = {"input": "Give JSON", "text": {"format": {"type": "json_object"}}}
    cases = [body, dict(body, response_format=None), dict(body, response_format={"type": "text"}),
             {"input": "Hi", "response_format": None},
             dict(body, response_format=None, text={"format": {"type": "json_schema", "schema": {"$ref": "#/missing"}}})]
    with server(*[[*b"{}", EOS]] * (2 * len(cases))) as s:
        for stream in (False, True):
            for request in cases:
                s.request("/v1/responses", dict(request, stream=stream))
        masks = [set(map(int, line.split())) for line in (s.path / "first_bytes").read_text().splitlines()]
    allowed = masks[0]
    assert ord("{") in allowed and ord("a") not in allowed
    assert masks == [allowed, allowed, set(), set(), set()] * 2


if __name__ == "__main__":
    test_null_response_format_keeps_responses_text_format()
    test_defaults()
    test_sampling_seed()
    test_stream_usage()
