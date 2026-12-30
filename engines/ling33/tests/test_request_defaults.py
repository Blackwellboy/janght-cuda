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


def test_wrong_numbers():
    chat = {"messages": [{"role": "user", "content": "Hi"}]}
    asks = {"/v1/chat/completions": chat, "/v1/messages": chat, "/v1/completions": {"prompt": "Hi"}, "/v1/responses": {"input": "Hi"}}
    bad = {"temperature": ["hot", -1, [1], True], "top_p": [1.5, -0.1, "0.5"], "top_k": ["all", 1.5, -2],
           "max_tokens": ["many", -5, 1.5, True, [9]]}
    good = {"temperature": [(None, "0"), (0, "0"), (2, "2")], "top_p": [(None, "1"), (0, "0"), (1, "1")],
            "top_k": [(None, "-1"), (-1, "-1"), (0, "0"), (40.0, "40"), (2**70, str(2**31 - 1))],
            "max_tokens": [(9, "9"), (16.0, "16"), (1e1, "10")]}
    unlimited = [None, -1, 10**12]
    n = 2 * len(asks) * (sum(map(len, good.values())) + len(unlimited))
    with server(*[[*b"hi", EOS]] * n) as srv:
        for route, ask in asks.items():
            limit = "max_output_tokens" if route == "/v1/responses" else "max_tokens"
            for stream in (False, True):
                def used(key, value):
                    srv.request(route, dict(ask, stream=stream, **{limit if key == "max_tokens" else key: value}))
                    return (srv.path / "sampling").read_text().splitlines()[-1].split()[list(good).index(key)]

                for key, values in bad.items():
                    name = limit if key == "max_tokens" else key
                    for v in values:
                        r = srv.request(route, dict(ask, stream=stream, **{name: v}), expected_status=400)
                        assert name + " must be" in r["error"]["message"], (route, name, v, r)
                for key, values in good.items():
                    for v, want in values:
                        assert used(key, v) == want, (route, key, v)
                for v in unlimited:
                    assert int(used("max_tokens", v)) > 1000
        srv.request("/v1/chat/completions", dict(chat, max_completion_tokens="many"), expected_status=400)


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
    test_wrong_numbers()
    test_stream_usage()
