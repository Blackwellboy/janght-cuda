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


if __name__ == "__main__":
    test_defaults()
    test_stream_usage()
