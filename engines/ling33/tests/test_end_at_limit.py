"""A stop token occupies a position but does not mean the answer was cut short."""
from cpu_server import EOS, server


def test_end_at_limit():
    chat = {"messages": [{"role": "user", "content": "Hi"}]}
    routes = {"chat/completions": chat, "responses": {"input": "Hi"}, "messages": chat, "completions": {"prompt": "Hi"}}
    cases = [(route, stream, ids, limit, cut)
             for route in routes for stream in (False, True)
             for ids, limit, cut in [([97, 98, EOS], 5, False), ([97, 98, EOS], 3, False),
                                     ([97, 98, 156892], 3, False), ([97, 98, EOS], 2, True),
                                     ([97, 98, EOS], 0, True)]]
    with server(*(case[2] for case in cases)) as srv:
        for route, stream, ids, limit, cut in cases:
            body = dict(routes[route], stream=stream, max_tokens=limit, enable_thinking=False)
            r = srv.request("/v1/" + route, body)
            last = r[-1] if isinstance(r, list) else r
            if route == "responses":
                if stream:
                    assert last["type"] == ("response.incomplete" if cut else "response.completed")
                assert (last["response"] if stream else last)["status"] == ("incomplete" if cut else "completed")
            elif route == "messages":
                assert (r[-2]["delta"] if stream else r)["stop_reason"] == ("max_tokens" if cut else "end_turn")
            else:
                assert last["choices"][0]["finish_reason"] == ("length" if cut else "stop"), (route, stream, ids, limit, last)


if __name__ == "__main__":
    test_end_at_limit()
