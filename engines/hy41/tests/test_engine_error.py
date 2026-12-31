"""When the engine fails, the client must hear of it, not get an empty or half answer that looks finished."""
import http.client
import json
import os
import time

from cpu_server import EOS, THINK_END, Server, run

ASK = {"messages": [{"role": "user", "content": "q"}], "prompt": "q", "input": "q"}
PATHS = "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"


def check(after):
    os.environ["FAKE_FAIL_AFTER"] = str(after)
    try:
        with Server([THINK_END, *b"answer", EOS]) as s:
            for path in PATHS:
                for more in {}, {"stop": ["zz"], "stop_sequences": ["zz"]}:
                    status, raw = s.request(path, dict(ASK, **more))
                    assert status == 500 and json.loads(raw)["error"]["message"], (path, status, raw)
                events = s.stream(path, ASK)
                assert events[-1]["error"]["message"], (path, events)
                if path == "/v1/responses":
                    assert [e.get("sequence_number") for e in events] == list(range(len(events)))
                assert not any(e.get("type") in ("message_stop", "response.completed") for e in events), events
                assert not any(c.get("finish_reason") for e in events for c in e.get("choices", [])), events
    finally:
        del os.environ["FAKE_FAIL_AFTER"]


def test_before_the_first_token():
    check(0)


def test_in_the_middle():
    check(4)


def test_shutdown_mid_reply():
    for path in PATHS:
        for stream in False, True:
            with Server([THINK_END, *b"answer" * 30, EOS], delay_ms=15) as s:
                c = http.client.HTTPConnection("localhost", s.port, timeout=5)
                try:
                    c.request("POST", path, json.dumps(dict(ASK, stream=stream)))
                    if stream:
                        r = c.getresponse()
                        # Wait for actual answer text, past any opening events.
                        while True:
                            line = r.readline()
                            assert line, path
                            if b'"a"' in line:
                                break
                    else:
                        for _ in range(200):
                            if s.prompts_file.stat().st_size:
                                break
                            time.sleep(.01)
                        assert s.prompts_file.stat().st_size
                    s.proc.terminate()
                    if stream:
                        tail = r.read()
                        assert b"event: error\ndata: " in tail and b"server_shutdown" in tail, (path, tail)
                        for end in (b"[DONE]", b"message_stop", b"response.completed", b"response.incomplete"):
                            assert end not in tail, (path, tail)
                    else:
                        r = c.getresponse()
                        assert r.status == 503 and json.loads(r.read())["error"]["code"] == "server_shutdown", path
                    assert s.proc.wait(timeout=5) == 0
                finally:
                    c.close()


if __name__ == "__main__":
    run(globals())
