"""The last SSE event must agree with the actual response and its stored copy."""
import json
from cpu_server import EOS, Server, run


def test_response_limit_event():
    path = "/v1/responses"
    with Server([*b"answer", EOS]) as s:
        for options, status, text in [({}, "completed", "answer"),
                                      ({"stop": "wer"}, "completed", "ans"),
                                      ({"max_output_tokens": 3}, "incomplete", "ans")]:
            req = dict(input="question", reasoning_effort="no_think", **options)
            whole = s.post(path, req)
            code, raw = s.request(path, dict(req, stream=True))
            assert code == 200
            frames = raw.decode().strip().split("\n\n")
            for number, frame in enumerate(frames):
                event, data = frame.splitlines()
                last = json.loads(data[len("data: "):])
                assert last.get("sequence_number") == number, last
            reply = last["response"]
            assert reply["output_text"] == whole["output_text"] == text
            assert reply["status"] == whole["status"] == status
            assert event == "event: response." + status, (event, status)
            assert last["type"] == "response." + status
            code, raw = s.request(path + "/" + reply["id"])
            assert code == 200 and json.loads(raw) == reply


def test_large_output_limit():
    path = "/v1/responses"
    limit = 2**32
    with Server([*b"answer", EOS], args=["--max-seq", "4096"]) as s:
        ask = dict(input="Question", reasoning_effort="no_think")
        first = s.post(path, ask)
        assert first["output_text"] == "answer"
        follow = dict(ask, previous_response_id=first["id"], max_output_tokens=limit)
        room = 4096 - s.post(path, dict(follow, max_output_tokens=2))["usage"]["input_tokens"]
        for extra, expected, status in ((0, "answer", "completed"), (room - 1, "a", "incomplete")):
            body = dict(follow, input=ask["input"] + "x" * extra)
            whole = s.post(path, body)
            events = s.stream(path, body)
            for reply in (whole, events[-1]["response"]):
                assert (reply["output_text"], reply["status"]) == (expected, status)
                assert reply["max_output_tokens"] == limit
                assert json.loads(s.request(path + "/" + reply["id"])[1]) == reply
            assert events[0]["response"]["max_output_tokens"] == limit


if __name__ == "__main__":
    run(globals())
