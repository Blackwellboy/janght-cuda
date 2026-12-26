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
            event, data = raw.decode().strip().split("\n\n")[-1].splitlines()
            last = json.loads(data[len("data: "):])
            reply = last["response"]
            assert reply["output_text"] == whole["output_text"] == text
            assert reply["status"] == whole["status"] == status
            assert event == "event: response." + status, (event, status)
            assert last["type"] == "response." + status
            code, raw = s.request(path + "/" + reply["id"])
            assert code == 200 and json.loads(raw) == reply


if __name__ == "__main__":
    run(globals())
