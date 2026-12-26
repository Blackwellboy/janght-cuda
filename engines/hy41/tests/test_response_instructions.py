"""Instructions apply to one Responses turn. The messages still carry over."""
from cpu_server import EOS, Server, run


def test_instruction_scope():
    path = "/v1/responses"
    with Server([*b"first answer", EOS]) as s:
        first = s.post(path, {"input": "first question", "instructions": "one turn only",
                              "reasoning_effort": "no_think"})
        assert "one turn only" in s.prompts()[-1]
        for stream in (False, True):
            for extra in ({"instructions": "updated rule"}, {"instructions": None}, {}):
                body = dict(input="follow up", previous_response_id=first["id"],
                            reasoning_effort="no_think", **extra)
                if stream:
                    reply = s.stream(path, body)[-1]["response"]
                else:
                    reply = s.post(path, body)
                prompt = s.prompts()[-1]
                assert all(t in prompt for t in ("first question", "first answer", "follow up"))
                assert "one turn only" not in prompt, (stream, extra, prompt)
                assert ("updated rule" in prompt) == bool(extra.get("instructions"))
                assert reply["instructions"] == extra.get("instructions")


if __name__ == "__main__":
    run(globals())
