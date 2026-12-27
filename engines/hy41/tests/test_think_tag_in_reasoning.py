"""With response_format, thinking that only mentions "</think>" must not be taken for the end of the thinking."""
import json

from cpu_server import EOS, THINK_END, Server, run


def test_mention():
    with Server([*b"strip </think> first", THINK_END, *b'{"ok":1}', EOS]) as s:
        ask = {"messages": [{"role": "user", "content": "q"}], "response_format": {"type": "json_object"}}
        m = s.post("/v1/chat/completions", ask)["choices"][0]["message"]
        assert m["reasoning_content"] == "strip </think> first", m
        assert json.loads(m["content"]) == {"ok": 1}, m


def test_literal_tags_in_the_answer():
    # The prompt already closed thinking. The whole answer belongs to the client,
    # even if the model uses the actual tag token in an example.
    answer = 'Use </think:opensource> here.'
    ask = {"messages": [{"role": "user", "content": "Show the closing tag."}], "reasoning_effort": "none"}
    with Server([*b"Use ", THINK_END, *b" here.", EOS]) as s:
        path = "/v1/chat/completions"
        m = s.post(path, ask)["choices"][0]["message"]
        assert (m["content"], m["reasoning_content"]) == (answer, "")
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in s.stream(path, ask)) == answer
        assert s.post("/v1/messages", ask)["content"] == [{"type": "text", "text": answer}]
        r = s.post("/v1/responses", {"input": "Show the closing tag.", "reasoning": {"effort": "none"}})
        assert r["output_text"] == answer
        s.post("/v1/responses", {"previous_response_id": r["id"], "input": "Explain it."})
        assert answer in s.prompts()[-1]


def test_quoted_tag_before_the_real_end():
    # Ordinary tokens can spell the tag without closing the thinking block.
    thought = "Quote </think:opensource> in JSON."
    answer = '{"tag":"</think:opensource>"}'
    ask = {"messages": [{"role": "user", "content": "Give the tag as JSON."}]}
    path = "/v1/chat/completions"
    with Server([*thought.encode(), THINK_END, *answer.encode(), EOS]) as s:
        for body in (ask, dict(ask, response_format={"type": "json_object"})):
            m = s.post(path, body)["choices"][0]["message"]
            assert (m["reasoning_content"], m["content"]) == (thought, answer)
            deltas = [e["choices"][0]["delta"] for e in s.stream(path, body)]
            assert "".join(d.get("reasoning_content", "") for d in deltas) == thought
            assert "".join(d.get("content", "") for d in deltas) == answer


if __name__ == "__main__":
    run(globals())
