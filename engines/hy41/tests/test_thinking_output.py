"""The model's thinking must not be handed to the client as the answer."""
from cpu_server import EOS, THINK_END, Server, run

ASK = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 200}
REPLY = [*b"hmm", THINK_END, *b"answer", EOS]


def test_answer_cut_off_while_thinking():
    with Server(REPLY) as s:
        cut = dict(ASK, max_tokens=2)
        m = s.post("/v1/chat/completions", cut)["choices"][0]["message"]
        assert (m["reasoning_content"], m["content"]) == ("hm", ""), m
        blocks = s.post("/v1/messages", cut)["content"]
        assert blocks == [{"type": "thinking", "thinking": "hm", "signature": ""}]
        m = s.post("/v1/chat/completions", ASK)["choices"][0]["message"]
        assert (m["reasoning_content"], m["content"]) == ("hmm", "answer"), m


def test_no_think_and_plain_completions_are_all_answer():
    with Server([*b"answer", EOS]) as s:
        m = s.post("/v1/chat/completions", dict(ASK, reasoning_effort="no_think"))["choices"][0]["message"]
        assert (m["reasoning_content"], m["content"]) == ("", "answer"), m
        assert s.post("/v1/completions", {"prompt": "q"})["choices"][0]["text"] == "answer"
        blocks = read_blocks(s.stream("/v1/messages", dict(ASK, reasoning_effort="no_think")))
        assert blocks == [("text", "answer")], blocks


def read_blocks(events):
    """Follow the Anthropic stream the way a client does: blocks open, grow and close by index."""
    blocks, is_open = [], False
    for e in events:
        if e["type"] == "content_block_start":
            assert e["index"] == len(blocks) and not is_open, events
            blocks.append((e["content_block"]["type"], ""))
            is_open = True
        elif e["type"] == "content_block_delta":
            kind, text = blocks[e["index"]]
            assert e["delta"]["type"] == kind + "_delta" and is_open, events
            blocks[e["index"]] = (kind, text + e["delta"][kind])
        elif e["type"] == "content_block_stop":
            assert e["index"] == len(blocks) - 1, events
            is_open = False
    assert not is_open
    return blocks


def test_anthropic_stream():
    with Server(REPLY) as s:
        events = s.stream("/v1/messages", ASK)
        assert read_blocks(events) == [("thinking", "hmm"), ("text", "answer")], events
        assert events[0]["message"]["usage"]["input_tokens"] > 0, events[0]
        assert events[-2]["type"] == "message_delta"
        assert events[-2]["usage"] == s.post("/v1/messages", ASK)["usage"]
        events = s.stream("/v1/messages", dict(ASK, max_tokens=2))
        assert read_blocks(events) == [("thinking", "hm")], events


if __name__ == "__main__":
    run(globals())
