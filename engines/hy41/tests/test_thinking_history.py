"""Replay an ordinary answer on the CPU server, with and without tools available."""
from cpu_server import EOS, THINK_END, Server, run


def check_history(path, tool):
    first = {"role": "user", "content": "Check"}
    follow = {"role": "user", "content": "Explain"}
    for tools in ([tool], []):
        reply = [*b"plan", THINK_END, *b"OK", EOS]
        with Server(reply) as s:
            ask = dict(messages=[first], tools=tools, max_tokens=32)
            result = s.post(path, ask)
            if "choices" in result:
                answer = result["choices"][0]["message"]
            else:
                answer = {"role": "assistant", "content": result["content"]}
            ask["messages"] = [first, answer, follow]
            s.post(path, ask)
            # Tools offered, even if unused, make the full turn reusable.
            before, after = [list(map(int, row.split())) for row in s.prompts_file.read_text().splitlines()]
            expected = reply if tools else [THINK_END, *b"OK", EOS]
            assert after[:len(before) + len(expected)] == before + expected, tools
            s.post(path, dict(ask, reasoning_effort="no_think"))
            assert "<think:opensource></think:opensource>OK" in s.prompts()[-1]


def test_chat_history():
    fn = {"name": "lookup", "parameters": {"type": "object"}}
    check_history("/v1/chat/completions", {"type": "function", "function": fn})


def test_message_history():
    check_history("/v1/messages", {"name": "lookup", "input_schema": {"type": "object"}})


if __name__ == "__main__":
    run(globals())
