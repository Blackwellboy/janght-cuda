"""A prompt or a system prompt that was read before is not read again."""
from cpu_engine import run_check


def test_prompt_reuse():
    run_check("prompt-reuse")


def test_one_turn_line():
    run_check("one-turn-line")


if __name__ == "__main__":
    test_prompt_reuse()
    test_one_turn_line()
