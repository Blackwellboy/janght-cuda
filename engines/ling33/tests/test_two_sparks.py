"""Two Sparks give the reply of one, and every control message has the length the worker waits for."""
from cpu_engine import run_check


def test_two_sparks():
    run_check("two-sparks")


if __name__ == "__main__":
    test_two_sparks()
