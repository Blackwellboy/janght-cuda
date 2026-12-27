"""The drafter gets its memory back with a saved chat."""
from cpu_engine import run_check


def test_drafter_memory():
    run_check("drafter-memory")


def test_long_read():
    run_check("long-read")


if __name__ == "__main__":
    test_drafter_memory()
    test_long_read()
