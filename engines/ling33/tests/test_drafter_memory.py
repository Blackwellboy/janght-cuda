"""The drafter gets its memory back with a saved chat."""
from cpu_engine import run_check


def test_drafter_memory():
    run_check("drafter-memory")


if __name__ == "__main__":
    test_drafter_memory()
