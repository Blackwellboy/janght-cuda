"""Dropping a chat during prefill must leave the engine usable."""
from cpu_engine import run_check


def test_cancel_prefill():
    run_check("cancel-prefill")


if __name__ == "__main__":
    test_cancel_prefill()
