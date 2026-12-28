"""A reply isn't cut short when it fills one of the small slots used for several chats at once."""
from cpu_engine import run_check


def test_full_slot():
    run_check("full-slot")


if __name__ == "__main__":
    test_full_slot()
