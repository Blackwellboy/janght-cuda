"""A reply can draft again after the other chat leaves, also with sampling."""
import pytest

from cpu_engine import run_check


@pytest.mark.parametrize("check", ["resume-draft", "resume-draft-sampled"])
def test_resume_draft(check):
    run_check(check)
