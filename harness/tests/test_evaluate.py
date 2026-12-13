import math

from enpire_aspire.evaluate import compare_markdown, fisher_exact, summarize, wilson
from enpire_aspire.runner import TrialRecord


def test_wilson_matches_reference_values():
    low, high = wilson(8, 10)
    assert math.isclose(low, 0.4902, abs_tol=1e-3) and math.isclose(high, 0.9433, abs_tol=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_fisher_exact_reference_values():
    assert math.isclose(fisher_exact(10, 0, 0, 10), 1.0825e-05, rel_tol=1e-3)
    assert math.isclose(fisher_exact(3, 7, 3, 7), 1.0, rel_tol=1e-9)
    assert math.isclose(fisher_exact(1, 9, 11, 3), 0.0028, abs_tol=2e-4)


def _record(ok, mode="none"):
    return TrialRecord("p", 0, ok, 1.0 if ok else 0.0, mode, 1, "terminated", 0.1)


def test_summary_and_report():
    summary = summarize([_record(True), _record(False, "jammed"), _record(False, "jammed")], task="t")
    assert summary.successes == 1 and summary.failure_modes == {"jammed": 2}
    other = summarize([_record(True)] * 3, task="t")
    other.policy = "q"
    text = compare_markdown([summary, other])
    assert "Fisher p" in text and "`q`" in text
