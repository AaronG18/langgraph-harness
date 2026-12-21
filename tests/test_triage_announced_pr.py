"""Regression: work announced by PR number is a claim.

Collected from the 2026-12-21 issue hunt. On infiniflow/ragflow#23055 two
commenters announced implementations they had already pushed, and neither was
the word "PR" anywhere in the sentence:

- "I've implemented the Go equivalent of the proposed Python fix in #23140."
- "Update on my Python implementation: I opened #23177 against `main` ..."

detect_soft_claims() returned nothing for both, so triage still reported an
issue with posted implementations as eligible.
"""

from __future__ import annotations

from langgraph_harness import detect_soft_claims, triage_issue


def test_implemented_fix_referenced_by_number_is_a_claim():
    text = (
        "I've implemented the Go equivalent of the proposed Python fix in #23140. "
        "The approach matches the issue's design: a `mergeBreak` sentinel is inserted "
        "wherever `Pretoken` removes a stop word."
    )

    claims = detect_soft_claims(text)

    assert [c.kind for c in claims] == ["soft_claim"]
    assert "#23140" in claims[0].evidence


def test_self_opened_pr_number_is_a_claim():
    text = (
        "Update on my Python implementation: I opened #23177 against `main` based on "
        "v0.27.2, but have now closed it."
    )

    claims = detect_soft_claims(text)

    assert [c.kind for c in claims] == ["soft_claim"]
    assert "#23177" in claims[0].evidence


def test_issue_with_announced_implementation_is_not_eligible():
    verdict = triage_issue(
        issue_number=23055,
        body="FulltextQueryer builds a phrase spanning removed stop words.",
        comments=[
            "I've implemented the Go equivalent of the proposed Python fix in #23140."
        ],
        repo="infiniflow/ragflow",
    )

    assert not verdict.eligible
    assert any(s.kind == "soft_claim" for s in verdict.blockers)


def test_opening_a_file_or_window_is_not_a_claim():
    for text in (
        "I opened the dashboard and the table shows the wrong count.",
        "I opened a support ticket with the vendor, see their portal.",
        "I pushed the button and the request still returns 500.",
    ):
        assert detect_soft_claims(text) == ()


def test_implementation_without_a_number_reference_is_not_a_claim():
    for text in (
        "I have implemented a custom store in my fork and the error is at line 12.",
        "I've implemented a workaround in my app, but the bug is still there.",
        "I opened an issue about the docs earlier.",
    ):
        assert detect_soft_claims(text) == ()


def test_denied_implementation_is_not_a_claim():
    assert detect_soft_claims("I have not implemented anything in #23140.") == ()
