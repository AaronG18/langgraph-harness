"""A polite "happy to help" is not a reservation to work on the issue.

The conditional-offer pattern listed "help" next to fix/work/take, so any
"happy to help ..." reply was reported as an offer to fix the issue. In the
2026-12-21 hunt corpus that flagged weaviate#14385 ("happy to help test"),
mem0#7453 ("happy to help wire one up") and openai-agents#6735
("Happy to help test those two cases"). Help only signals intent when it is
aimed at the change itself ("help fix", "help with the fix").
"""

from __future__ import annotations

import pytest

from langgraph_harness.triage import detect_soft_claims, triage_issue


@pytest.mark.parametrize(
    "text",
    [
        "I'm fine either way — happy to help test.",
        "The validator is in the repo — happy to help wire one up and publish the row.",
        "Thanks for the feedback! Happy to help test those two cases when the follow-up issue opens.",
        "Happy to help.",
        "Glad to help review the PR once it is up.",
        "Happy to help with the PR review.",
        "Happy to help answer questions in this thread.",
    ],
)
def test_polite_help_replies_are_not_claims(text: str):
    assert detect_soft_claims(text) == ()


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("I would be happy to fix this if assigned.", "happy to fix"),
        ("I'm happy to help fix this.", "happy to help fix"),
        ("Happy to help with the fix.", "happy to help with the fix"),
        ("Glad to help resolve this issue.", "glad to help resolve"),
        ("Willing to help prepare a patch.", "willing to help prepare"),
        ("Happy to help submit the change.", "happy to help submit"),
        ("Happy to help open a PR for this.", "happy to help open"),
        ("I'm glad to work on it.", "glad to work"),
    ],
)
def test_help_aimed_at_the_change_stays_a_claim(text: str, fragment: str):
    signals = detect_soft_claims(text)

    assert signals
    assert any(fragment in s.evidence.lower() for s in signals), [
        s.evidence for s in signals
    ]


def test_triage_ignores_polite_help_comment():
    verdict = triage_issue(
        issue_number=14385,
        body="bm25/hybrid groupBy drops objects whose grouping property is null.",
        comments=[
            "Happy to help test a branch if one lands.",
            "I'm fine either way — happy to help test.",
        ],
        repo="weaviate/weaviate",
    )

    assert verdict.eligible
    assert verdict.blockers == ()


def test_triage_keeps_conditional_fix_offer():
    verdict = triage_issue(
        issue_number=3566,
        body="Parallel tool calls are lost when one raises. Happy to fix if assigned.",
        repo="huggingface/smolagents",
    )

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and s.evidence == "Happy to fix"
        for s in verdict.blockers
    ), [s.evidence for s in verdict.blockers]
