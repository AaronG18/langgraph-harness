"""Regression: the dative form "assign me" (no "to") is a real work claim.

Collected from the 2026-12-21 issue hunt (tick 6). Chroma#8097's comment said
"could you assign me or give a go-ahead?" and other issues used "Can you assign
me?". Every assignment pattern in detect_soft_claims required "assign ... to
me", so these reservations were reported ELIGIBLE — a false negative that could
make an agent race an issue already claimed.
"""

from __future__ import annotations

from langgraph_harness import detect_soft_claims, triage_issue

# Real/adapted fragments from the hunt: all are affirmative "assign me" claims.
DATIVE_CLAIMS = [
    # chroma-core/chroma#8097 comment, verbatim lead clause
    "could you assign me or give a go-ahead? if you would rather I not, let me know.",
    "Can you assign me? I have a patch ready.",
    "Could you please assign me to this issue?",
    "Hi, please assign me, I'd like to work on it.",
]


def test_dative_assign_me_is_a_soft_claim():
    for text in DATIVE_CLAIMS:
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_dative_assign_me_blocks_triage():
    for text in DATIVE_CLAIMS:
        verdict = triage_issue(issue_number=1, body=text)
        assert not verdict.eligible, text
        assert any(s.kind == "soft_claim" for s in verdict.blockers), text


def test_negated_assign_me_is_not_a_claim():
    # A negation immediately before "assign me" must stay a non-claim.
    assert not any(
        s.kind == "soft_claim"
        for s in detect_soft_claims("Don't assign me to this, feel free to take it.")
    )
