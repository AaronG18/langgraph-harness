"""Regression: curly apostrophes in contractions must not hide a claim.

From the 2026-12-21 issue hunt (tick 10). Real comments typed with typographic
apostrophes were reported ELIGIBLE because the claim patterns only know the
ASCII apostrophe:

    weaviate#14381: "I’d like to work on ..."   (two commenters)
    mem0#8394:      "I’d like to take care of the implementation ..."

The same blind spot weakens the negation guards: "I don’t want to submit a PR"
slipped past the ASCII-only "don't" check.
"""

from __future__ import annotations

from langgraph_harness import detect_soft_claims, triage_issue

CURLY_CLAIMS = [
    "I\u2019d like to work on this issue.",
    "I\u2019d like to take care of the implementation and submit the patch.",
    "I\u2019ll open a PR shortly.",
    "I\u2019m working on this now.",
]


def test_curly_apostrophe_claims_are_detected():
    for text in CURLY_CLAIMS:
        claims = detect_soft_claims(text)

        assert any(s.kind == "soft_claim" for s in claims), text


def test_curly_evidence_keeps_the_original_wording():
    claims = detect_soft_claims(CURLY_CLAIMS[0])

    assert claims
    assert "\u2019" in claims[0].evidence
    assert "'" not in claims[0].evidence


def test_curly_negation_stays_a_non_claim():
    for text in (
        "I don\u2019t want to submit a PR, feel free to take it.",
        "Don\u2019t assign me to this, feel free to take it.",
    ):
        assert not any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_curly_claim_blocks_triage():
    verdict = triage_issue(issue_number=14381, comments=[CURLY_CLAIMS[0]])

    assert not verdict.eligible
    assert any(s.kind == "soft_claim" for s in verdict.blockers)


def test_ascii_claim_evidence_is_unchanged():
    claims = detect_soft_claims("I'd like to work on this issue.")

    assert claims and claims[0].evidence == "I'd like to work on"
