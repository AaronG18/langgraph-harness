"""Real-corpus regressions collected in the 2026-12-27 review.

Three independent findings from the hunt notes and this session:

1. ``detect_soft_decline`` only knew the abbreviation "PR" before a colon,
   while Apache Jena's issue form spells out "pull request" and "solution"
   after a question mark and a blank line. A reporter's "No" therefore left
   no evidence at all, although it is the strongest possible clean-target
   signal. The Yes side was already covered by the claim patterns.

2. The hunt notes claimed qdrant/qdrant#12243's "I'd be happy to take it on"
   was still an unflagged claim phrasing. Feeding the real text to the
   current detector shows it IS flagged (two claim signals). Encoding this
   as a test stops the stale note from turning into a fabricated "fix".

3. A real collection error from this session (``meteorjson`` missing in the
   optional SQLite store) must be classified as environment-only, never as a
   logic bug, so a hunt does not chase an un-installable dependency.
"""

from __future__ import annotations

import pytest

from langgraph_harness import (
    classify_test_failure,
    detect_soft_claims,
    detect_soft_decline,
    triage_issue,
)

JENA_PR_NO = "### Are you interested in making a pull request?\n\nNo"
JENA_SOLUTION_NO = "### Are you interested in contributing a solution yourself?\n\nNo"
JENA_PR_YES = (
    "### Are you interested in making a pull request?\n\nYes, if the change is welcome."
)
ABBREVIATION_NO = "Are you interested in making a PR: No"

QDRANT_12243 = "I'd like to work on this issue ... I'd be happy to take it on"
QDRANT_SHORT = "I'd be happy to take it on"

REAL_ENV_LOG = (
    "ERROR tests/test_production_integration.py\n"
    "E   ModuleNotFoundError: No module named 'meteorjson'\n"
    "!!! Interrupted: 1 error during collection !!!"
)


@pytest.mark.parametrize(
    "text",
    [JENA_PR_NO, JENA_SOLUTION_NO, ABBREVIATION_NO],
)
def test_spelled_out_template_no_is_recorded(text: str):
    signal = detect_soft_decline(text)

    assert signal is not None
    assert signal.kind == "soft_decline"
    assert "No" in signal.evidence
    assert signal.evidence in text  # verbatim slice, not a paraphrase


@pytest.mark.parametrize(
    "text",
    [
        JENA_PR_YES,
        "The pull request template asks for a test plan.",
        "No, I only reported the behaviour.",
        "If you are interested in submitting a pull request, read CONTRIBUTING.md first.",
    ],
)
def test_non_declines_stay_unflagged(text: str):
    assert detect_soft_decline(text) is None


def test_decline_is_evidence_not_a_blocker():
    verdict = triage_issue(issue_number=4576, body=JENA_PR_NO, repo="apache/jena")

    assert verdict.eligible
    assert any(s.kind == "soft_decline" for s in verdict.signals)
    assert verdict.blockers == ()


def test_typographic_apostrophes_do_not_hide_a_decline():
    text = "I don’t want to make a PR, and interested in making a pull request?\n\nNo"
    signal = detect_soft_decline(text)

    assert signal is not None
    assert "pull request" in signal.evidence


@pytest.mark.parametrize("text", [QDRANT_12243, QDRANT_SHORT])
def test_qdrant_take_it_on_phrasing_is_already_a_claim(text: str):
    signals = detect_soft_claims(text)

    assert signals
    assert all(s.kind == "soft_claim" for s in signals)
    assert not triage_issue(
        issue_number=12243, body=text, repo="qdrant/qdrant"
    ).eligible


def test_real_collection_error_is_environment_only():
    signal = classify_test_failure(REAL_ENV_LOG)

    assert signal is not None
    assert signal.kind == "environment_only:missing_dependency"
    assert signal.evidence == "ModuleNotFoundError"


def test_real_collection_error_does_not_change_a_clean_verdict():
    verdict = triage_issue(
        issue_number=1,
        body="A reproducible bug.",
        repo="HKUDS/LightRAG",
        test_log=REAL_ENV_LOG,
    )

    assert verdict.eligible
    assert any(s.kind.startswith("environment_only") for s in verdict.signals)
