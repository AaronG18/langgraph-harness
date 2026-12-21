"""Claims that spell out "pull request" or answer the issue-form question.

Two apache/jena issues filed 2026-12-21 (apache/jena#4576 and #4577) were
reported ELIGIBLE by the triage helper although the reporter had answered
the issue-form question "Are you interested in making a pull request?" /
"Are you interested in contributing a solution yourself?" with "Yes, if the
change is welcome". The template pattern only knew the abbreviation "PR"
before a colon, so the spelled-out wording and the question-mark/blank-line
layout produced no signal.

The same abbreviation assumption hid three offers in the hunt corpus:

- apache/jena style offers such as "Happy to open the documentation pull
  request once you say which mapping you want" (semantic-kernel#15059);
- "If the issue is accepted, I can raise a PR with the implementation."
  (mem0#8089) — the offer verb list lacked "raise";
- "so I can open the pull request?" (smolagents#3548).

Texts that only mention a pull request, or offer something other than the
change (patches for a disclosure report, a code review), stay unflagged.
"""

from __future__ import annotations

import pytest
from langgraph_harness.triage import detect_soft_claims, triage_issue

JENA_4576 = (
    "### Are you interested in making a pull request?\n\nYes, if the change is welcome."
)
JENA_4577 = (
    "### Are you interested in contributing a solution yourself?\n\n"
    "Yes, if the change is welcome."
)


@pytest.mark.parametrize(
    "text, fragment",
    [
        (JENA_4576, "making a pull request"),
        (JENA_4577, "contributing a solution"),
        (
            "Happy to open the documentation pull request once you say which mapping you want.",
            "open the documentation pull request",
        ),
        (
            "If the issue is accepted, I can raise a PR with the implementation.",
            "raise a PR",
        ),
        (
            "assign it to me so I can open the pull request?",
            "open the pull request",
        ),
        # The colon form the helper already knew keeps working.
        ("interested in making a PR: Yes", "PR: Yes"),
    ],
)
def test_pull_request_spelled_out_is_a_claim(text: str, fragment: str):
    signals = detect_soft_claims(text)

    assert signals
    assert any(fragment in s.evidence for s in signals), [s.evidence for s in signals]


@pytest.mark.parametrize(
    "text",
    [
        "Are you interested in making a pull request? No, just reporting.",
        "If you are interested in submitting a pull request, read CONTRIBUTING.md first.",
        "I'm happy to provide patches along with the reports.",
        "The pull request template asks for a test plan.",
        "You can open a pull request after signing the CLA.",
        "I'd like to review the pull request before merge.",
    ],
)
def test_pull_request_mentions_stay_unflagged(text: str):
    assert detect_soft_claims(text) == ()


def test_triage_flags_jena_template_answer():
    verdict = triage_issue(issue_number=4576, body=JENA_4576, repo="apache/jena")

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim"
        and s.reason == "issue template marks interest in a PR"
        and "pull request" in s.evidence
        for s in verdict.blockers
    ), [s.format() for s in verdict.blockers]


def test_triage_flags_contributing_solution_answer():
    verdict = triage_issue(issue_number=4577, body=JENA_4577, repo="apache/jena")

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and "solution" in s.evidence for s in verdict.blockers
    ), [s.format() for s in verdict.blockers]
