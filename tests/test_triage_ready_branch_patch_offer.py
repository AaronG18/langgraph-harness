"""A ready branch and an offer to submit a patch are claims too.

Two phrasings from the 2026-12-21 issue hunt corpus produced no signal:

- mem0ai/mem0#7393: "If you want the fix, the branch is ready and reopening
  takes a click" — only PR/fix/patch readiness was recognised, not a branch.
- mem0ai/mem0#8398: "I can submit the patch and tests." — the offer pattern
  looked for the noun "PR", so "submit the patch" slipped through.

A ready-state phrase under a conditional lead-in ("Once the branch is ready,
CI will run ...") only describes a future state, so it stays unflagged, while
"the branch is ready" on its own is a claim.
"""

from __future__ import annotations

import pytest

from langgraph_harness.triage import detect_soft_claims, triage_issue


@pytest.mark.parametrize(
    "text, fragment",
    [
        (
            "If you want the fix, the branch is ready and reopening takes a click.",
            "branch is ready",
        ),
        ("My branch is ready and includes a regression test.", "branch is ready"),
        (
            "The scope looks right. I can submit the patch and tests.",
            "submit the patch",
        ),
        (
            "I'd be happy to send a patch once the approach is agreed.",
            "send a patch",
        ),
        (
            "Once it is agreed I can open a patch for the parser.",
            "open a patch",
        ),
    ],
)
def test_ready_branch_and_patch_offers_are_claims(text: str, fragment: str):
    signals = detect_soft_claims(text)

    assert signals
    assert any(fragment in s.evidence.lower() for s in signals), [
        s.evidence for s in signals
    ]


@pytest.mark.parametrize(
    "text",
    [
        # A conditional future state, not a branch someone has prepared.
        "Once the branch is ready, CI will run the full matrix.",
        "When the fix is ready, a maintainer will merge it.",
        "After the branch is ready I will ask for a review.",
        # "patch" is the target only after an offer verb, not any mention.
        "The patch applies cleanly to main.",
        # Other verbs and targets stay out of the offer pattern.
        "I can submit the form and the page reloads.",
        "We should patch the parser before the next release.",
    ],
)
def test_non_claims_stay_unflagged(text: str):
    assert detect_soft_claims(text) == ()


def test_intent_under_when_is_still_a_claim():
    # The conditional guard only covers "fix/patch/branch is ready"; an offer
    # announced with "when" is still a claim.
    signals = detect_soft_claims("I'll tag you when I open a PR.")

    assert signals
    assert any("open a PR" in s.evidence for s in signals), [
        s.evidence for s in signals
    ]


def test_triage_flags_ready_branch_issue():
    verdict = triage_issue(
        issue_number=7393,
        body=("If you want the fix, the branch is ready and reopening takes a click."),
        repo="mem0ai/mem0",
    )

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and s.evidence == "branch is ready"
        for s in verdict.blockers
    ), [s.evidence for s in verdict.blockers]


def test_triage_flags_submit_patch_offer():
    verdict = triage_issue(
        issue_number=8398,
        body="If this scope looks right, I can submit the patch and tests.",
        repo="mem0ai/mem0",
    )

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and s.evidence == "I can submit the patch"
        for s in verdict.blockers
    ), [s.evidence for s in verdict.blockers]


def test_triage_keeps_conditional_branch_issue_eligible():
    verdict = triage_issue(
        issue_number=1,
        body="The retry loop drops the last error. Once the branch is ready, CI runs.",
        repo="mem0ai/mem0",
    )

    assert verdict.eligible
    assert verdict.blockers == ()
