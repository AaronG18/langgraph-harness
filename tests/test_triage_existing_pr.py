"""Regression: a real PR that references an issue blocks triage at ANY offset.

Collected from the 2026-12-21 issue hunt. detect_placeholder_pr() only flags
issue+1/+2, so real PRs at +3/+5/+7/+9/+30 were reported as ELIGIBLE even
though the caller had already found an open PR for them.
"""

from __future__ import annotations

from langgraph_harness import detect_existing_pr, detect_soft_claims, triage_issue

# (issue, real open PR numbers that reference it) from the hunt
REAL_OFFSET_CASES = [
    (3896, [3903]),  # RDFLib#3896 -> PR #3903 (+7)
    (3895, [3898]),  # RDFLib#3895 -> PR #3898 (+3)
    (3886, [3891]),  # RDFLib#3886 -> PR #3891 (+5)
    (8386, [8416]),  # mem0#8386 -> PR #8416 (+30)
    (3252, [3261]),  # smolagents#3252 -> PR #3261 (+9)
]


def test_existing_pr_at_arbitrary_offset_blocks_triage():
    for issue, prs in REAL_OFFSET_CASES:
        verdict = triage_issue(issue_number=issue, pr_numbers=prs)
        assert not verdict.eligible, (issue, prs)
        assert any(s.kind == "existing_pr" for s in verdict.blockers), (issue, prs)


def test_placeholder_kind_is_kept_for_plus_one_and_two():
    for pr in (101, 102):
        verdict = triage_issue(issue_number=100, pr_numbers=[pr])
        assert any(s.kind == "placeholder_pr" for s in verdict.blockers)
        assert not any(s.kind == "existing_pr" for s in verdict.blockers)


def test_existing_pr_deduplicates_and_ignores_junk():
    signals = detect_existing_pr(100, [103, 103, "104", None, True, 100])

    assert len(signals) == 1
    assert "103" in signals[0].evidence


def test_existing_pr_accepts_single_int():
    signals = detect_existing_pr(100, 107)

    assert len(signals) == 1
    assert signals[0].kind == "existing_pr"


def test_posted_pr_claim_phrasings_are_detected():
    # Real comment fragments missed by the previous claim patterns.
    for text in (
        "Draft PR #8257 addresses overlapping metadata and text updates.",
        "Opened #7395 with a minimal test-only fix for the symlink case.",
        "PR #8416 fixes the memory text on update.",
    ):
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_no_pr_means_no_existing_pr_signal():
    assert detect_existing_pr(100, []) == ()
    assert detect_existing_pr(100, None) == ()
