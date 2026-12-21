"""A "Branch:" label or a fix/ slash is only a posted fix branch when it names one.

CI flaky-test reports print "Branch: refs/pull/12267/merge" (qdrant#11503 and
#11566), prose writes "limited to that one branch: - When ..."
(smolagents#3548), and fix/tests appears in "the accompanying fix/tests were
prepared" (ragflow#20194). The old pattern matched the bare words "branch:"
and "fix/..." so each of those was reported as a ready fix branch.
"""

from __future__ import annotations

import pytest

from langgraph_harness.triage import detect_soft_claims, triage_issue


@pytest.mark.parametrize(
    "text",
    [
        "OS: macos-latest  Branch: refs/pull/12267/merge  #12267",
        "Branch: refs/pull/12266/merge",
        "Planned fix, limited to that one branch: - When there is no format specifier, format with an empty spec.",
        "This report and the accompanying fix/tests were prepared with AI assistance.",
        "Branch: main\nWorkflow run 1234",
        "Branch: master",
        "Branch: develop",
        "Branch: 208c58bf5c6b76e067557acff9fa33d76da334dd",
        "Branch: https://github.com/user/repo/tree/main/examples",
    ],
)
def test_metadata_and_prose_are_not_fix_branches(text: str):
    assert detect_soft_claims(text) == ()


@pytest.mark.parametrize(
    "text, fragment",
    [
        (
            "Branch: `fix/hybrid-negative-offset-14354`\nCommit: f9dee5ac",
            "fix/hybrid-negative-offset-14354",
        ),
        (
            "Branch: fix/14392-merge-not-found-404\nCommit: affe53b1",
            "fix/14392-merge-not-found-404",
        ),
        ("Branch: refs/heads/fix/1234-token-count", "fix/1234-token-count"),
        (
            "**Fix.** Branch: https://github.com/user/repo/tree/fix/1234-issue",
            "github.com/user/repo/tree/fix/1234-issue",
        ),
        (
            "Ready on branch `chaitanya0305:fix/run-result-token-usage`.",
            "fix/run-result-token-usage",
        ),
        (
            "A tested fix is on fix/8089-ts-llm-sampling-params.",
            "fix/8089-ts-llm-sampling-params",
        ),
    ],
)
def test_named_branches_stay_claims(text: str, fragment: str):
    signals = detect_soft_claims(text)

    assert signals
    assert any(fragment in s.evidence for s in signals), [s.evidence for s in signals]


def test_triage_ignores_ci_branch_metadata():
    verdict = triage_issue(
        issue_number=11566,
        body=(
            "Flaky test `test_task_stop`\n\n"
            "OS: windows-latest  Branch: refs/pull/12266/merge  #12266"
        ),
        repo="qdrant/qdrant",
    )

    assert verdict.eligible
    assert verdict.blockers == ()


def test_triage_keeps_branch_label_with_real_ref():
    verdict = triage_issue(
        issue_number=14354,
        body="Bug report.",
        comments=[
            (
                "**Branch and commit**\n"
                "Fork repository: https://github.com/Shanmukh-l33t/weaviate\n"
                "Branch: `fix/hybrid-negative-offset-14354`\n"
                "Full commit SHA: `f9dee5ac3a5e334b7f8bda947580d211a3966c8c`"
            )
        ],
    )

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and "fix/hybrid-negative-offset-14354" in s.evidence
        for s in verdict.blockers
    )
