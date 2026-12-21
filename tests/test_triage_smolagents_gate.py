"""Regression: huggingface/smolagents gates PRs behind issue assignment.

Collected from the 2026-12-21 issue hunt. smolagents added a PR policy check
that auto-closes PRs from authors without write access unless the linked issue
is assigned to the author. It was reported ELIGIBLE by the old gate table.
"""

from __future__ import annotations

from langgraph_harness import check_gated_repo, triage_issue


def test_smolagents_is_a_known_gated_repo():
    signal = check_gated_repo("huggingface/smolagents")

    assert signal is not None
    assert signal.kind == "gated_repo"
    assert "assigned" in signal.reason


def test_smolagents_gate_is_case_insensitive():
    assert check_gated_repo("HuggingFace/Smolagents") is not None


def test_smolagents_issue_is_skipped_by_triage():
    verdict = triage_issue(
        issue_number=3567,
        body="Bug report.",
        repo="huggingface/smolagents",
    )

    assert not verdict.eligible
    assert any(s.kind == "gated_repo" for s in verdict.blockers)


def test_untouched_repo_is_not_gated():
    assert check_gated_repo("HKUDS/LightRAG") is None
