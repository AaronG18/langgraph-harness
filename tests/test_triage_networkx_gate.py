"""Regression: networkx gates AI-authored PRs under its contribution policy.

Observed 2026-12-22 in the issue hunt: our fix for networkx/networkx#9161
went out as PR #9162, passed 41/41 CI check-runs and was closed unmerged by a
maintainer within minutes with no review comment. networkx CONTRIBUTING.md
documents an Automated Contributions Policy allowing maintainers to close
PRs authored by automated tools. The old KNOWN_GATED_REPOS table still
reported networkx issues as clean targets.
"""

from __future__ import annotations

from langgraph_harness import check_gated_repo, triage_issue


def test_networkx_is_a_known_gated_repo():
    signal = check_gated_repo("networkx/networkx")

    assert signal is not None
    assert signal.kind == "gated_repo"
    assert "Automated Contributions Policy" in signal.reason


def test_networkx_gate_is_case_insensitive():
    assert check_gated_repo("NetworkX/NetworkX") is not None


def test_networkx_issue_is_skipped_by_triage():
    verdict = triage_issue(
        issue_number=9161,
        body="graph_edit_distance returns 0 for a root self-loop.",
        repo="networkx/networkx",
    )

    assert not verdict.eligible
    assert any(s.kind == "gated_repo" for s in verdict.blockers)


def test_unrelated_repo_is_not_gated():
    assert check_gated_repo("RDFLib/rdflib") is None
