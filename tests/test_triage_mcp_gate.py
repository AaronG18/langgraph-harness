"""Regression: MCP reference repos are issues-only, and fastmcp is assignment-gated.

Observed 2026-12-13 in the MCP/knowledge-graph hot-issue scan (HARNESS §25):
CONTRIBUTING.md for both ``modelcontextprotocol/servers`` and
``modelcontextprotocol/inspector`` states "We accept issues, not pull requests"
and instructs outside contributors to share the prompt used, not a diff;
``PrefectHQ/fastmcp`` (formerly ``jlowin/fastmcp``) has a require-issue-link
bot that auto-closed PR #7042 because its issue was not assigned. None of the
three were in KNOWN_GATED_REPOS, so triage_issue reported their clean-looking
bug issues as eligible actionable targets.
"""

from __future__ import annotations

import pytest

from langgraph_harness import check_gated_repo, triage_issue


@pytest.mark.parametrize(
    "repo,reason_fragment",
    [
        ("modelcontextprotocol/servers", "issues-only"),
        ("modelcontextprotocol/inspector", "issues-only"),
        ("PrefectHQ/fastmcp", "require-issue-link"),
    ],
)
def test_mcp_and_fastmcp_repos_are_gated(repo: str, reason_fragment: str):
    signal = check_gated_repo(repo)

    assert signal is not None
    assert signal.kind == "gated_repo"
    assert reason_fragment in signal.reason


def test_mcp_gate_is_case_insensitive():
    assert check_gated_repo("ModelContextProtocol/Servers") is not None


def test_mcp_issue_is_skipped_by_triage():
    verdict = triage_issue(
        issue_number=5837,
        body="filesystem: edit_file silently rewrites every non-UTF-8 byte.",
        repo="modelcontextprotocol/servers",
    )

    assert not verdict.eligible
    assert any(s.kind == "gated_repo" for s in verdict.blockers)


def test_unrelated_repo_is_not_gated():
    assert check_gated_repo("neo4j/neo4j") is None
