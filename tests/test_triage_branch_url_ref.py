"""GitHub tree/compare links only evidence a posted branch when they point at one.

A tree link to a commit sha (qdrant CI templates, #11503/#11777) or to a default
branch path such as tree/main/examples/... (openai-agents#6833/#6875,
semantic-kernel#14032) is not a fix someone prepared; the old pattern flagged
every tree/compare URL as a ready fix branch.
"""

from __future__ import annotations

import pytest

from langgraph_harness.triage import detect_soft_claims, triage_issue


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/qdrant/qdrant/tree/208c58bf5c6b76e067557acff9fa33d76da334dd",
        "https://github.com/qdrant/qdrant/tree/636e53de6bd4be5cf2b688c1fb0a6fb6dc046e2e/.github",
        "https://github.com/user/repo/tree/1a2b3c4",
        "https://github.com/openai/openai-agents-python/tree/main/examples/mcp/streamable_http_remote_example",
        "https://github.com/UOR-Foundation/prism/tree/main/uor-addr",
        "https://github.com/MattyIceMatrix/vlc-1/tree/main/examples/third-party/agent-sdks-live",
        "https://github.com/user/repo/tree/master/docs",
        "https://github.com/user/repo/tree/dev/tests",
        "https://github.com/user/repo/tree/HEAD/src",
        "See https://github.com/user/repo/tree/main.",
    ],
)
def test_tree_links_to_sha_or_default_branch_are_not_claims(url: str):
    signals = detect_soft_claims(url)

    assert [s for s in signals if "github.com" in s.evidence] == []


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/Shanmukh-l33t/weaviate/tree/fix/14392-merge-not-found-404",
        "https://github.com/Vardan2210/mem0/tree/fix/8089-ts-llm-sampling-params",
        "https://github.com/user/repo/tree/1234-fix-token-count",
        "https://github.com/weaviate/weaviate/compare/main...Shanmukh-l33t:weaviate:fix/graphql-empty",
    ],
)
def test_tree_links_to_named_branches_and_compare_links_stay_claims(url: str):
    signals = detect_soft_claims(url)

    assert any(s.kind == "soft_claim" and "github.com" in s.evidence for s in signals)


def test_triage_ignores_snapshot_tree_link():
    verdict = triage_issue(
        issue_number=11503,
        body="CI template links github.com/qdrant/qdrant/tree/208c58bf5c6b76e067557acff9fa33d76da334dd to reproduce.",
        repo="qdrant/qdrant",
    )

    assert verdict.eligible
    assert verdict.blockers == ()


def test_triage_ignores_main_path_link_in_comment():
    verdict = triage_issue(
        issue_number=6833,
        body="Bug report.",
        comments=[
            "The example lives at https://github.com/openai/openai-agents-python/tree/main/examples/mcp.",
        ],
        repo="HKUDS/LightRAG",
    )

    assert verdict.eligible
    assert verdict.blockers == ()


def test_triage_keeps_fix_branch_link_as_claim():
    verdict = triage_issue(
        issue_number=14392,
        body="Bug report.",
        comments=[
            "Fix is on github.com/Shanmukh-l33t/weaviate/tree/fix/14392-merge-not-found-404",
        ],
        repo="HKUDS/LightRAG",
    )

    assert not verdict.eligible
    assert any(s.kind == "soft_claim" for s in verdict.blockers)
