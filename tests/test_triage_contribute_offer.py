"""Offers phrased with "contribute" or "put together a fix/PR" are claims too.

The offer patterns listed submit/open/send/work on/take/fix, which missed two
work verbs that real issue threads use. In the 2026-12-21 hunt corpus:

- microsoft/graphrag#2638: "I would like to contribute to this issue."
- weaviate/weaviate#14391: "I'd be happy to contribute a focused fix ..."
- mem0ai/mem0#7391: "We'd be glad to contribute, but ..."
- mem0ai/mem0#8089: "Happy to put together a fix covering all bindings ..."
- networkx/networkx#9153: "I'll put together a quick PR ..."

Each was reported as no claim at all. "put together" only counts when it names
a fix, patch, PR, pull request or solution, so "put together a repro" and
polite "happy to provide ..." replies stay unflagged.
"""

from __future__ import annotations

import pytest

from langgraph_harness.triage import detect_soft_claims, triage_issue


@pytest.mark.parametrize(
    "text, fragment",
    [
        (
            "Hello! I would like to contribute to this issue.",
            "would like to contribute",
        ),
        (
            "I'd be happy to contribute a focused fix with regression tests.",
            "happy to contribute",
        ),
        (
            "We'd be glad to contribute, but it touches core retrieval logic.",
            "glad to contribute",
        ),
        ("I'd love to contribute a patch for this.", "love to contribute"),
        (
            "I'll put together a quick PR to get past these CI failures.",
            "put together a quick pr",
        ),
        (
            "Happy to put together a fix covering all bindings if the scope is accepted.",
            "put together a fix",
        ),
        (
            "I would like to put together a small patch for this.",
            "put together a small patch",
        ),
        ("Glad to put together a PR once the approach is agreed.", "put together a pr"),
    ],
)
def test_contribute_and_put_together_offers_are_claims(text: str, fragment: str):
    signals = detect_soft_claims(text)

    assert signals
    assert any(fragment in s.evidence.lower() for s in signals), [
        s.evidence for s in signals
    ]


@pytest.mark.parametrize(
    "text",
    [
        # mem0#7453: an offer to add an adapter to a comparison, not this issue.
        "Happy to provide an adapter if you want another self-hosted system.",
        # networkx#9148: patches for future security reports.
        "I'm happy to provide patches along with the reports.",
        # openai-agents#6735: raising a follow-up topic.
        'I\'d like to raise "outcome unknown" as a separate follow-up once #6751 lands.',
        # "put together" without a fix/patch/PR target is ordinary work talk.
        "I'd like to put together a minimal repro before we discuss the root cause.",
        "Happy to put together a list of the affected providers.",
        # "help" still has to aim at the change itself.
        "Happy to help put together a test plan.",
        # Not a first-person offer.
        "You can try Streamable HTTP without running a local server.",
    ],
)
def test_other_uses_stay_unflagged(text: str):
    assert detect_soft_claims(text) == ()


def test_triage_flags_we_would_gladly_contribute():
    verdict = triage_issue(
        issue_number=7391,
        body=(
            "A graph-native store with traversal would fit. We'd be glad to "
            "contribute, but it touches core retrieval logic, so it is a bigger "
            "design change."
        ),
        repo="mem0ai/mem0",
    )

    assert not verdict.eligible
    assert any(
        s.kind == "soft_claim" and "glad to contribute" in s.evidence.lower()
        for s in verdict.blockers
    ), [s.evidence for s in verdict.blockers]


def test_triage_keeps_unrelated_provide_offer_eligible():
    verdict = triage_issue(
        issue_number=7453,
        body="The comparison table lists memory backends.",
        comments=[
            "Happy to provide an adapter if you want another self-hosted system."
        ],
        repo="mem0ai/mem0",
    )

    assert verdict.eligible
    assert verdict.blockers == ()
