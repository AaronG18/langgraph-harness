"""Regression: a PR mentioned as a noun is not an offer to open one.

Collected from the 2026-12-21 issue hunt. openai/openai-agents-python#6852
answers the "Have you searched for related issues?" checklist with

    no open or closed issue or PR covers `OpenAIResponsesCompactionSession` ...

and the old first PR-offer pattern had an optional subject, so the bare
"open ... PR" matched and the body was reported as "author/commenter offered to
submit a PR". The same shape flagged ordinary sentences such as "There is
already an open PR for this", "Please take a look at PR #1234" and "We should
fix the PR template." The subject is now required, so those return nothing
while real first-person and offer lead-ins still match.
"""

from __future__ import annotations

from langgraph_harness import detect_soft_claims, triage_issue


def test_issue_search_checklist_is_not_a_claim():
    body = (
        "- **Have you searched for related issues?** Yes - checked #6423, #6007, "
        "#5329, #5010, and #6163; no open or closed issue or PR covers "
        "`OpenAIResponsesCompactionSession` wiping branches when wrapping "
        "`AdvancedSQLiteSession`."
    )

    assert detect_soft_claims(body) == ()


def test_benign_pr_noun_phrases_are_not_claims():
    for text in (
        "There is already an open PR for this in #1234.",
        "We should fix the PR template.",
        "The fix in PR #99 is unrelated.",
        "This was fixed by an open PR.",
        "I reviewed the open PR yesterday.",
    ):
        assert detect_soft_claims(text) == (), text


def test_take_a_look_at_a_pr_is_not_a_claim():
    for text in (
        "Please take a look at PR #1234 when you get a chance.",
        "Can someone take a look at the PR?",
        "I can take a look at the PR later today.",
    ):
        assert detect_soft_claims(text) == (), text


def test_first_person_pr_offers_are_still_claims():
    for text in (
        "I'd like to submit a PR for this.",
        "I'll open a PR once I have a repro.",
        "I can send a PR for this.",
        "I will open a PR with a regression test.",
        "I'm happy to open a PR.",
    ):
        claims = detect_soft_claims(text)

        assert any(c.kind == "soft_claim" and "PR" in c.evidence for c in claims), text


def test_offer_lead_in_without_i_is_still_a_claim():
    for text in (
        "Happy to open a PR if you want.",
        "Glad to send a PR for this once it is green.",
    ):
        assert any(
            c.kind == "soft_claim" and "PR" in c.evidence
            for c in detect_soft_claims(text)
        ), text


def test_offer_relayed_for_the_reporter_is_still_a_claim():
    text = "Let me know if you'd like me to open a PR with the fix."

    claims = detect_soft_claims(text)

    assert [c.kind for c in claims] == ["soft_claim"]
    assert "open a PR" in claims[0].evidence


def test_checklist_body_does_not_block_triage():
    body = (
        "### Describe the bug\n"
        "Compaction replaces the wrong branch.\n\n"
        "- **Have you searched for related issues?** Yes - checked #6423; "
        "no open or closed issue or PR covers this."
    )

    verdict = triage_issue(
        issue_number=6852,
        body=body,
        pr_numbers=[],
        repo="openai/openai-agents-python",
    )

    assert not any(s.kind == "soft_claim" for s in verdict.signals)
