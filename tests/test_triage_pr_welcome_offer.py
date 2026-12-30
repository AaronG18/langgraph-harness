"""Conditional PR-scope offers found in real 2026-12-30 corpus.

`weaviate/weaviate#14405` commenter asked "Would you welcome a PR scoped to
adding previously absent named vectors through the merge path?" and followed
with "My proposed scope is to ..." and "Does this scope fit ...?". Neither
that nor "Would a PR be welcome?" (smolagents#2771, openai-agents#2940) was
recognised by detect_soft_claims(), so triage_issue() reported ELIGIBLE for
issues whose implementation was already proposed.
"""

from langgraph_harness import detect_soft_claims, triage_issue


def test_would_you_welcome_a_pr_scoped_to():
    text = (
        "Would you welcome a PR scoped to adding previously absent named vectors "
        "through the merge path?\n\nI traced this at 734db69a."
    )
    signals = detect_soft_claims(text)
    assert len(signals) == 1
    assert signals[0].kind == "soft_claim"
    assert "Would you welcome a PR" in signals[0].evidence
    assert "commenter proposed a PR scope" in signals[0].reason
    assert not triage_issue(
        issue_number=14405, body="bug", comments=[text], repo="weaviate/weaviate"
    ).eligible


def test_would_a_pr_be_welcome():
    text = "### Would a PR be welcome?\n\nI am happy to send one, but the shape is a design call."
    signals = detect_soft_claims(text)
    assert any("Would a PR be welcome" in s.evidence for s in signals)
    assert not triage_issue(
        issue_number=2771, body="bug", comments=[text], repo="huggingface/smolagents"
    ).eligible


def test_would_a_pull_request_be_welcome():
    text = "Would a pull request be welcome for this fix?"
    signals = detect_soft_claims(text)
    assert len(signals) == 1
    assert "Would a pull request be welcome" in signals[0].evidence


def test_my_proposed_scope_is_to():
    text = "My proposed scope is to compute the added target names under the existing object lock."
    signals = detect_soft_claims(text)
    assert len(signals) == 1
    assert "My proposed scope is to" in signals[0].evidence


def test_milvus_design_doc_pr_and_assignment():
    text = (
        "3. Would you welcome a design doc PR for this, and could it be assigned to me?"
    )
    signals = detect_soft_claims(text)
    assert signals
    assert not triage_issue(
        issue_number=50922, body="feature", comments=[text], repo="milvus-io/milvus"
    ).eligible


def test_generic_welcome_phrasing_is_not_a_claim():
    """Polite or informational mentions must stay clean."""
    assert not detect_soft_claims("Pull requests welcome!")
    assert not detect_soft_claims("Would you welcome feedback on this design?")
    assert not detect_soft_claims("Would you welcome a new contributor to the project?")
    assert not detect_soft_claims("A PR would be reviewed quickly by the maintainers.")
