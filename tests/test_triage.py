"""Issue triage heuristics distilled from repeated OSS issue hunts."""

from __future__ import annotations

import json

from langgraph_harness import (
    check_gated_repo,
    classify_test_failure,
    detect_placeholder_pr,
    detect_soft_claims,
    detect_soft_decline,
    triage_issue,
)
from langgraph_harness.cli import EXIT_OK, EXIT_VIOLATION, main

# --- soft claims -----------------------------------------------------------


def test_detects_offer_to_submit_pr():
    signals = detect_soft_claims("I'd like to submit a PR for this.")

    assert any(s.kind == "soft_claim" for s in signals)
    assert any("submit a PR" in s.evidence for s in signals)


def test_detects_assign_request_and_existing_fix():
    assert any(
        s.kind == "soft_claim" for s in detect_soft_claims("Please assign this to me.")
    )
    assert any(
        s.kind == "soft_claim" for s in detect_soft_claims("I have a fix ready.")
    )
    assert any(s.kind == "soft_claim" for s in detect_soft_claims("patch attached"))


def test_negation_does_not_count_as_claim():
    # "I don't want to submit a PR" must not be read as a claim.
    signals = detect_soft_claims("I don't want to submit a PR, feel free to take it.")

    assert not any("submit a PR" in s.evidence for s in signals)


def test_plain_bug_report_has_no_claim():
    assert (
        detect_soft_claims("Steps to reproduce:\n1. call foo()\n2. see ValueError")
        == ()
    )


def test_direct_work_intent_without_pr_word_is_a_claim():
    # Real hunts: most claims never say "PR". Each is a soft reservation.
    for text in (
        "Hi, I would like to fix this. I confirmed the bug on current main.",
        "I would like to work on this. The root cause looks like ...",
        "I'd like to take this issue, I already have a ready fix with tests.",
        "I can take this one ！ I've root-caused it and have a verified fix.",
    ):
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_conditional_offer_to_work_if_assigned_is_a_claim():
    # The exact phrasing from smolagents#3566 that the first scan missed.
    for text in (
        "Happy to fix if assigned.",
        "I would be happy to fix this if assigned.",
        "I can take this if a maintainer assigns me.",
        "I would like to work on this if assigned.",
    ):
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_assign_this_issue_to_me_is_a_claim():
    for text in (
        "Could you assign this issue to me for a small change and regression test?",
        "please validate this issue and assign it to @someone so the PR can proceed",
    ):
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_posted_fix_branch_is_a_claim():
    for text in (
        "Branch: https://github.com/user/repo/tree/fix/1234-issue",
        "https://github.com/user/repo/compare/main...user:fix/8398-memory-order",
        "I pushed a focused fix branch with this change.",
    ):
        assert any(s.kind == "soft_claim" for s in detect_soft_claims(text)), text


def test_reproduced_locally_is_a_claim():
    text = "Hi, I reproduced this locally with tokenizers 1.0.0 and can confirm."
    assert any(s.kind == "soft_claim" for s in detect_soft_claims(text))


def test_negation_inside_fragment_is_not_a_claim():
    # "feel free to take it" is an invitation to others, not a claim — the
    # negation sits inside the matched fragment, not before it.
    verdict_signals = detect_soft_claims(
        "feel free to take it, I do not want to submit a PR"
    )
    assert not any(
        "submit a PR" in s.evidence or "take it" in s.evidence for s in verdict_signals
    )


def test_soft_decline():
    decline = detect_soft_decline("Are you interested in making a PR? No")

    assert decline is not None
    assert decline.kind == "soft_decline"
    assert detect_soft_decline("interested in making a PR: Yes") is None


# --- placeholder PRs -------------------------------------------------------


def test_flags_issue_plus_one_pr():
    signal = detect_placeholder_pr(5467, [5468])

    assert signal is not None
    assert signal.kind == "placeholder_pr"
    assert "5468" in signal.evidence


def test_flags_issue_plus_two_and_ignores_far_numbers():
    assert detect_placeholder_pr(100, [102]) is not None
    assert detect_placeholder_pr(100, [150]) is None
    assert detect_placeholder_pr(100, []) is None


def test_placeholder_accepts_single_int_and_ignores_junk():
    assert detect_placeholder_pr(10, 11) is not None
    assert detect_placeholder_pr(10, ["11", None, True]) is None


# --- gated repos -----------------------------------------------------------


def test_known_gated_repo():
    signal = check_gated_repo("Microsoft/GraphRAG")

    assert signal is not None
    assert signal.kind == "gated_repo"
    assert check_gated_repo("openai/openai-agents-python") is not None
    assert check_gated_repo("HKUDS/LightRAG") is None


# --- environment-only failures --------------------------------------------


def test_missing_dependency_is_environment():
    signal = classify_test_failure("ModuleNotFoundError: No module named 'xlsxwriter'")

    assert signal is not None
    assert signal.kind == "environment_only:missing_dependency"


def test_remote_timeout_is_environment():
    log = "Loading @context http://schema.org ... ReadTimeout: timed out"
    signal = classify_test_failure(log)

    assert signal is not None
    assert signal.kind == "environment_only:network_timeout"


def test_real_assertion_is_not_classified_as_environment():
    log = "ModuleNotFoundError: No module named 'x'\nFAILED test_x: expected 2, got 3\nAssertionError"

    assert classify_test_failure(log) is None


def test_plain_failure_is_not_classified():
    assert classify_test_failure("1 failed, 10 passed") is None


# --- combined verdict ------------------------------------------------------


def test_clean_issue_is_eligible():
    verdict = triage_issue(
        issue_number=900,
        body="Bug: foo() returns None instead of 1 when x=2.",
        repo="HKUDS/LightRAG",
    )

    assert verdict.eligible
    assert verdict.blockers == ()


def test_claimed_issue_is_skipped():
    verdict = triage_issue(
        issue_number=900,
        body="Bug description.",
        comments=["I can contribute a narrow fix, please assign me."],
    )

    assert not verdict.eligible
    assert any(s.kind == "soft_claim" for s in verdict.blockers)


def test_placeholder_issue_is_skipped():
    verdict = triage_issue(issue_number=5467, pr_numbers=[5468])

    assert not verdict.eligible
    assert any(s.kind == "placeholder_pr" for s in verdict.blockers)


def test_gated_repo_is_skipped():
    verdict = triage_issue(issue_number=1, repo="microsoft/graphrag")

    assert not verdict.eligible
    assert any(s.kind == "gated_repo" for s in verdict.blockers)


def test_environment_failure_is_non_blocking_signal():
    verdict = triage_issue(
        issue_number=1,
        body="Bug report.",
        test_log="ModuleNotFoundError: No module named 'xlsxwriter'",
    )

    assert verdict.eligible  # env-only does not block the issue itself
    assert any(s.kind.startswith("environment_only") for s in verdict.signals)
    assert verdict.blockers == ()


def test_soft_decline_is_non_blocking_signal():
    verdict = triage_issue(
        issue_number=1,
        body="Bug.\nAre you interested in making a PR? No",
    )

    assert any(s.kind == "soft_decline" for s in verdict.signals)
    assert verdict.blockers == ()


def test_signals_are_deduplicated():
    verdict = triage_issue(
        issue_number=1,
        comments=["I'd like to submit a PR", "I'd like to submit a PR again"],
    )

    claims = [s for s in verdict.signals if s.kind == "soft_claim"]
    # Same evidence fragment collapses to one signal.
    assert len(claims) == 1


def test_verdict_as_dict_and_format():
    verdict = triage_issue(issue_number=5467, pr_numbers=[5468])
    payload = verdict.as_dict()

    assert payload["eligible"] is False
    assert len(payload["blockers"]) == 1
    assert "SKIP" in verdict.format()


# --- CLI -------------------------------------------------------------------


def test_cli_triage_eligible(capsys, tmp_path):
    path = tmp_path / "issue.json"
    path.write_text(
        json.dumps({"number": 900, "body": "Bug: foo() returns None.", "repo": "x/y"}),
        encoding="utf-8",
    )

    code = main(["triage", str(path)])

    assert code == EXIT_OK
    assert "ELIGIBLE" in capsys.readouterr().out


def test_cli_triage_skip(capsys, tmp_path):
    path = tmp_path / "issue.json"
    path.write_text(
        json.dumps(
            {
                "number": 5467,
                "comments": ["I'd like to submit a PR"],
                "pr_numbers": [5468],
            }
        ),
        encoding="utf-8",
    )

    code = main(["triage", str(path), "--json"])

    assert code == EXIT_VIOLATION
    payload = json.loads(capsys.readouterr().out)
    assert payload["eligible"] is False
