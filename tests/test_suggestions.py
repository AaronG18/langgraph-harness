"""Annotation suggestions turn prose-only SKILL/RULE lines into candidates for guards."""

from __future__ import annotations

import json

from langgraph_harness import Harness, suggest_annotations
from langgraph_harness.cli import EXIT_OK, main

DOC = """# guard

## Output
- MUST: return a JSON object with the results
- SHOULD: cite a source for every claim
- SHOULD: keep the answer short

## Already guarded
- MUST: return JSON [require=\\{\\s*"]
- MUST NOT: mention SECRET [forbid=SECRET]
"""


def test_suggests_only_prose_only_rules():
    suggestions = suggest_annotations(Harness.from_text(DOC))

    assert len(suggestions) == 2
    ids = {s.rule_id for s in suggestions}
    # The two already-annotated rules must never be suggested again.
    assert ids.isdisjoint({r.id for r in Harness.from_text(DOC).rules if r.require or r.forbid})


def test_suggestion_reasons_and_annotations():
    suggestions = suggest_annotations(Harness.from_text(DOC))
    by_reason = {s.reason: s for s in suggestions}

    assert "the rule asks for a JSON object" in by_reason
    assert "the rule asks for a source citation" in by_reason
    json_suggestion = by_reason["the rule asks for a JSON object"]
    assert json_suggestion.annotation == r'[require=\{\s*"]'
    assert json_suggestion.confidence == "high"


def test_suggestion_keeps_section_and_level():
    suggestions = suggest_annotations(Harness.from_text(DOC))
    json_suggestion = next(s for s in suggestions if "JSON object" in s.rule_text)

    assert json_suggestion.section == "Output"
    assert json_suggestion.level == "MUST"
    assert "(Output)" in json_suggestion.format()


def test_conservative_on_ambiguous_prose():
    """A word limit or 'do not mention X' needs domain wording: no guess."""
    doc = """# guard
- SHOULD: keep the plan under 200 words
- MUST NOT: mention internal tool names
- SHOULD: be polite and concise
"""
    assert suggest_annotations(Harness.from_text(doc)) == ()


def test_empty_harness_has_no_suggestions():
    assert suggest_annotations(Harness.from_text("# empty\n")) == ()


def test_cli_coverage_suggest_text(tmp_path, capsys):
    path = tmp_path / "guard.md"
    path.write_text(DOC, encoding="utf-8")

    code = main(["coverage", str(path), "--suggest"])
    out = capsys.readouterr().out

    assert code == EXIT_OK
    assert "suggested annotations (2):" in out
    assert "add " in out


def test_cli_coverage_suggest_json(tmp_path, capsys):
    path = tmp_path / "guard.md"
    path.write_text(DOC, encoding="utf-8")

    code = main(["coverage", str(path), "--suggest", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == EXIT_OK
    assert len(payload["suggestions"]) == 2
    assert payload["suggestions"][0]["confidence"] == "high"
