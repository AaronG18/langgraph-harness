"""Coverage reports which SKILL/RULE lines a validator can actually enforce."""

from __future__ import annotations

import json

from langgraph_harness import Harness
from langgraph_harness.cli import EXIT_OK, main

DOC = """# guard

## Output format
- MUST: return JSON [require=\\{]
- SHOULD: keep it short

## Tone
- MUST NOT: mention SECRET [forbid=SECRET]
- SHOULD: be polite
"""


def test_coverage_counts_levels_and_checkability():
    result = Harness.from_text(DOC).coverage()

    assert result.total == 4
    assert result.hard == 2
    assert result.advisory == 2
    assert result.machine_checkable == 2
    assert result.prose_only == 2
    assert result.checkable_ratio == 0.5


def test_coverage_is_split_by_section():
    result = Harness.from_text(DOC).coverage()

    assert result.by_section["Output format"] == {
        "total": 2, "machine_checkable": 1, "prose_only": 1,
    }
    assert result.by_section["Tone"] == {
        "total": 2, "machine_checkable": 1, "prose_only": 1,
    }


def test_empty_harness_has_no_division_by_zero():
    result = Harness.from_text("# empty\n").coverage()

    assert result.total == 0
    assert result.checkable_ratio == 0.0
    assert result.by_section == {}
    assert "0/0" in result.format()


def test_coverage_format_and_dict_are_stable():
    result = Harness.from_text(DOC).coverage()
    text = result.format()

    assert "machine-checkable: 2/4 (50%)" in text
    assert "  Tone: 2 rules, 1 checkable, 1 prose-only" in text
    assert result.as_dict()["checkable_ratio"] == 0.5
    assert result.as_dict()["by_section"]["Tone"]["prose_only"] == 1


def test_cli_coverage_text(tmp_path, capsys):
    path = tmp_path / "guard.md"
    path.write_text(DOC, encoding="utf-8")

    assert main(["coverage", str(path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "rules: 4 (hard 2, advisory 2)" in out


def test_cli_coverage_json(tmp_path, capsys):
    path = tmp_path / "guard.md"
    path.write_text(DOC, encoding="utf-8")

    assert main(["coverage", str(path), "--json", "--name", "guard"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)

    assert payload["harness"] == "guard"
    assert payload["machine_checkable"] == 2
    assert payload["prose_only"] == 2
    assert payload["by_section"]["Output format"]["total"] == 2
