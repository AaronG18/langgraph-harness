"""Stage plans, ledger records and run-level audit metrics."""

from __future__ import annotations

import json

from langgraph.graph import END

from langgraph_harness import (
    Harness,
    StageSpec,
    audit_state,
    evaluate_stage,
    harnessed,
    stage_gate,
)
from langgraph_harness.cli import EXIT_OK, main
from langgraph_harness.validation import Report, Violation


def test_stage_spec_rejects_empty_name():
    try:
        StageSpec("")
    except ValueError:
        pass
    else:
        raise AssertionError("empty stage name must be rejected")


def test_evaluate_stage_checks_evidence_predicate_and_rules():
    spec = StageSpec(
        "plan",
        evidence=["plan_text"],
        rule_ids=["R1"],
        check=lambda state: bool(state.get("approved")),
    )
    report = evaluate_stage(
        spec,
        {"plan_text": "steps", "approved": True},
        report=Report(violations=(Violation("R1", "MUST", "bad", "rule"),)),
    )

    assert report.ok is False
    assert report.failed_rule_ids == ("R1",)
    assert report.missing_evidence == ()
    assert report.failed_check is False


def test_evaluate_stage_reports_missing_evidence_and_failed_predicate():
    spec = StageSpec("build", evidence=["diff"], check=lambda state: False)
    report = evaluate_stage(spec, {})

    assert report.ok is False
    assert report.missing_evidence == ("diff",)
    assert report.failed_check is True
    assert "build" in json.dumps(report.as_dict())


def test_stage_gate_advances_repairs_then_exhausts():
    route = stage_gate("build", on_fail="repair", max_retries=1, on_exhausted="stop")
    failed = {"harness_stages": [{"stage": "build", "status": "failed"}],
              "harness_repair_count": 0}
    exhausted = {**failed, "harness_repair_count": 1}
    passed = {"harness_stages": [{"stage": "build", "status": "passed"}],
              "harness_repair_count": 0}

    assert route(failed) == "repair"
    assert route(exhausted) == "stop"
    assert route(passed) == END


STATE = {
    "harness_stages": [
        {"stage": "a", "status": "failed", "attempt": 1, "rule_ids": ["R1"]},
        {"stage": "a", "status": "passed", "attempt": 2},
        {"stage": "b", "status": "passed", "attempt": 1},
        {"stage": "c", "status": "exhausted", "attempt": 3},
    ],
    "harness_deviations": [{"stage": "a", "expected": "safe", "observed": "unsafe"}],
    "harness_skill_usage": [{"name": "planner"}],
}


def test_audit_state_separates_first_pass_from_final_success():
    result = audit_state(STATE, ["a", "b", "c", "d"])

    assert result["completed"] == ["a", "b"]
    assert result["missing"] == ["d"]
    assert result["compliance_rate"] == 0.5
    assert result["first_pass_rate"] == 0.25
    assert result["repair_success_rate"] == 1.0
    assert result["escaped_stages"] == ["c"]
    assert result["escape_rate"] == 0.25
    assert result["skill_loads"] == 1


def test_audit_state_with_empty_plan_has_no_division_error():
    result = audit_state({}, [])

    assert result["compliance_rate"] == 0.0
    assert result["first_pass_rate"] == 0.0
    assert result["deviation_count"] == 0


def test_harnessed_stage_records_pass_and_fail_with_attempts():
    harness = Harness.from_text("- MUST: answer SAFE [require=^SAFE$]")

    @harnessed(harness, validate=True, on_violation="record", stage="answer")
    def node(state):
        return {"messages": [{"content": state["value"]}]}

    failed = node({"value": "UNSAFE"})
    passed = node({**failed, "value": "SAFE"})

    assert failed["harness_stages"][0]["status"] == "failed"
    assert failed["harness_stages"][0]["attempt"] == 1
    assert failed["harness_deviations"][0]["stage"] == "answer"
    assert passed["harness_stages"][-1]["status"] == "passed"
    assert passed["harness_stages"][-1]["attempt"] == 2
    assert passed["harness_violations"] == []


def test_cli_audit_text_and_json(tmp_path, capsys):
    path = tmp_path / "state.json"
    path.write_text(json.dumps(STATE), encoding="utf-8")

    assert main(["audit", str(path), "--plan", "a,b,c,d"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "compliance: 50%" in text
    assert "first-pass: 25%" in text

    assert main(["audit", str(path), "--plan", "a,b,c,d", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["repair_success_rate"] == 1.0
    assert payload["escaped_stages"] == ["c"]
