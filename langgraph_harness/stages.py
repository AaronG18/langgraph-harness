"""Stage plans, stage gates and run-level audit metrics.

A SKILL/RULE document that says "do 1, 2, 3, 4, 5" is only a list of sentences.
A stage plan turns each step into a checkable unit: a set of evidence keys that
must be present in state, an optional predicate, and optional rule ids whose
validation report must be clean. The stage ledger in :mod:`langgraph_harness.state`
then records what actually happened, so compliance and repair rates are measured
instead of assumed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langgraph.graph import END

from .harness import Harness
from .state import (
    deviation_events,
    repair_count_of,
    skill_events,
    stage_events,
    stage_status_of,
)
from .validation import Report


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One planned step with explicit completion criteria."""

    name: str
    evidence: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()
    check: Callable[[object], bool] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("stage name must not be empty")
        invalid = set(self.evidence) | set(self.rule_ids)
        if any(not isinstance(item, str) for item in invalid):
            raise TypeError("stage evidence and rule_ids must be strings")


@dataclass(frozen=True, slots=True)
class StageReport:
    """Result of checking one stage against the current state."""

    stage: str
    ok: bool
    missing_evidence: tuple[str, ...] = ()
    failed_rule_ids: tuple[str, ...] = ()
    failed_check: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "ok": self.ok,
            "missing_evidence": list(self.missing_evidence),
            "failed_rule_ids": list(self.failed_rule_ids),
            "failed_check": self.failed_check,
        }


def _get(state: object, key: str) -> object:
    if isinstance(state, dict):
        return state.get(key)
    return getattr(state, key, None)


def evaluate_stage(
    spec: StageSpec,
    state: object,
    *,
    report: Report | None = None,
) -> StageReport:
    """Check a stage's evidence, predicate and rule-report against ``state``.

    An evidence key counts as present only when its value is truthy, so an empty
    list or an empty dict does not fake completion. When ``rule_ids`` is empty,
    every hard-rule violation in ``report`` fails the stage.
    """
    missing = tuple(key for key in spec.evidence if not _get(state, key))

    failed_rules: tuple[str, ...] = ()
    if report is not None:
        wanted = set(spec.rule_ids)
        failed_rules = tuple(
            violation.rule_id
            for violation in report.violations
            if not wanted or violation.rule_id in wanted
        )

    failed_check = bool(spec.check is not None and not spec.check(state))
    ok = not (missing or failed_rules or failed_check)
    return StageReport(spec.name, ok, missing, failed_rules, failed_check)


def stage_gate(
    stage: str,
    *,
    on_fail: object,
    otherwise: object = END,
    max_retries: int | None = None,
    on_exhausted: object = END,
    counter_key: str = "harness_repair_count",
) -> Callable[[object], object]:
    """Build a conditional-edge router that reads the stage ledger.

    A stage with status ``passed`` advances. A missing or failed stage goes to
    ``on_fail`` until ``max_retries`` repair attempts have been recorded, then
    to ``on_exhausted``. ``None`` keeps the old unbounded behaviour; set the
    bound in production so a repair loop cannot hit ``GraphRecursionError``.
    """
    if max_retries is not None and max_retries < 0:
        raise ValueError(f"max_retries must be >= 0 or None, got {max_retries!r}")

    def route(state: object) -> object:
        if stage_status_of(state, stage) == "passed":
            return otherwise
        if max_retries is None:
            return on_fail
        if repair_count_of(state, counter_key=counter_key) < max_retries:
            return on_fail
        return on_exhausted

    return route


def audit_state(
    state: object,
    plan: Sequence[str],
    *,
    harness: Harness | None = None,
) -> dict[str, object]:
    """Compute run-level compliance and repair metrics from the ledger.

    Rates are fractions in ``[0, 1]``. An empty plan yields zeros rather than a
    division error. The report separates first-pass success from final success
    so a high repair rate cannot be mistaken for a high first-pass accuracy.
    """
    planned = list(dict.fromkeys(plan))
    events = stage_events(state)
    latest: dict[str, dict[str, object]] = {}
    for event in events:
        latest[str(event.get("stage"))] = event

    passed = [name for name in planned if latest.get(name, {}).get("status") == "passed"]
    first_pass = [
        name for name in planned
        if any(
            event.get("stage") == name
            and event.get("status") == "passed"
            and int(event.get("attempt", 1)) == 1
            for event in events
        )
    ]
    escaped = [name for name in planned if latest.get(name, {}).get("status") == "exhausted"]

    deviations = deviation_events(state)
    deviated_stages = {str(event.get("stage")) for event in deviations}
    resolved = [
        name for name in deviated_stages
        if latest.get(name, {}).get("status") == "passed"
    ]

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    payload: dict[str, object] = {
        "planned": planned,
        "completed": passed,
        "missing": [name for name in planned if name not in latest],
        "compliance_rate": round(ratio(len(passed), len(planned)), 3),
        "first_pass_rate": round(ratio(len(first_pass), len(planned)), 3),
        "deviation_count": len(deviations),
        "deviated_stages": sorted(deviated_stages),
        "repair_success_rate": round(ratio(len(resolved), len(deviated_stages)), 3),
        "escaped_stages": escaped,
        "escape_rate": round(ratio(len(escaped), len(planned)), 3),
        "skill_loads": len(skill_events(state)),
        "stage_events": len(events),
    }
    if harness is not None:
        payload["coverage"] = harness.coverage().as_dict()
    return payload


def format_audit(payload: dict[str, object]) -> str:
    """Render an audit payload as a short, stable text report."""
    return "\n".join([
        "stages: %d planned, %d completed, %d missing" % (
            len(payload["planned"]), len(payload["completed"]), len(payload["missing"]),
        ),
        "compliance: %.0f%%  first-pass: %.0f%%" % (
            100 * float(payload["compliance_rate"]),
            100 * float(payload["first_pass_rate"]),
        ),
        "deviations: %d across %d stages, repair success: %.0f%%" % (
            int(payload["deviation_count"]),
            len(payload["deviated_stages"]),
            100 * float(payload["repair_success_rate"]),
        ),
        "escapes: %d (%.0f%%)  skill loads: %d" % (
            len(payload["escaped_stages"]),
            100 * float(payload["escape_rate"]),
            int(payload["skill_loads"]),
        ),
    ])


__all__ = [
    "StageSpec",
    "StageReport",
    "evaluate_stage",
    "stage_gate",
    "audit_state",
    "format_audit",
]
