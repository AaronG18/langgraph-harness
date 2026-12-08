"""State helpers: the per-node harness registry and recorded violations.

Inherit :class:`HarnessState` to add the two optional channels to a graph
state schema::

    from typing import Annotated
    from langgraph.graph.message import add_messages
    from langgraph_harness import HarnessState

    class State(HarnessState):
        messages: Annotated[list, add_messages]
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Any

try:  # Python 3.12+
    from typing import TypedDict
except ImportError:  # pragma: no cover
    from typing_extensions import TypedDict


def _append_events(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """LangGraph reducer for append-only audit ledgers."""
    if incoming is None:
        return list(existing or [])
    if isinstance(incoming, dict):
        extra = [incoming]
    else:
        extra = list(incoming)
    return list(existing or []) + extra


class HarnessState(TypedDict, total=False):
    """Mix-in channels used by :mod:`langgraph_harness`.

    Attributes:
        harness: Mapping of node name to the raw harness text that was bound.
        harness_violations: Violations recorded by nodes decorated with
            ``@harnessed(..., validate=True, on_violation="record")``.
        harness_repair_count: How many repair attempts have been made. Incremented
            automatically when ``@harnessed(..., count_repairs=True)`` records a
            violation, and read by ``harness_gate(max_retries=...)`` to stop a
            repair loop instead of letting it hit ``recursion_limit``.
        harness_stages: Append-only ledger of stage outcomes (append via
            :func:`record_stage`). Each entry has ``stage``, ``status``,
            ``attempt``, ``evidence`` and ``rule_ids``.
        harness_deviations: Append-only ledger of expected vs observed
            behaviour (append via :func:`record_deviation`).
        harness_skill_usage: Append-only ledger of loaded SKILL/RULE documents
            (append via :func:`record_skill`).
    """

    harness: dict[str, str]
    harness_violations: list[dict[str, Any]]
    harness_repair_count: int
    harness_stages: Annotated[list[dict[str, Any]], _append_events]
    harness_deviations: Annotated[list[dict[str, Any]], _append_events]
    harness_skill_usage: Annotated[list[dict[str, Any]], _append_events]


def repair_count_of(state: Any, *, counter_key: str = "harness_repair_count") -> int:
    """Return how many repair attempts ``state`` has recorded (0 when absent)."""
    value = state.get(counter_key) if isinstance(state, dict) else getattr(state, counter_key, None)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def record_repair_attempt(state: Any, *, counter_key: str = "harness_repair_count") -> dict[str, int]:
    """Return a state update that increments the repair counter by one.

    Use it inside a repair node when the node is not a ``@harnessed`` node::

        def repair(state):
            return {**record_repair_attempt(state), "messages": [...]}
    """
    return {counter_key: repair_count_of(state, counter_key=counter_key) + 1}


def violations_of(state: Any, *, sections: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Return the recorded violations from ``state`` (dict or object).

    Args:
        state: A state mapping or an object exposing ``harness_violations``.
        sections: When given, keep only violations that came from one of these
            ``##`` sections (``""`` selects the rules written before the first
            heading). Violations recorded before sections existed have no
            ``section`` key and are treated as ``""``.
    """
    if isinstance(state, dict):
        recorded = list(state.get("harness_violations") or [])
    else:
        recorded = list(getattr(state, "harness_violations", None) or [])

    if sections is None:
        return recorded

    wanted = set(sections)
    return [v for v in recorded if str(v.get("section", "")) in wanted]


def harness_of(state: Any, node: str) -> str | None:
    """Return the raw harness text bound to ``node`` in ``state``."""
    if isinstance(state, dict):
        return (state.get("harness") or {}).get(node)
    harness = getattr(state, "harness", None) or {}
    return harness.get(node)


def with_harness(state: Any, node: str, harness_text: str) -> dict[str, Any]:
    """Return a copy of ``state`` with ``node`` mapped to ``harness_text``."""
    if isinstance(state, dict):
        current = dict(state.get("harness") or {})
        current[node] = harness_text
        output = dict(state)
        output["harness"] = current
        return output
    current = dict(getattr(state, "harness", None) or {})
    current[node] = harness_text
    return {"harness": current}


def _ledger(state: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(state, dict):
        return list(state.get(key) or [])
    return list(getattr(state, key, None) or [])


def stage_events(state: Any, stage: str | None = None) -> list[dict[str, Any]]:
    """Return stage ledger entries, optionally only those for one stage."""
    events = _ledger(state, "harness_stages")
    if stage is None:
        return events
    return [event for event in events if event.get("stage") == stage]


def stage_of(state: Any, stage: str) -> dict[str, Any] | None:
    """Return the most recent ledger entry for ``stage``, or ``None``."""
    events = stage_events(state, stage)
    return events[-1] if events else None


def stage_status_of(state: Any, stage: str) -> str:
    """Current status of a stage; ``"missing"`` when it has no entry."""
    event = stage_of(state, stage)
    return str(event.get("status", "missing")) if event else "missing"


def record_stage(
    state: Any,
    stage: str,
    *,
    status: str,
    attempt: int = 1,
    evidence: dict[str, Any] | None = None,
    rule_ids: Iterable[str] | None = None,
    node: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return a state update that appends one stage outcome."""
    event: dict[str, Any] = {
        "stage": stage,
        "status": str(status),
        "attempt": int(attempt),
        "evidence": dict(evidence or {}),
        "rule_ids": list(rule_ids or []),
    }
    if node is not None:
        event["node"] = node
    return {"harness_stages": [event]}


def record_deviation(
    state: Any,
    *,
    stage: str,
    expected: str,
    observed: str,
    rule_id: str | None = None,
    attempt: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Return a state update that records an expected-vs-observed mismatch."""
    event: dict[str, Any] = {
        "stage": stage,
        "expected": str(expected),
        "observed": str(observed),
        "attempt": int(attempt),
    }
    if rule_id is not None:
        event["rule_id"] = rule_id
    return {"harness_deviations": [event]}


def record_skill(
    state: Any,
    *,
    name: str,
    version: str | None = None,
    trigger: str | None = None,
    stage: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return a state update that records which SKILL/RULE document was loaded."""
    event: dict[str, Any] = {"name": str(name)}
    if version is not None:
        event["version"] = str(version)
    if trigger is not None:
        event["trigger"] = str(trigger)
    if stage is not None:
        event["stage"] = str(stage)
    return {"harness_skill_usage": [event]}


def deviation_events(state: Any) -> list[dict[str, Any]]:
    """Return all recorded deviations."""
    return _ledger(state, "harness_deviations")


def skill_events(state: Any) -> list[dict[str, Any]]:
    """Return all recorded SKILL/RULE loads."""
    return _ledger(state, "harness_skill_usage")
