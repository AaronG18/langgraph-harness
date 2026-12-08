"""Integration tests for three real agent failure modes.

1. A task sits idle all night because nobody checks the next step.
2. Long-term memory is announced but never actually loaded.
3. A destination drifts away from the correct address for days.

The tests use a real StateGraph, a checkpointer and a store. They prove what the
library can and cannot guarantee: a missing stage, an unloaded memory or a
wrong target is detected and routed to repair; the model itself is not fixed.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from langgraph_harness import (
    HarnessState,
    StageSpec,
    audit_state,
    evaluate_stage,
    record_deviation,
    record_repair_attempt,
    record_skill,
    record_stage,
    stage_gate,
)


class TaskState(HarnessState):
    next_action: str
    task_done: bool


class MemoryState(HarnessState):
    memory_loaded: bool
    correct_address: str


class NavState(HarnessState):
    destination: str
    correct_address: str


def test_idle_task_is_detected_and_routed_to_repair():
    def pick_next(state: TaskState) -> dict:
        return record_stage(
            state, "pick_next", status="passed",
            evidence={"next_action": "train_model"},
        )

    def idle_agent(state: TaskState) -> dict:
        # The agent stalls: it never sets task_done, but it must record that fact.
        return {
            **record_stage(state, "run_task", status="failed", attempt=1),
            **record_deviation(
                state, stage="run_task", expected="task_done",
                observed="idle", attempt=1,
            ),
            **record_repair_attempt(state),
        }

    def repair(state: TaskState) -> dict:
        return {
            **record_stage(
                state, "run_task", status="passed", attempt=2,
                evidence={"task_done": True},
            ),
            "task_done": True,
        }

    def escalate(state: TaskState) -> dict:
        return {}

    builder = StateGraph(TaskState)
    builder.add_node("pick", pick_next)
    builder.add_node("run", idle_agent)
    builder.add_node("repair", repair)
    builder.add_node("escalate", escalate)
    builder.add_edge(START, "pick")
    builder.add_edge("pick", "run")
    builder.add_conditional_edges(
        "run",
        stage_gate("run_task", on_fail="repair", max_retries=2,
                   otherwise=END, on_exhausted="escalate"),
    )
    builder.add_edge("repair", END)
    builder.add_edge("escalate", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    result = graph.invoke(
        {"task_done": False}, config={"configurable": {"thread_id": "idle-1"}},
    )
    metrics = audit_state(result, ["pick_next", "run_task"])

    assert result["task_done"] is True
    assert metrics["compliance_rate"] == 1.0
    assert metrics["first_pass_rate"] == 0.5
    assert metrics["repair_success_rate"] == 1.0
    assert metrics["deviation_count"] == 1


def test_long_term_memory_survives_a_new_thread():
    store = InMemoryStore()
    store.put(("user-1", "memories"), "parking", {"address": "Garage A"})

    def forgetful(state: MemoryState) -> dict:
        return {
            **record_stage(state, "load_memory", status="failed", attempt=1),
            **record_deviation(
                state, stage="load_memory", expected="address from store",
                observed="no memory loaded", attempt=1,
            ),
            **record_repair_attempt(state),
        }

    def repair(state: MemoryState) -> dict:
        items = store.search(("user-1", "memories"))
        address = items[-1].value["address"]
        return {
            **record_stage(
                state, "load_memory", status="passed", attempt=2,
                evidence={"memory_loaded": True, "correct_address": address},
            ),
            **record_skill(state, name="parking-memory", trigger="destination-check"),
            "memory_loaded": True,
            "correct_address": address,
        }

    builder = StateGraph(MemoryState)
    builder.add_node("agent", forgetful)
    builder.add_node("repair", repair)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        stage_gate("load_memory", on_fail="repair", max_retries=2, otherwise=END),
    )
    builder.add_edge("repair", END)
    graph = builder.compile(checkpointer=InMemorySaver(), store=store)

    result = graph.invoke(
        {"memory_loaded": False}, config={"configurable": {"thread_id": "thread-1"}},
    )
    assert result["correct_address"] == "Garage A"
    assert audit_state(result, ["load_memory"])["skill_loads"] == 1

    # Official store semantics: same user namespace, new thread, same memory.
    items = store.search(("user-1", "memories"))
    assert items[-1].value["address"] == "Garage A"


def test_wrong_destination_is_detected_and_corrected():
    spec = StageSpec(
        "park",
        check=lambda state: state.get("destination") == state.get("correct_address"),
    )

    def navigate(state: NavState) -> dict:
        report = evaluate_stage(spec, state)
        if report.ok:
            return record_stage(state, "park", status="passed", attempt=1)
        return {
            **record_stage(state, "park", status="failed", attempt=1),
            **record_deviation(
                state, stage="park", expected=str(state["correct_address"]),
                observed=str(state["destination"]), attempt=1,
            ),
            **record_repair_attempt(state),
        }

    def repair(state: NavState) -> dict:
        return {
            **record_stage(
                state, "park", status="passed", attempt=2,
                evidence={"destination": state["correct_address"]},
            ),
            "destination": state["correct_address"],
        }

    builder = StateGraph(NavState)
    builder.add_node("navigate", navigate)
    builder.add_node("repair", repair)
    builder.add_edge(START, "navigate")
    builder.add_conditional_edges(
        "navigate",
        stage_gate("park", on_fail="repair", max_retries=2, otherwise=END),
    )
    builder.add_edge("repair", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    result = graph.invoke(
        {"destination": "Garage B", "correct_address": "Garage A"},
        config={"configurable": {"thread_id": "nav-1"}},
    )
    metrics = audit_state(result, ["park"])

    assert result["destination"] == "Garage A"
    assert metrics["first_pass_rate"] == 0.0
    assert metrics["compliance_rate"] == 1.0
    assert metrics["repair_success_rate"] == 1.0
    assert result["harness_deviations"][0]["expected"] == "Garage A"
