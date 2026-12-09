"""Keep an 8-GPU training queue alive without a black-box coding agent.

The scenario comes from a real complaint about a closed-source coding agent:
the agent was told to chain training jobs and remember the machine policy, but
one job hung and all eight GPUs sat idle overnight. A closed agent has no
state hook to inspect, so the fix is to move orchestration into a graph we
control.

This demo uses a mock launcher so it runs without GPUs. The graph:
- loads the long-term training policy from a LangGraph Store;
- verifies the policy and GPU count before launching;
- records every stage in the harness ledger;
- detects a hung job, releases its GPUs, records a deviation and picks the
  next task;
- prints an audit report after the queue drains.

In production, replace MockLauncher with the user's real launcher (Slurm, K8s,
Docker, or a shell wrapper) and run the same graph with a persistent
checkpointer/store. The external watchdog function below is the part a cron or
supervisor calls when the graph process itself is not running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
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

GPU_COUNT = 8
MODEL_SHARDS = 8


@dataclass(frozen=True)
class Task:
    name: str
    gpus: int
    outcome: str = "succeeded"  # "succeeded" or "hung"


class MockLauncher:
    """A tiny launcher that exposes the three calls a real adapter needs."""

    def __init__(self, tasks: list[Task], gpu_count: int = GPU_COUNT) -> None:
        self.gpu_count = gpu_count
        self.free = list(range(gpu_count))
        self.jobs: dict[str, dict[str, object]] = {}
        self.tasks = {task.name: task for task in tasks}
        self.completed: list[str] = []
        self._polls: dict[str, int] = {}

    def launch(self, name: str) -> str:
        task = self.tasks[name]
        if len(self.free) < task.gpus:
            raise RuntimeError(f"not enough GPUs for {name}: {len(self.free)} free")
        job_id = f"job-{name}"
        gpus = self.free[: task.gpus]
        del self.free[: task.gpus]
        self.jobs[job_id] = {"task": name, "gpus": gpus, "outcome": task.outcome}
        self._polls[job_id] = 0
        return job_id

    def status(self, job_id: str) -> str:
        job = self.jobs[job_id]
        self._polls[job_id] += 1
        if job["outcome"] == "hung":
            return "hung"
        return "succeeded"

    def release(self, job_id: str) -> dict[str, object] | None:
        job = self.jobs.pop(job_id, None)
        if job is not None:
            self.free.extend(job["gpus"])
            self.free.sort()
            self.completed.append(str(job["task"]))
        return job

    def free_gpus(self) -> int:
        return len(self.free)


class TrainingState(HarnessState):
    tasks: list[str]
    done: list[str]
    next_task: str
    gpus_free: int
    job_id: str
    job_status: str
    memory_loaded: bool
    shards: int


def _next_task(state: TrainingState, launcher: MockLauncher) -> str:
    for name in state.get("tasks", []):
        if name not in state.get("done", []) and name not in launcher.completed:
            return name
    return ""


def build_graph(launcher, store, *, checkpointer=None, server_managed=False):
    def load_memory(state: TrainingState) -> dict:
        items = store.search(("user", "training"))
        if not items:
            return {
                **record_stage(state, "load_memory", status="failed", attempt=1),
                **record_deviation(
                    state, stage="load_memory", expected="training policy",
                    observed="store is empty", attempt=1,
                ),
                **record_repair_attempt(state),
            }
        policy = items[-1].value
        return {
            **record_stage(
                state, "load_memory", status="passed", attempt=1,
                evidence={"memory_loaded": True, "shards": policy["shards"]},
            ),
            **record_skill(state, name="training-policy", trigger="startup"),
            "memory_loaded": True,
            "shards": int(policy["shards"]),
        }

    def repair_memory(state: TrainingState) -> dict:
        policy = {"shards": MODEL_SHARDS, "gpu_count": GPU_COUNT}
        store.put(("user", "training"), "policy", policy)
        return {
            **record_stage(
                state, "load_memory", status="passed", attempt=2,
                evidence={"memory_loaded": True, "shards": policy["shards"]},
            ),
            **record_skill(state, name="training-policy", trigger="repair"),
            "memory_loaded": True,
            "shards": int(policy["shards"]),
        }

    def plan(state: TrainingState) -> dict:
        name = _next_task(state, launcher)
        return {
            **record_stage(
                state, "plan", status="passed", attempt=1,
                evidence={"next_task": name},
            ),
            "next_task": name,
        }

    def launch(state: TrainingState) -> dict:
        name = state["next_task"]
        spec = StageSpec(
            f"launch:{name}",
            evidence=["memory_loaded"],
            check=lambda s: int(s.get("shards", 0)) == MODEL_SHARDS
            and int(s.get("gpus_free", 0)) >= GPU_COUNT,
        )
        report = evaluate_stage(spec, {**state, "gpus_free": launcher.free_gpus()})
        if not report.ok:
            return {
                **record_stage(
                    state, f"launch:{name}", status="failed", attempt=1,
                    rule_ids=[str(report.missing_evidence)],
                ),
                **record_deviation(
                    state, stage=f"launch:{name}",
                    expected=f"{MODEL_SHARDS} shards on {GPU_COUNT} free GPUs",
                    observed=str(report.as_dict()), attempt=1,
                ),
                **record_repair_attempt(state),
            }
        job_id = launcher.launch(name)
        return {
            **record_stage(
                state, f"launch:{name}", status="passed", attempt=1,
                evidence={"job_id": job_id, "gpus": GPU_COUNT},
            ),
            "job_id": job_id,
            "job_status": "running",
            "gpus_free": launcher.free_gpus(),
        }

    def repair_launch(state: TrainingState) -> dict:
        """Demo repair: skip a task that cannot get its GPUs.

        A production adapter should instead wait for a free slot or reload the
        model with the right shard count; the point here is that a failed
        preflight must never fall through to `watch` with an empty job id.
        """
        name = state["next_task"]
        return {
            **record_stage(
                state, f"launch:{name}", status="passed", attempt=2,
                evidence={"skipped": True},
            ),
            "job_status": "skipped",
            "job_id": "",
            "gpus_free": launcher.free_gpus(),
            "done": [*state.get("done", []), name],
        }

    def watch(state: TrainingState) -> dict:
        name = state["next_task"]
        job_id = state["job_id"]
        status = launcher.status(job_id)
        if status == "succeeded":
            launcher.release(job_id)
            return {
                **record_stage(
                    state, f"watch:{name}", status="passed", attempt=1,
                    evidence={"job_status": status},
                ),
                "job_status": status,
                "job_id": "",
                "gpus_free": launcher.free_gpus(),
                "done": [*state.get("done", []), name],
            }
        return {
            **record_stage(
                state, f"watch:{name}", status="failed", attempt=1,
                evidence={"job_status": status},
            ),
            **record_deviation(
                state, stage=f"watch:{name}", expected="job finishes or heartbeat",
                observed=status, attempt=1,
            ),
            **record_repair_attempt(state),
            "job_status": status,
        }

    def repair_hung(state: TrainingState) -> dict:
        name = state["next_task"]
        launcher.release(state["job_id"])
        return {
            **record_stage(
                state, f"watch:{name}", status="passed", attempt=2,
                evidence={"gpus_released": True},
            ),
            "job_id": "",
            "job_status": "released",
            "gpus_free": launcher.free_gpus(),
            "done": [*state.get("done", []), name],
        }

    builder = StateGraph(TrainingState)
    builder.add_node("load_memory", load_memory)
    builder.add_node("repair_memory", repair_memory)
    builder.add_node("plan", plan)
    builder.add_node("launch", launch)
    builder.add_node("watch", watch)
    builder.add_node("repair_hung", repair_hung)
    builder.add_node("repair_launch", repair_launch)

    builder.add_edge(START, "load_memory")
    builder.add_conditional_edges(
        "load_memory",
        stage_gate("load_memory", on_fail="repair_memory", max_retries=2,
                   otherwise="plan"),
    )
    builder.add_edge("repair_memory", "plan")
    builder.add_conditional_edges(
        "plan", lambda s: "launch" if s.get("next_task") else END,
    )
    builder.add_conditional_edges(
        "launch",
        lambda s: "watch" if s.get("job_id") else "repair_launch",
    )
    builder.add_conditional_edges(
        "watch",
        lambda s: "plan" if s.get("job_status") == "succeeded" else "repair_hung",
    )
    builder.add_edge("repair_hung", "plan")
    builder.add_edge("repair_launch", "plan")
    if server_managed:
        # LangGraph API owns persistence; a custom checkpointer/store is rejected.
        return builder.compile()
    return builder.compile(
        checkpointer=checkpointer or InMemorySaver(), store=store,
    )


def watchdog_tick(state: dict, launcher: MockLauncher) -> dict:
    """External supervisor hook: release a hung job even if the graph is idle.

    A cron/supervisor calls this when the graph process is not advancing. It is
    deliberately outside the graph: a graph that has stopped cannot route
    itself back to life.
    """
    job_id = state.get("job_id")
    if not job_id or job_id not in launcher.jobs:
        return {}
    if launcher.status(job_id) != "hung":
        return {}
    task = str(launcher.jobs[job_id]["task"])
    launcher.release(job_id)
    return {
        **record_stage(state, f"watch:{task}", status="failed", attempt=1,
                       evidence={"watchdog": "hung"}),
        **record_deviation(state, stage=f"watch:{task}",
                           expected="job finishes or heartbeat", observed="hung",
                           attempt=1),
        "job_id": "",
        "job_status": "released_by_watchdog",
        "gpus_free": launcher.free_gpus(),
    }


def run_demo() -> dict:
    store = InMemoryStore()
    store.put(("user", "training"), "policy",
              {"shards": MODEL_SHARDS, "gpu_count": GPU_COUNT})
    launcher = MockLauncher([
        Task("train_a", GPU_COUNT, outcome="hung"),
        Task("train_b", GPU_COUNT, outcome="succeeded"),
    ])
    graph = build_graph(launcher, store)
    result = graph.invoke(
        {"tasks": ["train_a", "train_b"], "done": [], "next_task": "",
         "gpus_free": GPU_COUNT, "job_id": "", "job_status": "",
         "memory_loaded": False, "shards": 0},
        config={"configurable": {"thread_id": "training-demo"}},
    )
    plan = ["load_memory", "plan", "launch:train_a", "watch:train_a",
            "launch:train_b", "watch:train_b"]
    metrics = audit_state(result, plan)
    return {
        "metrics": metrics,
        "gpus_free": result["gpus_free"],
        "done": result["done"],
        "deviations": result["harness_deviations"],
        "skill_loads": result["harness_skill_usage"],
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, sort_keys=True))
