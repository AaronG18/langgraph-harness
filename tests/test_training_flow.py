"""Full-flow tests for the 8-GPU training queue, not just the demo summary."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MODULE = None


def _example():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    path = Path(__file__).parents[1] / "examples" / "training_queue_agent.py"
    spec = importlib.util.spec_from_file_location("training_queue_agent_flow", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _MODULE = module
    return module


def _initial(module, tasks):
    return {
        "tasks": tasks, "done": [], "next_task": "", "gpus_free": module.GPU_COUNT,
        "job_id": "", "job_status": "", "memory_loaded": False, "shards": 0,
    }


def _events(state, stage):
    return [e for e in state["harness_stages"] if e["stage"] == stage]


def test_graph_is_a_real_compiled_state_graph():
    module = _example()
    store = module.InMemoryStore()
    store.put(("user", "training"), "policy",
              {"shards": module.MODEL_SHARDS, "gpu_count": module.GPU_COUNT})
    launcher = module.MockLauncher([module.Task("a", module.GPU_COUNT)])
    graph = module.build_graph(launcher, store)

    assert type(graph).__name__ == "CompiledStateGraph"
    assert isinstance(graph.checkpointer, module.InMemorySaver)
    nodes = set(graph.get_graph().nodes)
    assert {"load_memory", "plan", "launch", "watch",
            "repair_hung", "repair_launch"} <= nodes


def test_full_hung_flow_writes_every_stage_and_frees_all_gpus():
    module = _example()
    store = module.InMemoryStore()
    store.put(("user", "training"), "policy",
              {"shards": module.MODEL_SHARDS, "gpu_count": module.GPU_COUNT})
    launcher = module.MockLauncher([
        module.Task("train_a", module.GPU_COUNT, outcome="hung"),
        module.Task("train_b", module.GPU_COUNT, outcome="succeeded"),
    ])
    graph = module.build_graph(launcher, store)
    result = graph.invoke(
        _initial(module, ["train_a", "train_b"]),
        config={"configurable": {"thread_id": "flow-hung"}},
    )

    assert _events(result, "load_memory")[0]["status"] == "passed"
    assert _events(result, "launch:train_a")[0]["status"] == "passed"
    watched = _events(result, "watch:train_a")
    assert [(e["status"], e["attempt"]) for e in watched] == [
        ("failed", 1), ("passed", 2),
    ]
    assert _events(result, "launch:train_b")[0]["status"] == "passed"
    assert _events(result, "watch:train_b")[0]["status"] == "passed"
    assert result["done"] == ["train_a", "train_b"]
    assert result["gpus_free"] == module.GPU_COUNT
    assert launcher.jobs == {}
    assert launcher.free_gpus() == module.GPU_COUNT


def test_missing_memory_repairs_before_launch():
    module = _example()
    store = module.InMemoryStore()
    launcher = module.MockLauncher([
        module.Task("only_task", module.GPU_COUNT, outcome="succeeded"),
    ])
    graph = module.build_graph(launcher, store)
    result = graph.invoke(
        _initial(module, ["only_task"]),
        config={"configurable": {"thread_id": "flow-memory"}},
    )

    memory = _events(result, "load_memory")
    assert [(e["status"], e["attempt"]) for e in memory] == [
        ("failed", 1), ("passed", 2),
    ]
    assert result["harness_skill_usage"][-1]["trigger"] == "repair"
    assert result["done"] == ["only_task"]


def test_launch_preflight_failure_is_routed_without_crashing():
    module = _example()
    store = module.InMemoryStore()
    store.put(("user", "training"), "policy",
              {"shards": module.MODEL_SHARDS, "gpu_count": module.GPU_COUNT})
    launcher = module.MockLauncher([
        module.Task("blocker", module.GPU_COUNT, outcome="hung"),
        module.Task("blocked_task", module.GPU_COUNT, outcome="succeeded"),
    ])
    launcher.launch("blocker")  # occupy all GPUs
    graph = module.build_graph(launcher, store)
    result = graph.invoke(
        {**_initial(module, ["blocked_task"]), "gpus_free": 0},
        config={"configurable": {"thread_id": "flow-no-gpus"}},
    )

    launched = _events(result, "launch:blocked_task")
    assert [(e["status"], e["attempt"]) for e in launched] == [
        ("failed", 1), ("passed", 2),
    ]
    assert result["done"] == ["blocked_task"]
    assert result["job_id"] == ""
    assert result["harness_deviations"][0]["stage"] == "launch:blocked_task"
    assert "job-blocker" in launcher.jobs
