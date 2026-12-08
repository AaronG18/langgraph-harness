"""The 8-GPU training queue example must keep the queue moving after a hang."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MODULE = None


def _load_example():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    path = Path(__file__).parents[1] / "examples" / "training_queue_agent.py"
    spec = importlib.util.spec_from_file_location("training_queue_agent", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _MODULE = module
    return module


def test_demo_releases_hung_job_and_runs_next_task():
    module = _load_example()
    result = module.run_demo()
    metrics = result["metrics"]

    assert result["gpus_free"] == 8
    assert result["done"] == ["train_a", "train_b"]
    assert metrics["compliance_rate"] == 1.0
    assert metrics["first_pass_rate"] == 0.833
    assert metrics["repair_success_rate"] == 1.0
    assert metrics["escape_rate"] == 0.0
    assert metrics["skill_loads"] == 1
    assert result["deviations"][0]["stage"] == "watch:train_a"


def test_watchdog_tick_releases_a_hung_job_outside_the_graph():
    module = _load_example()
    launcher = module.MockLauncher([
        module.Task("train_x", module.GPU_COUNT, outcome="hung"),
    ])
    job_id = launcher.launch("train_x")
    update = module.watchdog_tick({"job_id": job_id, "gpus_free": 0}, launcher)

    assert update["job_id"] == ""
    assert update["job_status"] == "released_by_watchdog"
    assert update["gpus_free"] == 8
    assert launcher.free_gpus() == 8
