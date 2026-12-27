"""Production-shaped integration tests: SQLite persistence, real processes, supervisor.

These are deliberately not demo tests. They use a file-backed checkpointer/store,
spawn real worker processes, enforce an operation-key idempotency rule, and run a
separate supervisor process that kills a hung worker and releases its slots.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

# The SQLite checkpointer/store is an optional dev extra. Without this guard a
# missing transitive dependency (e.g. meteorjson) turns into a collection
# error that aborts the WHOLE suite, so a minimal `pip install -e .` cannot
# run any test. CI installs ".[dev]", where the module-level skip never fires.
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.store.sqlite import SqliteStore
except ImportError as exc:
    pytest.skip(
        f"optional SQLite checkpointer/store unavailable: {exc}",
        allow_module_level=True,
    )

_MODULE = None


def _example():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    path = Path(__file__).parents[1] / "examples" / "training_queue_agent.py"
    spec = importlib.util.spec_from_file_location("training_queue_prod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _MODULE = module
    return module


WORKER = r'''
import pathlib
import sys
import time

heartbeat = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
for _ in range(3):
    heartbeat.write_text(str(time.time()), encoding="utf-8")
    time.sleep(0.2)
if mode == "ok":
    raise SystemExit(0)
time.sleep(60)
'''


class LocalProcessLauncher:
    """A small real-process adapter with a JSON registry and operation keys."""

    def __init__(self, registry: Path, gpu_count: int = 8) -> None:
        self.registry = registry
        self.gpu_count = gpu_count
        self.worker = registry.parent / "worker.py"
        self.worker.write_text(WORKER, encoding="utf-8")
        self._procs: dict[str, subprocess.Popen] = {}
        self._write({"jobs": {}})

    def _read(self) -> dict:
        return json.loads(self.registry.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        tmp = self.registry.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.registry)

    def jobs(self) -> dict:
        return self._read()["jobs"]

    def free_gpus(self) -> int:
        used = sum(j["gpus"] for j in self.jobs().values()
                   if j["status"] in ("running", "hung"))
        return self.gpu_count - used

    def launch(self, task: str, operation_id: str, *, gpus: int = 8,
               mode: str = "ok") -> str:
        jobs = self.jobs()
        for job_id, job in jobs.items():
            if job["operation_id"] == operation_id:
                return job_id
        if self.free_gpus() < gpus:
            raise RuntimeError(f"not enough GPUs for {task}")
        job_id = f"job-{len(jobs) + 1}"
        heartbeat = self.registry.parent / f"{job_id}.heartbeat"
        heartbeat.write_text(str(time.time()), encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-u", str(self.worker), str(heartbeat), mode],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        jobs[job_id] = {
            "task": task, "operation_id": operation_id, "gpus": gpus,
            "pid": proc.pid, "heartbeat": str(heartbeat),
            "status": "running",
        }
        self._procs[job_id] = proc
        self._write({"jobs": jobs})
        return job_id

    def status(self, job_id: str, *, stale_after: float = 0.5) -> str:
        jobs = self.jobs()
        job = jobs[job_id]
        if job["status"] != "running":
            return job["status"]
        pid = int(job["pid"])
        try:
            os.kill(pid, 0)
        except OSError:
            job["status"] = "succeeded"
            self._write({"jobs": jobs})
            return job["status"]
        heartbeat = Path(job["heartbeat"])
        if time.time() - heartbeat.stat().st_mtime > stale_after:
            return "hung"
        return "running"

    def release(self, job_id: str, *, status: str = "released") -> None:
        jobs = self.jobs()
        job = jobs[job_id]
        if job["status"] == "running":
            pid = int(job["pid"])
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        job["status"] = status
        self._write({"jobs": jobs})


SUPERVISOR = r'''
import json
import os
import pathlib
import signal
import sys
import time

registry = pathlib.Path(sys.argv[1])
data = json.loads(registry.read_text(encoding="utf-8"))
changed = False
for job in data["jobs"].values():
    if job["status"] != "running":
        continue
    heartbeat = pathlib.Path(job["heartbeat"])
    stale = not heartbeat.exists() or time.time() - heartbeat.stat().st_mtime > 0.5
    if stale:
        try:
            os.kill(int(job["pid"]), signal.SIGTERM)
        except OSError:
            pass
        job["status"] = "released_by_supervisor"
        changed = True
if changed:
    tmp = registry.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(registry)
'''


def _production_graph(tmp_path, *, launcher, store, checkpointer):
    module = _example()
    return module.build_graph(launcher, store, checkpointer=checkpointer)


def test_sqlite_checkpointer_and_store_survive_a_new_graph_instance(tmp_path):
    module = _example()
    db = tmp_path / "state.sqlite"
    conn_saver = sqlite3.connect(db, check_same_thread=False)
    saver = SqliteSaver(conn_saver)
    saver.setup()
    conn_saver.commit()
    conn_store = sqlite3.connect(db, check_same_thread=False)
    store = SqliteStore(conn_store)
    store.setup()
    conn_store.commit()
    store.put(("user", "training"), "policy",
              {"shards": module.MODEL_SHARDS, "gpu_count": module.GPU_COUNT})

    launcher = module.MockLauncher([module.Task("task", module.GPU_COUNT)])
    graph = _production_graph(tmp_path, launcher=launcher, store=store,
                              checkpointer=saver)
    result = graph.invoke(
        {"tasks": ["task"], "done": [], "next_task": "", "gpus_free": module.GPU_COUNT,
         "job_id": "", "job_status": "", "memory_loaded": False, "shards": 0},
        config={"configurable": {"thread_id": "persisted"}},
    )
    assert result["done"] == ["task"]
    conn_saver.close()
    conn_store.close()

    conn_saver2 = sqlite3.connect(db, check_same_thread=False)
    saver2 = SqliteSaver(conn_saver2)
    conn_store2 = sqlite3.connect(db, check_same_thread=False)
    store2 = SqliteStore(conn_store2)
    store2.setup()
    conn_store2.commit()
    graph2 = _production_graph(tmp_path, launcher=launcher, store=store2,
                               checkpointer=saver2)
    state = graph2.get_state({"configurable": {"thread_id": "persisted"}})
    assert state.values["done"] == ["task"]
    assert state.values["memory_loaded"] is True
    assert store2.search(("user", "training"))[-1].value["shards"] == module.MODEL_SHARDS
    conn_saver2.close()
    conn_store2.close()


def test_operation_key_is_idempotent_and_blocks_a_second_process(tmp_path):
    launcher = LocalProcessLauncher(tmp_path / "jobs.json")
    first = launcher.launch("train", "task-a")
    second = launcher.launch("train", "task-a")

    assert first == second
    assert len(launcher.jobs()) == 1
    assert launcher.free_gpus() == 0

    launcher.release(first)
    assert launcher.free_gpus() == 8
    third = launcher.launch("train", "task-b")
    assert third != first
    assert len(launcher.jobs()) == 2


def test_independent_supervisor_kills_hung_worker_and_frees_slots(tmp_path):
    launcher = LocalProcessLauncher(tmp_path / "jobs.json")
    job_id = launcher.launch("slow", "task-hung", mode="hang")
    time.sleep(1.8)
    assert launcher.status(job_id, stale_after=0.3) == "hung"

    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text(SUPERVISOR, encoding="utf-8")
    subprocess.run([sys.executable, str(supervisor), str(launcher.registry)],
                   check=True, timeout=10)

    job = launcher.jobs()[job_id]
    assert job["status"] == "released_by_supervisor"
    assert launcher.free_gpus() == 8
    proc = launcher._procs[job_id]
    proc.wait(timeout=5)
    assert proc.poll() is not None
