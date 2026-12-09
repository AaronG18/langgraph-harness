"""Real LangGraph Agent Server E2E: HTTP, logs and persisted thread state.

This test starts `python -m langgraph_cli dev` in a subprocess. The server
imports this repository's package through tests/e2e/service_graph.py, executes
the training-queue graph over HTTP, and returns the thread state. The test
asserts the ledger, the audit rates, the server log and a clean shutdown.

Run only in the dedicated CI job:
    RUN_SERVER_E2E=1 python -m pytest -q tests/test_server_e2e.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).parents[1]
E2E_DIR = ROOT / "tests" / "e2e"
PLAN = [
    "load_memory", "plan", "launch:train_a", "watch:train_a",
    "launch:train_b", "watch:train_b",
]
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SERVER_E2E") != "1",
    reason="set RUN_SERVER_E2E=1 to start the real LangGraph Agent Server",
)


def _example():
    path = ROOT / "examples" / "training_queue_agent.py"
    spec = importlib.util.spec_from_file_location("e2e_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, limit: int = 3000) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[-limit:]


def _wait_ready(base: str, proc: subprocess.Popen, log: Path) -> None:
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError("server exited early:\n" + _tail(log))
        try:
            response = httpx.get(base + "/ok", timeout=1)
            if response.status_code == 200 and response.json().get("ok"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise AssertionError("server did not become ready:\n" + _tail(log))


def _events(state: dict, stage: str) -> list[dict]:
    return [e for e in state["harness_stages"] if e["stage"] == stage]


def test_agent_server_runs_training_graph_and_logs_success(tmp_path):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log = tmp_path / "server.log"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "langgraph_cli", "dev",
         "--config", "langgraph.json", "--port", str(port),
         "--no-browser", "--no-reload"],
        cwd=str(E2E_DIR),
        stdout=log.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        _wait_ready(base, proc, log)
        thread = httpx.post(base + "/threads", json={}, timeout=10)
        assert thread.status_code == 200, thread.text
        thread_id = thread.json()["thread_id"]

        run = httpx.post(
            base + f"/threads/{thread_id}/runs/wait",
            json={
                "assistant_id": "training",
                "input": {
                    "tasks": ["train_a", "train_b"], "done": [], "next_task": "",
                    "gpus_free": 8, "job_id": "", "job_status": "",
                    "memory_loaded": False, "shards": 0,
                },
            },
            timeout=120,
        )
        assert run.status_code == 200, run.text + "\n" + _tail(log)
        assert run.json()["done"] == ["train_a", "train_b"]
        assert run.json()["gpus_free"] == 8

        state = httpx.get(base + f"/threads/{thread_id}/state", timeout=10)
        assert state.status_code == 200, state.text
        values = state.json()["values"]

        assert _events(values, "watch:train_a")[0]["status"] == "failed"
        assert _events(values, "watch:train_a")[1]["status"] == "passed"
        assert _events(values, "watch:train_b")[0]["status"] == "passed"
        assert values["harness_deviations"][0]["stage"] == "watch:train_a"

        metrics = _example().audit_state(values, PLAN)
        assert metrics["compliance_rate"] == 1.0
        assert metrics["first_pass_rate"] == 0.833
        assert metrics["repair_success_rate"] == 1.0
        assert metrics["escape_rate"] == 0.0

        logs = _tail(log, 12000)
        assert "Starting background run" in logs
        assert "Background run succeeded" in logs
        assert "Traceback" not in logs
        assert "GraphLoadError" not in logs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
