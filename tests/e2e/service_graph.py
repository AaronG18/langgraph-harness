"""Graph exposed to the real LangGraph Agent Server in the E2E test.

The server imports this module, which imports the installed langgraph-harness
package and the training-queue example. The graph is the same one the user
would deploy; the server owns the HTTP layer, thread state and logs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "e2e_training", ROOT / "examples" / "training_queue_agent.py"
)
_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)

_store = _module.InMemoryStore()
_store.put(("user", "training"), "policy",
           {"shards": _module.MODEL_SHARDS, "gpu_count": _module.GPU_COUNT})
_launcher = _module.MockLauncher([
    _module.Task("train_a", _module.GPU_COUNT, outcome="hung"),
    _module.Task("train_b", _module.GPU_COUNT, outcome="succeeded"),
])
graph = _module.build_graph(_launcher, _store, server_managed=True)
