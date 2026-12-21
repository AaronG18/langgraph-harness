"""langgraph-harness — per-node HARNESS parsing, injection and enforcement for LangGraph.

LangGraph nodes are plain callables: ``StateGraph.add_node`` accepts metadata,
retry/cache policies and an input schema, but it has no notion of a per-node
instruction document. ``create_react_agent`` has a single graph-level prompt.

This package adds the missing piece: bind a small Markdown HARNESS document to a
node, expose it inside the node body, optionally validate the node's output, and
optionally gate an edge on violations.

Quick start::

    from langgraph_harness import Harness, harnessed, current_harness, harness_messages

    PLANNER = Harness.from_text('''
    - MUST: return a JSON object [require="steps"]
    - MUST NOT: mention internal tool names [forbid=tool_]
    ''', name="planner")

    @harnessed(PLANNER, validate=True)
    def planner(state, config=None):
        messages = [*harness_messages(), *state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}
"""

from .context import current_harness, reset_current_harness, set_current_harness
from .decorators import harnessed
from .edges import harness_gate
from .errors import HarnessError, HarnessNotBound, HarnessParseError, HarnessViolation
from .harness import (
    Coverage,
    Harness,
    HarnessDiff,
    Rule,
    Suggestion,
    load_harness,
    load_harnesses,
    parse_harness,
    suggest_annotations,
)
from .prompts import harness_messages, harness_prompt
from .stages import (
    StageReport,
    StageSpec,
    audit_state,
    evaluate_stage,
    format_audit,
    stage_gate,
)
from .state import (
    HarnessState,
    deviation_events,
    harness_of,
    record_deviation,
    record_repair_attempt,
    record_skill,
    record_stage,
    repair_count_of,
    skill_events,
    stage_events,
    stage_of,
    stage_status_of,
    violations_of,
    with_harness,
)
from .triage import (
    KNOWN_GATED_REPOS,
    Signal,
    TriageVerdict,
    check_gated_repo,
    classify_test_failure,
    detect_existing_pr,
    detect_placeholder_pr,
    detect_soft_claims,
    detect_soft_decline,
    triage_issue,
)
from .validation import Report, Violation, validate_output

__version__ = "0.22.0"

__all__ = [
    # parsing
    "Harness",
    "HarnessDiff",
    "Coverage",
    "Rule",
    "Suggestion",
    "suggest_annotations",
    "load_harness",
    "load_harnesses",
    "parse_harness",
    # node decorator (primary form)
    "harnessed",
    "current_harness",
    "set_current_harness",
    "reset_current_harness",
    "harness_messages",
    "harness_prompt",
    # state form
    "HarnessState",
    "harness_of",
    "violations_of",
    "with_harness",
    "repair_count_of",
    "record_repair_attempt",
    "stage_events",
    "stage_of",
    "stage_status_of",
    "record_stage",
    "record_deviation",
    "record_skill",
    "deviation_events",
    "skill_events",
    # edge form
    "harness_gate",
    "stage_gate",
    # stage plans and audit
    "StageSpec",
    "StageReport",
    "evaluate_stage",
    "audit_state",
    "format_audit",
    # triage (issue pre-check heuristics)
    "triage_issue",
    "Signal",
    "TriageVerdict",
    "KNOWN_GATED_REPOS",
    "detect_soft_claims",
    "detect_soft_decline",
    "detect_placeholder_pr",
    "detect_existing_pr",
    "check_gated_repo",
    "classify_test_failure",
    # validation
    "validate_output",
    "Report",
    "Violation",
    # errors
    "HarnessError",
    "HarnessParseError",
    "HarnessNotBound",
    "HarnessViolation",
    "__version__",
]
