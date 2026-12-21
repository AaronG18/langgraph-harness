# langgraph-harness

**Per-node HARNESS parsing, injection and enforcement for LangGraph nodes.**

A [LangGraph](https://github.com/langchain-ai/langgraph) graph is a set of plain
callables. `StateGraph.add_node` accepts metadata, retry/cache policies, an input
schema, error handlers and timeouts — but it has **no notion of a per-node
instruction document**. `create_react_agent` has a single **graph-level** `prompt`
(plus `pre_model_hook` / `post_model_hook` for global interception). So today the
answer to *"can each node's agent parse its own HARNESS?"* is: **not natively.**

`langgraph-harness` adds that missing layer:

```python
from langgraph_harness import Harness, harnessed, current_harness, harness_messages

PLANNER = Harness.from_text("""
- MUST: return a JSON object [require="steps"]
- MUST NOT: mention internal tool names [forbid=tool_]
- SHOULD: keep the plan under 200 words
""", name="planner")

@harnessed(PLANNER, validate=True)
def planner(state, config=None):
    messages = [*harness_messages(), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}
```

`current_harness()` inside the node returns *that node's* harness — not a global
prompt, and not another node's document.

## Why a node decorator (and not only an edge or a state field)?

| Form | What it can do | Why it is not enough alone |
| --- | --- | --- |
| **Node decorator** | Binds the document to one node, exposes it inside the node, validates the output | — (this is the primary form) |
| **State field** | Carries the node→harness registry and violations across steps | Every node still has to read it manually |
| **Edge** | Routes to a repair/fallback node when rules fail | An edge runs *after* the node; it cannot inject instructions into the node's LLM call |

The package therefore ships all three, with the decorator as the entry point:
`@harnessed(...)` binds and injects, `HarnessState` records, and
`harness_gate(...)` routes.

## Install

```bash
pip install langgraph-harness
```

On PyPI: <https://pypi.org/project/langgraph-harness/>.

Requires Python 3.10+ and `langgraph>=1.0`.

## The HARNESS format

A harness is a small Markdown document. Only bullet lines that start with `MUST`,
`MUST NOT` or `SHOULD` are parsed as rules:

```markdown
# Planner harness

- MUST: return a JSON object [require="steps"]
- MUST NOT: mention internal tool names [forbid=tool_]
- SHOULD: keep the plan short
```

* `MUST` / `MUST NOT` are **enforced**; `SHOULD` failures are **warnings**.
* `[require=REGEX]` — the output must match the regex.
* `[forbid=REGEX]` — the output must not match the regex.
* Rules without an annotation are still injected into the prompt; they simply
  cannot be verified automatically.

### Sections

`#` is the document title; a `##` (or deeper) heading groups the rules below it.
The prompt then names each group, and validation can be scoped to one of them:

```markdown
# Planner harness

- MUST: reply in English [require=[A-Za-z]]

## Output format
- MUST: return JSON [require=\{\s*"steps"]

## Tone
- MUST NOT: apologise [forbid=^\s*I'm sorry]
```

```python
harness.sections()                      # {"": (R1,), "Output format": (R2,), "Tone": (R3,)}
harness.rules_in("Tone")                # (R3,)
validate_output(text, harness, sections=["Output format"])   # only R2 is checked
```

A document without `##` headings keeps the flat prompt it always had, and
`violations`/`warnings` now carry the `section` they came from.

## Three forms

### 1. Node decorator (primary)

```python
from langgraph_harness import harnessed, current_harness

@harnessed("harnesses/planner.md", validate=True)
def planner(state):
    harness = current_harness()          # this node's document
    ...
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `validate` | `False` | Check the node's returned text against `require` / `forbid` |
| `on_violation` | `"raise"` | `"raise"` → `HarnessViolation`; `"record"` → append to `harness_violations` |
| `inject_messages` | `False` | Prepend a `SystemMessage` with the harness to a copy of `state["messages"]` |
| `name` | function name | Node name used in errors |
| `count_repairs` | `False` | On `"record"`, also increment `harness_repair_count` |

The node may return a string, a state dict, **or a `Command`**. For a `Command` the
text inside `update` is validated, and the recorded violations are merged into that
same `update`, so `goto` / `graph` / `resume` come through untouched:

```python
@harnessed(PLANNER, validate=True, on_violation="record", count_repairs=True)
def planner(state):
    return Command(update={"messages": [answer]}, goto="tools")
```

### 2. State

```python
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph_harness import HarnessState

class State(HarnessState):
    messages: Annotated[list, add_messages]
```

`HarnessState` adds three optional channels: `harness` (node → raw text),
`harness_violations` (violations of the latest attempt, cleared once a node complies)
and `harness_repair_count` (how many repair attempts have run). Helpers: `harness_of`,
`violations_of`, `with_harness`, `repair_count_of`, `record_repair_attempt`.

### 3. Edge gate

```python
from langgraph.graph import END, START, StateGraph
from langgraph_harness import harness_gate

builder.add_conditional_edges(
    "planner",
    harness_gate(on_violation="repair", otherwise=END),
)
```

When `state["harness_violations"]` is non-empty the router returns `"repair"`.
Only `MUST` / `MUST NOT` failures are recorded, so a `SHOULD` warning never sends the
graph down the repair branch.

A gate can also listen to one section only, which is what you want when a repair node
can fix formatting but not tone:

```python
builder.add_conditional_edges(
    "planner",
    harness_gate(on_violation="repair", sections=["Output format"]),
)
```

A violation recorded under `Tone` is then ignored by this edge, and a violation
recorded before the first `##` heading belongs to the empty section name `""`.

Without a bound, a repair node that keeps failing sends the graph back forever and
ends in `GraphRecursionError`. Set `max_retries` to cap it:

```python
@harnessed(PLANNER, validate=True, on_violation="record", count_repairs=True)
def planner(state): ...

builder.add_conditional_edges(
    "planner",
    harness_gate(on_violation="repair", max_retries=2, on_exhausted="give_up"),
)
```

`count_repairs=True` increments `harness_repair_count` on each violation; after
`max_retries` attempts the router goes to `on_exhausted` instead of looping. A node
that finally complies clears `harness_violations`, so the gate returns `otherwise`.

## API at a glance

```python
Harness.from_text(text, name=...)      # parse Markdown
Harness.from_file(path, name=...)      # parse a file
parse_harness(text, name=...)          # same, functional form
load_harness(str | Path | Harness)     # resolve any of the three
load_harnesses(dir) -> {key: Harness}  # every .md below dir, keyed by relative path

harnessed(harness, *, validate, on_violation, inject_messages,
          count_repairs, name, stage)
current_harness()                      # inside a harnessed node
harness_messages() / harness_prompt()  # render to a SystemMessage / str

HarnessState                           # TypedDict mix-in
violations_of(state, sections=None) / harness_of(state, node) / with_harness(state, node, text)
repair_count_of(state) / record_repair_attempt(state)

harness_gate(on_violation="repair", otherwise=END,
             max_retries=None, on_exhausted=END, sections=None)

harness.sections() / harness.rules_in(section)
harness.coverage() -> Coverage(total, hard, advisory,
                               machine_checkable, prose_only, by_section)
harness.diff(other) -> HarnessDiff(added, removed, changed)   # .format() / .as_dict()

StageSpec(name, evidence=(), rule_ids=(), check=None)
evaluate_stage(spec, state, report=None) -> StageReport
stage_gate(stage, on_fail, otherwise=END, max_retries=None, on_exhausted=END)

record_stage(state, stage, status, ...) / record_deviation(state, ...)
record_skill(state, name, ...) / stage_status_of(state, stage)
audit_state(state, plan, harness=None) -> metrics dict
format_audit(payload) -> text report

triage_issue(*, issue_number, body="", comments=(), pr_numbers=(), repo="", test_log=None)
-> TriageVerdict(eligible, signals)
detect_existing_pr(issue_number, pr_numbers) -> tuple[Signal, ...]

validate_output(text, harness, sections=None) -> Report(violations, warnings)
```

## Command line

The same checks are available without writing Python, which is what a CI job
needs when it has a fixture and the harness that produced it:

```bash
# exit 0 pass, 1 violation, 2 usage/parse error
langgraph-harness check guard.md output.txt
langgraph-harness check guard.md --text "SAFE answer"
cat output.txt | langgraph-harness check guard.md

langgraph-harness check guard.md output.txt --json     # machine-readable
langgraph-harness check guard.md output.txt --strict   # SHOULD warns fail too
langgraph-harness check guard.md output.txt --section "Output format"
langgraph-harness prompt guard.md                      # what the node receives
langgraph-harness init harnesses/planner.md            # starter document with sections
langgraph-harness diff old.md new.md                   # 0 identical / 1 different / 2 error
langgraph-harness coverage guard.md                    # which rules a validator can enforce
langgraph-harness coverage guard.md --json             # same report as JSON
langgraph-harness coverage guard.md --suggest           # also propose annotations for prose-only rules
langgraph-harness audit state.json --plan plan,build,test
langgraph-harness audit state.json --plan plan,build --harness guard.md --json
langgraph-harness triage issue.json                 # exit 0 eligible / 1 skip / 2 error
langgraph-harness triage issue.json --json          # machine-readable verdict
```

`python -m langgraph_harness ...` is equivalent when the console script is not on
`PATH`. The JSON form for `check` is stable: `{harness, ok, violations[], warnings[]}`.

`coverage` makes SKILL/RULE quality measurable. A rule with `[require=...]` or
`[forbid=...]` is machine-checkable; a rule without either can only be read by the
model. The report splits the counts by `##` section, so an author can see exactly
where a prose-only rule should gain an annotation before it is trusted as a guard.

`coverage --suggest` goes one step further: for prose-only rules whose wording
states an unambiguous shape, it prints a ready-to-paste annotation and the reason.
Today it recognises "return/respond with JSON" and "cite/include a source".
It is deliberately conservative: word-count limits and "do not mention X" need
domain-specific regexes and are left for the author, because a wrong suggestion
is worse than none. Nothing is rewritten automatically — the author reviews and
pastes the proposed annotation. From Python, `suggest_annotations(harness)`
returns `Suggestion` objects with the same fields as the JSON output.

`triage` is a conservative pre-check for OSS issue hunts. It accepts a JSON object
with `number`, `body`, `comments`, `pr_numbers`, `repo`, and an optional `test_log`.
It reports soft claims (including dative "assign me" reservations without "to me",
and work announced by number such as "I opened #123" or "I've implemented ... in
#123"), existing PRs that reference the issue (issue+1/+2 are tagged as placeholders, any
other offset as `existing_pr`), known gated repositories (collaborator-only or
issue-assignment PR policies), explicit PR
declines, and unambiguous environment-only test failures. A PR offer needs a
first-person or offer lead-in, so noun phrases like "no open or closed issue or
PR" and review requests like "take a look at PR #1234" stay unflagged. A
first-person offer to submit a patch counts the same as one to submit a PR, and
a standalone "the branch is ready" is treated as an existing fix; a ready state
under a conditional lead-in ("once the branch is ready") is not. Contractions
are matched with either apostrophe, so a typographic "I’d like to work on this" is
still a claim and "Don’t assign me" is still negated. "Pull request" spelled out
counts the same as "PR", including issue-form answers like "interested in making
a pull request?" followed by "Yes" and offers to "raise a PR" or "open the ...
pull request"; a bare mention without a Yes stays clean. A GitHub tree link only
counts as a posted branch when its ref is not a commit sha or a default branch
name, so snapshot and `tree/main/...` paths are not claims. A `Branch:` label or
`fix/...` ref only counts when it actually names a branch: CI metadata such as
`Branch: refs/pull/12267/merge`, `Branch: main`, a bare commit sha, prose like
"limited to that one branch:" and "the accompanying fix/tests" stay unflagged.
An eligible verdict means "worth a closer read", not "definitely a bug"; the caller
still needs to reproduce the report and read the full discussion.

## Stage ledger and self-repair

A SKILL/RULE that says "do steps 1 to 5" is still prose until each step has an
exit criterion. `StageSpec` turns a step into evidence keys that must be present
in state, an optional predicate, and the rule ids whose report must be clean.
`@harnessed(..., stage="plan")` appends every validated attempt to
`harness_stages`, and appends failures to `harness_deviations`. Loading a
document is recorded through `record_skill`.

`stage_gate("plan", on_fail="repair", max_retries=1, on_exhausted="escalate")`
reads the ledger: a passed stage advances; a failed or missing stage goes to the
repair node until the bound is reached; then it goes to `on_exhausted` or an
`interrupt()` for a human decision. The repair node must receive the specific
failed rule text and evidence, not a generic "try again" instruction.

`audit_state(state, plan)` computes `compliance_rate`, `first_pass_rate`,
`repair_success_rate`, `escape_rate`, `skill_loads` and `stage_events` from that
ledger. First-pass and final success are reported separately so a repair loop
cannot inflate first-pass accuracy.

LangGraph writes checkpoints at super-step boundaries and restarts a whole node
after a retry or resume. Side effects before a stage boundary therefore have to
be idempotent, or wrapped as a separate node / `task`.

## Failure modes verified by integration tests

`tests/test_failure_modes.py` runs three real `StateGraph`s with a checkpointer
(and a store for the memory case). They cover the failure shapes behind
"the agent idled all night", "it forgot the instruction again", and "it went to
the wrong parking lot for four days":

- a task never sets `task_done`: the missing stage is recorded as a deviation
  and `stage_gate` routes to a repair node; audit reports first-pass 0 and
  repair success 1;
- a memory is not loaded: the stage fails, repair reads the address from a
  LangGraph `store`, and `record_skill` logs which document was used. The same
  address is available from a new `thread_id` under the same user namespace;
- `destination` drifts from `correct_address`: a `StageSpec` predicate detects
  the mismatch, records expected vs observed, and the repair node restores the
  anchored address.

Limits, stated plainly: this does not patch a closed coding agent, a closed
vehicle UI, or any closed product. It only works when the agent runs on a graph
whose nodes write the ledger. Machine-checkable conditions can be enforced; semantic correctness
still needs a test or a human reviewer. `stage_gate` checks
`harness_repair_count` **before** routing, so if the failing node increments
that counter, set `max_retries` one higher than the number of repairs you want.

## Use case: keeping an 8-GPU training queue alive

A closed-source coding agent can write the launch script, but it cannot expose
its internal task state. When a training job hangs, the agent has no hook to
notice, so all GPUs sit idle. The fix is not a better prompt; it is moving the
queue into a graph you control.

`examples/training_queue_agent.py` is a runnable mock of that setup:

- the training policy is loaded from a LangGraph Store and must produce
  `memory_loaded` evidence;
- a `StageSpec` checks the shard count and free GPU count before launch;
- every step is appended to the `HarnessState` ledger;
- a hung job is recorded as a deviation, its GPUs are released, and the next
  task runs;
- `audit_state` reports compliance, first-pass and repair rates.

```bash
python examples/training_queue_agent.py
```

The demo ends with `gpus_free=8`, both tasks in `done`, one deviation on
`watch:train_a`, `compliance_rate=1.0`, `first_pass_rate=0.833` and
`repair_success_rate=1.0`. The closed agent can keep writing code; this graph
owns task state, memory and the watchdog. A production adapter only needs
`launch`/`status`/`release`; `watchdog_tick` is the external hook a cron or
supervisor calls when the graph process itself is idle.

The example is a tested template, not a production deployment. Before using it
on a real 8-GPU queue: replace `MockLauncher` with the real launcher, use a
persistent checkpointer and store (Postgres or SQLite), make launch/retry
side effects idempotent with operation keys, and run `watchdog_tick` from a
supervisor that survives the graph process. `tests/test_training_flow.py`
exercises a compiled `StateGraph` through the hung-job, missing-memory and
no-free-GPU paths; `tests/test_production_integration.py` covers a SQLite
checkpointer/store across a graph restart, a real subprocess launcher with
operation-key idempotency, and a separate supervisor that kills a hung worker
and frees its slots. `tests/test_server_e2e.py` starts the real
`langgraph dev` Agent Server, imports this package through a graph module,
runs the scenario over HTTP with `POST /threads/{id}/runs/wait`, and asserts
the returned thread state plus server logs (`Background run succeeded`,
`graph_id=training`, no traceback). CI runs the three jobs
`training-integration`, `production-integration` and `server-e2e`, all
required on `main`.

## How it works

`@harnessed` binds the parsed harness to a `contextvars.ContextVar` for the
duration of the call and resets it in a `finally` block. Context variables are
task-local, so concurrent nodes (sync or async) do not see each other's harness.
The decorated wrapper also exposes `__harness__`, `__harness_name__` and
`__harness_node__` for introspection.

## Verification

```bash
pytest -q
# 159 passed, 1 skipped (the real server E2E; use RUN_SERVER_E2E=1)
```

The integration tests build a real `StateGraph` with two nodes that each call
`current_harness()` and assert they see *only their own* document, and a graph
where a violating node is routed to a repair node by `harness_gate`.

## Real-model demo

`examples/real_llm_demo.py` runs two nodes with conflicting harnesses and
asserts that each node answers with its own word:

```bash
python examples/real_llm_demo.py --mock                  # deterministic, no key
OPENAI_API_KEY=...   python examples/real_llm_demo.py --provider openai
DEEPSEEK_API_KEY=... python examples/real_llm_demo.py --provider deepseek
GEMINI_API_KEY=...   python examples/real_llm_demo.py --provider gemini
OLLAMA_MODEL=qwen2.5:1.5b python examples/real_llm_demo.py --provider ollama
```

## Publishing

* `.github/workflows/ci.yml` runs the test suite on Python 3.10–3.13.
* `.github/workflows/publish.yml` builds the sdist/wheel, runs `twine check`,
  and uploads to PyPI on a GitHub release. It works with a `PYPI_API_TOKEN`
  repository secret or with PyPI trusted publishing (no secret).

Locally:

```bash
python -m build
twine check dist/*
TWINE_USERNAME=__token__ TWINE_PASSWORD=pypi-... twine upload dist/*
```

## Limitations

* Regex checks are shallow: they prove a string contains (or avoids) a pattern,
  not that the model *semantically* followed the rule. Use the harness as a
  guardrail, not as a proof.
* `inject_messages=True` prepends a `SystemMessage` to the node's copy of
  `state["messages"]`; the node owns the LLM call and should not echo that
  message back into state.
* The package does not call an LLM. It parses, injects, validates and routes;
  the model invocation stays in your node.

## License

MIT
