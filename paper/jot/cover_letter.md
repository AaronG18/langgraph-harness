Dear Editor,

Please consider the manuscript "From Prompted Rules to Auditable Stages:
Measuring and Repairing Skill/Rule Compliance in LangGraph Agents" for
publication in the Journal of Object Technology.

The paper addresses a software-engineering problem in LLM agents: rules and
skills are injected as prose, but the run has no auditable record of which step
was executed, which rule was checked, or whether a repair succeeded. The
manuscript presents a rule-to-evidence contract, a stage ledger, a bounded gate
and an audit report, implemented as the open-source langgraph-harness package.
It evaluates the artifact with 124 automated tests, a real langgraph dev Agent
Server end-to-end run, SQLite checkpoint/store restart, real subprocess
idempotency and an independent supervisor.

The work fits JOT because it is a software tool/environment contribution with a
software-engineering method, not an application of software to another domain.
The artifact is available at https://github.com/AaronG18/langgraph-harness
(commit 4e403ef), and the paper reports both positive results and explicit
limits: the GPUs are simulated, the server uses an in-memory runtime, and no
human study was run.

The manuscript has not been published or submitted elsewhere, and there is no
preprint. Generative AI was used for drafting and editing; the author reviewed
the content and takes full responsibility for it.

I would be glad to suggest an Associate Editor with expertise in software
engineering tools and verification if that would help.

Sincerely,
Yuxiang Gao
Independent Researcher
https://github.com/AaronG18
