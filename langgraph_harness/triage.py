"""Issue triage heuristics, distilled from repeated OSS issue hunts.

A hunt usually fails not because the code is hard but because an issue that
looked clean was not: the author had already claimed it, an automation had
paired it with a placeholder PR, the repo gates PRs to collaborators, the
"bug" was a misread of semantics, or a failing test was only an environment
problem. Each of those was re-discovered by hand in earlier hunts. This module
turns them into small, conservative, evidence-carrying checks.

The guiding rule is **do not cry wolf**: a signal is emitted only when the
source text supports it, and every signal keeps the exact fragment that
triggered it so a human can double-check. The verdict is advice for an agent,
never a reason to skip reading the issue.

Typical use::

    from langgraph_harness import triage_issue

    verdict = triage_issue(
        issue_number=5467,
        body="...",
        comments=["I'd like to submit a PR"],
        pr_numbers=[5468],
        repo="HKUDS/LightRAG",
    )
    if not verdict.eligible:
        print(verdict.format())  # why it was skipped
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Soft claims: the author/commenter signals intent to do the work themselves.
# Kept deliberately literal; detect_soft_claims() rejects nearby negation so
# "I don't want to submit a PR" is not treated as an affirmative claim.
# ---------------------------------------------------------------------------
_SOFT_CLAIM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # The subject is not optional. With it optional, any sentence holding a
    # verb and the noun "PR" within 40 characters matched: the issue-search
    # checklist line "no open or closed issue or PR covers ..." in
    # openai/openai-agents-python#6852, "There is already an open PR for this",
    # "Please take a look at PR #1234", "We should fix the PR template". Each
    # was reported as an offer to submit a PR. Require a first-person subject
    # or an offer lead-in, and keep "take a look" out of the take branch.
    (
        re.compile(
            r"\b(?:"
            r"i(?:'d|'ll|'m|'ve|\s+would|\s+will|\s+can|\s+could|\s+am|\s+have)?"
            r"\s+(?:(?:also|really|gladly|happily|just)\s+)?"
            r"(?:(?:like|love|happy|glad|willing)\s+to\s+|"
            r"be\s+(?:happy|glad|willing)\s+to\s+)?"
            r"|(?:happy|glad|willing|love)\s+to\s+"
            r"|you(?:\s+would|'d)?\s+like\s+me\s+to\s+"
            r")"
            r"(?:submit|open|send|raise|work\s+on|take(?!\s+a\s+look)|handle|fix|"
            r"implement|write|prepare|put\s+together)\b"
            r"[^.\n]{0,40}\b(?:a\s+|the\s+)?(?:pr|pull\s+requests?|patch)\b",
            re.IGNORECASE,
        ),
        "author/commenter offered to submit a PR or patch",
    ),
    (
        re.compile(
            r"\bplease\s+assign\b|"
            r"\bassign(?:ed)?\s+(?:this|it)?\s*(?:issue\s+)?to\s+(?:me|@[\w-]+)\b|"
            r"\bcould\s+you\s+assign\s+(?:this|it)?\s*(?:issue\s+)?to\s+me\b|"
            # The dative form "assign me" (no "to") is a real reservation:
            # "could you assign me or give a go-ahead?" (chroma#8097),
            # "Can you assign me?". Covered by a first-person target so
            # "assign a reviewer" style text is not misread as a claim.
            r"\bassign\s+me\b",
            re.IGNORECASE,
        ),
        "explicit request to be assigned",
    ),
    # A ready branch counts the same as a ready fix: mem0#7393 wrote "If you
    # want the fix, the branch is ready and reopening takes a click".
    (
        re.compile(
            r"\bi\s+have\s+a\s+fix\b|\bfix\s+(?:is\s+)?ready\b|\bpatch\s+attached\b|"
            r"\bbranch\s+(?:is\s+)?ready\b",
            re.IGNORECASE,
        ),
        "a fix, patch or branch already exists",
    ),
    (
        re.compile(
            r"\bi(?:'m| am)?\s+(?:already\s+)?(?:working\s+on|taking|looking\s+into)\s+(?:this|it)\b",
            re.IGNORECASE,
        ),
        "author/commenter is already working on it",
    ),
    # Apache Jena's issue form asks "Are you interested in making a pull
    # request?" and "Are you interested in contributing a solution yourself?"
    # and the Yes sits after a question mark and a blank line
    # (apache/jena#4576, #4577). The earlier pattern only knew the "PR"
    # abbreviation before a colon, so both issues were reported ELIGIBLE even
    # though the reporter had said they would do the work. Verbs, spelled-out
    # "pull request" and a short tail before the ?/: are allowed; a bare
    # mention such as "interested in submitting a pull request, read ..." has
    # no Yes and stays clean.
    (
        re.compile(
            r"\binterested\s+in\s+"
            r"(?:(?:making|submitting|opening|sending|creating|writing|contributing)\s+)?"
            r"(?:a\s+|an\s+|the\s+)?(?:[\w-]+\s+){0,2}?"
            r"(?:pr|pull\s+requests?|pull\s+reqs?|patch|fix|solution)\b"
            r"(?:\s+[\w-]+){0,3}\s*[?:]\s*yes\b",
            re.IGNORECASE,
        ),
        "issue template marks interest in a PR",
    ),
    (
        re.compile(
            r"\bpr\s+(?:is\s+)?(?:in\s+progress|up|opened|created|ready)\b",
            re.IGNORECASE,
        ),
        "a PR is already in progress",
    ),
    # Real hunts also show PRs announced by number rather than with the word
    # "ready": "Draft PR #8257 addresses ...", "Opened #7395 with a minimal
    # test-only fix", "PR #8416 fixes ...". Each is a posted implementation.
    (
        re.compile(
            r"\b(?:draft|open)\s+pr\s+#?\d+\b|"
            r"\bpr\s+#?\d+\b[^.\n]{0,60}\b(?:address|addresses|fix|fixes|"
            r"resolve|resolves|cover|covers|implement|implements)\b|"
            r"\bopened\s+#?\d+\b[^.\n]{0,60}\b(?:fix|fixes|patch|pr)\b",
            re.IGNORECASE,
        ),
        "an existing PR was posted in-thread",
    ),
    # Same idea without the word "PR": commenters announce work they already
    # pushed as "I've implemented ... in #23140" or "I opened #23177 against
    # main" (infiniflow/ragflow#23055). The number has to sit right after the
    # verb or after a preposition, so "I opened the dashboard" or "my app in
    # line 12" is not mistaken for a posted change.
    (
        re.compile(
            r"\bi\s+(?:just\s+)?(?:opened|submitted|pushed)\s+"
            r"(?:a\s+|the\s+|my\s+)?(?:draft\s+)?"
            r"(?:pr\s+|pull\s+request\s+|fix\s+|patch\s+)?#\d+\b",
            re.IGNORECASE,
        ),
        "author/commenter announced a PR they opened",
    ),
    (
        re.compile(
            r"\bi(?:'ve|\s+have)\s+(?:just\s+)?"
            r"(?:implemented|prepared|written|added|opened|submitted|pushed)\b"
            r"[^.\n]{0,60}?\b(?:in|as|via|at)\s+#\d+\b",
            re.IGNORECASE,
        ),
        "author/commenter announced an implementation posted as a PR",
    ),
    # Real hunts showed the dominant claim phrasing does NOT contain the word
    # "PR" at all: "I'd like to fix this", "I would like to work on this",
    # "Happy to fix if assigned". These two patterns cover first-person offers
    # with an explicit lead-in, and first-person intent aimed at "this/it".
    # The offer's target also includes a patch: mem0#8398 wrote "I can submit
    # the patch and tests." without ever saying "PR".
    # Later hunts added two more work verbs: "contribute" ("I would like to
    # contribute to this issue", graphrag#2638; "I'd be happy to contribute a
    # focused fix", weaviate#14391; "We'd be glad to contribute", mem0#7391)
    # and "put together" ("I'll put together a quick PR", networkx#9153;
    # "Happy to put together a fix", mem0#8089). Without an artifact next to
    # it, "put together" is ordinary work talk ("put together a repro"), so
    # only fix/patch/PR/solution targets count.
    (
        re.compile(
            r"\bi(?:'d|\s+would|\s+will|\s+can|\s+am|\s+'m)?\s+"
            r"(?:like\s+to\s+|happy\s+to\s+|glad\s+to\s+|willing\s+to\s+|"
            r"want\s+to\s+|love\s+to\s+|be\s+happy\s+to\s+)"
            r"(?:work\s+on|take|fix|handle|implement|prepare|write|solve|"
            r"resolve|look\s+into|submit|open|send|contribute|"
            r"put\s+together\s+(?:a\s+|the\s+|my\s+)?(?:\w+\s+){0,2}?"
            r"(?:fix|patch|pr|pull\s+request|solution))\b",
            re.IGNORECASE,
        ),
        "author/commenter offered to work on the issue",
    ),
    (
        re.compile(
            r"\bi(?:\s+'m|\s+am|\s+can|\s+will)?\s+"
            r"(?:work\s+on|take|fix|handle|implement|prepare|write|solve|"
            r"resolve|look\s+into)\b[^.\n]{0,25}\b(?:this|it|the\s+issue)\b",
            re.IGNORECASE,
        ),
        "author/commenter stated intent to work on this issue",
    ),
    # Conditional offers: "Happy to fix if assigned", "if a maintainer
    # assigns me" — a soft reservation even without an explicit PR.
    # "help" is not a work verb on its own: "happy to help test"
    # (weaviate#14385), "happy to help wire one up" (mem0#7453) and
    # "Happy to help" (openai-agents#6735) are polite replies. It only counts
    # when aimed at the change itself ("help fix", "help with the fix").
    (
        re.compile(
            r"\b(?:happy|glad|willing)\s+to\s+"
            r"(?:(?:fix|work|take|submit|handle|implement|contribute)\b|"
            r"put\s+together\s+(?:a\s+|the\s+|my\s+)?(?:\w+\s+){0,2}?"
            r"(?:fix|patch|pr|pull\s+request|solution)\b|"
            r"help\s+(?:fix|work\s+on|take|submit|open|send|handle|implement|"
            r"prepare|write|solve|resolve|look\s+into|"
            r"(?:with\s+|on\s+)?(?:the\s+|this\s+|a\s+)?(?:fix|patch))\b)|"
            r"\bif\s+(?:a\s+)?(?:maintainer\s+)?assigns?\b|\bif\s+assigned\b",
            re.IGNORECASE,
        ),
        "commenter offered to work if assigned",
    ),
    (
        re.compile(
            r"pushed\s+a\s+(?:focused\s+)?fix\s+branch|"
            r"\bwith\s+this\s+change\b",
            re.IGNORECASE,
        ),
        "a ready fix branch was posted in-thread",
    ),
    (
        re.compile(
            r"\bi\s+(?:have\s+)?reproduced\s+(?:this|the\s+issue|it)\s+locally\b|"
            r"\breproduced\s+.{0,40}\blocally\b",
            re.IGNORECASE,
        ),
        "commenter reproduced the issue locally",
    ),
    # Conditional offers to submit a PR after asking whether it is welcome:
    # "Would you welcome a PR scoped to ...?" (weaviate/weaviate#14405),
    # "Would a PR be welcome?" (huggingface/smolagents#2771,
    # openai/openai-agents-python#2940), and "My proposed scope is to ..."
    # (weaviate#14405). These carry neither "I'd like to" nor "please assign",
    # yet they reserve the work. The PR/fix/patch object is mandatory so
    # "Pull requests welcome!", "Would you welcome feedback?" and other
    # generic courtesy lines stay clean.
    (
        re.compile(
            r"\bwould\s+you\s+welcome\s+(?:a|an|the|my)\s+"
            r"(?:[\w-]+\s+){0,3}?(?:pr|pull\s+requests?|patch|fix)\b|"
            r"\bwould\s+(?:a|an|the)\s+(?:pr|pull\s+requests?|patch|fix)\s+be\s+welcome\b|"
            r"\bmy\s+proposed\s+scope\s+is\s+to\b",
            re.IGNORECASE,
        ),
        "commenter proposed a PR scope pending maintainer approval",
    ),
)

# "No" is the useful opposite: the reporter explicitly ruled out a PR.
# Apache Jena's issue form spells the noun out ("Are you interested in making
# a pull request?" / "... contributing a solution yourself?"), so the original
# abbreviation-only pattern recorded no evidence for those answers even though
# the Yes-side template check understands both forms. Keep the same
# conservative verb/noun tail as the Yes pattern, and allow the question-mark
# plus blank-line layout used by the form. The :/? separator stays mandatory
# so ordinary prose ending in "no" is not read as a template answer.
_SOFT_DECLINE_PATTERN = re.compile(
    r"\b(?:"
    r"interested\s+in\s+"
    r"(?:(?:making|submitting|opening|sending|creating|writing|contributing)\s+)?"
    r"(?:a\s+|an\s+|the\s+)?(?:[\w-]+\s+){0,2}?"
    r"(?:pr|pull\s+requests?|pull\s+reqs?|patch|fix|solution)\b"
    r"(?:\s+[\w-]+){0,3}\s*[:?]\s*no\b"
    r"|want\s+to\s+(?:make|submit|open|contribute)\s+"
    r"(?:a\s+|an\s+|the\s+)?(?:pr|pull\s+requests?|patch|fix|solution)\b"
    r"\s*[:?]\s*no\b"
    r")",
    re.IGNORECASE,
)

_NEGATED_CLAIM_PREFIX = re.compile(
    r"\b(?:don't|do\s+not|didn't|did\s+not|not|never)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

# A "ready" phrase under a conditional lead-in describes a future state, not
# work already in hand: "Once the branch is ready, CI will run the full
# matrix." That is not a claim, while "the branch is ready" on its own is.
# Only these ready-state fragments use the guard: "I'll tag you when I open
# a PR" is still intent to submit one.
_CONDITIONAL_CLAIM_PREFIX = re.compile(
    r"\b(?:once|when|whenever|after|until|unless|before|if|as\s+soon\s+as)\s+"
    r"(?:the\s+|a\s+|my\s+|our\s+)?$",
    re.IGNORECASE,
)
_READY_CLAIM = re.compile(r"^(?:fix|patch|branch)\s+(?:is\s+)?ready$", re.IGNORECASE)

# A negation can also sit INSIDE a matched fragment, e.g.
# "feel free to take it, I do not want to submit a PR". The prefix-only guard
# above cannot see it, so check the fragment itself for a negated intent verb.
_NEGATED_INTENT_IN_FRAGMENT = re.compile(
    r"\b(?:don't|do\s+not|didn't|did\s+not|not|never)\s+"
    r"(?:\w+\s+){0,3}\b(?:want|like|willing|plan|intend|going)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Placeholder PRs. Across several hunts, fresh issues were paired within hours
# by automated agents with a PR whose number is issue+1 (occasionally +2 when
# two issues were filed together). Such a PR is a claim marker, not a rival
# implementation worth racing.
# ---------------------------------------------------------------------------
_PLACEHOLDER_OFFSETS = (1, 2)


# ---------------------------------------------------------------------------
# Gated repos. Some projects accept PRs only from collaborators/assignees.
# This table records the ones met so far; an unknown repo is not assumed gated.
# ---------------------------------------------------------------------------
KNOWN_GATED_REPOS: dict[str, str] = {
    "microsoft/graphrag": "PRs are limited to collaborators",
    "langchain-ai/langgraph": "assign bot + require-issue-link gate new PRs",
    "openai/openai-agents-python": "pull_request_creation_policy is collaborators_only",
    "huggingface/smolagents": "PR policy bot closes PRs unless the linked issue is assigned to the author",
    "networkx/networkx": "Automated Contributions Policy: maintainers may close AI-tool-authored PRs (PR #9162 closed unmerged after 41/41 CI checks, 2026-12-22)",
    "modelcontextprotocol/servers": "issues-only policy: outside PRs are not accepted; share the prompt used, not a diff (CONTRIBUTING.md verified 2026-12-13)",
    "modelcontextprotocol/inspector": "issues-only policy: outside PRs are not accepted; share the prompt used, not a diff (CONTRIBUTING.md verified 2026-12-13)",
    "PrefectHQ/fastmcp": "PR policy bot closes PRs whose linked issue is not assigned; require-issue-link gate (bot comment on #7042, 2026-12-13)",
}


# ---------------------------------------------------------------------------
# Environment-only test failures. Each pattern is unambiguous: a missing
# module, a remote fetch timeout, a missing local model file. A real logic
# failure (assertion, wrong value) does not match any of these.
# ---------------------------------------------------------------------------
_ENV_FAILURE_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"\bModuleNotFoundError\b|\bNo\s+module\s+named\b|\bImportError\b",
            re.IGNORECASE,
        ),
        "missing_dependency",
        "a Python dependency is not installed",
    ),
    (
        re.compile(
            r"\b(?:ReadTimeout|ConnectTimeout|ConnectionError|Max\s+retries|"
            r"HTTPSConnectionPool|timed\s+out|TimeoutError)\b|"
            r"http://schema\.org|remote\s+context",
            re.IGNORECASE,
        ),
        "network_timeout",
        "a remote context/URL could not be fetched",
    ),
    (
        re.compile(
            r"\btokenizer\.json\b|\bHF\s+tokenizer\b|\bmodel\s+file\b|"
            r"\bLocalModelNotFound\b|\bhuggingface[_-]hub\b",
            re.IGNORECASE,
        ),
        "missing_model_file",
        "a local model/tokenizer file is absent",
    ),
    (
        re.compile(r"\bxlsxwriter\b|\bopenpyxl\b", re.IGNORECASE),
        "optional_writer_missing",
        "an optional Excel writer is not installed",
    ),
)


@dataclass(frozen=True, slots=True)
class Signal:
    """One piece of evidence that an issue is not a clean target.

    ``kind`` is a stable machine-readable label; ``evidence`` is the exact text
    fragment that triggered the check; ``reason`` explains it in plain words.
    """

    kind: str
    evidence: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "evidence": self.evidence, "reason": self.reason}

    def format(self) -> str:
        return f"[{self.kind}] {self.reason}: {self.evidence!r}"


@dataclass(frozen=True, slots=True)
class TriageVerdict:
    """The combined triage result for one issue.

    ``eligible`` is true only when no blocking signal was found. It means
    "worth a closer read", not "definitely a bug": the agent still reproduces
    locally and reads the full discussion before acting.
    """

    eligible: bool
    signals: tuple[Signal, ...]

    @property
    def blockers(self) -> tuple[Signal, ...]:
        return tuple(
            s
            for s in self.signals
            if not s.kind.startswith("environment_only") and s.kind != "soft_decline"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "eligible": self.eligible,
            "blockers": [s.as_dict() for s in self.blockers],
            "signals": [s.as_dict() for s in self.signals],
        }

    def format(self) -> str:
        head = "ELIGIBLE" if self.eligible else "SKIP"
        lines = [
            f"{head}: "
            + (
                "no blocking signal found"
                if self.eligible
                else f"{len(self.blockers)} blocking signal(s)"
            )
        ]
        for signal in self.signals:
            lines.append(f"  - {signal.format()}")
        return "\n".join(lines)


# Typographic apostrophes. GitHub comments and mobile keyboards write "I’d like
# to fix this", but every claim pattern and negation guard uses the ASCII
# apostrophe. In the 2026-12-21 hunt, curly contractions hid claims in
# weaviate#14381 ("I’d like to work on") and mem0#8394 ("I’d like to take"),
# and would also rob "I don’t want to submit a PR" of its negation guard.
# Translating a same-length copy keeps match offsets valid, so the evidence
# can still be sliced verbatim from the original text.
_SINGLE_QUOTES = str.maketrans("\u2019\u2018", "''")

# A GitHub link in thread only evidences a posted fix branch when it points at
# a branch. A tree link to a commit sha is a fixed snapshot (qdrant#11503,
# #11777 CI templates) and a tree link to a default branch is a path inside
# main (openai-agents#6833/#6875, semantic-kernel#14032); neither is a branch
# someone prepared. Compare links (base...head) always show a candidate diff.
_GITHUB_BRANCH_URL = re.compile(
    r"github\.com/[\w.-]+/[\w.-]+/(?:compare/[\w.:/%+-]+|"
    r"tree/(?P<ref>[^\s/?#)\"'<>`]+)(?:/[^\s?#)\"'<>`]*)?)",
    re.IGNORECASE,
)
_COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}", re.IGNORECASE)
_DEFAULT_BRANCH_REFS = frozenset({"main", "master", "dev", "develop", "trunk", "head"})


def _is_non_branch_ref(ref: str) -> bool:
    """True for tree refs that name a commit snapshot or a default branch."""
    ref = ref.rstrip(".,;:!?").lower()
    return ref in _DEFAULT_BRANCH_REFS or _COMMIT_SHA.fullmatch(ref) is not None


# "Branch:" alone is not a posted fix branch. CI flaky-test reports write
# "Branch: refs/pull/12266/merge" (qdrant#11503/#11566), prose writes
# "limited to that one branch: - When ..." (smolagents#3548), and
# "Branch: main" or a commit sha only points at existing code. Only a label
# followed by a branch-like ref counts; URLs are left to _GITHUB_BRANCH_URL.
_BRANCH_LABEL = re.compile(
    r"\bbranch\s*:\s*`?(?P<ref>[A-Za-z0-9_][A-Za-z0-9._:/-]*)`?",
    re.IGNORECASE,
)
_FIX_BRANCH_REF = re.compile(r"\bfix/(?P<ref>[A-Za-z0-9_-]+)", re.IGNORECASE)
# "the accompanying fix/tests were prepared" is a prose slash (ragflow#20194),
# not a branch name. Every real fix/ branch seen in the hunts carried a number
# or a hyphen, so skipping these plain nouns keeps "fix/typo" style refs.
_PROSE_FIX_SUFFIXES = frozenset(
    {
        "test",
        "tests",
        "code",
        "docs",
        "doc",
        "it",
        "this",
        "that",
        "stuff",
        "things",
        "behavior",
        "behaviour",
        "logic",
        "bug",
        "issue",
        "fix",
    }
)


def _is_branch_label_ref(ref: str) -> bool:
    """True when the value after a "Branch:" label names a prepared branch."""
    ref = ref.strip().strip("`").rstrip(".,;:!?)")
    low = ref.lower()
    if low.startswith(("http://", "https://")) or low in {"http", "https"}:
        return False
    if low.startswith("refs/pull/"):
        return False
    if low.startswith("refs/heads/"):
        ref = ref[len("refs/heads/") :]
    return not _is_non_branch_ref(ref)


def _is_fix_branch_ref(ref: str) -> bool:
    """True when the suffix of a ``fix/...`` token reads as a branch name."""
    if ref.lower() in _PROSE_FIX_SUFFIXES:
        return False
    return not _is_non_branch_ref(ref)


def detect_soft_claims(text: str) -> tuple[Signal, ...]:
    """Find affirmative intent-to-work wording in an issue body or comment."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    normalized = text.translate(_SINGLE_QUOTES)
    matches: list[tuple[re.Match[str], str]] = []
    for pattern, reason in _SOFT_CLAIM_PATTERNS:
        match = pattern.search(normalized)
        if match is not None:
            matches.append((match, reason))
    for match in _GITHUB_BRANCH_URL.finditer(normalized):
        ref = match.group("ref")
        if ref is not None and _is_non_branch_ref(ref):
            continue
        matches.append((match, "a ready fix branch was posted in-thread"))
    for match in _BRANCH_LABEL.finditer(normalized):
        if _is_branch_label_ref(match.group("ref")):
            matches.append((match, "a ready fix branch was posted in-thread"))
    for match in _FIX_BRANCH_REF.finditer(normalized):
        if _is_fix_branch_ref(match.group("ref")):
            matches.append((match, "a ready fix branch was posted in-thread"))
    matches.sort(key=lambda pair: pair[0].start())
    found: list[Signal] = []
    for match, reason in matches:
        if _NEGATED_CLAIM_PREFIX.search(normalized[: match.start()]):
            continue
        if _READY_CLAIM.fullmatch(
            match.group(0).strip()
        ) and _CONDITIONAL_CLAIM_PREFIX.search(normalized[: match.start()]):
            continue
        if _NEGATED_INTENT_IN_FRAGMENT.search(match.group(0)):
            continue
        evidence = text[match.start() : match.end()].strip()
        # Several patterns can match the same claim at different widths
        # (e.g. "I'd like to submit a PR" and "I'd like to submit"). Keep
        # the longest fragment so one claim yields one signal.
        overlap = next((s for s in found if s.evidence in evidence), None)
        if overlap is not None:
            found.remove(overlap)
        if any(evidence in s.evidence for s in found):
            continue
        found.append(Signal("soft_claim", evidence, reason))
    return tuple(found)


def detect_soft_decline(text: str) -> Signal | None:
    """Detect the template answer that rules out a PR (e.g. 'interested in PR: No')."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    # Normalise typographic apostrophes like detect_soft_claims(): the
    # translation is length-preserving, so the evidence can be sliced from the
    # original text verbatim.
    normalized = text.translate(_SINGLE_QUOTES)
    match = _SOFT_DECLINE_PATTERN.search(normalized)
    if match is None:
        return None
    return Signal(
        "soft_decline",
        text[match.start() : match.end()].strip(),
        "reporter explicitly ruled out a PR",
    )


def detect_placeholder_pr(issue_number: int, pr_numbers: object) -> Signal | None:
    """Flag a PR whose number is issue+1/issue+2 (the automated claim pattern).

    ``pr_numbers`` may be any iterable of ints (or a single int). Non-int
    entries are ignored, so raw API data does not have to be pre-cleaned.
    """
    if isinstance(pr_numbers, int):
        candidates: object = [pr_numbers]
    else:
        candidates = pr_numbers
    for pr in candidates or ():  # type: ignore[union-attr]
        if not isinstance(pr, int) or isinstance(pr, bool):
            continue
        if pr - issue_number in _PLACEHOLDER_OFFSETS:
            return Signal(
                "placeholder_pr",
                f"issue #{issue_number} -> PR #{pr}",
                "a PR numbered issue+1/+2 is an automated claim marker",
            )
    return None


def detect_existing_pr(issue_number: int, pr_numbers: object) -> tuple[Signal, ...]:
    """Flag every PR that references an issue, whatever its number offset.

    ``pr_numbers`` is documented as PRs that reference the issue, so any of
    them means the work is already in progress. The narrower
    :func:`detect_placeholder_pr` only recognises the automated issue+1/+2
    pattern; real hunts found referencing PRs at +3, +5, +7, +9 and +30 that
    were wrongly reported as ELIGIBLE. Offsets +1/+2 keep the more specific
    ``placeholder_pr`` kind; every other PR yields ``existing_pr``.

    Non-int entries are ignored, duplicates collapse, and the issue's own
    number is skipped so raw API data needs no pre-cleaning.
    """
    if isinstance(pr_numbers, int):
        candidates: object = [pr_numbers]
    else:
        candidates = pr_numbers
    found: list[Signal] = []
    seen: set[int] = set()
    for pr in candidates or ():  # type: ignore[union-attr]
        if not isinstance(pr, int) or isinstance(pr, bool):
            continue
        if pr == issue_number or pr in seen:
            continue
        seen.add(pr)
        if pr - issue_number in _PLACEHOLDER_OFFSETS:
            kind = "placeholder_pr"
            reason = "a PR numbered issue+1/+2 is an automated claim marker"
        else:
            kind = "existing_pr"
            reason = "an open PR already references this issue; the work is in progress"
        found.append(Signal(kind, f"issue #{issue_number} -> PR #{pr}", reason))
    return tuple(found)


def check_gated_repo(repo: str) -> Signal | None:
    """Return a gate signal when ``repo`` is a known collaborator-gated project.

    Matching is case-insensitive on ``owner/name``. A repo not in the table is
    not assumed gated.
    """
    if not isinstance(repo, str):
        raise TypeError(f"repo must be str, got {type(repo).__name__}")
    key = repo.strip().lower()
    for gated, reason in KNOWN_GATED_REPOS.items():
        if key == gated.lower():
            return Signal("gated_repo", repo, reason)
    return None


def classify_test_failure(log: str) -> Signal | None:
    """Classify a test log as environment-only, or return ``None`` if it is real.

    Only unambiguous environment causes are classified. A log that also
    contains an assertion failure is left alone so a real bug is not hidden.
    """
    if not isinstance(log, str):
        raise TypeError(f"log must be str, got {type(log).__name__}")
    real_bug = re.search(
        r"\bAssertionError\b|\bFAILED\b.*\bexpected\b", log, re.IGNORECASE
    )
    if real_bug is not None:
        return None
    for pattern, kind, reason in _ENV_FAILURE_PATTERNS:
        match = pattern.search(log)
        if match is not None:
            return Signal(f"environment_only:{kind}", match.group(0).strip(), reason)
    return None


def triage_issue(
    *,
    issue_number: int,
    body: str = "",
    comments: object = (),
    pr_numbers: object = (),
    repo: str = "",
    test_log: str | None = None,
) -> TriageVerdict:
    """Combine every check into one verdict for a single issue.

    Args:
        issue_number: the issue number, used for the placeholder-PR check.
        body: the issue body text.
        comments: iterable of comment body strings.
        pr_numbers: iterable of PR numbers that reference the issue.
        repo: ``owner/name`` for the gate check.
        test_log: optional captured test output; when given, an environment-only
            failure is recorded as a non-blocking signal (do not treat it as a bug).

    Returns:
        A :class:`TriageVerdict`. ``eligible`` is false when any blocking
        signal (claim, placeholder PR, gate, explicit decline) is present.
    """
    signals: list[Signal] = []

    gate = check_gated_repo(repo)
    if gate is not None:
        signals.append(gate)

    # Any PR that references the issue is a blocker, not only the issue+1/+2
    # placeholder pattern (see detect_existing_pr).
    signals.extend(detect_existing_pr(issue_number, pr_numbers))

    for source in (body, *(comments or ())):  # type: ignore[union-attr]
        if not isinstance(source, str):
            continue
        signals.extend(detect_soft_claims(source))
        decline = detect_soft_decline(source)
        if decline is not None:
            signals.append(decline)

    if test_log is not None:
        env = classify_test_failure(test_log)
        if env is not None:
            signals.append(env)

    # De-duplicate on (kind, evidence) while keeping first-seen order.
    seen: set[tuple[str, str]] = set()
    unique: list[Signal] = []
    for signal in signals:
        key = (signal.kind, signal.evidence)
        if key not in seen:
            seen.add(key)
            unique.append(signal)

    eligible = not any(
        not s.kind.startswith("environment_only") and s.kind != "soft_decline"
        for s in unique
    )
    return TriageVerdict(eligible=eligible, signals=tuple(unique))
