# JOT submission draft

First JOT-style draft of:

> From Prompted Rules to Auditable Stages: Measuring and Repairing Skill/Rule
> Compliance in LangGraph Agents

## Status

- 5,253 words, 8 tables, 1 text-only architecture figure.
- Uses the official `jot.cls` (copied from the JOT template repository).
- Inline `thebibliography`, so no `.bib`/BibTeX step is required.
- No PDF is included: this machine has no TeX distribution. JOT requires a PDF
  at submission, so compile before uploading.

## Compile

```bash
cd paper/jot
pdflatex main.tex
pdflatex main.tex
```

The second run resolves references and the table of contents. The JOT class
needs the standard TeX Live packages listed in its manual (`booktabs`,
`listings`, `geometry`, `hyperref`, etc.).

## JOT submission

1. Read `cover_letter.md` and replace the placeholder contact details if needed.
2. Confirm scope with `editor@jot.fm` before submitting if you are unsure; the
   paper is a software tool/environment contribution, which JOT explicitly
   solicits.
3. Create an account at <https://jot-manuscript.ca/ojs/index.php/jot/>.
4. New submission: upload the compiled PDF, title, abstract, keywords, authors
   and affiliations; paste the cover letter.
5. Use `Independent Researcher` as the affiliation; JOT does not require a
   university affiliation. The corresponding email is collected by the system.
6. Wait for the editor acknowledgement (days), then the assigned Associate
   Editor and up to three reviewers. A decision normally arrives within three
   months.
7. On acceptance, choose CC BY, CC BY-ND or CC BY-NC-ND; JOT assigns the DOI and
   publishes continuously.

## Before submitting

JOT says a typical paper is 25--30 pages. This draft is intentionally a first
version; the next revision should add:

- more related work on agent evaluation and rule/contract systems;
- a larger evaluation matrix (more scenarios, repeated runs, failure rates);
- a Postgres-backed deployment section and a real launcher adapter;
- a discussion of reviewer trust and human-in-the-loop escalation;
- a figure for the state machine (the current figure is text-only).

Do not submit the same manuscript elsewhere while it is under JOT review.

## AI disclosure

The acknowledgments already state that generative AI was used for drafting and
editing and that the author reviewed the content and takes responsibility.
Keep that statement in the final version.
