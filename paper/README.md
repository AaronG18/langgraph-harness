# Paper drafts

The current target venue is the **Journal of Object Technology (JOT)**, a
diamond open-access journal with no author fees.

## Files

- `jot/main.tex` -- first JOT-style draft, using the official `jot.cls`.
- `jot/jot.cls` -- official JOT class file.
- `jot/cover_letter.md` -- draft cover letter.
- `jot/README.md` -- compile and submission checklist.
- `main.tex` -- generic article version kept as an archive.
- `abstract.txt` -- plain-text abstract.
- `arxiv_metadata.md` -- archived arXiv metadata; arXiv is no longer the target.

## JOT draft status

The first draft is 5,253 words with 8 tables and a text-only architecture
figure. JOT says a typical paper is 25--30 pages, so this is a reviewable first
version, not the final submission. The next revision should add more related
work, a larger evaluation matrix, a Postgres deployment section and a real
launcher adapter.

## Compile the JOT draft

No TeX distribution is installed on the development machine, so no PDF is
included. On a machine with TeX Live / MacTeX:

```bash
cd paper/jot
pdflatex main.tex
pdflatex main.tex
```

JOT requires a PDF at submission.

## Reproduce the reported results

```bash
cd ..
python -m pytest -q
# 123 passed, 1 skipped (server E2E skipped by default)

RUN_SERVER_E2E=1 python -m pytest -q tests/test_server_e2e.py
# 1 passed

python examples/training_queue_agent.py
```

The paper reports the controlled scenario at commit `4e403ef`: compliance
1.000, first-pass 0.833, repair success 1.000, escape 0.000, one deviation,
eight GPU slots free at the end.

## Submission boundary

JOT submission needs the author's account at
`https://jot-manuscript.ca/ojs/index.php/jot/` and a compiled PDF. The
assistant can prepare the source, cover letter and checklist, but cannot submit
on the author's behalf. arXiv submission was considered and is no longer
planned; `arxiv_metadata.md` is kept only as an archive.
