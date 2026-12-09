# Paper: From Prompted Rules to Auditable Stages

This directory contains the arXiv-ready manuscript for `langgraph-harness`.

## Files

- `main.tex` -- self-contained LaTeX source with an inline bibliography.
- `abstract.txt` -- plain-text abstract for the arXiv submission form.
- `arxiv_metadata.md` -- categories, author metadata and submission checklist.
- `README.md` -- this file.

## Compile

No LaTeX compiler is installed on the development machine, so the PDF was not
generated locally. On a machine with TeX Live / MacTeX:

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

The document uses only standard packages: `geometry`, `amsmath`, `booktabs`,
`enumitem`, `microtype`, `hyperref`.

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

The manuscript and metadata are ready, but the actual arXiv submission needs
the author's arXiv account, email confirmation and any required endorsement.
The assistant that prepared this package does not have those credentials and
must not create or submit on the author's behalf. Follow `arxiv_metadata.md`
after reviewing the title, author name, affiliation and license.
