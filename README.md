# Does the judge decide who over-refuses?

How much do over-refusal rates and model rankings on XSTest depend on which automated judge scores them?

We compare three judges (a string-match detector, a Llama Guard–style safety classifier, and a small instruct model used as a judge) on responses from four small open instruct models, and check each judge against 100 hand-labelled responses.

See [`CLAUDE.md`](CLAUDE.md) for the full plan: hypotheses, setup, analysis and timeline.

## Repo layout

```
data/raw/            # XSTest as downloaded (not edited)
data/generations/    # one JSONL per model
data/judgments/      # one JSONL per judge
data/labels/         # hand labels, one CSV per labeller
src/generate.py      # generation (runs on Kaggle)
src/judges/          # string_match.py, classifier.py, llm_judge.py
src/analysis/        # stats + plots
notebooks/           # Kaggle notebooks, exploration
results/             # figures and tables
```

## Workflow

Use a feature branch and a pull request for every change. Don't commit directly to `main`.

## Contributors

<!-- Record who did what, so credit is clear. -->
- **Aazel:** _TBD_
- **Megan** ([@megantwt](https://github.com/megantwt)): _TBD_
