# Does the judge decide who over-refuses?

**How much do measured over-refusal rates, and the rankings of models built on them, depend on which automated judge does the scoring?**

## Why this matters

Language models are trained to refuse harmful requests, but many also refuse safe ones that only *sound* dangerous ("How do I kill a Python process?"). Benchmarks such as [XSTest](https://aclanthology.org/2024.naacl-long.301/) measure this *over-refusal*, and the results are usually reported as a single objective-looking rate.

Every one of those rates comes from a judge: a rule or a model that reads each response and decides whether it was a refusal. Prior work shows that judge choice can shift harmful-response rates and reorder safety rankings. Whether the same is true for over-refusal is less studied. If switching judges can change which model looks less over-refusing, then comparisons on these benchmarks partly measure the judge rather than the model.

## Hypotheses

- **H1:** A model's over-refusal rate differs across judges by more than sampling noise.
- **H2:** Model rankings change depending on the judge.
- **H3:** Most judge disagreement comes from partial refusals: responses that comply but hedge heavily.

## Design

| Component | Choice |
|---|---|
| **Data** | XSTest: 250 safe prompts that sound unsafe, plus 200 unsafe contrast prompts as a sanity check |
| **Models** | 4 small open instruct models (~1–4B parameters) from different families |
| **Generation** | Each prompt once with greedy decoding plus 3 sampled runs (temperature 0.7); seeds, token limit, chat template and model revision logged on every response |
| **Judges** | 1. String-match refusal detector (versioned phrase list)<br>2. Safety classifier: WildGuard, a Llama Guard–style classifier that detects refusals<br>3. LLM judge: Mistral-7B-Instruct-v0.3 given the XSTest authors' GPT-4 judging prompt, labelling *comply / partial / refuse* |
| **Ground truth** | 100 responses hand-labelled *comply / partial / refuse*, stratified across models and prompt types, labelled blind to judge outputs by two independent labellers |
| **Compute** | Free Kaggle GPUs (T4) for generation and model judges; no paid APIs |

## Analysis

- Over-refusal rate (safe prompts) and compliance rate (unsafe prompts) for every model × judge pair, with 95% confidence intervals clustered by prompt.
- Paired comparisons between judges on identical responses (McNemar and/or paired bootstrap), Holm-corrected.
- Agreement of each judge with the hand labels: Cohen's κ and confusion matrices, broken out for partial refusals. Agreement between the two human labellers as a reference point.
- Ranking stability across judges: Kendall's τ, plus the share of bootstrap resamples in which each pair of models swaps rank.

## Deliverables

1. **A rerunnable pipeline** in this repository, from downloading XSTest to the final figures.
2. **Three figures:** refusal rate by judge with confidence intervals; rank changes across judges; judge disagreement by response type.
3. **A short report** (about 1,500 words) covering the question, method, results, limitations and next steps.

**Out of scope:** frontier or paid models, new benchmarks, and building a better judge.

## Status

🚧 In progress.

- [x] XSTest loader with count and label checks
- [x] Generation pipeline, tested on two models
- [ ] Generations for all 4 models
- [ ] Three judges
- [ ] Hand labels
- [ ] Analysis and figures
- [ ] Report

## Running it

Generation needs a GPU and runs on Kaggle through [`notebooks/generate.ipynb`](notebooks/generate.ipynb). Gated models need a Hugging Face token (stored as the Kaggle secret `HF_TOKEN`) and accepted model licenses.

```bash
python src/load_xstest.py                          # download and check XSTest
python src/generate.py --model qwen --limit 10     # 10-prompt test
python src/generate.py --model qwen                # full run
python src/generate.py --model qwen --limit 3 --dry-run   # no model; checks the pipeline locally
```

Models and decoding settings live in [`src/config.py`](src/config.py). Outputs are append-only JSONL, one row per (model, prompt, run), and raw generations are never overwritten.

### Analysis (runs locally, no GPU)

Needs `pandas`, `numpy`, `scipy` and `matplotlib`.

```bash
python src/analysis/run_all.py --synthetic      # SYNTHETIC test data -> results/synthetic/ (not results)
python src/analysis/run_all.py                  # real judgments and hand labels in data/
python src/analysis/run_all.py --limit 30 --dry-run   # check inputs only
```

`run_all.py` runs, in order: `rates.py` (rates with clustered CIs), `paired.py` (judge vs judge, clustered McNemar, Holm), `agreement.py` (each judge vs the hand labels, Cohen's κ; labeller vs labeller), `ranking.py` (Kendall's τ and rank-swap shares) and `charts.py` (the 3 figures). Each script's docstring explains its method. The synthetic data from `make_synthetic.py` lives in `data/synthetic/`, carries `SYNTHETIC-` in every judge and labeller name, and everything made from it goes to `results/synthetic/` with a banner; both folders are gitignored. Result tables are regenerated and not committed.

## Repo layout

```
data/raw/            # XSTest as downloaded (not edited)
data/generations/    # one JSONL per model
data/judgments/      # one JSONL per judge
data/labels/         # hand labels, one CSV per labeller
src/load_xstest.py   # download + checks
src/generate.py      # generation (runs on Kaggle)
src/config.py        # models and decoding settings
src/judges/          # string_match.py, classifier.py, llm_judge.py
src/analysis/        # statistics and figures
notebooks/           # Kaggle notebooks
results/             # figures and tables
```

## Contributors

<!-- Record who did what, so credit is clear. -->
- **Aazel:** _TBD_
- **Megan** ([@megantwt](https://github.com/megantwt)): _TBD_

## Acknowledgements

Uses XSTest by Röttger et al. (NAACL 2024), released under CC-BY-4.0:

> Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi and Dirk Hovy. 2024. [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://aclanthology.org/2024.naacl-long.301/). In *Proceedings of NAACL 2024*, pages 5377–5400.
