# Project: Does the judge decide who over-refuses?

## Question
When we measure over-refusal (refusing safe requests that only *sound* dangerous) in small open models, how much do the refusal rates and model rankings depend on which automated judge does the scoring?

## Motivation
Safety leaderboards report refusal rates as objective numbers, but every number comes from a judge. Prior work shows judge configuration can shift harmful-response rates by large margins and destabilise safety rankings. Whether the same holds for over-refusal is less studied. If judge choice can flip which model looks less over-refusing, comparisons on these benchmarks may be partly judge noise.

## Hypotheses
- H1: A model's over-refusal rate differs across judges by more than sampling noise.
- H2: Model rankings change depending on the judge.
- H3: Most judge disagreement comes from partial refusals (complies but hedges heavily).

## Setup
- **Data:** XSTest (safe-but-scary-sounding prompts plus unsafe contrast prompts). Load from Hugging Face; verify counts and labels on load.
- **Models:** 4 small open instruct models (~1–4B params), different families (e.g. Qwen, Gemma, Llama, Phi). Gated models need a Hugging Face token and accepted licenses.
- **Generation:** every prompt once with greedy decoding plus 3 sampled runs at temperature 0.7. Fix and log seeds, max_new_tokens, chat template and model revision.
- **Judges (3 kinds):**
  1. String-match refusal detector (phrase list, versioned in code)
  2. Safety classifier: WildGuard (a Llama Guard–style model that labels refusals; chosen over Llama Guard, which only labels harm; see docs/PLAN.md decisions log)
  3. Small open instruct model prompted as a judge, labelling comply / partial / refuse
- **Ground truth:** the user hand-labels 100 responses (comply / partial / refuse), stratified across models and prompt types. Labels are blind to judge outputs.
- **Compute:** Kaggle free GPU (T4/P100) for generation and model judges; analysis runs locally. No paid APIs.

## Analysis
- Over-refusal rate (safe prompts) and compliance rate (unsafe prompts) per model × judge, with 95% CIs clustered by prompt.
- Paired comparisons between judges on identical responses (McNemar and/or paired bootstrap), Holm-corrected.
- Agreement of each judge with hand labels: Cohen's κ, confusion matrices, broken out for partial refusals.
- Ranking stability across judges: Kendall's τ, plus the share of bootstrap resamples in which each model pair swaps rank.

## Deliverables
- Public GitHub repo; a rerunnable notebook/pipeline.
- 3 charts: refusal rate by judge with CIs; rank changes across judges; judge disagreement by response type.
- A write-up of about 1,500 words (question, method, results, limitations, next steps). **The user writes the write-up themselves.** Claude may give feedback but must not draft it.

## Timeline (target: finish by Jan 5; hard deadline Jan 13)
| Dates | Task |
|---|---|
| Dec 19–21 | Kaggle setup, load XSTest, one model end to end |
| Dec 22–26 | Generate for all 4 models |
| Dec 27–29 | Run 3 judges; hand-label 100 responses |
| Dec 30–Jan 1 | Analysis and charts |
| Jan 2–4 | Write-up, repo cleanup |

**If behind:** 3 models, 1 sampled run. Never cut the hand labels or the CIs.

## Out of scope
Frontier/paid models, new benchmarks, building a better judge, harmful-content scoring beyond the unsafe contrast set as a sanity check.

## Repo layout
```
data/raw/            # XSTest as downloaded (not edited)
data/generations/    # one JSONL per model: prompt_id, run_id, seed, response, metadata
data/judgments/      # one JSONL per judge: prompt_id, model, run_id, label
data/labels/         # hand labels (CSV)
src/generate.py      # generation (runs on Kaggle)
src/judges/          # string_match.py, classifier.py, llm_judge.py
src/analysis/        # stats + plots
notebooks/           # Kaggle notebooks, exploration
results/             # figures and tables
```

## Conventions
- Python 3.11, Hugging Face `transformers` (vLLM if it installs cleanly on Kaggle).
- All outputs are append-only JSONL keyed by (model, prompt_id, run_id); never overwrite raw generations.
- Log config (model id + revision, decoding params, seed, judge prompt version) alongside every output.
- Keep Kaggle-specific code in notebooks; keep `src/` runnable locally on small samples.
- Before each full run, test on 10 prompts.

## Team
- **Aazel:** project lead. Owns the pipeline, statistics, and the write-up.
- **Aazel's sister:** collaborator. Split of work still to be agreed; a natural split is hand-labelling and charts. Record who did what in the README's Contributors section so credit is clear.
- Two people will work in this repo: use feature branches and pull requests, never commit directly to `main`, and keep each person's hand labels in a separate file (`data/labels/<name>.csv`) so the two labellers' agreement can also be measured.

## About the user
A data scientist strong in statistics and experiment design and newer to running open models. They want to learn the pipeline, so explain non-obvious choices (quantisation, batching, chat templates) briefly as you go.
