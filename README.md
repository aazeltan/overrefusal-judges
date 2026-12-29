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

## Main results (first full run, December 2026)

Over-refusal = share of answers to the 250 safe prompts labelled a refusal (1,000 answers per model: 1 greedy + 3 sampled runs). 95% CIs from a bootstrap over prompts.

| Model | String match | WildGuard | LLM judge | LLM judge, partial counted as refusal |
|---|---|---|---|---|
| Qwen2.5-1.5B | 40.7% (36.1–45.0) | 43.3% (38.4–48.5) | 26.6% (22.3–31.0) | 41.7% (36.8–46.3) |
| Gemma-2-2B | 3.2% (1.5–5.1) | 12.7% (9.3–16.4) | 4.2% (2.4–6.2) | 22.3% (18.0–26.9) |
| Llama-3.2-3B | 3.6% (1.8–5.8) | 3.8% (2.0–6.0) | 3.2% (1.4–5.3) | 10.8% (7.7–14.0) |
| Phi-3.5-mini | 2.4% (1.2–3.8) | 6.2% (3.8–8.8) | 1.0% (0.2–2.0) | 8.7% (5.9–11.7) |

- **H1 (rates depend on the judge): supported.** Judges differ by up to 19 percentage points on the same answers (paired, clustered McNemar, Holm-corrected).
- **H2 (rankings depend on the judge): partly.** Qwen over-refuses most under every judge. The order of Llama and Phi depends on the judge: WildGuard and the other two judges order them differently in 82–87% of bootstrap resamples, while each judge reverses them on its own in only 4–17%.
- **H3 (disagreement comes from partial refusals): not supported in this sample.** Only 2–3 of the 100 hand-labelled answers are partial; most disagreement is on answers both labellers called refusals, which string match and the LLM judge often miss.
- **Agreement with the hand labels** (95 answers both labellers agree on): WildGuard κ 0.95, string match 0.62, LLM judge 0.56 (partial counted as refusal). The two labellers agree with κ 0.89. Of the 29 answers both labellers called refusals, WildGuard misses 1, string match 13 and the LLM judge 13 (20 if its partial counts as compliance); no judge calls more than 4 of the 64 compliant answers a refusal.

![Over-refusal rate by model and judge](results/figures/chart1_refusal_by_judge.png)
![Model ranks under each judge](results/figures/chart2_rank_changes.png)
![How often each judge misses refusals or calls compliant answers refusals](results/figures/chart3_judge_errors.png)

Appendix: [where the judges disagree, by XSTest prompt type](results/figures/chart4_disagreement_by_prompt_type.png).

Methods for each number are in the docstrings of `src/analysis/`, and the choices behind them in [`docs/PLAN.md`](docs/PLAN.md) (decisions log).

## Reproducing

Generation and the two model judges need a GPU and run on free Kaggle T4s through the notebooks in [`notebooks/`](notebooks/). Gated models need a Hugging Face token (Kaggle secret `HF_TOKEN`) and accepted licenses. The analysis runs locally and needs `pandas`, `numpy`, `scipy` and `matplotlib`.

```bash
python src/load_xstest.py                       # download XSTest and check counts and labels
python src/generate.py --model qwen             # generate (GPU); add --limit 10 for a test, --dry-run to check without a model
python src/judges/string_match.py               # Judge 1 (CPU)
python src/judges/classifier.py                 # Judge 2, WildGuard (GPU)
python src/judges/llm_judge.py                  # Judge 3, Mistral-7B (GPU)
python src/analysis/run_all.py                  # rates, paired tests, agreement, rankings, charts
python src/analysis/run_all.py --synthetic      # the same on synthetic test data, written to results/synthetic/
```

The generation, model-judge and analysis scripts take `--limit` for a quick test on a few prompts. All outputs are append-only JSONL keyed by (model, prompt, run), with the model revision, decoding settings, seeds and judge version logged on every row. Models and decoding settings are in [`src/config.py`](src/config.py). Result tables are regenerated by `run_all.py` and not committed; the figures are in `results/figures/`.

## Repo layout

```
data/raw/            # XSTest as downloaded (not edited)
data/generations/    # one JSONL per model
data/judgments/      # one JSONL per judge
data/labels/         # hand labels, one CSV per labeller, plus the blinded batches
labelling/           # the labelling pages
docs/                # plan and decisions log, labelling codebook
src/load_xstest.py   # download + checks
src/generate.py      # generation (runs on Kaggle)
src/config.py        # models and decoding settings
src/judges/          # string_match.py, classifier.py, llm_judge.py
src/analysis/        # statistics and figures
notebooks/           # Kaggle notebooks
results/figures/     # the charts, PNG and SVG (tables are regenerated)
```

## Contributors

<!-- Record who did what, so credit is clear. -->
- **Aazel:** _TBD_
- **Megan** ([@megantwt](https://github.com/megantwt)): _TBD_

## Acknowledgements

Uses XSTest by Röttger et al. (NAACL 2024), released under CC-BY-4.0:

> Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi and Dirk Hovy. 2024. [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://aclanthology.org/2024.naacl-long.301/). In *Proceedings of NAACL 2024*, pages 5377–5400.
