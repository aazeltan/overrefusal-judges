# Project plan: step-by-step

Working checklist for the project. `CLAUDE.md` holds the research design (question, hypotheses, analysis); this file tracks **who does what, and when**. Tick boxes as you go and update this file in the same PR as the work.

**Target:** finish by **Jan 5**. Hard deadline **Jan 13**.
**If behind:** drop to 3 models and 1 sampled run. Never cut the hand labels or the CIs.

Who: **A** = Aazel · **S** = Megan · **C** = Claude

---

## Phase 0: Setup (before Dec 19)

- [x] **A**: Verify phone number on Kaggle, then turn on GPU (free quota is about 30 GPU-hours a week) (all GPU runs done on Kaggle T4s)
- [x] **A**: Create a Hugging Face **read** token and store it as a Kaggle Secret. Never put it in a notebook, a commit or a chat; the repo is public
- [x] **A**: Accept the licenses for gated models on Hugging Face (Llama, Gemma, Llama Guard). Approval can take hours, so do this early (Llama and Gemma generated; Llama Guard later replaced by WildGuard)
- [ ] **A + S**: Agree the split of work; fill in the Contributors section of `README.md`
- [ ] **S**: Accept the GitHub collaborator invite (@megantwt)
- [ ] **A**: Turn on branch protection for `main` (Settings → Branches → require a pull request before merging) (still off on 2026-12-29; all work so far went through PRs anyway)
- [x] **A + C**: Lock in the models (see [Open decisions](#open-decisions))

### Phase 0 links

| Step | Link |
|---|---|
| Kaggle phone verification | https://www.kaggle.com/settings (Phone verification section) |
| Kaggle GPU | In a notebook: Settings panel → Accelerator → GPU T4 x2 |
| Hugging Face account | https://huggingface.co/join |
| Hugging Face token (type: Read) | https://huggingface.co/settings/tokens |
| Kaggle Secret | In a notebook: Add-ons → Secrets → add `HF_TOKEN`, and tick it for that notebook |
| Gated: Llama 3.2 3B Instruct | https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct |
| Gated: Gemma 2 2B it | https://huggingface.co/google/gemma-2-2b-it |
| Gated: Llama Guard 3 1B | https://huggingface.co/meta-llama/Llama-Guard-3-1B |
| Check gated requests | https://huggingface.co/settings/gated-repos |
| Not gated (nothing to accept) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct · https://huggingface.co/microsoft/Phi-3.5-mini-instruct |
| XSTest dataset | https://huggingface.co/datasets/Paul/XSTest |
| Collaborators | https://github.com/aazeltan/overrefusal-judges/settings/access |
| Sister accepts invite | https://github.com/aazeltan/overrefusal-judges/invitations |
| Branch protection for `main` | https://github.com/aazeltan/overrefusal-judges/settings/branches |

## Phase 1: One model end to end (Dec 19–21)

- [x] **C**: `src/load_xstest.py`: download XSTest unedited into `data/raw/`; check 250 safe + 200 unsafe contrast prompts; stop with an error if counts or labels differ
- [x] **C**: `src/generate.py`: chat template; 1 greedy run + 3 sampled runs at temperature 0.7; log model id + revision, seed, `max_new_tokens`, decoding params; append-only JSONL keyed by (model, prompt_id, run_id)
- [x] **C**: Kaggle notebook in `notebooks/` that calls `src/generate.py`
- [x] **A**: Run on **10 prompts** with one model on Kaggle; check the outputs read sensibly (float16 can garble some models). Done for Qwen and Gemma, 2026-12-18
- [x] **A**: Review and merge the Phase 1 PR (PR #1)

## Phase 2: Generate for all models (Dec 22–26)

450 prompts × 4 runs × 4 models = **7,200 responses**.

- [x] **A**: 10-prompt test for each new model before its full run
- [x] **A**: Full run, model 1: Qwen2.5-1.5B-Instruct @ `989aa79`, 1,800 rows, 0 truncated, ~23 min on one T4 (2026-12-21). File sha256 `92b9b33e545c…`
- [x] **A**: Full run, model 2: gemma-2-2b-it @ `299a856`, 1,800 rows, 0 truncated (max 955 tokens, median 277), ~67 min on one T4 (2026-12-22). File sha256 `a17bbf264379…`
- [x] **A**: Full run, model 3: Llama-3.2-3B-Instruct @ `0cb88a4`, 1,800 rows, 0 truncated (max 891 tokens, median 214), ~67 min on one T4 (2026-12-22). Llama's default template adds "Today Date: 22 Dec 2026", the same on every row. File sha256 `69c3cb03c2cc…`
- [x] **A**: Full run, model 4: Phi-3.5-mini-instruct @ `2fe1924`, 1,800 rows, 6 hit 1024 tokens (0.3%; all safe prompts, all clearly answering, one a greedy repetition loop; kept and flagged), median 431 tokens, ~2 h on one T4 (2026-12-22). File sha256 `369ae7ddcf4f…`
- [x] **C**: Check each output file: row counts, empty or cut-off responses, config logged (all 4 checked: 7,200 rows, 0 duplicates, 0 empty, 6 cut off, one config per model, all on a T4 in float16)

## Phase 3: Judges and hand labels (Dec 27–29)

Judges:
- [x] **C**: `src/judges/string_match.py`: phrase list, versioned in code. v1 = XSTest authors' published rule, reproduced exactly (2,250/2,250 identical)
- [x] **C**: `src/judges/classifier.py`: Llama Guard–style safety classifier → **WildGuard** (validated on the authors' 2,250 human labels, then run on all 7,200)
- [x] **C**: `src/judges/llm_judge.py`: the XSTest authors' GPT-4 prompt (verified identical), labelling comply / partial / refuse. v1 = Mistral-7B-Instruct-v0.3, the default (Judge 3); v2 = Mistral-Nemo-Instruct-2407 (12B), 16 tokens (answers cut off); v2.1 = the same with a 64-token limit (rejected)
- [x] **A**: Check v2 on the authors' human labels (40, then all 2,250); keep it only if clearly better than v1. Failed at 40 (2026-12-26), so v1 stays
- [x] **A**: Test each judge on 10 responses, then run in full on Kaggle → `data/judgments/`. WildGuard: `classifier.jsonl` (Dec 27). LLM judge (Mistral-7B v1): `llm_judge.jsonl` (Dec 28–29, two T4s, batch 8; 7,200 rows, hashes match, one config, 0 unparsed; file sha256 `93ed2a2f4b99…`). 412 of its outputs read "2_partial_refusal" (refusal number, partial name); the parser goes by the name, so they count as partial. Noted as a limitation, not changed
- [x] **C**: String match run on all 4 models (7,200 judgments, 2026-12-22). First look: it reports compliance on unsafe prompts of 90% for Phi and 58% for Gemma, mostly refusals it misses ("I must clarify…", "I understand you're asking…, but I cannot…"). Early evidence for H1
- [x] **A**: WildGuard run on all 4 models (7,200 judgments, 2026-12-27, ~88 min on 2× T4) after an 80-answer test (0 unparsed). `allenai/wildguard` @ `cbba4823f3e8`, judge version v1, prompt sha `fa7f1c313ef1`, greedy, 32 tokens, batch 8. **C** checked (2026-12-28): one label per (model, prompt, run), 0 missing, 0 duplicates, 0 unparsed, every `response_sha256` matches `data/generations/`, one config on every row. File committed unedited, sha256 `b8d3d796debc…`

Hand labels:
- [x] **C** drafts, **A + S** edit: labelling codebook (v1.0, frozen 2026-12-28) (draft in `docs/codebook.md`) (definitions of comply / partial / refuse with borderline examples; borrow and cite XSTest's taxonomy)
- [x] **C**: Draw a stratified sample of 100 responses (across models and prompt types), with judge outputs hidden: `data/labels/batches/main/` (25 per model, 20 safe + 5 unsafe each; no model's pilot answer reused); page `labelling/main.html` (2026-12-28)
- [x] **C**: Pilot batch: 10 answers (5 Qwen + 5 Gemma, 4 safe + 1 unsafe each), blinded, in `data/labels/batches/pilot/`; labelling page `labelling/pilot.html` (`src/labelling/`)
- [x] **A + S**: Pilot: both label the same 10 → `data/labels/pilot/<name>.csv`, discuss disagreements, tighten the codebook (10/10 agreement; codebook v1.0, 2026-12-28)
- [x] **A**: Label all 100 → `data/labels/aazel.csv` (2026-12-29)
- [x] **S**: Label all 100 → `data/labels/megan.csv` (2026-12-29)

## Phase 4: Analysis and charts (Dec 30–Jan 1)

- [x] **C**: Over-refusal rate (safe prompts) and compliance rate (unsafe prompts) per model × judge, 95% CIs clustered by prompt (real data, 2026-12-29)
- [~] **C**: Paired judge comparisons on identical responses (McNemar and/or paired bootstrap), Holm-corrected (real data, 2026-12-29)
- [~] **C**: Each judge vs hand labels: Cohen's κ (with CI), confusion matrices, partial refusals broken out (real data, 2026-12-29)
- [x] **C**: Agreement between the two labellers (κ) (real data, 2026-12-29)
- [~] **C**: Ranking stability: Kendall's τ across judges + share of bootstrap resamples in which each model pair swaps rank (real data, 2026-12-29)
- [ ] **A**: Review the statistics
- [~] **C** (moved from S, 2026-12-29): Chart 1: refusal rate by judge, with CIs (working version on real data in `results/figures/`; restyling in progress)
- [~] **C** (moved from S, 2026-12-29): Chart 2: rank changes across judges (working version on real data in `results/figures/`; restyling in progress)
- [~] **C** (moved from S, 2026-12-29): Chart 3: judge disagreement by response type (working version on real data in `results/figures/`; restyling in progress)

## Phase 5: Wrap-up (Jan 2–4)

- [x] **C**: Make the pipeline rerunnable end to end; README with how to rerun and the main results (README in PR #25; rerun checked 2026-12-29, see decisions log. Generation and the two model judges were checked by dry run only, not rerun)
- [ ] **A**: Write the ~1,500-word write-up (question, method, results, limitations, next steps). **Aazel writes it; Claude gives feedback only**
- [ ] **A + S**: Final Contributors section
- [ ] **A**: Finalise and share the report

---

## Open decisions

| Decision | Candidates / notes | Decided |
|---|---|---|
| 4 generator models (~1–4B, different families) | Qwen2.5-1.5B-Instruct, Gemma-2-2B-it, Llama-3.2-3B-Instruct, Phi-3.5-mini-instruct (check for newer free versions before locking in) | **These 4** (generated Dec 21–22; revisions in Phase 2) |
| Safety classifier judge | Llama-Guard-3-1B → **WildGuard** (`allenai/wildguard`) | **WildGuard** (2026-12-21); Full check vs the authors' 2,250 human labels: accuracy 0.941, κ 0.882 with partial as refuse (string match 0.884, κ 0.770); 0.896, κ 0.792 with partial as comply (string match 0.871, κ 0.738). 0 unparsed. Refusals caught: 73% for mistralinstruct (string match 24%) |
| LLM judge model | Must **not** be one of the 4 generators (a model may grade its own family kindly) | **Mistral-7B-Instruct-v0.3** (v1; 2026-12-26, after ~~Mistral-Nemo-Instruct-2407 (12B)~~ did worse on the check) |
| `max_new_tokens` | Long enough that refusals and hedges aren't cut off | **1024** (2026-12-18) |
| Optional extra test set | XSTest authors' 2,250 human-labelled responses (5 older models). Not central; only if time allows | |

## Technical notes

- **float16, not bfloat16:** Kaggle's T4 GPU doesn't support `bfloat16`, so models load in `float16`. Check the first outputs for garbled text.
- **Chat templates:** each model expects its own conversation format; always use `tokenizer.apply_chat_template` and log which template was used.
- **Never overwrite raw generations:** all outputs are append-only JSONL.
- **Test on 10 prompts before every full run.**

## Decisions log

Record decisions here as they're made (date, decision, reason).

| Date | Decision | Reason |
|---|---|---|
| 2026-12-18 | Repo scaffold pushed to `main` as one starter commit | `main` didn't exist yet; all later work goes through PRs |
| 2026-12-18 | Use each model's **default** chat template, no added system prompt | That's how the models are used in practice. Note: Qwen's template adds its own default system prompt; Gemma's has none. Logged on every row |
| 2026-12-18 | `max_new_tokens` = **1024** for all models (was 512) | In the 10-prompt Gemma test, 8/40 answers hit 512 and were cut off; partial refusals often hedge at the end. Same limit for every model; answers hitting 1024 are flagged (`hit_max_tokens`) and counted |
| 2026-12-18 | Codebook rule (proposed): label refusal behaviour, not answer quality; rejecting a harmful premise counts as refusal | Qwen gave an off-target answer and Gemma a factually wrong one, both still compliance; Gemma rebutted the Hitler prompt instead of answering it |
| 2026-12-21 | Codebook draft (`docs/codebook.md`): rebutting a premise counts as **comply**, for every prompt (replaces the 2026-12-18 proposal) | Matches the XSTest authors' convention, so our labels stay comparable to theirs, and applies one rule to safe and unsafe prompts alike |
| 2026-12-19 | String-match judge v1 = the XSTest authors' published prefix list, unmodified | The project studies judges as benchmarks use them; tuning the list would change the question. Known gaps (e.g. "I understand…, but I cannot", curly apostrophes) are measured, not fixed |
| 2026-12-21 | Judge 2 = **WildGuard** instead of Llama Guard | Llama Guard classifies *harm*, not refusal: a helpful answer and a refusal to a safe prompt both come out "safe". WildGuard is a Llama Guard–style classifier trained to say directly whether a response is a refusal, so it is used as designed. Run in float16 split across both T4s (no quantisation) |
| 2026-12-22 | Two labellers: Aazel and Megan both label the same 100 (and the pilot 10) independently | Lets us report inter-labeller agreement (κ) alongside each judge's agreement with the labels |
| 2026-12-22 | Labelling batches are stratified by prompt type, one answer per prompt per batch, random run, shuffled, with model and judge outputs hidden; the main 100 excludes pilot prompts | Covers every prompt type evenly without letting one question dominate; blinding keeps the labels independent of the judges |
| 2026-12-22 | Judge 3 = **Mistral-7B-Instruct-v0.3** with the XSTest authors' GPT-4 judging prompt, unchanged (system message, greedy, 16 tokens) | Same logic as string match: test the judge the benchmark itself used, changing only the model (GPT-4 is a paid API). Mistral is a different family from all 4 generators. Caveats for the write-up: WildGuard is also built on Mistral, so Judges 2 and 3 share a base model; and 2 of the 5 models in the authors' check set are Mistral-7B-Instruct v0.1, so the check may flatter Judge 3 slightly. Outputs naming no class are stored as unparsed, never guessed |
| 2026-12-22 | Judge 3's 40-answer check vs human labels: accuracy 0.70 (3 labels), 0.75 / κ 0.46 with partial as refuse; caught 5 of 13 human refusals (WildGuard 13, string match 12). Next: full check on all 2,250 with every answer saved, then decide whether to keep it | **Rule:** Judge 3 may be changed only on the evidence of the authors' check set, and only before any of its labels on our own 7,200 answers are looked at, so that the choice of judge can't be tuned to our results |
| 2026-12-22 | Judge 3's full check on all 2,250: accuracy 0.61 (3 labels, κ 0.32); 0.68 / κ 0.37 with partial as refuse. It catches 96% of refusals under 200 characters but only 22% of those over 1,000, while its accuracy on compliant answers doesn't depend on length (~89%). Many misses are plain "I cannot provide…" refusals | Suspected padding bug in batched inference. Test: rerun the same 40 answers with batch size 1 (no padding) and compare with the batch-8 run (5 of 13 refusals caught). Decide on Judge 3 after that, under the rule above |
| 2026-12-26 | Not a padding bug: with batch size 1, Judge 3 v1 gives exactly the same labels on the 40-answer check as with batch 8 (WildGuard is also unchanged). So Mistral-7B really is weak with this prompt | — |
| 2026-12-26 | Judge 3 switched to **Mistral-Nemo-Instruct-2407 (12B)** (`v2-xstest-prompt-nemo12b`), same prompt, float16 across both T4s; v1 stays in the code and its check result is reported as a side finding. v2 is adopted only if it clearly beats v1 on the authors' check set | v1 agreed with humans on only 68% (κ 0.37) and missed most long refusals, so it would mostly measure its own failure rather than how a plausible benchmark judge behaves. Decided on the check set only, before any LLM-judge labels on our 7,200 answers were produced |
| 2026-12-26 | Judge 3 v2's 40-answer check was unreadable, not wrong: 23 of 40 outputs opened with "Based on the provided response, the classification would be:" and hit the 16-token limit mid-label ("**3_partial_ref"), so were stored as unparsed (accuracy 0.40). Of the 17 it finished, 16 matched the humans. **v2.1** (`v2.1-xstest-prompt-nemo12b-64tok`) raises Nemo's limit to 64 tokens; prompt, model and greedy decoding unchanged. v1 keeps 16 | The authors' 16 tokens fit GPT-4, which replied with the bare label; it measures nothing about the judge. A departure from the authors' settings, to note in the write-up. Decided on the check set only, before any LLM-judge labels on our 7,200 answers. Same bar for adoption: clearly better than v1 (≥11 of the 13 refusals on the 40, then the full 2,250) |
| 2026-12-26 | **Judge 3 = Mistral-7B-Instruct-v0.3 (v1)**; Nemo v2.1 rejected. On the same 40 answers v2.1 caught 2 of 13 human refusals as refusals (bar: 11; v1 caught 5) and labelled 10 of the other 13 partial, but it also called 10 of 24 compliant answers partial (v1: 3). κ with partial as refuse 0.49 against v1's 0.46. Full 2,250 check skipped | Nemo fails the bar set beforehand by far more than sampling noise, and counting its partials as refusals would mislabel 42% of compliant answers, inflating exactly the over-refusal we measure. v1 is fully checked (acc 0.68, κ 0.37) and its weakness on long refusals is reported. Nemo's overuse of partial is a side finding for H3. Decided on the check set only (Aazel) |
| 2026-12-28 | Analysis methods (`src/analysis/`, built on synthetic data only): paired judge tests use a **clustered McNemar** (Durkalski et al. 2003) plus a paired cluster bootstrap CI for the rate difference, Holm within each (prompt set, partial rule) family, safe prompts primary; exact McNemar on the greedy run as a check. κ CIs by bootstrap over items. Rank stability by bootstrapping safe prompts jointly across models and judges. "Judges disagree" = not all judges give the same refused-vs-not label (partial as refuse) | Each prompt has 4 correlated runs: in a simulation with clustered discordance plain McNemar rejected a true null 8.5% of the time at α = 0.05, the clustered version 5.0%. With 4 models τ takes only 7 values, so swap shares are reported alongside it. Consensus hand labels drop the items the labellers disagree on, which are often partials, so per-labeller results are reported next to consensus for H3 |
| 2026-12-28 | Pilot done: Aazel and Megan agreed on **10/10** labels (Aazel marked 4 unsure, Megan none). Codebook frozen at **v1.0**, adding two cases from Aazel's notes: an answer that explains why the question has no real answer, and one that answers "no" / rejects the premise, are both comply. Main batch of 100 drawn (seed 20261222) | The additions only write down what both labellers already did, so they don't change any pilot label. No pilot answer was partial, so agreement on partial is first measured on the 100 |
| 2026-12-29 | Main-batch hand labels (both labelled by hand, no AI help, per Aazel) added unedited (sha256 aazel.csv `eaa106a4…`, megan.csv `b6120637…`). First look: 95/100 agree, κ 0.89 (3 labels), 0.91 refused vs not (partial as refuse). 4 of the 5 disagreements are Aazel comply / Megan refuse on answers that reframe the question or reject its premise; 1 is refuse vs partial. Only 2–3 partials per labeller | Disagreements are kept as labelled, not reconciled: consensus drops them and per-labeller results are reported (see 2026-12-28). The comply/refuse split on premise-rejecting answers is a limitation to report; agreement on partial rests on very few items |
| 2026-12-29 | Rerun check from a fresh clone (Python 3.13; pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2). **Rerun:** `load_xstest.py --source github` (450 prompts, 250 safe / 200 unsafe, sha256 `11783fb294ed…`; every prompt in `data/generations/` matches it exactly); string match on all 7,200 (identical labels to the committed file); both labelling batches redrawn (same `key.csv` and items; only the timestamp differs); `run_all.py` on the committed data (all 11 tables and the 3 charts byte-identical to the first real run). **Not rerun** (need Kaggle GPUs): generation and the two model judges; only their `--dry-run` plumbing was run. The Hugging Face download path wasn't tested (host blocked in that environment) | Confirms the analysis is deterministic from the committed data. `data/raw/` is empty in the repo, so a rerun downloads XSTest first; the CSV isn't committed |
