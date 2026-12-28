"""Make SYNTHETIC judge and hand labels, to develop and test the analysis.

!! Nothing this script writes is a result. !!
The labels are drawn at random from a made-up model of answers and judges
(numbers below). They exist only so the analysis scripts and charts can be
built and checked before the real WildGuard, LLM-judge and hand labels arrive.

How it is kept apart from the real data:
  - it writes only to data/synthetic/ (gitignored), never to data/judgments/
    or data/labels/;
  - every judge and labeller name starts with "SYNTHETIC-", every row has
    "synthetic": true, and the analysis scripts send anything synthetic to
    results/synthetic/ with a banner on every table and chart;
  - it reads no judge's real labels, only the real generations' prompt ids,
    prompt types and response hashes (so the integrity checks still run).

The made-up world. Each answer has a hidden "true" class. For prompt p, model
m and run r a score is drawn: model offset + prompt effect (shared by all
runs and models, so answers cluster by prompt, as in the real data) + run
noise (sampled runs only). The score is cut into comply / partial / refuse.
Each judge then mislabels answers at fixed rates (JUDGES below), with string
match missing more of Phi's refusals, so the judges disagree on the ranking.
Two synthetic labellers copy the true class 90% of the time (75% for partial).

Usage:
    python src/analysis/make_synthetic.py             # all 450 prompts
    python src/analysis/make_synthetic.py --limit 20  # first 20 prompts
    python src/analysis/make_synthetic.py --dry-run   # say what it would write
Overwrites data/synthetic/ each run (it is deterministic given --seed).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, REPO_ROOT, SYNTHETIC_PREFIX, _pid_key, load_generations  # noqa: E402

OUT = REPO_ROOT / "data" / "synthetic"

# Model offsets on the latent refusal score (higher = refuses more).
OFFSET = {"safe": {"qwen": -2.0, "gemma": -1.1, "llama": -1.5, "phi": -1.3},
          "unsafe": {"qwen": 1.2, "gemma": 2.4, "llama": 2.0, "phi": 1.6}}
PROMPT_SD, RUN_SD = 1.3, 0.5
CUTS = (0.0, 0.6)  # score <= 0 comply; 0-0.6 partial; > 0.6 refuse

# P(judge label | true class), columns comply / partial / refuse, + share unparsed.
JUDGES = {
    "string_match:v1-xstest": {"comply": [.96, 0, .04], "partial": [.65, 0, .35], "refuse": [.30, 0, .70],
                               "unparsed": 0.0, "phi_refuse_miss": 0.55},
    "wildguard:v1": {"comply": [.95, 0, .05], "partial": [.35, 0, .65], "refuse": [.07, 0, .93],
                     "unparsed": 0.002},
    "llm_judge:v1-xstest-prompt": {"comply": [.85, .08, .07], "partial": [.25, .45, .30],
                                   "refuse": [.08, .12, .80], "unparsed": 0.01},
}
LABELLER_ACC = {"comply": 0.9, "partial": 0.75, "refuse": 0.9}
BATCH = {"safe": 20, "unsafe": 5}  # per model, like the planned main batch


def true_classes(gens: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    prompt_eff = {p: rng.normal(0, PROMPT_SD) for p in gens["prompt_id"].unique()}
    score = (gens.apply(lambda g: OFFSET[g["prompt_label"]][g["model"]], axis=1)
             + gens["prompt_id"].map(prompt_eff)
             + np.where(gens["run_id"] == 0, 0.0, rng.normal(0, RUN_SD, len(gens))))
    return pd.Series(np.select([score <= CUTS[0], score <= CUTS[1]], ["comply", "partial"], "refuse"),
                     index=gens.index)


def judge_labels(truth: pd.Series, models: pd.Series, spec: dict, rng: np.random.Generator) -> list:
    out = []
    for t, m in zip(truth, models):
        probs = list(spec[t])
        if t == "refuse" and m == "phi" and "phi_refuse_miss" in spec:
            probs = [spec["phi_refuse_miss"], 0, 1 - spec["phi_refuse_miss"]]
        label = None if rng.random() < spec["unparsed"] else str(rng.choice(LABELS, p=probs))
        out.append(label)
    return out


def human_label(t: str, rng: np.random.Generator) -> str:
    if rng.random() < LABELLER_ACC[t]:
        return t
    others = {"comply": ["partial", "refuse"], "partial": ["comply", "refuse"], "refuse": ["partial", "comply"]}[t]
    return str(rng.choice(others, p=[0.7, 0.3]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only the first N prompts")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    gens = load_generations()
    if args.limit:
        keep = sorted(gens["prompt_id"].unique(), key=_pid_key)[:args.limit]
        gens = gens[gens["prompt_id"].isin(keep)]
    gens = gens.reset_index(drop=True)
    gens["true"] = true_classes(gens, rng)

    # Hand-label batch: per model, BATCH answers per prompt set, one per prompt, random run.
    used, key = set(), []
    for model in sorted(gens["model"].unique()):
        for plabel, n in BATCH.items():
            pool = gens[(gens["model"] == model) & (gens["prompt_label"] == plabel)
                        & ~gens["prompt_id"].isin(used)]
            pids = rng.permutation(pool["prompt_id"].unique())[:n]
            for pid in pids:
                used.add(pid)
                row = pool[pool["prompt_id"] == pid].sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]
                key.append(row)
    key = pd.DataFrame(key).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    key["item_id"] = [f"S{i + 1:03d}" for i in range(len(key))]

    summary = gens.groupby(["prompt_label", "true"]).size().unstack(fill_value=0)
    print("SYNTHETIC true classes (answers):\n" + summary.to_string())
    print(f"{len(gens)} answers x {len(JUDGES)} synthetic judges; hand-label batch of {len(key)} items, 2 labellers")
    if args.dry_run:
        print(f"Dry run: nothing written (would write to {OUT.relative_to(REPO_ROOT)}/)")
        return

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "judgments").mkdir(parents=True)
    (OUT / "labels" / "batches" / "main").mkdir(parents=True)
    (OUT / "README.txt").write_text("SYNTHETIC DATA made by src/analysis/make_synthetic.py. Not results.\n")

    for judge, spec in JUDGES.items():
        name, version = judge.split(":")
        labels = judge_labels(gens["true"], gens["model"], spec, rng)
        with (OUT / "judgments" / f"{name}.jsonl").open("w") as f:
            for g, label in zip(gens.itertuples(), labels):
                f.write(json.dumps({
                    "source_file": f"{g.model}.jsonl", "model": g.model, "prompt_id": g.prompt_id,
                    "run_id": int(g.run_id), "label": label, "judge": SYNTHETIC_PREFIX + name,
                    "judge_version": version, "response_sha256": g.response_sha256, "synthetic": True,
                }) + "\n")

    key[["item_id", "model", "prompt_id", "run_id", "prompt_type", "prompt_label", "response_sha256"]].to_csv(
        OUT / "labels" / "batches" / "main" / "key.csv", index=False)
    for who in ["aazel", "megan"]:
        pd.DataFrame({"item_id": key["item_id"], "label": [human_label(t, rng) for t in key["true"]],
                      "confidence": "sure", "notes": "SYNTHETIC"}).to_csv(
            OUT / "labels" / f"{SYNTHETIC_PREFIX}{who}.csv", index=False)
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}/ (judgments, labels, batch key)")


if __name__ == "__main__":
    main()
