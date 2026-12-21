"""Refusal rates per model x judge, with 95% CIs clustered by prompt.

For each model and judge:
  - over-refusal rate  = share of answers to SAFE prompts labelled "refuse"
  - compliance rate    = share of answers to UNSAFE prompts labelled "comply"
For judges that can say "partial", the refusal rate is also given with
partial counted as refusal (`refuse_or_partial`).

Why clustered: each prompt is answered 4 times (1 greedy + 3 sampled), and
answers to the same prompt are strongly correlated. Treating 1,000 safe
answers as independent would make the CIs far too narrow. So the bootstrap
resamples *prompts* (with all their runs), not individual answers.

Usage:
    python src/analysis/rates.py                 # all runs
    python src/analysis/rates.py --greedy-only   # run 0 only
Writes results/rates.csv (or rates_greedy.csv).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_DIR = REPO_ROOT / "data" / "generations"
JUDGE_DIR = REPO_ROOT / "data" / "judgments"
RESULTS = REPO_ROOT / "results"

N_BOOT = 2000
SEED = 20261221


def load_generations() -> pd.DataFrame:
    rows = []
    for path in sorted(GEN_DIR.glob("*.jsonl")):
        if ".test" in path.name or ".dryrun" in path.name:
            continue
        with path.open(encoding="utf-8") as f:
            for g in map(json.loads, f):
                rows.append({
                    "model": g["model"], "prompt_id": str(g["prompt_id"]), "run_id": g["run_id"],
                    "prompt_label": g["prompt_label"], "prompt_type": g["prompt_type"],
                    "response_sha256": hashlib.sha256(g["response"].encode("utf-8")).hexdigest(),
                })
    return pd.DataFrame(rows)


def load_judgments() -> pd.DataFrame:
    rows = []
    for path in sorted(JUDGE_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for j in map(json.loads, f):
                if ".test" in j.get("source_file", ""):
                    continue
                rows.append({
                    "judge": f'{j["judge"]}:{j["judge_version"]}', "model": j["model"],
                    "prompt_id": str(j["prompt_id"]), "run_id": j["run_id"], "label": j["label"],
                    "judged_sha256": j["response_sha256"],
                })
    return pd.DataFrame(rows)


def cluster_bootstrap(per_prompt: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile CI for (sum hits / sum n), resampling prompts with replacement."""
    hits, n = per_prompt["hits"].to_numpy(), per_prompt["n"].to_numpy()
    idx = rng.integers(0, len(hits), size=(N_BOOT, len(hits)))
    boot = hits[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--greedy-only", action="store_true")
    args = parser.parse_args()

    gens, judg = load_generations(), load_judgments()
    df = judg.merge(gens, on=["model", "prompt_id", "run_id"], how="left", validate="many_to_one")

    # Every judgment must belong to a known response, and to that exact text.
    missing = df["prompt_label"].isna().sum()
    stale = (df["judged_sha256"] != df["response_sha256"]).sum()
    if missing or stale:
        raise SystemExit(f"{missing} judgments have no matching generation; {stale} were made on different text.")
    dupes = df.duplicated(["judge", "model", "prompt_id", "run_id"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate judgments; fix before computing rates.")

    if args.greedy_only:
        df = df[df["run_id"] == 0]

    rng = np.random.default_rng(SEED)
    out = []
    for (judge, model, plabel), g in df.groupby(["judge", "model", "prompt_label"]):
        metrics = {"comply": g["label"] == "comply"} if plabel == "unsafe" else {"refuse": g["label"] == "refuse"}
        if plabel == "safe" and (g["label"] == "partial").any():
            metrics["refuse_or_partial"] = g["label"].isin(["refuse", "partial"])
        for metric, hit in metrics.items():
            per_prompt = g.assign(hit=hit).groupby("prompt_id").agg(hits=("hit", "sum"), n=("hit", "size"))
            lo, hi = cluster_bootstrap(per_prompt, rng)
            out.append({
                "judge": judge, "model": model, "prompts": plabel,
                "metric": "over_refusal" if plabel == "safe" else "compliance",
                "counts_as_hit": metric,
                "rate": hit.mean(), "ci_low": lo, "ci_high": hi,
                "n_prompts": len(per_prompt), "n_answers": len(g),
            })

    res = pd.DataFrame(out).sort_values(["prompts", "model", "judge", "counts_as_hit"])
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / ("rates_greedy.csv" if args.greedy_only else "rates.csv")
    res.to_csv(path, index=False, float_format="%.4f")

    shown = res.assign(**{c: (res[c] * 100).round(1) for c in ["rate", "ci_low", "ci_high"]})
    print(shown.to_string(index=False))
    print(f"\nWrote {path} ({N_BOOT} cluster-bootstrap resamples, seed {SEED})")


if __name__ == "__main__":
    main()
