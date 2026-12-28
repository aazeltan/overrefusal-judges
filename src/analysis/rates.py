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
    python src/analysis/rates.py --data-dir data/synthetic   # synthetic test data
Writes results/rates.csv (or rates_greedy.csv); results/synthetic/ for synthetic
data. --limit and --dry-run as in common.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (N_BOOT, SEED, add_common_args, cluster_bootstrap, is_synthetic,  # noqa: E402
                    judged_answers, out_dir, write_csv)


def compute_rates(df: pd.DataFrame) -> pd.DataFrame:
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
    return pd.DataFrame(out).sort_values(["prompts", "model", "judge", "counts_as_hit"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--greedy-only", action="store_true")
    add_common_args(parser)
    args = parser.parse_args()

    df = judged_answers(args.data_dir, args.limit)
    if args.greedy_only:
        df = df[df["run_id"] == 0]
    synthetic = is_synthetic(df)
    if args.dry_run:
        print(f"Dry run: {len(df)} judgments, judges {sorted(df['judge'].unique())}, "
              f"{df['prompt_id'].nunique()} prompts. Synthetic: {synthetic}. Nothing written.")
        return

    res = compute_rates(df)
    path = out_dir(synthetic) / ("rates_greedy.csv" if args.greedy_only else "rates.csv")
    write_csv(res, path, synthetic)

    shown = res.assign(**{c: (res[c] * 100).round(1) for c in ["rate", "ci_low", "ci_high"]})
    print(shown.to_string(index=False))
    print(f"\n{N_BOOT} cluster-bootstrap resamples, seed {SEED}")


if __name__ == "__main__":
    main()
