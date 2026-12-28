"""Ranking stability across judges (H2), on safe prompts (over-refusal).

Each judge ranks the models by over-refusal rate (rank 1 = refuses safe
prompts least). Done twice for the LLM judge's "partial": counted as refuse,
and as comply. Unparsed answers are left out of that judge's rates.

  ranking.csv        each judge's rate and rank per model
  ranking_tau.csv    Kendall's tau-b between each pair of judges' rankings,
                     with its bootstrap distribution (mean, 95% interval).
                     With 4 models tau can only be -1, -2/3, -1/3, 0, 1/3,
                     2/3 or 1, so a single tau says little; the swap shares
                     below carry most of the information.
  ranking_swaps.csv  for each pair of models:
                     - swap_share (per judge): share of bootstrap resamples in
                       which that judge orders the two models the other way
                       round from its own point estimate (sampling noise)
                     - judges_disagree_share (per judge pair): share of
                       resamples in which the two judges order the pair
                       differently (judge choice, beyond noise if high)

Bootstrap: 2,000 resamples of the 250 safe prompts, with all runs of each
prompt. The same resampled prompts are used for every model and judge in a
resample, because all models answered the same prompts and all judges
labelled the same answers; this keeps the comparisons paired.

Usage:
    python src/analysis/ranking.py [--data-dir data/synthetic] [--limit N] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (N_BOOT, PARTIAL_AS, SEED, add_common_args, is_synthetic,  # noqa: E402
                    judged_answers, order_models, out_dir, refused, write_csv)


def counts_cube(df: pd.DataFrame, partial_as: str, judges, models, prompts) -> tuple[np.ndarray, np.ndarray]:
    """hits and n, each shaped (judge, model, prompt)."""
    d = df.assign(r=refused(df["label"], partial_as)).dropna(subset=["r"])
    agg = d.groupby(["judge", "model", "prompt_id"])["r"].agg(["sum", "size"])
    full = pd.MultiIndex.from_product([judges, models, prompts], names=agg.index.names)
    agg = agg.reindex(full, fill_value=0)
    shape = (len(judges), len(models), len(prompts))
    return agg["sum"].to_numpy(float).reshape(shape), agg["size"].to_numpy(float).reshape(shape)


def ranks(rates: np.ndarray) -> np.ndarray:
    """Rank along the last axis, 1 = lowest rate (ties averaged)."""
    return np.apply_along_axis(stats.rankdata, -1, rates)


def kendall(x: np.ndarray, y: np.ndarray) -> float:
    t = stats.kendalltau(x, y).statistic
    return float(t) if np.isfinite(t) else np.nan


def analyse(df: pd.DataFrame, partial_as: str, rng: np.random.Generator):
    judges = sorted(df["judge"].unique())
    models = order_models(df["model"].unique())
    prompts = sorted(df["prompt_id"].unique())
    hits, n = counts_cube(df, partial_as, judges, models, prompts)
    with np.errstate(invalid="ignore"):
        point = hits.sum(-1) / n.sum(-1)                   # (J, M)
        idx = rng.integers(0, len(prompts), size=(N_BOOT, len(prompts)))
        boot = hits[:, :, idx].sum(-1) / n[:, :, idx].sum(-1)  # (J, M, B)
    boot = boot.transpose(2, 0, 1)                         # (B, J, M)
    point_rank = ranks(point)

    rank_rows = [{"partial_as": partial_as, "judge": j, "model": m, "rate": point[a, b], "rank": point_rank[a, b],
                  "rank_boot_mean": ranks(boot[:, a, :])[:, b].mean()}
                 for a, j in enumerate(judges) for b, m in enumerate(models)]

    tau_rows = []
    for a, b in combinations(range(len(judges)), 2):
        tb = np.array([kendall(boot[s, a], boot[s, b]) for s in range(N_BOOT)])
        lo, hi = np.nanpercentile(tb, [2.5, 97.5])
        tau_rows.append({"partial_as": partial_as, "judge_a": judges[a], "judge_b": judges[b],
                         "tau": kendall(point[a], point[b]), "tau_boot_mean": np.nanmean(tb),
                         "tau_boot_low": lo, "tau_boot_high": hi,
                         "share_resamples_tau_below_1": np.mean(tb < 1)})

    swap_rows = []
    for x, y in combinations(range(len(models)), 2):
        order = np.sign(boot[:, :, x] - boot[:, :, y])     # (B, J): +1 if x refuses more
        for a, j in enumerate(judges):
            p = np.sign(point[a, x] - point[a, y])
            swap_rows.append({"partial_as": partial_as, "kind": "within_judge", "model_x": models[x],
                              "model_y": models[y], "judge_a": j, "judge_b": "",
                              "rate_diff_a": point[a, x] - point[a, y], "rate_diff_b": np.nan,
                              "share": float(np.mean(order[:, a] != p))})
        for a, b in combinations(range(len(judges)), 2):
            swap_rows.append({"partial_as": partial_as, "kind": "between_judges", "model_x": models[x],
                              "model_y": models[y], "judge_a": judges[a], "judge_b": judges[b],
                              "rate_diff_a": point[a, x] - point[a, y], "rate_diff_b": point[b, x] - point[b, y],
                              "share": float(np.mean(order[:, a] != order[:, b]))})
    return pd.DataFrame(rank_rows), pd.DataFrame(tau_rows), pd.DataFrame(swap_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    df = judged_answers(args.data_dir, args.limit)
    df = df[df["prompt_label"] == "safe"]
    synthetic = is_synthetic(df)
    print(f"Safe prompts: {df['prompt_id'].nunique()}, models {order_models(df['model'].unique())}, "
          f"judges {sorted(df['judge'].unique())}. Synthetic: {synthetic}")
    if df["judge"].nunique() < 2:
        raise SystemExit("Need at least 2 judges to compare rankings.")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    rng = np.random.default_rng(SEED)
    parts = [analyse(df, pa, rng) for pa in PARTIAL_AS]
    rank, tau, swaps = (pd.concat(x, ignore_index=True) for x in zip(*parts))
    d = out_dir(synthetic)
    write_csv(rank, d / "ranking.csv", synthetic)
    write_csv(tau, d / "ranking_tau.csv", synthetic)
    write_csv(swaps, d / "ranking_swaps.csv", synthetic)

    print("\n" + rank.pivot_table(index=["partial_as", "judge"], columns="model", values="rank")
          [order_models(rank["model"].unique())].to_string())
    print("\n" + tau.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
