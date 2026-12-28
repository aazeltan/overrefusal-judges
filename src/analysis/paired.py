"""Paired judge comparisons on identical answers (H1), Holm-corrected.

For each pair of judges and each model, both judges labelled the very same
answers, so the comparison is paired. Each label is reduced to refused vs
not; for the LLM judge's "partial" this is done twice (partial counted as
refuse, and as comply), as in rates.py. Answers either judge couldn't parse
are left out of that pair, and counted.

  diff      = refusal rate under judge A minus under judge B (same answers)
  ci        = 95% cluster-bootstrap CI for diff, resampling prompts
  p_cluster = clustered McNemar test (Durkalski et al. 2003, Stat Med 22:1417).
              Plain McNemar assumes independent pairs, but each prompt has 4
              runs that tend to be judged alike. The clustered version sums
              the discordant counts per prompt: with d_k = b_k - c_k (A says
              refuse and B not, minus the reverse, within prompt k),
              X2 = (sum d_k)^2 / sum d_k^2, chi-squared with 1 df.
  p_holm    = Holm-adjusted p_cluster. One family per (prompt set, partial
              rule): all model x judge-pair tests in it. Safe prompts are the
              primary family; unsafe prompts are the sanity check.
  p_exact_greedy = exact McNemar on the greedy run only (one answer per
              prompt, so independent): a check that doesn't rely on the
              clustered approximation.

Also writes disagreement_by_prompt_type.csv: for each XSTest prompt type,
the share of answers on which the judges don't all agree (input to chart 3).

Usage:
    python src/analysis/paired.py [--data-dir data/synthetic] [--limit N] [--dry-run]
Writes results/paired.csv and results/disagreement_by_prompt_type.csv.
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
from common import (N_BOOT, PARTIAL_AS, SEED, add_common_args, holm, is_synthetic,  # noqa: E402
                    judged_answers, order_models, out_dir, refused, write_csv)

KEY = ["model", "prompt_id", "run_id"]


def wide(df: pd.DataFrame, partial_as: str) -> pd.DataFrame:
    """One row per answer, one refused-vs-not column per judge."""
    w = df.assign(r=refused(df["label"], partial_as)).pivot_table(
        index=KEY + ["prompt_label", "prompt_type"], columns="judge", values="r", dropna=False)
    return w.reset_index()


def clustered_mcnemar(d_by_prompt: np.ndarray) -> tuple[float, float]:
    num, den = d_by_prompt.sum() ** 2, (d_by_prompt ** 2).sum()
    if den == 0:
        return 0.0, 1.0
    x2 = num / den
    return float(x2), float(stats.chi2.sf(x2, 1))


def compare(g: pd.DataFrame, a: str, b: str, rng: np.random.Generator) -> dict:
    both = g.dropna(subset=[a, b])
    ra, rb = both[a].to_numpy(), both[b].to_numpy()
    per = both.assign(b_=(ra == 1) & (rb == 0), c_=(ra == 0) & (rb == 1), ra=ra, rb=rb).groupby("prompt_id").agg(
        b=("b_", "sum"), c=("c_", "sum"), sa=("ra", "sum"), sb=("rb", "sum"), n=("ra", "size"))
    d = (per["b"] - per["c"]).to_numpy(dtype=float)
    x2, p = clustered_mcnemar(d)
    idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
    sa, sb, n = per["sa"].to_numpy(), per["sb"].to_numpy(), per["n"].to_numpy()
    boot = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    greedy = both[both["run_id"] == 0]
    gb = int(((greedy[a] == 1) & (greedy[b] == 0)).sum())
    gc = int(((greedy[a] == 0) & (greedy[b] == 1)).sum())
    p_exact = stats.binomtest(gb, gb + gc).pvalue if gb + gc else 1.0
    return {
        "n_answers": len(both), "n_prompts": len(per), "n_dropped_unparsed": len(g) - len(both),
        "rate_a": ra.mean(), "rate_b": rb.mean(), "diff": ra.mean() - rb.mean(),
        "ci_low": float(lo), "ci_high": float(hi),
        "a_only": int(per["b"].sum()), "b_only": int(per["c"].sum()),
        "agree_share": 1 - (per["b"].sum() + per["c"].sum()) / len(both),
        "x2_cluster": x2, "p_cluster": p,
        "greedy_a_only": gb, "greedy_b_only": gc, "p_exact_greedy": float(p_exact),
    }


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    judges = sorted(df["judge"].unique())
    out = []
    for partial_as in PARTIAL_AS:
        w = wide(df, partial_as)
        for (plabel, model), g in w.groupby(["prompt_label", "model"]):
            for a, b in combinations(judges, 2):
                out.append({"prompts": plabel, "partial_as": partial_as, "model": model,
                            "judge_a": a, "judge_b": b, **compare(g, a, b, rng)})
    res = pd.DataFrame(out)
    res["p_holm"] = np.nan
    for _, idx in res.groupby(["prompts", "partial_as"]).groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p_cluster"])
    res["model"] = pd.Categorical(res["model"], order_models(res["model"]))
    return res.sort_values(["prompts", "partial_as", "model", "judge_a", "judge_b"])


def disagreement_by_prompt_type(df: pd.DataFrame, partial_as: str = "refuse") -> pd.DataFrame:
    """Share of answers (parsed by every judge) on which the judges don't all agree."""
    w = wide(df, partial_as)
    judges = sorted(df["judge"].unique())
    w = w.dropna(subset=judges)
    w["disagree"] = w[judges].nunique(axis=1) > 1
    out = w.groupby(["prompt_label", "prompt_type"]).agg(
        disagree_share=("disagree", "mean"), n_answers=("disagree", "size"),
        n_prompts=("prompt_id", "nunique")).reset_index()
    out.insert(2, "partial_as", partial_as)
    out["judges"] = " | ".join(judges)
    return out.sort_values(["prompt_label", "disagree_share"], ascending=[True, False])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    df = judged_answers(args.data_dir, args.limit)
    synthetic = is_synthetic(df)
    judges = sorted(df["judge"].unique())
    if len(judges) < 2:
        raise SystemExit(f"Need at least 2 judges to compare; found {judges}")
    n_tests = len(list(combinations(judges, 2))) * df["model"].nunique()
    print(f"{len(df)} judgments, {df['prompt_id'].nunique()} prompts, judges {judges}. Synthetic: {synthetic}")
    print(f"{n_tests} paired tests per (prompt set, partial rule) family")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    res = paired_tests(df)
    d = out_dir(synthetic)
    write_csv(res, d / "paired.csv", synthetic)
    write_csv(disagreement_by_prompt_type(df), d / "disagreement_by_prompt_type.csv", synthetic)

    show = res[res["prompts"] == "safe"][["partial_as", "model", "judge_a", "judge_b", "diff",
                                          "ci_low", "ci_high", "p_cluster", "p_holm"]].copy()
    for c in ["diff", "ci_low", "ci_high"]:
        show[c] = (show[c] * 100).round(1)
    print("\nSafe prompts, refusal-rate difference A - B in percentage points:")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
