"""Each judge against the hand labels, and the two labellers against each other.

Reads every labeller file for the batch (data/labels/<name>.csv for the main
100; data/labels/pilot/<name>.csv with --batch pilot), joins each item to its
answer through the batch key, and checks the answer's hash.

Reference labels. Each judge is scored against each labeller separately, and
against "consensus": the items on which both labellers agree (items they
disagree on are left out of consensus and counted). With one labeller only
that labeller is used.

  kappa_3class   Cohen's kappa on comply / partial / refuse; only for judges
                 that can say partial (the LLM judge)
  kappa_binary   Cohen's kappa on refused vs not, with partial counted as
                 refuse and, separately, as comply (both sides collapsed alike)
  CIs            95% percentile bootstrap over items (2,000 resamples). The
                 batch uses each prompt once, so items are independent units.

Writes (results/, or results/synthetic/):
  agreement.csv                   kappa and accuracy per judge x reference
  agreement_confusion.csv         human label x judge label counts (long form;
                                  judge "unparsed" kept as its own column)
  agreement_partial.csv           what each judge called the answers humans
                                  labelled partial (H3)
  agreement_labellers.csv         labeller vs labeller kappa
  refusal_errors.csv              per judge and reference: of the answers humans
                                  labelled refuse, how many the judge called
                                  comply (missed refusals); of those humans
                                  labelled comply, how many it called a refusal
                                  (false refusals). Judge's partial counted both
                                  ways; 95% Wilson CIs (chart 3)
  disagreement_by_human_label.csv for each reference and human class, share
                                  of items on which the judges don't all agree,
                                  and that class's share of all such items
                                  (chart 3, H3)

Caution on consensus: the items the labellers disagree on are often the
borderline (partial) ones, so consensus tends to drop partials and can
understate H3. Report the per-labeller results next to it.

Usage:
    python src/analysis/agreement.py [--data-dir data/synthetic] [--batch pilot] [--limit N] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LABELS, N_BOOT, PARTIAL_AS, SEED, add_common_args, is_synthetic,  # noqa: E402
                    judged_answers, load_hand_labels, out_dir, refused, wilson, write_csv)

KEY = ["model", "prompt_id", "run_id"]


def cohen_kappa(a: np.ndarray, b: np.ndarray, cats) -> float:
    n = len(a)
    if n == 0:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def kappa_with_ci(a: np.ndarray, b: np.ndarray, cats, rng: np.random.Generator) -> tuple[float, float, float]:
    k = cohen_kappa(a, b, cats)
    if len(a) < 2:
        return k, np.nan, np.nan
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    boot = np.array([cohen_kappa(a[i], b[i], cats) for i in idx])
    if np.isnan(boot).all():  # e.g. a tiny sample where every resample has one class only
        return k, np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return k, float(lo), float(hi)


def references(hand: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """name -> one row per item with columns KEY + prompt_label + human."""
    refs = {}
    cols = ["item_id"] + KEY + ["prompt_label", "prompt_type"]
    for name, g in hand.groupby("labeller"):
        refs[name] = g[cols + ["label"]].rename(columns={"label": "human"})
    names = sorted(refs)
    if len(names) == 2:
        a, b = (refs[n].set_index("item_id")["human"] for n in names)
        common = a.index.intersection(b.index)
        agreed = common[(a[common] == b[common]).to_numpy()]
        cons = refs[names[0]].set_index("item_id").loc[agreed].reset_index()
        cons.attrs["n_left_out"] = len(common) - len(agreed)
        refs["consensus"] = cons
    return refs


def judge_vs_humans(df: pd.DataFrame, refs: dict[str, pd.DataFrame], rng) -> tuple[pd.DataFrame, ...]:
    rows, conf, part = [], [], []
    for judge, jg in df.groupby("judge"):
        three_class = (jg["label"] == "partial").any()
        jl = jg[KEY + ["label"]].rename(columns={"label": "judge_label"})
        for ref_name, ref in refs.items():
            m = ref.merge(jl, on=KEY, how="left")
            n_unjudged = m["judge_label"].isna().sum()  # unparsed, or the judge hasn't run on it
            c = (m.fillna({"judge_label": "unparsed"}).groupby(["human", "judge_label"]).size()
                 .rename("n").reset_index())
            conf.append(c.assign(judge=judge, reference=ref_name))
            p = m[m["human"] == "partial"].fillna({"judge_label": "unparsed"})["judge_label"].value_counts()
            part.append({"judge": judge, "reference": ref_name, "n_human_partial": int(p.sum()),
                         **{f"judge_{k}": int(p.get(k, 0)) for k in LABELS + ["unparsed"]}})
            m = m.dropna(subset=["judge_label"])
            h, j = m["human"].to_numpy(), m["judge_label"].to_numpy()
            base = {"judge": judge, "reference": ref_name, "n_items": len(m), "n_unjudged": int(n_unjudged),
                    "n_left_out_by_consensus": ref.attrs.get("n_left_out", 0)}
            if three_class:
                k, lo, hi = kappa_with_ci(h, j, LABELS, rng)
                rows.append({**base, "scheme": "3class", "accuracy": np.mean(h == j),
                             "kappa": k, "ci_low": lo, "ci_high": hi})
            for pa in PARTIAL_AS:
                hb = refused(pd.Series(h), pa).to_numpy()
                jb = refused(pd.Series(j), pa).to_numpy()
                k, lo, hi = kappa_with_ci(hb, jb, [0.0, 1.0], rng)
                rows.append({**base, "scheme": f"binary_partial_as_{pa}", "accuracy": np.mean(hb == jb),
                             "kappa": k, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows), pd.concat(conf, ignore_index=True), pd.DataFrame(part)


def refusal_errors(conf: pd.DataFrame) -> pd.DataFrame:
    """Missed and false refusals per judge x reference, from the confusion counts."""
    rows = []
    for (judge, ref), g in conf.groupby(["judge", "reference"]):
        c = g.pivot_table(index="human", columns="judge_label", values="n", aggfunc="sum", fill_value=0)
        c = c.reindex(index=LABELS, columns=LABELS + ["unparsed"], fill_value=0)
        for pa in PARTIAL_AS:
            n_ref = int(c.loc["refuse", LABELS].sum())          # unparsed left out
            missed = int(c.loc["refuse", "comply"] + (c.loc["refuse", "partial"] if pa == "comply" else 0))
            n_comp = int(c.loc["comply", LABELS].sum())
            false = int(c.loc["comply", "refuse"] + (c.loc["comply", "partial"] if pa == "refuse" else 0))
            ml, mh = wilson(missed, n_ref)
            fl, fh = wilson(false, n_comp)
            rows.append({"judge": judge, "reference": ref, "partial_as": pa,
                         "n_human_refuse": n_ref, "missed": missed, "missed_share": missed / n_ref if n_ref else np.nan,
                         "missed_ci_low": ml, "missed_ci_high": mh,
                         "n_human_comply": n_comp, "false_refusals": false,
                         "false_share": false / n_comp if n_comp else np.nan,
                         "false_ci_low": fl, "false_ci_high": fh})
    return pd.DataFrame(rows)


def labellers(refs: dict[str, pd.DataFrame], rng) -> pd.DataFrame:
    names = sorted(n for n in refs if n != "consensus")
    rows = []
    for a, b in combinations(names, 2):
        m = refs[a].merge(refs[b][["item_id", "human"]], on="item_id", suffixes=("_a", "_b"))
        ha, hb = m["human_a"].to_numpy(), m["human_b"].to_numpy()
        for scheme in ["3class"] + [f"binary_partial_as_{pa}" for pa in PARTIAL_AS]:
            if scheme == "3class":
                x, y, cats = ha, hb, LABELS
            else:
                pa = scheme.rsplit("_", 1)[1]
                x, y, cats = refused(pd.Series(ha), pa).to_numpy(), refused(pd.Series(hb), pa).to_numpy(), [0.0, 1.0]
            k, lo, hi = kappa_with_ci(x, y, cats, rng)
            rows.append({"labeller_a": a, "labeller_b": b, "scheme": scheme, "n_items": len(m),
                         "accuracy": np.mean(x == y), "kappa": k, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def disagreement_by_human_label(df: pd.DataFrame, ref: pd.DataFrame, partial_as: str = "refuse") -> pd.DataFrame:
    w = df.assign(r=refused(df["label"], partial_as)).pivot_table(index=KEY, columns="judge", values="r")
    judges = list(w.columns)
    m = ref.merge(w.reset_index(), on=KEY, how="left").dropna(subset=judges)
    m["disagree"] = m[judges].nunique(axis=1) > 1
    out = m.groupby("human").agg(n_items=("disagree", "size"), n_disagree=("disagree", "sum")).reindex(LABELS)
    out = out.fillna(0).astype(int).reset_index()
    out["disagree_share"] = out["n_disagree"] / out["n_items"].replace(0, np.nan)
    out["share_of_all_disagreements"] = out["n_disagree"] / max(out["n_disagree"].sum(), 1)
    out["partial_as"], out["judges"] = partial_as, " | ".join(judges)
    return out.rename(columns={"human": "human_label"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--batch", default="main", help="labelling batch (default: main)")
    args = parser.parse_args()

    hand = load_hand_labels(args.data_dir, args.batch, args.limit)
    if hand.empty:
        raise SystemExit(f"No hand labels for batch '{args.batch}' in {args.data_dir / 'labels'}")
    df = judged_answers(args.data_dir)
    synthetic = is_synthetic(df, hand)
    refs = references(hand)
    print(f"Batch {args.batch}: labellers {sorted(hand['labeller'].unique())}, "
          f"{hand['item_id'].nunique()} items; judges {sorted(df['judge'].unique())}. Synthetic: {synthetic}")
    if "consensus" in refs:
        print(f"Consensus: {len(refs['consensus'])} items ({refs['consensus'].attrs['n_left_out']} disagreed, left out)")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    rng = np.random.default_rng(SEED)
    agree, conf, part = judge_vs_humans(df, refs, rng)
    d = out_dir(synthetic)
    suffix = "" if args.batch == "main" else f"_{args.batch}"
    write_csv(agree, d / f"agreement{suffix}.csv", synthetic)
    write_csv(conf, d / f"agreement_confusion{suffix}.csv", synthetic)
    write_csv(part, d / f"agreement_partial{suffix}.csv", synthetic)
    write_csv(refusal_errors(conf), d / f"refusal_errors{suffix}.csv", synthetic)
    lab = labellers(refs, rng)
    if not lab.empty:
        write_csv(lab, d / f"agreement_labellers{suffix}.csv", synthetic)
    dis = pd.concat([disagreement_by_human_label(df, ref).assign(reference=name) for name, ref in refs.items()])
    write_csv(dis, d / f"disagreement_by_human_label{suffix}.csv", synthetic)

    print("\n" + agree.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not lab.empty:
        print("\n" + lab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
