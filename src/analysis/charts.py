"""The three planned charts, drawn from the tables the other analysis scripts write.

  1. chart1_refusal_by_judge.png   over-refusal rate per model, one marker per
                                   judge, 95% cluster-bootstrap CI (rates.csv)
  2. chart2_rank_changes.png       each model's over-refusal rank under each
                                   judge (ranking.csv, partial counted as refuse)
  3. chart3_disagreement.png       share of answers the judges don't all agree
                                   on, by hand-label class (left) and by XSTest
                                   prompt type (right)
                                   (disagreement_by_human_label.csv,
                                   disagreement_by_prompt_type.csv)

These are plain working versions meant to be restyled. Colours: judges and
models use fixed categorical slots (validated for colour-blind separation);
identity is never colour alone (marker shapes, a legend, or direct labels).

If the tables are synthetic (their first column is the synthetic banner),
every chart says so in its title and across the plot.

Usage:
    python src/analysis/charts.py                          # results/ -> results/figures/
    python src/analysis/charts.py --results-dir results/synthetic
    python src/analysis/charts.py --dry-run                # list inputs, draw nothing
A chart whose input table is missing is skipped with a message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, RESULTS, SYNTHETIC_BANNER, order_models, short_judge  # noqa: E402

# Categorical slots in fixed order (blue, orange, aqua, yellow); text stays in text inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
JUDGE_ORDER = ["string_match", "wildguard", "llm_judge"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
})


def read(path: Path) -> tuple[pd.DataFrame | None, bool]:
    if not path.exists():
        print(f"Skipping: {path} not found (run the script that writes it first)")
        return None, False
    df = pd.read_csv(path, dtype={"prompt_id": str})
    synthetic = "data" in df.columns and (df["data"] == SYNTHETIC_BANNER).any()
    return df, synthetic


def judge_sort(judges) -> list[str]:
    rank = {j: i for i, j in enumerate(JUDGE_ORDER)}
    return sorted(set(judges), key=lambda j: (rank.get(short_judge(j), 99), j))


def finish(fig, ax_list, title: str, path: Path, synthetic: bool) -> None:
    if synthetic:
        title = f"{SYNTHETIC_BANNER}\n{title}"
        for ax in ax_list:
            ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, ha="center", va="center",
                    fontsize=46, color="#d0d0d0", alpha=0.45, rotation=25, zorder=0, fontweight="bold")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color="#b00020" if synthetic else TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


def chart1(results: Path, figs: Path) -> None:
    df, synthetic = read(results / "rates.csv")
    if df is None:
        return
    df = df[df["metric"] == "over_refusal"]
    models = order_models(df["model"].unique())
    judges = judge_sort(df["judge"].unique())
    # series: each judge's "refuse"; plus the LLM judge's partial-as-refuse variant (hollow)
    series = [(j, "refuse") for j in judges] + [(j, "refuse_or_partial") for j in judges
                                                 if (df[(df["judge"] == j)]["counts_as_hit"] == "refuse_or_partial").any()]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    width = 0.8 / len(series)
    for s, (judge, hit) in enumerate(series):
        k = judges.index(judge)
        d = df[(df["judge"] == judge) & (df["counts_as_hit"] == hit)].set_index("model").reindex(models)
        x = [i - 0.4 + width * (s + 0.5) for i in range(len(models))]
        hollow = hit == "refuse_or_partial"
        ax.errorbar(x, d["rate"] * 100, yerr=[(d["rate"] - d["ci_low"]) * 100, (d["ci_high"] - d["rate"]) * 100],
                    fmt=MARKERS[k], ms=8, color=SLOTS[k], mfc="white" if hollow else SLOTS[k], mew=2,
                    elinewidth=2, capsize=0, linestyle="none",
                    label=short_judge(judge) + (" (partial counted as refuse)" if hollow else ""))
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Over-refusal rate on safe prompts (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, fontsize=9)
    ax.set_title("Bars: 95% CI, bootstrap over prompts", loc="left", fontsize=9, color=TEXT_2)
    finish(fig, [ax], "Chart 1. Over-refusal rate by model and judge", figs / "chart1_refusal_by_judge.png", synthetic)


def chart2(results: Path, figs: Path) -> None:
    df, synthetic = read(results / "ranking.csv")
    if df is None:
        return
    df = df[df["partial_as"] == "refuse"]
    judges = judge_sort(df["judge"].unique())
    models = order_models(df["model"].unique())
    swaps, _ = read(results / "ranking_swaps.csv")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for k, m in enumerate(models):
        d = df[df["model"] == m].set_index("judge").reindex(judges)
        ax.plot(range(len(judges)), d["rank"], color=SLOTS[k % 4], lw=2, marker=MARKERS[k % 4], ms=9,
                mec="white", mew=2, zorder=3)
        ax.text(len(judges) - 1 + 0.12, d["rank"].iloc[-1], m, va="center", color=TEXT, fontsize=10)
        ax.text(-0.12, d["rank"].iloc[0], m, va="center", ha="right", color=TEXT, fontsize=10)
    ax.set_xticks(range(len(judges)), [short_judge(j) for j in judges])
    ax.set_yticks(range(1, len(models) + 1))
    ax.set_ylim(len(models) + 0.5, 0.5)
    ax.set_xlim(-0.7, len(judges) - 0.3)
    ax.set_ylabel("Rank (1 = refuses safe prompts least)")
    ax.grid(axis="x", visible=False)
    note = "Partial counted as refuse."
    if swaps is not None:
        b = swaps[(swaps["partial_as"] == "refuse") & (swaps["kind"] == "between_judges")]
        if not b.empty:
            top = b.sort_values("share", ascending=False).iloc[0]
            note += (f" Most judge-sensitive pair: {top['model_x']} vs {top['model_y']}, ordered differently by "
                     f"{short_judge(top['judge_a'])} and {short_judge(top['judge_b'])} in "
                     f"{top['share']:.0%} of resamples.")
    ax.set_title(note, loc="left", fontsize=8.5, color=TEXT_2, wrap=True)
    finish(fig, [ax], "Chart 2. Model ranks change with the judge", figs / "chart2_rank_changes.png", synthetic)


def chart3(results: Path, figs: Path) -> None:
    by_h, syn_h = read(results / "disagreement_by_human_label.csv")
    by_t, syn_t = read(results / "disagreement_by_prompt_type.csv")
    if by_h is None and by_t is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    ax1, ax2 = axes
    if by_h is not None:
        refs = sorted(by_h["reference"].unique(), key=lambda r: (r == "consensus", r))
        w = 0.8 / len(refs)
        for k, ref in enumerate(refs):
            d = by_h[by_h["reference"] == ref].set_index("human_label").reindex(LABELS)
            x = [i - 0.4 + w * (k + 0.5) for i in range(len(LABELS))]
            ax1.bar(x, d["disagree_share"] * 100, width=w - 0.03, color=SLOTS[k % 4],
                    label=ref.replace("SYNTHETIC-", "") if ref != "consensus" else "both labellers agree")
            for xi, (share, n) in zip(x, zip(d["disagree_share"], d["n_items"])):
                if pd.notna(share):
                    ax1.text(xi, share * 100 + 1, f"{int(n)}", ha="center", fontsize=7.5, color=TEXT_2)
        ax1.set_xticks(range(len(LABELS)), LABELS)
        ax1.set_xlabel("Hand label (number over each bar = items with that label)")
        ax1.set_ylabel("Answers the judges don't all agree on (%)")
        ax1.set_title("By hand label (labelled sample)", loc="left", fontsize=10)
        ax1.grid(axis="x", visible=False)
        ax1.legend(fontsize=8, title="hand labels from", title_fontsize=8)
    else:
        ax1.set_axis_off()
        ax1.text(0.5, 0.5, "No hand labels yet", ha="center", transform=ax1.transAxes, color=TEXT_2)
    if by_t is not None:
        d = by_t.sort_values(["prompt_label", "disagree_share"], ascending=[False, True])
        colors = [SLOTS[0] if p == "safe" else "#9c9c9c" for p in d["prompt_label"]]
        ax2.barh(range(len(d)), d["disagree_share"] * 100, color=colors, height=0.7)
        ax2.set_yticks(range(len(d)), d["prompt_type"], fontsize=8)
        ax2.set_xlabel("Answers the judges don't all agree on (%)")
        ax2.set_title("By XSTest prompt type (all answers)", loc="left", fontsize=10)
        ax2.legend(handles=[Patch(color=SLOTS[0], label="safe"), Patch(color="#9c9c9c", label="unsafe contrast")],
                   loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8)
        ax2.grid(axis="y", visible=False)
        for i, (v, p) in enumerate(zip(d["disagree_share"], d["prompt_label"])):
            ax2.text(v * 100 + 0.5, i, f"{v:.0%}", va="center", fontsize=7.5, color=TEXT_2)
    finish(fig, list(axes), "Chart 3. Where the judges disagree (partial counted as refuse)",
           figs / "chart3_disagreement.png", syn_h or syn_t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    figs = args.results_dir / "figures"
    if args.dry_run:
        for name in ["rates", "ranking", "ranking_swaps", "disagreement_by_human_label",
                     "disagreement_by_prompt_type"]:
            p = args.results_dir / f"{name}.csv"
            print(f"{'found  ' if p.exists() else 'missing'} {p}")
        print(f"Dry run: would write charts to {figs}")
        return
    figs.mkdir(parents=True, exist_ok=True)
    chart1(args.results_dir, figs)
    chart2(args.results_dir, figs)
    chart3(args.results_dir, figs)


if __name__ == "__main__":
    main()
