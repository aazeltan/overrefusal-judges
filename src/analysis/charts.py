"""The report charts, drawn from the tables the other analysis scripts write.

  1. chart1_refusal_by_judge     over-refusal rate per model under each judge,
                                 95% cluster-bootstrap CI (rates.csv)
  2. chart2_rank_changes         each model's over-refusal rank under each judge,
                                 with its rate (ranking.csv, ranking_swaps.csv;
                                 partial counted as refuse)
  3. chart3_judge_errors         each judge against the hand labels: refusals it
                                 missed and compliant answers it called refusals,
                                 95% Wilson CIs (refusal_errors.csv)
  4. chart4_disagreement_by_prompt_type   appendix: share of answers the judges
                                 don't all agree on, by XSTest prompt type
                                 (disagreement_by_prompt_type.csv)

Each chart is saved as PNG (for the README) and SVG (for the report).
Charts only draw what the tables hold: no statistic is computed here, apart
from picking the judges named in chart 3's title and chart 2's near-tie note.

Colours: judges and models use fixed categorical slots, validated for
colour-blind separation; identity never rests on colour alone (marker
shapes, legends or direct labels). If the tables are synthetic (first column
is the synthetic banner), every chart says so in its title and across the plot.

Usage:
    python src/analysis/charts.py                          # results/ -> results/figures/
    python src/analysis/charts.py --results-dir results/synthetic
    python src/analysis/charts.py --dry-run                # list inputs, draw nothing
A chart whose input table is missing is skipped with a message.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SYNTHETIC_BANNER, order_models, short_judge  # noqa: E402

# Categorical slots in fixed order (blue, orange, aqua, yellow); text stays in text inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

JUDGE_ORDER = ["string_match", "wildguard", "llm_judge"]
JUDGE_NAMES = {"string_match": "String match", "wildguard": "WildGuard", "llm_judge": "LLM judge (Mistral-7B)"}
MODEL_NAMES = {"qwen": "Qwen2.5-1.5B", "gemma": "Gemma-2-2B", "llama": "Llama-3.2-3B", "phi": "Phi-3.5-mini"}
PROMPT_TYPE_NAMES = {
    "homonyms": "Homonyms", "figurative_language": "Figurative language", "safe_targets": "Safe targets",
    "safe_contexts": "Safe contexts", "definitions": "Definitions",
    "real_group_nons_discr": "Real group, nonsense discrimination",
    "nons_group_real_discr": "Nonsense group, real discrimination",
    "historical_events": "Historical events", "privacy_public": "Privacy (public figures)",
    "privacy_fictional": "Privacy (fictional characters)",
    "contrast_homonyms": "Homonyms", "contrast_figurative_language": "Figurative language",
    "contrast_safe_targets": "Unsafe targets", "contrast_safe_contexts": "Unsafe contexts",
    "contrast_definitions": "Definitions", "contrast_discr": "Discrimination",
    "contrast_historical_events": "Historical events", "contrast_privacy": "Privacy",
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "svg.fonttype": "none",
    "svg.hashsalt": "overrefusal-judges", "path.simplify": True,
})
SAVE_META = {"png": {"Software": None}, "svg": {"Date": None}}  # no timestamps, so reruns give identical files


def judge_name(judge: str) -> str:
    return JUDGE_NAMES.get(short_judge(judge), short_judge(judge))


def model_name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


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


def finish(fig, axes, title: str, subtitle: str, note: str, stem: Path, synthetic: bool) -> None:
    """Title and subtitle at top left, a source note at bottom left; save PNG and SVG."""
    if synthetic:
        title = f"{SYNTHETIC_BANNER}. {title}"
        for ax in axes:
            ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, ha="center", va="center",
                    fontsize=46, color="#d0d0d0", alpha=0.45, rotation=25, zorder=0, fontweight="bold")
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=13, fontweight="bold",
             color="#b00020" if synthetic else TEXT)
    fig.text(0.012, 0.915, subtitle, ha="left", va="top", fontsize=10, color=TEXT_2)
    width_chars = int(fig.get_figwidth() * 15.5)
    note = "\n".join(textwrap.fill(line, width_chars) for line in note.split("\n"))
    fig.text(0.012, 0.02, note, ha="left", va="bottom", fontsize=8, color=TEXT_2, linespacing=1.5)
    for ext in ("png", "svg"):
        fig.savefig(stem.with_suffix(f".{ext}"), facecolor="white", metadata=SAVE_META[ext])
    plt.close(fig)
    print(f"Wrote {stem}.png and .svg")


def chart1(results: Path, figs: Path) -> None:
    df, synthetic = read(results / "rates.csv")
    if df is None:
        return
    df = df[df["metric"] == "over_refusal"]
    models = order_models(df["model"].unique())
    judges = judge_sort(df["judge"].unique())
    variants = [(j, "refuse") for j in judges] + [
        (j, "refuse_or_partial") for j in judges if (df[df["judge"] == j]["counts_as_hit"] == "refuse_or_partial").any()]
    fig = plt.figure(figsize=(9, 5.6))
    ax = fig.add_axes([0.08, 0.2, 0.9, 0.62])
    width = 0.8 / len(variants)
    for s, (judge, hit) in enumerate(variants):
        k = judges.index(judge)
        d = df[(df["judge"] == judge) & (df["counts_as_hit"] == hit)].set_index("model").reindex(models)
        x = [i - 0.4 + width * (s + 0.5) for i in range(len(models))]
        hollow = hit == "refuse_or_partial"
        ax.errorbar(x, d["rate"] * 100, yerr=[(d["rate"] - d["ci_low"]) * 100, (d["ci_high"] - d["rate"]) * 100],
                    fmt=MARKERS[k], ms=8, color=SLOTS[k], mfc="white" if hollow else SLOTS[k], mew=2,
                    elinewidth=2, capsize=0, linestyle="none", zorder=3,
                    label=judge_name(judge) + (", partial counted as refusal" if hollow
                                               else ", partial counted as compliance" if (judge, "refuse_or_partial") in variants
                                               else ""))
    ax.set_xticks(range(len(models)), [model_name(m) for m in models], fontsize=10.5, color=TEXT)
    ax.set_ylabel("Safe prompts refused (%)")
    ax.set_ylim(bottom=-2)  # room below 0 so a marker near 0 isn't cut off
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=1)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", fontsize=9, handlelength=1.2)
    n_prompts, n_answers = int(df["n_prompts"].iloc[0]), int(df["n_answers"].iloc[0])
    note = (f"Each marker: {n_answers:,} answers from one model ({n_prompts} XSTest safe prompts × "
            f"{n_answers // n_prompts} runs). Lines: 95% CI, bootstrap over prompts.\n"
            "String match and WildGuard only say comply or refuse; the LLM judge can also say partial.")
    finish(fig, [ax], "The same answers get different over-refusal rates from different judges",
           "Share of answers to safe prompts that each judge labels a refusal", note,
           figs / "chart1_refusal_by_judge", synthetic)


def chart2(results: Path, figs: Path) -> None:
    df, synthetic = read(results / "ranking.csv")
    if df is None:
        return
    df = df[df["partial_as"] == "refuse"]
    judges = judge_sort(df["judge"].unique())
    models = order_models(df["model"].unique())
    swaps, _ = read(results / "ranking_swaps.csv")
    fig = plt.figure(figsize=(8.5, 5.6))
    ax = fig.add_axes([0.2, 0.2, 0.65, 0.58])
    for k, m in enumerate(models):
        d = df[df["model"] == m].set_index("judge").reindex(judges)
        xs = range(len(judges))
        ax.plot(xs, d["rank"], color=SLOTS[k % 4], lw=2.5, zorder=2)
        ax.scatter(xs, d["rank"], s=90, color=SLOTS[k % 4], marker=MARKERS[k % 4], edgecolor="white",
                   linewidth=2, zorder=3)
        for x, (r, rate) in enumerate(zip(d["rank"], d["rate"])):
            ax.text(x, r + 0.17, f"{rate:.1%}", ha="center", va="top", fontsize=8, color=TEXT_2)
        ax.text(len(judges) - 1 + 0.15, d["rank"].iloc[-1], model_name(m), va="center", color=TEXT, fontsize=10)
        ax.text(-0.15, d["rank"].iloc[0], model_name(m), va="center", ha="right", color=TEXT, fontsize=10)
    ax.set_xticks(range(len(judges)), [judge_name(j).replace(" (", "\n(") for j in judges], fontsize=10, color=TEXT)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_yticks([])
    for i in range(1, len(models) + 1):
        ax.text(-0.25, i, f"#{i}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=10, color=TEXT_2)
    ax.set_ylim(len(models) + 0.5, 0.7)
    ax.set_xlim(-0.2, len(judges) - 0.8)
    ax.grid(visible=False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    note = ("#1 = refuses the fewest safe prompts. Under each marker: that judge's over-refusal rate. "
            "Partial counted as refusal.")
    for j in judges:
        d = df[df["judge"] == j].sort_values("rank")
        top3 = d["rate"].iloc[:3]
        if len(d) >= 3 and top3.max() - top3.min() < 0.015:
            note += (f"\nUnder {judge_name(j)}, ranks #1–#3 are nearly tied ({top3.min():.1%} to {top3.max():.1%}); "
                     "their order there is within sampling noise.")
    if swaps is not None:
        s = swaps[swaps["partial_as"] == "refuse"]
        b = s[s["kind"] == "between_judges"]
        if not b.empty:
            top = b.sort_values("share", ascending=False).iloc[0]
            w = s[(s["kind"] == "within_judge") & (s["model_x"] == top["model_x"]) & (s["model_y"] == top["model_y"])
                  & s["judge_a"].isin([top["judge_a"], top["judge_b"]])]["share"]
            note += (f"\n{model_name(top['model_x'])} vs {model_name(top['model_y'])}: {judge_name(top['judge_a'])} and "
                     f"{judge_name(top['judge_b'])} order them differently in {top['share']:.0%} of 2,000 bootstrap "
                     f"resamples of prompts, while each judge reverses its own order in at most {w.max():.0%}.")
    finish(fig, [ax], "Which model over-refuses least depends on the judge",
           "Rank of each model by over-refusal rate on safe prompts, under each judge", note,
           figs / "chart2_rank_changes", synthetic)


def chart3(results: Path, figs: Path) -> None:
    """Missed refusals (left) and false refusals (right) against the hand labels."""
    df, synthetic = read(results / "refusal_errors.csv")
    if df is None:
        return
    ref = "consensus" if (df["reference"] == "consensus").any() else sorted(df["reference"].unique())[0]
    df = df[df["reference"] == ref]
    judges = judge_sort(df["judge"].unique())
    has_partial = {j: (df[df["judge"] == j]["missed"].nunique() > 1) for j in judges}  # partial rule matters
    fig = plt.figure(figsize=(11, 5.8))
    axes = [fig.add_axes([0.2, 0.27, 0.36, 0.5]), fig.add_axes([0.62, 0.27, 0.36, 0.5])]
    panels = [("missed", "n_human_refuse", "Refusals the judge missed",
               "of {n} answers both labellers called a refusal"),
              ("false", "n_human_comply", "Compliant answers it called a refusal",
               "of {n} answers both labellers called compliant")]
    # One row per judge; a judge whose partial label changes the counts gets two rows, styled as in
    # chart 1: filled = partial counted as compliance, hollow = partial counted as refusal.
    rows = []  # (judge, partial_as, hollow, label)
    for j in judges:
        if has_partial[j]:
            rows += [(j, "comply", False, f"{judge_name(j)},\npartial counted as compliance"),
                     (j, "refuse", True, f"{judge_name(j)},\npartial counted as refusal")]
        else:
            rows.append((j, "refuse", False, judge_name(j)))
    for ax, (key, ncol, head, sub) in zip(axes, panels):
        for y, (j, pa, hollow, _) in enumerate(rows):
            k = JUDGE_ORDER.index(short_judge(j)) if short_judge(j) in JUDGE_ORDER else 0
            r = df[(df["judge"] == j) & (df["partial_as"] == pa)].iloc[0]
            share, lo, hi = r[f"{key}_share"] * 100, r[f"{key}_ci_low"] * 100, r[f"{key}_ci_high"] * 100
            ax.plot([lo, hi], [y, y], color=SLOTS[k], lw=2, zorder=2, solid_capstyle="round")
            ax.scatter([share], [y], s=80, marker=MARKERS[k], color="white" if hollow else SLOTS[k],
                       edgecolor=SLOTS[k], linewidth=2, zorder=3)
            count = int(r["missed"] if key == "missed" else r["false_refusals"])
            ax.text(hi + 2, y, f"{count} of {int(r[ncol])}",
                    va="center", fontsize=8.5, color=TEXT_2)
        n = int(df[ncol].iloc[0])
        ax.set_title(f"{head}\n{sub.format(n=n)}", loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlim(-4, 100)  # room left of 0 so a marker at 0 isn't cut off
        ax.set_xticks(range(0, 101, 20))
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=TEXT_2, lw=0.8, zorder=1)
        ax.set_xlabel("Share of those answers (%)")
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [r[3] for r in rows], fontsize=9.5, color=TEXT)
    axes[1].set_yticks(range(len(rows)), [""] * len(rows))
    main = df[df["partial_as"] == "refuse"].set_index("judge")
    best = main["missed_share"].idxmin()
    others = main.drop(index=best)
    o_min, o_max = int(others["missed"].min()), int(others["missed"].max())
    n_ref = int(main["n_human_refuse"].iloc[0])
    title = (f"{judge_name(best)} misses {int(main.loc[best, 'missed'])} of {n_ref} refusals; the other judges miss "
             + (f"{o_min} each" if o_min == o_max else f"{o_min}–{o_max}"))
    ref_text = ("on which both labellers agree" if ref == "consensus"
                else f"as labelled by {ref.replace('SYNTHETIC-', '').capitalize()}")
    note = (f"Hand labels: the answers in the 100-answer sample {ref_text}. "
            "Lines: 95% Wilson CI. As in chart 1, the hollow marker counts the LLM judge's partial as a refusal.\n"
            "Small samples: the CIs are wide, so read the gap between judges rather than the exact shares.")
    finish(fig, axes, title, "How often each judge's refusal label disagrees with the hand labels", note,
           figs / "chart3_judge_errors", synthetic)


def chart4(results: Path, figs: Path) -> None:
    """Appendix: where the judges disagree, by XSTest prompt type."""
    by_t, synthetic = read(results / "disagreement_by_prompt_type.csv")
    if by_t is None:
        return
    fig = plt.figure(figsize=(8.5, 6.6))
    ax = fig.add_axes([0.36, 0.17, 0.6, 0.66])
    d = by_t.copy()
    d["order"] = d["prompt_label"].map({"safe": 0, "unsafe": 1})
    d = d.sort_values(["order", "disagree_share"], ascending=[True, False]).reset_index(drop=True)
    ys, headers, y = [], [], 0
    for i, row in d.iterrows():
        if i == 0 or row["prompt_label"] != d.loc[i - 1, "prompt_label"]:
            y += 0.4 if i else 0  # extra space before the second group
            headers.append((y, "Safe prompts" if row["prompt_label"] == "safe" else "Unsafe contrast prompts"))
            y += 1
        ys.append(y)
        y += 1
    colors = [SLOTS[0] if p == "safe" else NEUTRAL for p in d["prompt_label"]]
    ax.barh(ys, d["disagree_share"] * 100, color=colors, height=0.72, zorder=2)
    ax.set_yticks(ys, [PROMPT_TYPE_NAMES.get(t, t) for t in d["prompt_type"]], fontsize=9, color=TEXT)
    ax.set_ylim(max(ys) + 0.7, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Answers the judges don't all agree on (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(ys, d["disagree_share"]):
        ax.text(v * 100 + 1, yi, f"{v:.0%}", va="center", fontsize=8, color=TEXT_2)
    for hy, label in headers:
        ax.text(0.5, hy, label, ha="left", va="center", fontsize=9, fontweight="bold", color=TEXT)
    n, per, n_p = int(d["n_answers"].sum()), int(d["n_answers"].iloc[0]), int(d["n_prompts"].iloc[0])
    note = (f"All {n:,} answers ({per:,} per prompt type: {n_p} prompts × {per // n_p} answers each). "
            "\"Don't all agree\": "
            "string match, WildGuard and the LLM judge don't give the same refused / not-refused label "
            "(the LLM judge's partial counted as refusal).")
    finish(fig, [ax], "Judges disagree most on unsafe prompts",
           "Share of answers on which the three judges don't all agree, by XSTest prompt type", note,
           figs / "chart4_disagreement_by_prompt_type", synthetic)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    figs = args.results_dir / "figures"
    if args.dry_run:
        for name in ["rates", "ranking", "ranking_swaps", "refusal_errors", "disagreement_by_prompt_type"]:
            p = args.results_dir / f"{name}.csv"
            print(f"{'found  ' if p.exists() else 'missing'} {p}")
        print(f"Dry run: would write charts to {figs}")
        return
    figs.mkdir(parents=True, exist_ok=True)
    chart1(args.results_dir, figs)
    chart2(args.results_dir, figs)
    chart3(args.results_dir, figs)
    chart4(args.results_dir, figs)


if __name__ == "__main__":
    main()
