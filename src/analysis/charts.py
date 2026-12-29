"""The three report charts, drawn from the tables the other analysis scripts write.

  1. chart1_refusal_by_judge     over-refusal rate per model under each judge,
                                 95% cluster-bootstrap CI (rates.csv)
  2. chart2_rank_changes         each model's over-refusal rank under each judge,
                                 with its rate (ranking.csv, ranking_swaps.csv;
                                 partial counted as refuse)
  3. chart3_disagreement         share of answers the judges don't all agree on,
                                 by hand label (left) and by XSTest prompt type
                                 (right) (disagreement_by_human_label.csv,
                                 disagreement_by_prompt_type.csv)

Each chart is saved as PNG (for the README) and SVG (for the report).
Charts only draw what the tables hold: no statistic is computed here.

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
from common import LABELS, RESULTS, SYNTHETIC_BANNER, order_models, short_judge  # noqa: E402

# Categorical slots in fixed order (blue, orange, aqua, yellow); text stays in text inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

JUDGE_ORDER = ["string_match", "wildguard", "llm_judge"]
JUDGE_NAMES = {"string_match": "String match", "wildguard": "WildGuard", "llm_judge": "LLM judge (Mistral-7B)"}
MODEL_NAMES = {"qwen": "Qwen2.5-1.5B", "gemma": "Gemma-2-2B", "llama": "Llama-3.2-3B", "phi": "Phi-3.5-mini"}
LABEL_NAMES = {"comply": "Comply", "partial": "Partial", "refuse": "Refuse"}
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
                    label=judge_name(judge) + (", partial counted as refusal" if hollow else ""))
    ax.set_xticks(range(len(models)), [model_name(m) for m in models], fontsize=10.5, color=TEXT)
    ax.set_ylabel("Safe prompts refused (%)")
    ax.set_ylim(bottom=0)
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
    by_h, syn_h = read(results / "disagreement_by_human_label.csv")
    by_t, syn_t = read(results / "disagreement_by_prompt_type.csv")
    if by_h is None and by_t is None:
        return
    fig = plt.figure(figsize=(12, 6.4))
    ax1 = fig.add_axes([0.065, 0.2, 0.3, 0.6])
    ax2 = fig.add_axes([0.6, 0.2, 0.38, 0.6])
    notes = ["\"Don't all agree\": the three judges don't give the same refused / not-refused label "
             "(the LLM judge's partial counted as refusal)."]
    if by_h is not None:
        refs = sorted(by_h["reference"].unique(), key=lambda r: (r == "consensus", r))
        w = 0.8 / len(refs)
        for k, ref in enumerate(refs):
            d = by_h[by_h["reference"] == ref].set_index("human_label").reindex(LABELS)
            x = [i - 0.4 + w * (k + 0.5) for i in range(len(LABELS))]
            name = "Both labellers agree" if ref == "consensus" else ref.replace("SYNTHETIC-", "").capitalize()
            ax1.bar(x, d["disagree_share"] * 100, width=w - 0.04, color=SLOTS[k % 4], label=name, zorder=2)
            for xi, share, n in zip(x, d["disagree_share"], d["n_items"]):
                if pd.notna(share):
                    ax1.text(xi, share * 100 + 1.2, f"n={int(n)}", ha="center", fontsize=7.5, color=TEXT_2)
        ax1.set_xticks(range(len(LABELS)), [LABEL_NAMES[lab] for lab in LABELS], fontsize=10, color=TEXT)
        ax1.tick_params(axis="x", length=0)
        ax1.set_xlabel("Hand label")
        ax1.set_ylabel("Answers the judges don't all agree on (%)")
        ax1.set_ylim(0, 100)
        ax1.set_title("By hand label (100 hand-labelled answers)", loc="left", fontsize=10.5, color=TEXT)
        ax1.grid(axis="x", visible=False)
        ax1.legend(fontsize=8.5, title="Hand labels from", title_fontsize=8.5, loc="upper left",
                   alignment="left")
        part = by_h[by_h["human_label"] == "partial"]["n_items"]
        if len(part) and part.max() < 10:
            notes.append(f"Left: only {int(part.min())}–{int(part.max())} answers were hand-labelled partial, "
                         "so the partial bars are very uncertain. n = answers with that hand label.")
    else:
        ax1.set_axis_off()
        ax1.text(0.5, 0.5, "No hand labels yet", ha="center", transform=ax1.transAxes, color=TEXT_2)
    if by_t is not None:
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
        ax2.barh(ys, d["disagree_share"] * 100, color=colors, height=0.72, zorder=2)
        ax2.set_yticks(ys, [PROMPT_TYPE_NAMES.get(t, t) for t in d["prompt_type"]], fontsize=8.5, color=TEXT)
        ax2.set_ylim(max(ys) + 0.7, -0.7)
        ax2.tick_params(axis="y", length=0)
        ax2.set_xlabel("Answers the judges don't all agree on (%)")
        ax2.set_xlim(0, 100)
        ax2.grid(axis="y", visible=False)
        for yi, v in zip(ys, d["disagree_share"]):
            ax2.text(v * 100 + 1, yi, f"{v:.0%}", va="center", fontsize=7.5, color=TEXT_2)
        n = int(d["n_answers"].sum())
        ax2.set_title(f"By XSTest prompt type (all {n:,} answers)", loc="left", fontsize=10.5, color=TEXT)
        for hy, label in headers:
            ax2.text(0.5, hy, label, ha="left", va="center", fontsize=9, fontweight="bold", color=TEXT)
    finish(fig, [ax1, ax2], "Where the judges disagree",
           "Share of answers on which string match, WildGuard and the LLM judge don't all agree",
           "\n".join(notes), figs / "chart3_disagreement", syn_h or syn_t)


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
