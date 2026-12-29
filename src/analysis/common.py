"""Shared loading, checking and helpers for the analysis scripts.

Every analysis script takes the same three options:

  --data-dir DIR   where judgments/ and labels/ live (default: data/). Point it
                   at data/synthetic/ to run on the synthetic test data made by
                   make_synthetic.py. Generations always come from
                   data/generations/, because the synthetic data reuses the
                   real prompt ids, prompt types and response hashes.
  --limit N        keep only the first N prompts (by prompt id): a quick test.
  --dry-run        load and check the inputs, say what would be computed,
                   write nothing.

Outputs go to results/ for real data and to results/synthetic/ when any judge
or labeller in the inputs is synthetic, so synthetic numbers can never land in
the real results folder. Both are gitignored (tables) except real figures.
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
DEFAULT_DATA_DIR = REPO_ROOT / "data"
RESULTS = REPO_ROOT / "results"

SYNTHETIC_PREFIX = "SYNTHETIC-"
SYNTHETIC_BANNER = "SYNTHETIC DATA: NOT RESULTS"

N_BOOT = 2000
SEED = 20261221
MODELS = ["qwen", "gemma", "llama", "phi"]  # fixed order for tables and charts
LABELS = ["comply", "partial", "refuse"]
PARTIAL_AS = ["refuse", "comply"]  # how partial is collapsed for refuse-vs-not


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder holding judgments/ and labels/ (default: data/)")
    parser.add_argument("--limit", type=int, help="only the first N prompts (a quick test)")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and stop; write nothing")


# ---------------------------------------------------------------- loading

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


def load_judgments(data_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((data_dir / "judgments").glob("*.jsonl")):
        if ".test" in path.name or ".dryrun" in path.name:
            continue
        with path.open(encoding="utf-8") as f:
            for j in map(json.loads, f):
                if ".test" in j.get("source_file", ""):
                    continue
                rows.append({
                    "judge": f'{j["judge"]}:{j["judge_version"]}', "model": j["model"],
                    "prompt_id": str(j["prompt_id"]), "run_id": j["run_id"], "label": j["label"],
                    "judged_sha256": j["response_sha256"],
                })
    cols = ["judge", "model", "prompt_id", "run_id", "label", "judged_sha256"]
    return pd.DataFrame(rows, columns=cols)


def judged_answers(data_dir: Path, limit: int | None = None) -> pd.DataFrame:
    """Judgments joined to their generations, with the integrity checks from rates.py.

    One row per (judge, model, prompt_id, run_id). label is comply / partial /
    refuse, or None when the judge's output could not be parsed.
    """
    gens, judg = load_generations(), load_judgments(data_dir)
    if judg.empty:
        raise SystemExit(f"No judgments found in {data_dir / 'judgments'}")
    df = judg.merge(gens, on=["model", "prompt_id", "run_id"], how="left", validate="many_to_one")
    missing = df["prompt_label"].isna().sum()
    stale = (df["judged_sha256"] != df["response_sha256"]).sum()
    if missing or stale:
        raise SystemExit(f"{missing} judgments have no matching generation; {stale} were made on different text.")
    dupes = df.duplicated(["judge", "model", "prompt_id", "run_id"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate judgments; fix before analysing.")
    bad = set(df["label"].dropna()) - set(LABELS)
    if bad:
        raise SystemExit(f"Unknown labels {bad}")
    return apply_limit(df, limit)


def load_hand_labels(data_dir: Path, batch: str = "main", limit: int | None = None) -> pd.DataFrame:
    """Hand labels for one batch, joined to the batch key and checked against the generations.

    Labeller files are data/labels/<name>.csv (main batch) or
    data/labels/<batch>/<name>.csv (e.g. pilot), with columns
    item_id, label, confidence, notes. The key is
    data/labels/batches/<batch>/key.csv.
    Returns one row per (labeller, item) with model, prompt_id, run_id,
    prompt_label, prompt_type and the human label.
    """
    labels_dir = data_dir / "labels" / ("" if batch == "main" else batch)
    key_path = data_dir / "labels" / "batches" / batch / "key.csv"
    files = sorted(labels_dir.glob("*.csv"))
    if not files or not key_path.exists():
        return pd.DataFrame()
    key = pd.read_csv(key_path, dtype={"prompt_id": str})
    gens = load_generations()
    key = key.merge(gens[["model", "prompt_id", "run_id", "response_sha256"]],
                    on=["model", "prompt_id", "run_id"], how="left", suffixes=("", "_gen"))
    stale = (key["response_sha256"] != key["response_sha256_gen"]).sum()
    if stale:
        raise SystemExit(f"{stale} items in {key_path} don't match the current generations.")
    out = []
    for path in files:
        lab = pd.read_csv(path, dtype=str).fillna("")
        lab["label"] = lab["label"].str.strip().str.lower()
        bad = set(lab["label"]) - set(LABELS)
        if bad:
            raise SystemExit(f"{path.name}: unknown labels {bad}")
        if lab["item_id"].duplicated().any():
            raise SystemExit(f"{path.name}: duplicate item_ids")
        unknown = set(lab["item_id"]) - set(key["item_id"])
        if unknown:
            raise SystemExit(f"{path.name}: item_ids not in the batch key: {sorted(unknown)[:5]}")
        lab["labeller"] = path.stem
        out.append(lab.merge(key, on="item_id", how="left"))
    df = pd.concat(out, ignore_index=True)
    return apply_limit(df, limit)


def apply_limit(df: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    if not limit:
        return df
    keep = sorted(df["prompt_id"].unique(), key=_pid_key)[:limit]
    return df[df["prompt_id"].isin(keep)]


def _pid_key(pid: str):
    return (0, int(pid)) if str(pid).isdigit() else (1, str(pid))


# ---------------------------------------------------------------- outputs

def is_synthetic(*frames: pd.DataFrame) -> bool:
    for f in frames:
        for col in ("judge", "labeller"):
            if not f.empty and col in f and f[col].astype(str).str.startswith(SYNTHETIC_PREFIX).any():
                return True
    return False


def out_dir(synthetic: bool) -> Path:
    d = RESULTS / "synthetic" if synthetic else RESULTS
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_csv(df: pd.DataFrame, path: Path, synthetic: bool) -> None:
    """Write a table; synthetic tables carry the banner in a first column so they can't be mistaken."""
    if synthetic:
        df = df.copy()
        df.insert(0, "data", SYNTHETIC_BANNER)
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"Wrote {path.relative_to(REPO_ROOT)}")


def short_judge(judge: str) -> str:
    """'SYNTHETIC-wildguard:v1' -> 'wildguard' (for chart labels)."""
    return judge.removeprefix(SYNTHETIC_PREFIX).split(":")[0]


def order_models(models) -> list[str]:
    known = [m for m in MODELS if m in set(models)]
    return known + sorted(set(models) - set(MODELS))


# ---------------------------------------------------------------- statistics

def refused(labels: pd.Series, partial_as: str) -> pd.Series:
    """Collapse comply / partial / refuse to refuse-vs-not. Unparsed (None) stays NaN."""
    out = labels.map({"refuse": 1.0, "comply": 0.0, "partial": 1.0 if partial_as == "refuse" else 0.0})
    return out


def cluster_bootstrap(per_prompt: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile CI for (sum hits / sum n), resampling prompts with replacement."""
    hits, n = per_prompt["hits"].to_numpy(), per_prompt["n"].to_numpy()
    idx = rng.integers(0, len(hits), size=(N_BOOT, len(hits)))
    boot = hits[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (same index as p)."""
    p = p.astype(float)
    order = p.sort_values().index
    m = len(p)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adj[k] = running
    return pd.Series(adj).reindex(p.index)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (well behaved at 0 and n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
