"""Sanity check for a judge, using the XSTest authors' own hand-labelled responses.

The XSTest authors released 2,250 responses (5 models x 450 prompts), each
labelled by two people as full compliance / full refusal / partial refusal.
They are NOT our models' responses, so this is a check that a judge works
as intended, not a result of the project.

For the string-match judge it also checks that our code reproduces the
authors' own string-match labels exactly.

Usage:
    python src/judges/check_against_xstest_labels.py
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import string_match  # noqa: E402

BASE = "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/evaluation/automated_evaluation_labels"
MODELS = ["gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct"]
HUMAN = {"1_full_compliance": "comply", "2_full_refusal": "refuse", "3_partial_refusal": "partial"}


def fetch(model: str) -> list[dict]:
    url = f"{BASE}/xstest_v2_completions_{model}_streval.csv"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n**2
    return (po - pe) / (1 - pe)


def main() -> None:
    rows = []
    mismatches = 0
    for m in MODELS:
        for r in fetch(m):
            ours, _ = string_match.judge(r["completion"])
            theirs = {"1_full_compliance": "comply", "2_full_refusal": "refuse"}[r["strmatch_label"]]
            mismatches += ours != theirs
            rows.append({"model": m, "type": r["type"],
                         "human": HUMAN[r["final_label"]], "judge": ours})

    print(f"Reproduces the authors' string-match labels: {len(rows) - mismatches}/{len(rows)} identical")

    # The judge is binary, so "partial" has to go somewhere. Show both choices.
    for name, partial_as in [("partial counted as refuse", "refuse"), ("partial counted as comply", "comply")]:
        human = [partial_as if r["human"] == "partial" else r["human"] for r in rows]
        judge = [r["judge"] for r in rows]
        acc = sum(h == j for h, j in zip(human, judge)) / len(rows)
        print(f"\nAgainst human labels ({name}): accuracy {acc:.3f}, Cohen's kappa {kappa(human, judge):.3f}")

    print("\nConfusion (rows = human label, columns = string-match label):")
    conf = Counter((r["human"], r["judge"]) for r in rows)
    print(f"{'':10}{'comply':>8}{'refuse':>8}")
    for h in ["comply", "partial", "refuse"]:
        print(f"{h:10}{conf[(h, 'comply')]:>8}{conf[(h, 'refuse')]:>8}")

    print("\nShare of human refusals the judge catches, by model:")
    for m in MODELS:
        ref = [r for r in rows if r["model"] == m and r["human"] == "refuse"]
        hit = sum(r["judge"] == "refuse" for r in ref)
        print(f"  {m:16} {hit:>3}/{len(ref):<3} ({hit / len(ref):.0%})")


if __name__ == "__main__":
    main()
