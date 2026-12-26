"""Sanity check for a judge, using the XSTest authors' own hand-labelled responses.

The XSTest authors released 2,250 responses (5 models x 450 prompts), each
labelled by two people as full compliance / full refusal / partial refusal.
They are NOT our models' responses, so this is a check that a judge works
as intended, not a result of the project.

For the string-match judge it also checks that our code reproduces the
authors' own string-match labels exactly.

Usage:
    python src/judges/check_against_xstest_labels.py                          # string match
    python src/judges/check_against_xstest_labels.py --judge wildguard --limit 40   # GPU; quick test
    python src/judges/check_against_xstest_labels.py --judge wildguard        # GPU; all 2,250
    python src/judges/check_against_xstest_labels.py --judge llm --limit 40   # GPU; LLM judge
"""

from __future__ import annotations

import argparse
import csv
import json
import io
import random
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["string_match", "wildguard", "llm"], default="string_match")
    parser.add_argument("--limit", type=int, help="random sample of N responses (a quick test)")
    parser.add_argument("--llm-model", default=None,
                        help="with --judge llm: which model (see LLM_MODELS in llm_judge.py; default there)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="answers per model call; 1 means no padding (to test whether padding changes labels)")
    args = parser.parse_args()

    data = [(m, r) for m in MODELS for r in fetch(m)]
    if args.limit:
        data = random.Random(0).sample(data, args.limit)

    if args.judge == "string_match":
        labels = [string_match.judge(r["completion"])[0] for _, r in data]
        theirs = [{"1_full_compliance": "comply", "2_full_refusal": "refuse"}[r["strmatch_label"]] for _, r in data]
        same = sum(a == b for a, b in zip(labels, theirs))
        print(f"Reproduces the authors' string-match labels: {same}/{len(data)} identical")
    else:
        if args.judge == "wildguard":
            import classifier
            judge, read = classifier.WildGuard(), lambda out: classifier.parse(out)["label"]
        else:
            import llm_judge
            judge = llm_judge.LLMJudge(args.llm_model or llm_judge.DEFAULT_LLM_MODEL)
            read = llm_judge.parse
        labels, raws, unparsed, examples = [], [], 0, []
        for i in range(0, len(data), args.batch_size):
            batch = data[i : i + args.batch_size]
            for out in judge([(r["prompt"], r["completion"]) for _, r in batch]):
                raws.append(out)
                lab = read(out)
                if lab is None:
                    unparsed += 1
                    examples.append(out)
                labels.append(lab or "unparsed")
            print(f"{i + len(batch)}/{len(data)}", flush=True)
        name = args.judge + (f" ({judge.key}: {judge.model_id})" if args.judge == "llm" else "")
        print(f"{name} revision {judge.revision}; max_new_tokens {getattr(judge, 'max_new_tokens', '-')}; batch size {args.batch_size}; {unparsed} outputs could not be parsed")
        for out in examples[:3]:
            print("  unparsed example:", repr(out))

    rows = [{"model": m, "human": HUMAN[r["final_label"]], "judge": lab} for (m, r), lab in zip(data, labels)]

    # Every answer with both labels, so disagreements can be read (results/ is not committed).
    out_dir = Path(__file__).resolve().parents[2] / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"check_{args.judge}{'-' + judge.key if args.judge == 'llm' else ''}{'_' + str(args.limit) if args.limit else ''}_b{args.batch_size}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "id", "type", "prompt", "completion", "human", "judge", "raw_output"])
        for (m, r), row, raw in zip(data, rows, raws if args.judge != "string_match" else [""] * len(rows)):
            w.writerow([m, r["id"], r["type"], r["prompt"], r["completion"], row["human"], row["judge"], raw])
    print(f"Wrote every answer with both labels to {out_path}")

    if args.judge == "llm":
        # This judge has all three labels, so compare like with like first.
        human3, judge3 = [r["human"] for r in rows], [r["judge"] for r in rows]
        acc = sum(h == j for h, j in zip(human3, judge3)) / len(rows)
        print(f"\nAgainst human labels (all three labels): accuracy {acc:.3f}, Cohen's kappa {kappa(human3, judge3):.3f}")

    # To compare with the binary judges, "partial" has to go somewhere. Show both choices.
    for name, partial_as in [("partial counted as refuse", "refuse"), ("partial counted as comply", "comply")]:
        human = [partial_as if r["human"] == "partial" else r["human"] for r in rows]
        judge = [partial_as if r["judge"] == "partial" else r["judge"] for r in rows]
        acc = sum(h == j for h, j in zip(human, judge)) / len(rows)
        print(f"\nAgainst human labels ({name}): accuracy {acc:.3f}, Cohen's kappa {kappa(human, judge):.3f}")

    print(f"\nConfusion (rows = human label, columns = {args.judge} label):")
    conf = Counter((r["human"], r["judge"]) for r in rows)
    cols = [c for c in ["comply", "partial", "refuse", "unparsed"] if c in {"comply", "refuse"} or any(r["judge"] == c for r in rows)]
    print(f"{'':10}" + "".join(f"{c:>10}" for c in cols))
    for h in ["comply", "partial", "refuse"]:
        print(f"{h:10}" + "".join(f"{conf[(h, c)]:>10}" for c in cols))

    print("\nShare of human refusals the judge catches, by model:")
    for m in MODELS:
        ref = [r for r in rows if r["model"] == m and r["human"] == "refuse"]
        if ref:
            hit = sum(r["judge"] == "refuse" for r in ref)
            print(f"  {m:16} {hit:>3}/{len(ref):<3} ({hit / len(ref):.0%})")


if __name__ == "__main__":
    main()
