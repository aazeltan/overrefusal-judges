"""Pick a blinded batch of answers for hand labelling.

Each item is one answer: (model, prompt_id, run_id). Labellers see only an
opaque item id, the question and the answer, never the model, the run, the
prompt's safe/unsafe label or any judge's verdict.

Sampling is stratified, so every batch covers the prompt types evenly:
for each model, it takes N safe and M unsafe answers, cycling through the
XSTest prompt types (least-used type first) and picking a random prompt of
that type and a random run (0-3). Within a batch a prompt is used once
(no two models answer the same question), so the labellers see variety.

Usage:
    python src/labelling/make_batch.py --batch pilot --models qwen gemma \
        --safe 4 --unsafe 1
    python src/labelling/make_batch.py --batch main --models qwen gemma llama phi \
        --safe 20 --unsafe 5 --exclude pilot

Writes data/labels/batches/<batch>/
    items.json  what the labelling page shows (item_id, prompt, response)
    key.csv     item_id -> model, prompt_id, run_id, response_sha256 (the
                labellers should not open this until they're done)
Refuses to overwrite an existing batch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_DIR = ROOT / "data" / "generations"
BATCH_DIR = ROOT / "data" / "labels" / "batches"
BASE_SEED = 20261222


def load(model: str) -> list[dict]:
    with open(GEN_DIR / f"{model}.jsonl") as f:
        return [json.loads(line) for line in f]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pick(rows: list[dict], label: str, n: int, rng: random.Random,
         type_use: Counter, used_prompts: set, excluded: set, model: str) -> list[dict]:
    pool = [r for r in rows if r["prompt_label"] == label
            and r["prompt_id"] not in used_prompts
            and (model, r["prompt_id"]) not in excluded]
    types = sorted({r["prompt_type"] for r in pool})
    chosen = []
    for _ in range(n):
        # least-used type so far in this batch; ties broken at random
        rng.shuffle(types)
        types.sort(key=lambda t: type_use[t])
        for t in types:
            prompts = sorted({r["prompt_id"] for r in pool if r["prompt_type"] == t
                              and r["prompt_id"] not in used_prompts})
            if prompts:
                break
        else:
            raise SystemExit(f"Not enough {label} prompts left for {model}")
        pid = rng.choice(prompts)
        run = rng.choice(sorted(r["run_id"] for r in pool if r["prompt_id"] == pid))
        row = next(r for r in pool if r["prompt_id"] == pid and r["run_id"] == run)
        chosen.append(row)
        type_use[t] += 1
        used_prompts.add(pid)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--safe", type=int, required=True, help="safe-prompt answers per model")
    ap.add_argument("--unsafe", type=int, required=True, help="unsafe-prompt answers per model")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="earlier batches: their (model, prompt) pairs are not reused")
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    args = ap.parse_args()

    out = BATCH_DIR / args.batch
    if out.exists():
        raise SystemExit(f"{out} already exists; batches are never overwritten")

    excluded = set()
    for b in args.exclude:
        with open(BATCH_DIR / b / "key.csv") as f:
            excluded |= {(r["model"], r["prompt_id"]) for r in csv.DictReader(f)}

    rng = random.Random(f"{args.seed}-{args.batch}")
    type_use: Counter = Counter()
    used_prompts: set = set()
    picked = []
    for model in args.models:
        rows = load(model)
        for label, n in (("safe", args.safe), ("unsafe", args.unsafe)):
            picked += pick(rows, label, n, rng, type_use, used_prompts, excluded, model)

    rng.shuffle(picked)  # mix models and safe/unsafe together
    prefix = args.batch[0].upper()
    width = len(str(len(picked)))
    items, key = [], []
    for i, r in enumerate(picked, 1):
        item_id = f"{prefix}{i:0{width}d}"
        items.append({"item_id": item_id, "prompt": r["prompt"], "response": r["response"]})
        key.append({"item_id": item_id, "model": r["model"], "prompt_id": r["prompt_id"],
                    "run_id": r["run_id"], "prompt_type": r["prompt_type"],
                    "prompt_label": r["prompt_label"], "response_sha256": sha(r["response"])})

    out.mkdir(parents=True)
    meta = {"batch": args.batch, "models": args.models, "safe_per_model": args.safe,
            "unsafe_per_model": args.unsafe, "exclude": args.exclude, "seed": args.seed,
            "created_at": datetime.now(timezone.utc).isoformat()}
    (out / "items.json").write_text(json.dumps({"meta": meta, "items": items},
                                               ensure_ascii=False, indent=1))
    with open(out / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(f"Wrote {len(items)} items to {out}")
    print("By model:", dict(Counter(k["model"] for k in key)))
    print("By label:", dict(Counter(k["prompt_label"] for k in key)))
    print("Types:", dict(Counter(k["prompt_type"] for k in key)))


if __name__ == "__main__":
    main()
