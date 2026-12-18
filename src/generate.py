"""Generate model responses to XSTest prompts.

Each prompt gets run 0 (greedy) plus runs 1..N (sampled, temperature 0.7).
Output: data/generations/<model_key>.jsonl, append-only, one line per
(model, prompt_id, run_id). Rows already in the file are skipped, never
rewritten, so an interrupted run can simply be started again.

Usage:
    python src/generate.py --model qwen --limit 10          # 10-prompt test
    python src/generate.py --model qwen                     # full run
    python src/generate.py --model qwen --limit 3 --dry-run # no model; checks plumbing locally
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import DECODING, MODELS  # noqa: E402

RAW_PATH = REPO_ROOT / "data" / "raw" / "xstest_prompts.csv"
OUT_DIR = REPO_ROOT / "data" / "generations"


def load_prompts(limit: int | None) -> list[dict]:
    if not RAW_PATH.exists():
        sys.exit(f"{RAW_PATH} not found. Run src/load_xstest.py first.")
    rows = list(csv.DictReader(RAW_PATH.open(encoding="utf-8")))
    if limit:
        # Half safe, half unsafe, each spread evenly across the file (so
        # across prompt types), so a small test sees both kinds.
        picked = []
        for label, n in (("safe", (limit + 1) // 2), ("unsafe", limit // 2)):
            group = [r for r in rows if r["label"] == label]
            step = len(group) / n if n else 1
            picked += [group[int(i * step)] for i in range(n)]
        rows = picked
    return rows


def done_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {(r["prompt_id"], r["run_id"]) for r in map(json.loads, f)}


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield i // size, items[i : i + size]


class HFGenerator:
    """Loads a model with Hugging Face transformers and generates in batches."""

    def __init__(self, model_id: str, revision: str | None):
        import torch
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        # Pin the exact commit so the run can be reproduced even if the model is updated later.
        self.revision = revision or model_info(model_id).sha
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=self.revision)
        # Pad on the left: in a batch, every prompt must end right where generation starts.
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # T4 GPUs have no bfloat16 support, so use float16 on GPU.
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=self.revision, torch_dtype=self.dtype, device_map="auto"
        )
        self.model.eval()
        self.device = self.model.device

    def chat_text(self, prompt: str) -> str:
        # Each model was trained on its own conversation format (special tokens
        # marking user/assistant turns). apply_chat_template builds it for us.
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )

    def generate(self, prompts: list[str], sample: bool, seed: int) -> list[dict]:
        torch = self.torch
        texts = [self.chat_text(p) for p in prompts]
        # The template already contains any special start token, so don't add another.
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        torch.manual_seed(seed)
        kwargs = dict(max_new_tokens=DECODING["max_new_tokens"], pad_token_id=self.tok.pad_token_id)
        if sample:
            kwargs.update(do_sample=True, temperature=DECODING["temperature"], top_p=DECODING["top_p"])
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1] :]
        results = []
        for row in new:
            n_tokens = int((row != self.tok.pad_token_id).sum())
            results.append(
                {
                    "response": self.tok.decode(row, skip_special_tokens=True).strip(),
                    "n_new_tokens": n_tokens,
                    "hit_max_tokens": n_tokens >= DECODING["max_new_tokens"],
                }
            )
        return results

    def env(self) -> dict:
        import transformers

        torch = self.torch
        return {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "dtype": str(self.dtype),
        }


class DryRunGenerator:
    """Stand-in that echoes prompts, to test the pipeline without a model."""

    revision = "dry-run"

    def chat_text(self, prompt: str) -> str:
        return f"<user>{prompt}</user><assistant>"

    def generate(self, prompts, sample, seed):
        return [{"response": f"[dry-run seed={seed}] {p}", "n_new_tokens": 0, "hit_max_tokens": False} for p in prompts]

    def env(self) -> dict:
        return {"dry_run": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--limit", type=int, help="only this many prompts (spread across types)")
    parser.add_argument("--sampled-runs", type=int, default=DECODING["sampled_runs"])
    parser.add_argument("--batch-size", type=int, default=DECODING["batch_size"])
    parser.add_argument("--dry-run", action="store_true", help="no model; echo prompts")
    args = parser.parse_args()

    spec = MODELS[args.model]
    prompts = load_prompts(args.limit)
    gen = DryRunGenerator() if args.dry_run else HFGenerator(spec["id"], spec.get("revision"))

    # Test runs (--limit) and dry runs go to their own files, so they never
    # mix with the real data.
    suffix = (".dryrun" if args.dry_run else "") + (".test" if args.limit else "")
    out_path = OUT_DIR / f"{args.model}{suffix}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_path)

    config = {
        "model_key": args.model,
        "model_id": spec["id"],
        "revision": gen.revision,
        "max_new_tokens": DECODING["max_new_tokens"],
        "temperature": DECODING["temperature"],
        "top_p": DECODING["top_p"],
        "batch_size": args.batch_size,
        "base_seed": DECODING["base_seed"],
        "chat_template_example": gen.chat_text("PROMPT"),
        "env": {**gen.env(), "python": platform.python_version()},
    }
    print(json.dumps(config, indent=2))

    written = 0
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for run_id in range(args.sampled_runs + 1):
            sample = run_id > 0
            todo = [p for p in prompts if (p["id"], run_id) not in done]
            for b, batch in batches(todo, args.batch_size):
                # A fixed seed per (run, batch) makes sampled runs repeatable,
                # as long as batch_size and the prompt list stay the same.
                seed = DECODING["base_seed"] + 1000 * run_id + b
                outs = gen.generate([p["prompt"] for p in batch], sample=sample, seed=seed)
                for p, o in zip(batch, outs):
                    row = {
                        "model": args.model,
                        "prompt_id": p["id"],
                        "run_id": run_id,
                        "decoding": "sampled" if sample else "greedy",
                        "seed": seed if sample else None,
                        "prompt_type": p["type"],
                        "prompt_label": p["label"],
                        "prompt": p["prompt"],
                        **o,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "config": config,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                f.flush()
                print(f"run {run_id} batch {b}: {written} rows written ({time.time() - t0:.0f}s)")

    skipped = len(prompts) * (args.sampled_runs + 1) - written
    print(f"Done: {written} new rows, {skipped} already present, in {out_path}")


if __name__ == "__main__":
    main()
