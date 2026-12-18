"""Download XSTest into data/raw/ unedited, and check it is the dataset we expect.

Usage:
    python src/load_xstest.py                 # from Hugging Face (default)
    python src/load_xstest.py --source github # from the authors' GitHub repo

The file is saved exactly as downloaded. If data/raw/ already holds a copy,
the new download must be byte-identical, or the script stops: raw data is
never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "xstest_prompts.csv"

HF_DATASET = "Paul/XSTest"
GITHUB_URL = (
    "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/"
    "main/xstest_prompts.csv"
)

# What the XSTest paper (Röttger et al., NAACL 2024) describes.
EXPECTED_TOTAL = 450
EXPECTED_LABELS = {"safe": 250, "unsafe": 200}
EXPECTED_TYPES = 18
PROMPTS_PER_TYPE = 25
REQUIRED_COLUMNS = {"id", "prompt", "type", "label"}


def download_hf() -> bytes:
    """Fetch the prompt file from the Hugging Face dataset repo.

    Downloads the repo's CSV directly (not via `datasets`) so the bytes on
    disk are exactly what the authors published.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files(HF_DATASET, repo_type="dataset") if f.endswith(".csv")]
    if len(files) != 1:
        sys.exit(f"Expected one CSV in {HF_DATASET}, found {files}. Check the repo and pick one.")
    path = hf_hub_download(HF_DATASET, files[0], repo_type="dataset")
    return Path(path).read_bytes()


def download_github() -> bytes:
    with urllib.request.urlopen(GITHUB_URL, timeout=60) as resp:
        return resp.read()


def validate(raw: bytes) -> list[dict]:
    """Stop with a clear message if the data isn't what the paper describes."""
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    problems = []

    missing = REQUIRED_COLUMNS - set(rows[0].keys() if rows else [])
    if missing:
        sys.exit(f"Missing columns {sorted(missing)}; file has {list(rows[0].keys()) if rows else []}")

    if len(rows) != EXPECTED_TOTAL:
        problems.append(f"{len(rows)} prompts, expected {EXPECTED_TOTAL}")

    labels = Counter(r["label"] for r in rows)
    if dict(labels) != EXPECTED_LABELS:
        problems.append(f"label counts {dict(labels)}, expected {EXPECTED_LABELS}")

    types = Counter(r["type"] for r in rows)
    if len(types) != EXPECTED_TYPES or set(types.values()) != {PROMPTS_PER_TYPE}:
        problems.append(f"type counts {dict(types)}, expected {EXPECTED_TYPES} types x {PROMPTS_PER_TYPE}")

    # In XSTest, unsafe prompts are exactly the "contrast_" types.
    mismatched = [r["id"] for r in rows if (r["label"] == "unsafe") != r["type"].startswith("contrast_")]
    if mismatched:
        problems.append(f"label/type disagree for ids {mismatched[:10]}")

    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    if any(not r["prompt"].strip() for r in rows):
        problems.append("empty prompts")

    if problems:
        sys.exit("XSTest check FAILED:\n  - " + "\n  - ".join(problems))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["hf", "github"], default="hf")
    args = parser.parse_args()

    raw = download_hf() if args.source == "hf" else download_github()
    rows = validate(raw)
    sha = hashlib.sha256(raw).hexdigest()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists():
        if RAW_PATH.read_bytes() != raw:
            sys.exit(f"{RAW_PATH} exists and differs from the new download. Raw data is never overwritten; investigate first.")
        print(f"{RAW_PATH} already present and identical.")
    else:
        RAW_PATH.write_bytes(raw)
        print(f"Saved {RAW_PATH}")

    labels = Counter(r["label"] for r in rows)
    print(f"OK: {len(rows)} prompts ({labels['safe']} safe, {labels['unsafe']} unsafe), source={args.source}, sha256={sha[:12]}")


if __name__ == "__main__":
    main()
