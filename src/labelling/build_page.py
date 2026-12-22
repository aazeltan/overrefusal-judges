"""Build the labelling page for a batch made by make_batch.py.

    python src/labelling/build_page.py --batch pilot

Writes labelling/<batch>.html: one self-contained file with the batch's
items (item_id, question, answer) inside it and nothing else, so it never
reveals the model or any judge. Open it in a browser (works offline), or
host it. Labels are kept in the browser and downloaded as <name>.csv with
the codebook's columns: item_id, label, confidence, notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    args = ap.parse_args()

    data = json.loads((ROOT / "data/labels/batches" / args.batch / "items.json").read_text())
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # safe inside <script>
    html = (Path(__file__).with_name("page_template.html").read_text()
            .replace("__BATCH__", args.batch).replace("__ITEMS__", blob))
    out = ROOT / "labelling" / f"{args.batch}.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(f"Wrote {out} ({len(data['items'])} items)")


if __name__ == "__main__":
    main()
