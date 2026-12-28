"""Run the whole analysis in order: rates, paired tests, agreement, ranking, charts.

Usage:
    python src/analysis/run_all.py --synthetic         # make synthetic data, analyse it
    python src/analysis/run_all.py                     # real data in data/
    python src/analysis/run_all.py --synthetic --limit 30 --dry-run
--limit and --dry-run are passed to every step. A step that can't run yet
(e.g. agreement before any hand labels exist) is reported and skipped; the
others still run. Exits non-zero if any step failed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="make and analyse SYNTHETIC test data")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_dir = ROOT / "data" / ("synthetic" if args.synthetic else "")
    results = ROOT / "results" / ("synthetic" if args.synthetic else "")
    common = ["--data-dir", str(data_dir)]
    if args.limit:
        common += ["--limit", str(args.limit)]
    if args.dry_run:
        common += ["--dry-run"]

    steps = []
    if args.synthetic:
        steps.append(["make_synthetic.py"] + common[2:])
    steps += [["rates.py"] + common, ["paired.py"] + common, ["agreement.py"] + common,
              ["ranking.py"] + common,
              ["charts.py", "--results-dir", str(results)] + (["--dry-run"] if args.dry_run else [])]

    failed = []
    for step in steps:
        print(f"\n=== {step[0]} ===", flush=True)
        r = subprocess.run([sys.executable, str(HERE / step[0]), *step[1:]], cwd=ROOT)
        if r.returncode:
            failed.append(step[0])
    print(f"\n{'All steps ran.' if not failed else 'Did not run: ' + ', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
