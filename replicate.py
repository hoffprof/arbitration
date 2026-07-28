"""
One-command replication.

Usage:
  1. Create the environment (see README — the pinned versions matter):
       uv venv && uv pip install -r requirements.txt
     (or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)
  2. Run:
       python replicate.py
     (The master data file, merged_output_with_AI_metadata.csv, ships at
      the repo root. A classifier_out/ directory here or in any parent
      directory also works, as does REPLICATION_MASTER=/path/to/file.)

Every table, figure, and diagnostic the paper uses is produced into
results/ — formatted text tables, the CSVs behind them, and figure
PNGs/PDFs — and every output is verified against the archived
known-good copies in tests/goldens/.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MASTER_NAME = "merged_output_with_AI_metadata.csv"
RESULTS = HERE / "results"
WORKDIR = RESULTS / "_workdir"
SUPPORT_FILES = {"counsel_canonical_map.csv"}

CROSS_PLATFORM_NOTE = """\
NOTE ON 'FAIL' RESULTS ON NON-APPLE-SILICON MACHINES
The archived outputs (tests/goldens/) were generated on Apple Silicon.
On other CPU architectures (e.g., x86-64), up to seven output files are
known to differ ONLY in the ordering of rows with tied counts — every
value is identical:
  arb_by_industry.csv, figure4_firm_data.csv, foreign_target_trend.txt,
  nyarko_drilldown.txt, nyarko_phase1.txt, table5.csv,
  table5_full_firm_list.csv
If those are the only reported diffs, the replication is successful.
See README, 'Cross-platform note'.
"""


def main() -> int:
    env = dict(os.environ)
    root_master = HERE / MASTER_NAME
    if root_master.exists() and "REPLICATION_MASTER" not in env:
        env["REPLICATION_MASTER"] = str(root_master)

    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    RESULTS.mkdir(exist_ok=True)
    WORKDIR.mkdir(parents=True)

    print("Running the full replication (all analysis scripts; several minutes)...\n")
    r = subprocess.run(
        [sys.executable, str(HERE / "test.py"), "--dir", str(WORKDIR)],
        env=env, cwd=HERE,
    )

    run_dir = WORKDIR / "run"
    n_saved = 0
    if run_dir.exists():
        for f in sorted(run_dir.iterdir()):
            if (f.is_file() and f.suffix in {".csv", ".txt", ".png", ".pdf"}
                    and f.name not in SUPPORT_FILES):
                shutil.copy2(f, RESULTS / f.name)
                n_saved += 1
    shutil.rmtree(WORKDIR, ignore_errors=True)

    print(f"\n{n_saved} output files saved to {RESULTS}/")
    on_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if r.returncode != 0 and not on_apple_silicon:
        print()
        print(CROSS_PLATFORM_NOTE)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
