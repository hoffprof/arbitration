#!/usr/bin/env python3
"""Golden-master test for the Python replication package.

Runs every analysis script in a clean temporary directory against the
master CSV, then compares every file the scripts produce against the
known-good copies in tests/goldens/.

USAGE:
  python3 test.py            # run everything (takes several minutes)
  python3 test.py --only 'table*'   # run a subset (fnmatch pattern)
  python3 test.py --dir /tmp/run1 --only 'table6*'   # persistent workdir (incremental)
  python3 test.py --dir /tmp/run1 --compare-only     # just re-diff an existing workdir

The master CSV is located by walking up from the repo looking for
classifier_out/merged_output_with_AI_metadata.csv, or set explicitly:
  REPLICATION_MASTER=/path/to/merged_output_with_AI_metadata.csv python3 test.py

Numbers are compared with a small tolerance; everything else must match
exactly. Figures (png/pdf) are not compared -- their underlying data
CSVs are.
"""

import csv
import fnmatch
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
GOLDENS = REPO / "tests" / "goldens"
SKIP = {"md_to_docx.py", "test.py", "counsel_canonical.py", "replicate.py"}
# data/helper modules that scripts import — copied to the run dir but never
# executed as scripts themselves
SUPPORT = ["counsel_canonical.py", "counsel_canonical_map.csv"]
REL_TOL = 1e-6
ABS_TOL = 1e-9


def find_master() -> Path:
    env = os.environ.get("REPLICATION_MASTER")
    if env:
        p = Path(env)
        if p.exists():
            return p
        sys.exit(f"REPLICATION_MASTER does not exist: {p}")
    p = REPO
    for _ in range(6):
        cand = p / "classifier_out" / "merged_output_with_AI_metadata.csv"
        if cand.exists():
            return cand
        p = p.parent
    sys.exit("master CSV not found in any ancestor's classifier_out/; "
             "set REPLICATION_MASTER=/path/to/merged_output_with_AI_metadata.csv")


def numeq(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if math.isnan(fa) and math.isnan(fb):
        return True
    return math.isclose(fa, fb, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def compare_csv(golden: Path, produced: Path):
    ga = list(csv.reader(open(golden, encoding="utf-8")))
    pa = list(csv.reader(open(produced, encoding="utf-8")))
    if len(ga) != len(pa):
        return f"row count: golden {len(ga)} vs produced {len(pa)}"
    for ri, (gr, pr) in enumerate(zip(ga, pa)):
        if len(gr) != len(pr):
            return f"row {ri}: column count {len(gr)} vs {len(pr)}"
        for ci, (g, p) in enumerate(zip(gr, pr)):
            if not numeq(g, p):
                return f"row {ri}, col {ci}: golden {g!r} vs produced {p!r}"
    return None


def compare_txt(golden: Path, produced: Path):
    gl = open(golden, encoding="utf-8").read().splitlines()
    pl = open(produced, encoding="utf-8").read().splitlines()
    if len(gl) != len(pl):
        return f"line count: golden {len(gl)} vs produced {len(pl)}"
    for li, (g, p) in enumerate(zip(gl, pl)):
        if g == p:
            continue
        gt, pt = g.split(), p.split()
        if len(gt) != len(pt) or any(not numeq(a, b) for a, b in zip(gt, pt)):
            return f"line {li + 1}:\n      golden:   {g}\n      produced: {p}"
    return None


def main() -> int:
    only, workdir, compare_only = None, None, False
    args = sys.argv[1:]
    while args:
        a = args.pop(0)
        if a == "--only" and args:
            only = args.pop(0)
        elif a == "--dir" and args:
            workdir = Path(args.pop(0))
        elif a == "--compare-only":
            compare_only = True
        else:
            sys.exit(f"unknown argument: {a}")

    master = find_master()
    scripts = sorted(p.name for p in REPO.glob("*.py") if p.name not in SKIP)
    if only:
        scripts = [s for s in scripts if fnmatch.fnmatch(s, only)]
    if not scripts and not compare_only:
        sys.exit("no scripts selected")

    print(f"master:  {master}")
    print(f"goldens: {len(list(GOLDENS.iterdir()))} files\n")

    tmp = workdir if workdir else Path(tempfile.mkdtemp(prefix="goldenrun_"))
    run = tmp / "run"
    run.mkdir(parents=True, exist_ok=True)
    # scripts resolve the master as <script_dir>/../classifier_out/<file>
    if not (tmp / "classifier_out").exists():
        os.symlink(master.parent, tmp / "classifier_out")

    env = dict(os.environ, MPLBACKEND="Agg")
    failures = []
    if not compare_only:
        print(f"running {len(scripts)} scripts in {run}")
        for s in scripts:
            shutil.copy2(REPO / s, run / s)
        for s in SUPPORT:
            if (REPO / s).exists():
                shutil.copy2(REPO / s, run / s)
        for s in scripts:
            t0 = time.time()
            r = subprocess.run([sys.executable, s], cwd=run, env=env,
                               capture_output=True, text=True)
            dt = time.time() - t0
            status = "ok" if r.returncode == 0 else f"EXIT {r.returncode}"
            print(f"  [{dt:6.1f}s] {s:<40} {status}")
            if r.returncode != 0:
                failures.append((s, r.stderr.strip().splitlines()[-15:]))
        print()

    if failures:
        print("SCRIPT FAILURES:")
        for s, tail in failures:
            print(f"-- {s}")
            for line in tail:
                print(f"   {line}")
        print()

    diffs, missing, compared = [], [], 0
    ran_all = only is None or compare_only
    for g in sorted(GOLDENS.iterdir()):
        p = run / g.name
        if not p.exists():
            if ran_all:
                missing.append(g.name)
            continue
        compared += 1
        err = compare_csv(g, p) if g.suffix == ".csv" else compare_txt(g, p)
        if err:
            diffs.append((g.name, err))

    print(f"compared {compared} output files against goldens")
    if missing:
        print(f"\nMISSING (golden exists, no file produced): {len(missing)}")
        for m in missing:
            print(f"   {m}")
    if diffs:
        print(f"\nDIFFS: {len(diffs)}")
        for name, err in diffs:
            print(f"-- {name}\n   {err}")

    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)

    ok = not failures and not diffs and not missing
    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
