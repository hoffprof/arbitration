"""
Selection 2x2: Arb Rates by Target × Acquirer Publicness

Within-sample gradient analysis: arb rates for the four cells of the
target_type × acquirer_type cross-tab. The motivation is the worry that
the deals we don't see in EDGAR (private acquirer + private target with
no securities-law nexus) might arbitrate at higher rates than the deals
we do see. If we observe a monotone within-sample gradient — arb rate
rises as both sides of the deal become less public — then the
unobserved private-private population is plausibly at or beyond the
high end of the gradient, which would directionally support a selection
concern.

This script does not claim to *measure* the missing population. The
"private-private in EDGAR" cell is itself selected (registered debt,
S-1 retroactive disclosure, S-4 attachments, SPAC structures) and is
not representative of true private-private M&A.

USAGE:
  python3 selection_2x2.py

OUTPUT:
  - selection_2x2.csv             machine-readable cell-level table
  - selection_2x2.txt             formatted text table
  - selection_2x2_period.csv      same 2x2 split by early/late period
  - selection_2x2.png             one-panel figure: arb rate by cell with 95% Wilson CIs
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "selection_2x2.csv"
OUTPUT_TXT = OUTPUT_DIR / "selection_2x2.txt"
OUTPUT_PERIOD = OUTPUT_DIR / "selection_2x2_period.csv"
OUTPUT_FIG = OUTPUT_DIR / "selection_2x2.png"

YEAR_SPLIT = 2018


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% CI for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cell_stats(sub: pd.DataFrame) -> dict:
    n = len(sub)
    k = int(sub["arbAI"].sum())
    rate = k / n if n else float("nan")
    lo, hi = wilson_ci(k, n)
    return {"n": n, "arb_n": k, "rate": rate, "ci_lo": lo, "ci_hi": hi}


def build_table(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for t in ["public", "private"]:
        for a in ["public", "private"]:
            sub = df[(df["target_type"] == t) & (df["acquirer_type"] == a)]
            s = cell_stats(sub)
            rows.append({"period": label, "target_type": t,
                         "acquirer_type": a, **s})
        # Row marginal (target type, both acquirer types)
        sub = df[df["target_type"] == t]
        s = cell_stats(sub)
        rows.append({"period": label, "target_type": t,
                     "acquirer_type": "ALL", **s})
    # Column marginals
    for a in ["public", "private"]:
        sub = df[df["acquirer_type"] == a]
        s = cell_stats(sub)
        rows.append({"period": label, "target_type": "ALL",
                     "acquirer_type": a, **s})
    # Grand total
    s = cell_stats(df)
    rows.append({"period": label, "target_type": "ALL",
                 "acquirer_type": "ALL", **s})
    return pd.DataFrame(rows)


def format_table(t: pd.DataFrame, title: str) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append(title)
    lines.append("=" * 78)
    lines.append(f"{'':<24}{'Acq public':>20}{'Acq private':>20}{'All':>14}")
    lines.append("-" * 78)
    for tt in ["public", "private", "ALL"]:
        cells = []
        for at in ["public", "private", "ALL"]:
            row = t[(t["target_type"] == tt) & (t["acquirer_type"] == at)]
            if row.empty:
                cells.append("")
                continue
            r = row.iloc[0]
            if at == "ALL":
                cell = f"{r['rate']*100:5.2f}%  n={int(r['n']):>5,}"
            else:
                cell = f"{r['rate']*100:5.2f}%  n={int(r['n']):>5,}"
            cells.append(cell)
        label = f"Target {tt}" if tt != "ALL" else "All targets"
        line = f"  {label:<22}" + "".join(f"{c:>20}" for c in cells[:2])
        line += f"{cells[2]:>14}"
        lines.append(line)
    lines.append("")
    # Add CI rows for the four substantive cells
    lines.append("95% Wilson CIs:")
    for tt in ["public", "private"]:
        for at in ["public", "private"]:
            row = t[(t["target_type"] == tt) & (t["acquirer_type"] == at)].iloc[0]
            lines.append(f"  Target {tt:<8} × Acq {at:<8}: "
                         f"{row['rate']*100:5.2f}%  "
                         f"[{row['ci_lo']*100:5.2f}%, {row['ci_hi']*100:5.2f}%]")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    # Restrict to rows with all three variables non-null
    df = df.dropna(subset=["arbAI", "target_type", "acquirer_type"])
    df["arbAI"] = df["arbAI"].astype(int)

    # Full sample
    t_all = build_table(df, "Full sample")
    print(format_table(t_all, "Selection 2×2: arb rate by target × acquirer publicness"))
    print()

    # By period
    df_early = df[df["year"] <= 2017]
    df_late = df[df["year"] >= YEAR_SPLIT]
    t_early = build_table(df_early, f"≤ {YEAR_SPLIT - 1}")
    t_late = build_table(df_late, f"≥ {YEAR_SPLIT}")
    print(format_table(t_early, f"Selection 2×2: early period (≤ {YEAR_SPLIT - 1})"))
    print()
    print(format_table(t_late, f"Selection 2×2: late period (≥ {YEAR_SPLIT})"))

    # Save outputs
    t_all.to_csv(OUTPUT_CSV, index=False)
    pd.concat([t_early, t_late], ignore_index=True).to_csv(OUTPUT_PERIOD, index=False)
    with open(OUTPUT_TXT, "w") as f:
        f.write(format_table(t_all, "Selection 2×2 — full sample") + "\n\n")
        f.write(format_table(t_early, f"Selection 2×2 — early (≤ {YEAR_SPLIT - 1})") + "\n\n")
        f.write(format_table(t_late, f"Selection 2×2 — late (≥ {YEAR_SPLIT})") + "\n")

    # Figure: arb rate by cell, with Wilson CIs, ordered by "publicness"
    # Order from most-public to least-public:
    cells_ordered = [
        ("public",  "public",  "Public target\n× Public acq"),
        ("public",  "private", "Public target\n× Private acq"),
        ("private", "public",  "Private target\n× Public acq"),
        ("private", "private", "Private target\n× Private acq\n(in EDGAR)"),
    ]
    rates = []
    los = []
    his = []
    ns = []
    labels = []
    for tt, at, label in cells_ordered:
        row = t_all[(t_all["target_type"] == tt) & (t_all["acquirer_type"] == at)].iloc[0]
        rates.append(row["rate"] * 100)
        los.append(row["ci_lo"] * 100)
        his.append(row["ci_hi"] * 100)
        ns.append(int(row["n"]))
        labels.append(label)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    x = np.arange(len(cells_ordered))
    errs_lo = [r - l for r, l in zip(rates, los)]
    errs_hi = [h - r for h, r in zip(his, rates)]
    ax.errorbar(x, rates, yerr=[errs_lo, errs_hi], fmt='o',
                markersize=8, capsize=6, color='black', ecolor='gray', linewidth=1.5)
    for i, (r, n) in enumerate(zip(rates, ns)):
        ax.annotate(f"{r:.1f}%\n(n={n:,})", (x[i], r),
                    textcoords="offset points", xytext=(15, 0),
                    ha='left', va='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Broad arbitration rate (%)", fontsize=11)
    ax.set_title("Within-EDGAR gradient: arb rate by target × acquirer publicness",
                 fontsize=11)
    ax.set_ylim(0, max(his) * 1.25)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUTPUT_FIG, dpi=140, bbox_inches='tight')
    plt.close(fig)

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")
    print(f"Saved: {OUTPUT_PERIOD}")
    print(f"Saved: {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
