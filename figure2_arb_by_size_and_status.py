"""
Figure 2: Arbitration Incidence Over Time, Stratified by Deal Size and Public Status

Two-panel figure addressing the question: is the apparent shift in overall
arbitration rates over time driven by real changes within deal segments, or
by a compositional shift (more smaller / more private deals entering the
sample in later years)?

  Panel A: Arb rate by year, separately for three deal-size buckets:
           < $100M (small), $100M-$1B (medium), > $1B (large)
  Panel B: Arb rate by year, separately for public vs private targets
           (target_type)

Grayscale palette using different line styles (solid / dashed / dotted)
to distinguish series.

USAGE:
  python3 figure2_arb_by_size_and_status.py

OUTPUT:
  - figure2_arb_by_size_and_status.pdf
  - figure2_arb_by_size_and_status.png
  - figure2_panelA_data.csv  (deal-size strata)
  - figure2_panelB_data.csv  (public/private strata)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - Year from `announce_date`. Deal size from `transaction_price_total / 1M`.
  - target_type from pandects/FactSet metadata (public / private).
  - Years with fewer than MIN_N_PER_YEAR_STRATUM deals in a stratum are
    dropped from THAT stratum's series (so each line's confidence intervals
    stay informative).
  - 95% Wilson confidence intervals shown as light shaded bands.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = OUTPUT_DIR / "figure2_arb_by_size_and_status.pdf"
OUTPUT_PNG = OUTPUT_DIR / "figure2_arb_by_size_and_status.png"

MIN_N_PER_YEAR_STRATUM = 20

# Deal-size bucket definitions (in millions USD)
SIZE_BUCKETS = [
    ("< $100M",       lambda m: m < 100,            "solid"),
    ("$100M-$1B",     lambda m: (m >= 100) & (m < 1_000), "dashed"),
    ("> $1B",         lambda m: m >= 1_000,         "dotted"),
]

PUBLIC_PRIVATE = [
    ("Private Target", "private", "solid"),
    ("Public Target",  "public",  "dashed"),
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def yearly_series(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Compute arb rate + CI per year for rows matching `mask`."""
    sub = df[mask & df["arbAI"].notna() & df["year"].notna()].copy()
    sub["arbAI"] = sub["arbAI"].astype(int)
    sub["year"] = sub["year"].astype(int)
    g = sub.groupby("year")["arbAI"].agg(["sum", "count"]).rename(
        columns={"sum": "k", "count": "n"})
    g["rate"] = g["k"] / g["n"]
    cis = [wilson_ci(int(k), int(n)) for k, n in zip(g["k"], g["n"])]
    g["ci_lo"] = [c[0] for c in cis]
    g["ci_hi"] = [c[1] for c in cis]
    g = g[g["n"] >= MIN_N_PER_YEAR_STRATUM].reset_index()
    return g


def plot_stratified(ax, df: pd.DataFrame, strata: list, title: str,
                    panel_label: str) -> pd.DataFrame:
    """Plot stratified arb rates on the given axis. Returns underlying data."""
    all_data = []
    # Use varying gray shades + line styles for grayscale distinguishability
    gray_shades = ["0.0", "0.35", "0.55"]
    for i, (label, criterion, ls) in enumerate(strata):
        if callable(criterion):
            mask = criterion(df["price_M"]) & df["price_M"].notna()
        else:
            mask = df["target_type"] == criterion
        s = yearly_series(df, mask)
        if len(s) == 0:
            continue
        s["stratum"] = label
        all_data.append(s)

        color = gray_shades[i % len(gray_shades)]
        ax.fill_between(s["year"], s["ci_lo"] * 100, s["ci_hi"] * 100,
                        color=color, alpha=0.15, edgecolor="none")
        ax.plot(s["year"], s["rate"] * 100,
                color=color, linewidth=1.5, linestyle=ls,
                marker="o", markersize=3, label=label)

    ax.set_xlabel("Year of Announcement")
    ax.set_ylabel("% of Deals with Arbitration")
    ax.set_title(f"{panel_label}: {title}", loc="left", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df["price_M"] = df["transaction_price_total"] / 1_000_000

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    panel_a = plot_stratified(axA, df, SIZE_BUCKETS,
                              "By Deal Size", "(A)")
    panel_b = plot_stratified(axB, df, PUBLIC_PRIVATE,
                              "By Target Public/Private Status", "(B)")

    plt.tight_layout()
    plt.savefig(OUTPUT_PDF)
    plt.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)

    # Save underlying data for replication
    panel_a.to_csv(OUTPUT_DIR / "figure2_panelA_data.csv", index=False)
    panel_b.to_csv(OUTPUT_DIR / "figure2_panelB_data.csv", index=False)

    # Console summary
    print("=" * 78)
    print("Panel A: Arb rate by deal size bucket (overall by stratum)")
    print("=" * 78)
    for stratum, sub in panel_a.groupby("stratum"):
        tot_n = int(sub["n"].sum())
        tot_k = int(sub["k"].sum())
        print(f"  {stratum:<14s} n={tot_n:>5}, arb=1: {tot_k:>4} ({tot_k/tot_n*100:>5.1f}%)")

    print()
    print("=" * 78)
    print("Panel B: Arb rate by target public/private status (overall by stratum)")
    print("=" * 78)
    for stratum, sub in panel_b.groupby("stratum"):
        tot_n = int(sub["n"].sum())
        tot_k = int(sub["k"].sum())
        print(f"  {stratum:<14s} n={tot_n:>5}, arb=1: {tot_k:>4} ({tot_k/tot_n*100:>5.1f}%)")

    # Within-stratum stability check: compute rate in early period (2000-2010)
    # vs late period (2016-2025) for each stratum
    print()
    print("=" * 78)
    print("Within-stratum stability: early (2000-2010) vs late (2016-2025) rates")
    print("=" * 78)
    for label_set, data in [("Size", panel_a), ("Public", panel_b)]:
        for stratum, sub in data.groupby("stratum"):
            early = sub[(sub["year"] >= 2000) & (sub["year"] <= 2010)]
            late = sub[(sub["year"] >= 2016) & (sub["year"] <= 2025)]
            e_rate = early["k"].sum() / max(1, early["n"].sum()) * 100
            l_rate = late["k"].sum() / max(1, late["n"].sum()) * 100
            print(f"  {label_set:>6}  {stratum:<14s}  early={e_rate:>5.1f}% (n={int(early['n'].sum()):>4})  "
                  f"late={l_rate:>5.1f}% (n={int(late['n'].sum()):>5})  "
                  f"Δ={l_rate - e_rate:+.1f}pp")

    print(f"\nSaved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
