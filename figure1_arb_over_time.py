"""
Figure 1: Incidence of Whole-Contract Arbitration Clauses Over Time

Plots the share of merger agreements containing a whole-contract arbitration
clause (arbAI = 1) for each year of announcement, with 95% Wilson confidence
intervals shown as a shaded band. Grayscale palette for print compatibility.

USAGE:
  python3 figure1_arb_over_time.py

OUTPUT:
  - figure1_arb_over_time.pdf  (vector — preferred for the paper)
  - figure1_arb_over_time.png  (raster — for quick preview)
  - figure1_arb_over_time.csv  (underlying data: year, n, k, rate, ci_lo, ci_hi)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - Year is derived from `announce_date` (consistent across FactSet and pandects).
  - arbAI is the AI-generated strict-rule arbitration label (~97% precision on audit).
  - Years with fewer than MIN_N_PER_YEAR deals are dropped to avoid uninformative
    very-wide confidence intervals.
  - Wilson CI used instead of normal approximation — better small-sample behavior.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = OUTPUT_DIR / "figure1_arb_over_time.pdf"
OUTPUT_PNG = OUTPUT_DIR / "figure1_arb_over_time.png"
OUTPUT_CSV = OUTPUT_DIR / "figure1_arb_over_time.csv"

MIN_N_PER_YEAR = 30   # drop years below this threshold


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def build_yearly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute arb rate + Wilson CI per year."""
    df = df.copy()
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df[df["year"].notna() & df["arbAI"].notna()].copy()
    df["year"] = df["year"].astype(int)
    df["arbAI"] = df["arbAI"].astype(int)

    grouped = df.groupby("year")["arbAI"].agg(["sum", "count"]).rename(
        columns={"sum": "k", "count": "n"})
    grouped["rate"] = grouped["k"] / grouped["n"]
    cis = [wilson_ci(int(k), int(n)) for k, n in zip(grouped["k"], grouped["n"])]
    grouped["ci_lo"] = [c[0] for c in cis]
    grouped["ci_hi"] = [c[1] for c in cis]
    grouped = grouped[grouped["n"] >= MIN_N_PER_YEAR]
    return grouped.reset_index()


def plot(yearly: pd.DataFrame) -> None:
    """Plot arb rate over time with shaded 95% CI band."""
    fig, ax = plt.subplots(figsize=(8, 5))
    years = yearly["year"]

    ax.fill_between(years, yearly["ci_lo"] * 100, yearly["ci_hi"] * 100,
                    color="0.7", alpha=0.5, label="95% CI",
                    edgecolor="none")
    ax.plot(years, yearly["rate"] * 100,
            color="black", linewidth=1.5,
            marker="o", markersize=4, markerfacecolor="black",
            label="Annual incidence")

    ax.set_xlabel("Year of Announcement")
    ax.set_ylabel("% of Deals with Whole-Contract Arbitration")
    ax.set_xticks(years[::max(1, len(years) // 12)])
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False)

    plt.tight_layout()
    plt.savefig(OUTPUT_PDF)
    plt.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    yearly = build_yearly_series(df)

    print("=" * 78)
    print(f"Figure 1: Whole-Contract Arbitration Incidence by Year "
          f"(n = {int(yearly['n'].sum()):,} across {len(yearly)} years)")
    print("=" * 78)
    print(f"  {'Year':>4}  {'n':>5}  {'arb=1':>6}  {'rate':>7}  {'95% CI':>15}")
    for _, r in yearly.iterrows():
        print(f"  {int(r['year']):>4}  {int(r['n']):>5}  {int(r['k']):>6}  "
              f"{r['rate']*100:>6.1f}%  "
              f"[{r['ci_lo']*100:>5.1f}%, {r['ci_hi']*100:>5.1f}%]")

    yearly.to_csv(OUTPUT_CSV, index=False)
    plot(yearly)

    print(f"\nSaved:")
    print(f"  {OUTPUT_PDF}")
    print(f"  {OUTPUT_PNG}")
    print(f"  {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
