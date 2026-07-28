"""
Strine Enforceability Shock — DE Seat Share in M&A Arbitration

Tests whether the DE-seat share among M&A arbitration deals dropped
discontinuously around the Strine litigation that struck down DCAP:

  - Aug 2012:  D. Del. ruled DCAP unconstitutional
  - Oct 2013:  Third Circuit affirmed (Strine v. Del. Coalition for Open Gov't)

The substantive hypothesis: DCAP/DRAA themselves weren't substantively
elected by most parties (the contract language doesn't show widespread
adoption), so any shock effect runs through a salience/enforceability
channel — parties default to writing "Wilmington" as the seat for a
conventional AAA/JAMS arbitration, and Strine made that less appealing
because Delaware's ability to deliver arbitration-like processes was
called into question.

Tests:
  1. Year-by-year DE / NY / London seat share among arb=1 deals,
     2007-2018, with both candidate shock dates marked.
  2. Pre/post pooled comparisons at the 2013 cut and the 2012 cut, with
     95% Wilson CIs and z-tests of proportion-difference.
  3. Negative controls: NY-seat and London-seat shares at the same
     dates. If those also drop, we have a common time shock; if only
     DE drops, the Strine reading is supported.
  4. DE-law arb subsample as a sharper test.

USAGE:
  python3 strine_shock.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "strine_shock.csv"
OUT_TXT = DIR / "strine_shock.txt"
OUT_FIG = DIR / "strine_shock.png"


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def prop_diff_test(k1, n1, k2, n2):
    """Two-sample z-test for proportion difference (post minus pre)."""
    p1 = k1 / n1 if n1 else float("nan")
    p2 = k2 / n2 if n2 else float("nan")
    diff = p2 - p1
    se = float("nan")
    if n1 > 0 and n2 > 0:
        # Standard error of difference
        se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = diff / se if se and se > 0 else float("nan")
    pval = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
    return diff, se, z, pval


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["arbAI", "year"]).copy()
    df["arbAI"] = df["arbAI"].astype(int)
    df["year"] = df["year"].astype(int)
    df["de_law"] = (df["colAI"] == 1).astype(int)

    # Restrict to arb=1 with known seat
    arb = df[(df["arbAI"] == 1) & df["arb_seat_AI"].notna()].copy()
    seat = arb["arb_seat_AI"].astype(str).str.lower()
    arb["seat_de"]     = seat.str.contains("delaware|wilmington", na=False).astype(int)
    arb["seat_ny"]     = seat.str.contains("new york", na=False).astype(int)
    arb["seat_london"] = seat.str.contains("london", na=False).astype(int)

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 84)
    p("Strine Enforceability Shock — DE-Seat Share in M&A Arbitration")
    p("=" * 84)
    p(f"Sample: arb=1 deals with known seat, N = {len(arb):,}")
    p("")

    # ----- (1) Year-by-year DE / NY / London seat share -----
    p("Year-by-year seat shares within arb=1 deals (2007-2018):")
    p(f"  {'Year':<6}{'n':>6}{'DE n':>6}{'DE %':>8}{'NY %':>8}{'London %':>10}")
    p("-" * 50)
    rows = []
    for y in range(2007, 2019):
        sub = arb[arb["year"] == y]
        n = len(sub)
        de_n = int(sub["seat_de"].sum())
        de_p = de_n / n * 100 if n else 0
        ny_p = sub["seat_ny"].mean() * 100 if n else 0
        ld_p = sub["seat_london"].mean() * 100 if n else 0
        rows.append({"year": y, "n_arb_seat": n, "de_n": de_n,
                     "de_share": de_p / 100, "ny_share": ny_p / 100,
                     "london_share": ld_p / 100})
        marker = ""
        if y == 2012: marker = "  <- D.Del. struck down DCAP (Aug)"
        if y == 2013: marker = "  <- 3d Cir. affirmed (Oct)"
        if y == 2015: marker = "  <- DRAA enacted (May)"
        p(f"  {y:<6}{n:>6}{de_n:>6}{de_p:>7.1f}%{ny_p:>7.1f}%{ld_p:>9.1f}%{marker}")

    # ----- (2) Pre/post at 2013 cut -----
    def run_cut(cut_year: int, label: str, sample: pd.DataFrame,
                pre_years=(None, None), post_years=(None, None)):
        # Default 4-year windows around the cut
        pre_lo  = pre_years[0]  if pre_years[0]  else cut_year - 4
        pre_hi  = pre_years[1]  if pre_years[1]  else cut_year - 1
        post_lo = post_years[0] if post_years[0] else cut_year
        post_hi = post_years[1] if post_years[1] else cut_year + 3
        pre  = sample[(sample["year"] >= pre_lo) & (sample["year"] <= pre_hi)]
        post = sample[(sample["year"] >= post_lo) & (sample["year"] <= post_hi)]

        p("")
        p(f"--- {label} ({pre_lo}-{pre_hi} vs {post_lo}-{post_hi}) ---")
        for outcome, name in [("seat_de", "DE seat"),
                              ("seat_ny", "NY seat (neg. control)"),
                              ("seat_london", "London seat (neg. control)")]:
            n1 = len(pre);  k1 = int(pre[outcome].sum())
            n2 = len(post); k2 = int(post[outcome].sum())
            p1 = k1/n1 if n1 else float("nan")
            p2 = k2/n2 if n2 else float("nan")
            lo1, hi1 = wilson_ci(k1, n1)
            lo2, hi2 = wilson_ci(k2, n2)
            diff, se, z, pval = prop_diff_test(k1, n1, k2, n2)
            star = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
            p(f"  {name:<28}  Pre {p1*100:>5.2f}% [{lo1*100:>5.2f}, {hi1*100:>5.2f}] (n={n1:>4})"
              f"  Post {p2*100:>5.2f}% [{lo2*100:>5.2f}, {hi2*100:>5.2f}] (n={n2:>4})"
              f"  diff={diff*100:+5.2f}pp  z={z:+5.2f}  p={pval:.3f}{star}")

    # ----- 2012 cut (district court decision) and 2013 cut (Third Circuit) -----
    p("")
    p("=" * 84)
    p("Pre/post pooled comparisons (full arb=1 sample)")
    p("=" * 84)
    p("Cut at 2012 treats August 2012 district court decision as the shock.")
    p("Cut at 2013 treats October 2013 Third Circuit affirmance as the shock,")
    p("with the 2012 calendar year staying in the pre-period.")
    run_cut(2012, "Cut at 2012 (district court)", arb)
    run_cut(2013, "Cut at 2013 (Third Circuit)",  arb)

    # ----- DE-law arb subsample -----
    p("")
    p("=" * 84)
    p("Pre/post pooled comparisons (DE-LAW arb=1 subsample)")
    p("=" * 84)
    arb_de_law = arb[arb["de_law"] == 1].copy()
    p(f"Sample: arb=1 + DE-law + known seat, N = {len(arb_de_law):,}")
    run_cut(2012, "Cut at 2012 — DE-law (district court)", arb_de_law)
    run_cut(2013, "Cut at 2013 — DE-law (Third Circuit)",  arb_de_law)

    # ----- Save CSV -----
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    # ----- Figure: 2-panel year-by-year share, full sample + DE-law subsample -----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140, sharey=True)

    # Panel A: full arb=1 sample
    ax = axes[0]
    yrs = [r["year"] for r in rows]
    de_share = [r["de_share"] * 100 for r in rows]
    ny_share = [r["ny_share"] * 100 for r in rows]
    ld_share = [r["london_share"] * 100 for r in rows]
    ax.plot(yrs, de_share, marker='o', color='black', linewidth=2, label="Delaware")
    ax.plot(yrs, ny_share, marker='s', color='gray', linewidth=1.5, linestyle='--', label="New York")
    ax.plot(yrs, ld_share, marker='^', color='gray', linewidth=1.5, linestyle=':', label="London")
    ax.axvline(2012, color='red', linestyle='--', alpha=0.6, linewidth=1)
    ax.axvline(2013, color='red', linestyle='--', alpha=0.6, linewidth=1)
    ax.axvline(2015, color='blue', linestyle=':',  alpha=0.6, linewidth=1)
    ax.text(2012, ax.get_ylim()[1] if ax.get_ylim()[1] else 50, "D.Del.\nAug 2012",
            color='red', fontsize=8, va='top', ha='right')
    ax.text(2013.1, ax.get_ylim()[1] if ax.get_ylim()[1] else 50, "3d Cir.\nOct 2013",
            color='red', fontsize=8, va='top', ha='left')
    ax.set_title("Panel A: full arb=1 sample\n(seat share among arb deals)", fontsize=10)
    ax.set_xlabel("Year")
    ax.set_ylabel("Seat share (%)")
    ax.legend(fontsize=9, framealpha=1.0)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Panel B: DE-law arb=1 subsample
    ax = axes[1]
    rows_de_law = []
    for y in range(2007, 2019):
        sub = arb_de_law[arb_de_law["year"] == y]
        n = len(sub)
        de_n = int(sub["seat_de"].sum())
        rows_de_law.append({
            "year": y, "n": n, "de_n": de_n,
            "de_share": de_n / n if n else 0,
            "ny_share": sub["seat_ny"].mean() if n else 0,
            "london_share": sub["seat_london"].mean() if n else 0,
        })
    yrs2 = [r["year"] for r in rows_de_law]
    de2 = [r["de_share"] * 100 for r in rows_de_law]
    ny2 = [r["ny_share"] * 100 for r in rows_de_law]
    ld2 = [r["london_share"] * 100 for r in rows_de_law]
    ax.plot(yrs2, de2, marker='o', color='black', linewidth=2, label="Delaware")
    ax.plot(yrs2, ny2, marker='s', color='gray', linewidth=1.5, linestyle='--', label="New York")
    ax.plot(yrs2, ld2, marker='^', color='gray', linewidth=1.5, linestyle=':', label="London")
    ax.axvline(2012, color='red', linestyle='--', alpha=0.6, linewidth=1)
    ax.axvline(2013, color='red', linestyle='--', alpha=0.6, linewidth=1)
    ax.axvline(2015, color='blue', linestyle=':',  alpha=0.6, linewidth=1)
    # Show n-per-year as small annotations
    for r in rows_de_law:
        ax.annotate(f"n={r['n']}", (r["year"], r["de_share"] * 100),
                    textcoords="offset points", xytext=(0, 8), ha='center',
                    fontsize=7, color='black', alpha=0.7)
    ax.set_title("Panel B: DE-law arb subsample\n(sharper at-risk population, small n per year)",
                 fontsize=10)
    ax.set_xlabel("Year")
    ax.legend(fontsize=9, framealpha=1.0)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Strine enforceability shock: DE share of arbitration seats over time\n"
                 "(red dashed: Aug 2012 district court + Oct 2013 3d Cir; blue dotted: May 2015 DRAA)",
                 fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=140, bbox_inches='tight')
    plt.close(fig)

    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
