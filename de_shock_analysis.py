"""
Delaware Arbitration Statute Shock Analysis (exploratory)

Tests whether the three Delaware arbitration-statute shocks show up in
our broad-arbitration data:

  - April 2009:   Delaware Confidential Arbitration Process (DCAP)
                  enacted. Sitting Chancery judges as confidential
                  arbitrators, available for commercial disputes ≥ $1M.
  - Oct 2013:     Third Circuit (Strine v. Del. Coalition for Open Gov't)
                  struck down DCAP as First-Amendment-violative.
  - May 2015:     Delaware Rapid Arbitration Act (DRAA) enacted.
                  Replacement regime: private arbitrators, public
                  docketing, expedited timelines.

Several plausible outcomes to look at:
  (a) overall broad-arbitration rate
  (b) Delaware-SEATED arbitration rate
  (c) Delaware-seated arb rate among DE-law deals (the natural at-risk
      population for a Delaware statutory shock)
  (d) DRAA-cited deals (n is tiny but the timing pattern matters)

USAGE:
  python3 de_shock_analysis.py

OUTPUT:
  - de_shock_data.csv      year-level rates
  - de_shock_text.txt      formatted pre/post tables around each shock
  - de_shock_plot.png      4-panel figure with shock dates marked
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "de_shock_data.csv"
OUT_TXT = DIR / "de_shock_text.txt"
OUT_FIG = DIR / "de_shock_plot.png"

SHOCKS = [
    (2009, "DCAP enacted (Apr 2009)"),
    (2013, "DCAP struck down (Oct 2013)"),
    (2015, "DRAA enacted (May 2015)"),
]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["arbAI", "year"]).copy()
    df["arbAI"] = df["arbAI"].astype(int)
    df["year"] = df["year"].astype(int)

    # Construct the four series
    df["de_law"] = (df["colAI"] == 1).astype(int)
    df["de_seated_arb"] = (
        (df["arbAI"] == 1) &
        df["arb_seat_AI"].astype(str).str.contains(
            "Delaware|Wilmington", case=False, na=False)
    ).astype(int)
    df["draa_cited"] = (
        (df["arbAI"] == 1) &
        df["arb_institution_AI"].astype(str).str.contains("DRAA", case=False, na=False)
    ).astype(int)

    lines = []
    def p(s: str = ""):
        lines.append(s); print(s)

    # ----- (1) Pre-DRAA DRAA-cited deals (data quality check) -----
    p("=" * 78)
    p("Data quality check: deals citing DRAA before May 2015")
    p("=" * 78)
    pre_draa = df[(df["draa_cited"] == 1) & (df["year"] < 2015)]
    p(f"Pre-DRAA DRAA-cited deals: n = {len(pre_draa)}")
    for _, r in pre_draa.iterrows():
        url = str(r.get("url", "?"))[:60]
        p(f"  {int(r['year'])}  target={r.get('target', '?')[:30]:<30}  url={url}")

    # ----- (2) Year-by-year rates -----
    p("")
    p("=" * 78)
    p("Year-by-year counts and rates")
    p("=" * 78)
    p(f"  {'Year':<6}{'Total':>8}{'Arb=1':>8}{'Arb rate':>10}"
      f"{'DE-law':>8}{'DE-seat':>9}{'DE-seat/arb':>13}{'DE-seat/DE-law':>16}")
    p("-" * 78)
    year_rows = []
    for y in sorted(df["year"].unique()):
        if y < 2000 or y > 2025:
            continue
        sub = df[df["year"] == y]
        total = len(sub)
        arb = int(sub["arbAI"].sum())
        de_law = int(sub["de_law"].sum())
        de_seat = int(sub["de_seated_arb"].sum())
        draa = int(sub["draa_cited"].sum())
        arb_rate = arb / total if total else 0
        de_seat_per_arb = de_seat / arb if arb else 0
        de_law_arb = int(sub[(sub["de_law"] == 1) & (sub["arbAI"] == 1)].shape[0])
        de_seat_per_de_law = de_seat / de_law if de_law else 0
        year_rows.append({
            "year": int(y), "total": total, "arb": arb, "arb_rate": arb_rate,
            "de_law": de_law, "de_seat": de_seat, "draa": draa,
            "de_law_arb": de_law_arb,
            "de_seat_per_arb": de_seat_per_arb,
            "de_seat_per_de_law": de_seat_per_de_law,
        })
        p(f"  {int(y):<6}{total:>8,}{arb:>8,}{arb_rate*100:>9.2f}%"
          f"{de_law:>8,}{de_seat:>9}{de_seat_per_arb*100:>12.1f}%"
          f"{de_seat_per_de_law*100:>15.2f}%")

    # ----- (3) Pre/post pooled comparisons around each shock -----
    p("")
    p("=" * 78)
    p("Pre/post pooled rates around each shock (4-year windows)")
    p("=" * 78)
    for shock_year, shock_label in SHOCKS:
        pre_window = (df["year"] >= shock_year - 4) & (df["year"] < shock_year)
        post_window = (df["year"] >= shock_year) & (df["year"] < shock_year + 4)
        p(f"\n{shock_label}")
        for label, mask in [("PRE ", pre_window), ("POST", post_window)]:
            sub = df[mask]
            n = len(sub)
            arb = int(sub["arbAI"].sum())
            arb_rate = arb / n if n else 0
            de_seat = int(sub["de_seated_arb"].sum())
            de_seat_rate = de_seat / n if n else 0
            de_law_n = int(sub["de_law"].sum())
            de_seat_in_de_law = int(sub[(sub["de_law"] == 1) &
                                         (sub["de_seated_arb"] == 1)].shape[0])
            de_seat_among_de_law = de_seat_in_de_law / de_law_n if de_law_n else 0
            lo, hi = wilson_ci(arb, n)
            p(f"  {label} ({shock_year-4 if label.startswith('PRE') else shock_year}-"
              f"{shock_year-1 if label.startswith('PRE') else shock_year+3}): "
              f"n={n:>5,}  arb={arb_rate*100:>5.2f}% [95% CI: {lo*100:.2f}, {hi*100:.2f}]  "
              f"DE-seat-arb={de_seat_rate*100:.3f}%  "
              f"DE-seat/DE-law={de_seat_among_de_law*100:.2f}% (n_de_law={de_law_n})")

    # ----- (4) Figure: 4 panels with shock dates -----
    yr = pd.DataFrame(year_rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=140, sharex=True)

    panels = [
        (axes[0][0], "Overall broad-arbitration rate",
         yr["arb_rate"] * 100, "Pr(arbAI=1), %"),
        (axes[0][1], "DE-seated arb / all deals (raw count plotted)",
         yr["de_seat"], "Count of DE-seated arb deals"),
        (axes[1][0], "DE-seated arb / DE-law deals",
         yr["de_seat_per_de_law"] * 100, "% of DE-law deals"),
        (axes[1][1], "DE-seated arb / all arb deals",
         yr["de_seat_per_arb"] * 100, "% of arb deals"),
    ]
    for ax, title, ydata, ylabel in panels:
        ax.plot(yr["year"], ydata, marker='o', color='black', linewidth=1.6)
        for shock_year, label in SHOCKS:
            ax.axvline(shock_year, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis='y', linestyle=':', alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    # Add shock labels just once, on the top-left panel
    ax = axes[0][0]
    for shock_year, label in SHOCKS:
        ax.text(shock_year, ax.get_ylim()[1] * 0.95, label.split(" (")[0],
                rotation=90, fontsize=7, va='top', ha='right',
                color='red', alpha=0.8)
    axes[1][0].set_xlabel("Year of announcement", fontsize=10)
    axes[1][1].set_xlabel("Year of announcement", fontsize=10)
    fig.suptitle("Delaware arbitration-statute shocks and arb-rate series\n"
                 "(red dashed lines: 2009 DCAP, 2013 Strine, 2015 DRAA)",
                 fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=140, bbox_inches='tight')
    plt.close(fig)

    yr.to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
