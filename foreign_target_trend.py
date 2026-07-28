"""
Foreign-Target Arbitration Time Trend

The main paper finding is that within-EDGAR arb rates are roughly flat
once composition is controlled for. The natural follow-up question:
*is arbitration flat everywhere within M&A, or is it flat on average
but rising in particular subdomains?* In particular, foreign-target
deals are the modal arbitration case in M&A (the foreign-target
coefficient is the largest in the regression) and are also the corner
where Delaware Chancery has the weakest reach. If arbitration is
growing anywhere in M&A, this is where we would expect to see it.

USAGE:
  python3 foreign_target_trend.py

OUTPUT:
  - foreign_target_trend.csv         year-level arb rates for foreign-target deals
  - foreign_target_trend.txt         formatted text summary
  - foreign_target_trend.png         line plot: foreign vs domestic over time
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUT_CSV = Path(__file__).resolve().parent / "foreign_target_trend.csv"
OUT_TXT = Path(__file__).resolve().parent / "foreign_target_trend.txt"
OUT_FIG = Path(__file__).resolve().parent / "foreign_target_trend.png"

US_UK_CAN = {"United States", "United Kingdom", "Canada"}


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cell_stats(sub: pd.DataFrame) -> dict:
    n = len(sub)
    k = int(sub["arbAI"].sum())
    rate = k / n if n else float("nan")
    lo, hi = wilson_ci(k, n)
    return {"n": n, "arb_n": k, "rate": rate, "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["arbAI", "year", "target_country_combined"])
    df["arbAI"] = df["arbAI"].astype(int)
    df["year"] = df["year"].astype(int)

    has_country = df["target_country_combined"].notna()
    df["target_is_foreign"] = (has_country & ~df["target_country_combined"].isin(US_UK_CAN)).astype(int)

    lines = []

    def p(s: str = ""):
        lines.append(s)
        print(s)

    # ----- Block 1: period split -----
    p("=" * 78)
    p("Foreign-target arbitration time trend")
    p("=" * 78)
    p(f"Sample: N = {len(df):,} (rows with arbAI, year, and target_country_combined all known)")
    p("")
    p("Period split (early ≤2017 vs late ≥2018):")
    p(f"  {'Group':<40}{'n':>8}{'arb_n':>8}{'rate':>10}{'95% CI':>22}")
    p("-" * 78)

    rows = []
    for label, mask in [
        ("Foreign target — Early (≤2017)",
            (df["target_is_foreign"] == 1) & (df["year"] <= 2017)),
        ("Foreign target — Late (≥2018)",
            (df["target_is_foreign"] == 1) & (df["year"] >= 2018)),
        ("US/UK/CA target — Early (≤2017)",
            (df["target_is_foreign"] == 0) & (df["year"] <= 2017)),
        ("US/UK/CA target — Late (≥2018)",
            (df["target_is_foreign"] == 0) & (df["year"] >= 2018)),
    ]:
        sub = df[mask]
        s = cell_stats(sub)
        rows.append({"group": label, **s})
        ci = f"[{s['ci_lo']*100:5.2f}%, {s['ci_hi']*100:5.2f}%]"
        p(f"  {label:<40}{s['n']:>8,}{s['arb_n']:>8,}{s['rate']*100:>9.2f}%{ci:>22}")

    # ----- Block 2: year-by-year (for the figure) -----
    p("")
    p("Year-by-year arb rates (foreign vs domestic targets):")
    p(f"  {'Year':<6}{'Foreign n':>11}{'Foreign rate':>15}{'Domestic n':>13}{'Domestic rate':>16}")
    p("-" * 65)
    year_rows = []
    for y in sorted(df["year"].unique()):
        if y < 2000 or y > 2025:
            continue
        f = df[(df["target_is_foreign"] == 1) & (df["year"] == y)]
        d = df[(df["target_is_foreign"] == 0) & (df["year"] == y)]
        fs, ds = cell_stats(f), cell_stats(d)
        year_rows.append({"year": int(y), "foreign_n": fs["n"], "foreign_rate": fs["rate"],
                          "foreign_ci_lo": fs["ci_lo"], "foreign_ci_hi": fs["ci_hi"],
                          "domestic_n": ds["n"], "domestic_rate": ds["rate"],
                          "domestic_ci_lo": ds["ci_lo"], "domestic_ci_hi": ds["ci_hi"]})
        f_rate_str = f"{fs['rate']*100:.1f}%" if fs["n"] > 0 else "—"
        d_rate_str = f"{ds['rate']*100:.1f}%" if ds["n"] > 0 else "—"
        p(f"  {int(y):<6}{fs['n']:>11,}{f_rate_str:>15}{ds['n']:>13,}{d_rate_str:>16}")

    # ----- Block 3: linear time trend within each subsample -----
    p("")
    p("Linear time trend (OLS of arbAI on year), within each subsample:")
    p("-" * 78)
    import statsmodels.formula.api as smf
    for label, mask in [
        ("Foreign target",   df["target_is_foreign"] == 1),
        ("US/UK/CA target",  df["target_is_foreign"] == 0),
    ]:
        sub = df[mask].copy()
        sub["year_c"] = sub["year"] - 2010  # center for interpretability
        m = smf.ols("arbAI ~ year_c", data=sub).fit(cov_type="HC1")
        slope = m.params["year_c"] * 100
        se = m.bse["year_c"] * 100
        pv = m.pvalues["year_c"]
        intercept = m.params["Intercept"] * 100
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  {label}: slope = {slope:+.4f}pp/year{star}  (SE {se:.4f}, p = {pv:.4f})")
        p(f"    intercept (year=2010): {intercept:.2f}%   N = {len(sub):,}")

    # ----- Block 4: cross-country breakdown for foreign-target deals -----
    p("")
    p("Foreign-target arb rates by country group (most common foreign origins):")
    p("-" * 78)
    foreign = df[df["target_is_foreign"] == 1]
    country_counts = foreign["target_country_combined"].value_counts().head(15)
    for country, n in country_counts.items():
        sub = foreign[foreign["target_country_combined"] == country]
        s = cell_stats(sub)
        p(f"  {country:<30} n = {s['n']:>4,}   arb = {s['rate']*100:>5.1f}%   [{s['ci_lo']*100:.1f}, {s['ci_hi']*100:.1f}]")

    # Save
    pd.DataFrame(rows).to_csv(Path(__file__).resolve().parent / "foreign_target_period.csv", index=False)
    pd.DataFrame(year_rows).to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")

    # ----- Figure: foreign vs domestic arb rate over time with CIs -----
    y_df = pd.DataFrame(year_rows)
    # Suppress years with very small n in either group
    y_df = y_df[(y_df["foreign_n"] >= 5) & (y_df["domestic_n"] >= 50)]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)
    yrs = y_df["year"].values
    # Foreign
    ax.plot(yrs, y_df["foreign_rate"] * 100, marker='o', color='black',
            linewidth=2, label="Foreign target (non US/UK/CA)")
    ax.fill_between(yrs, y_df["foreign_ci_lo"] * 100, y_df["foreign_ci_hi"] * 100,
                    color='gray', alpha=0.25)
    # Domestic
    ax.plot(yrs, y_df["domestic_rate"] * 100, marker='s', color='black',
            linewidth=2, linestyle='--', label="US/UK/CA target")
    ax.fill_between(yrs, y_df["domestic_ci_lo"] * 100, y_df["domestic_ci_hi"] * 100,
                    color='lightgray', alpha=0.4)

    ax.set_xlabel("Year of announcement", fontsize=11)
    ax.set_ylabel("Broad arbitration rate (%)", fontsize=11)
    ax.set_title("Broad-arbitration rate over time: foreign vs. domestic targets\n(shaded bands = 95% Wilson CIs)",
                 fontsize=11)
    ax.legend(loc='upper left', fontsize=10, framealpha=1.0)
    ax.set_ylim(0, max(y_df["foreign_ci_hi"]) * 100 * 1.15)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=140, bbox_inches='tight')
    plt.close(fig)

    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
