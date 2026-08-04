"""
Delaware's Share of M&A Dispute Resolution — Court + Arbitration Combined

Reframes the Delaware-shock question. Delaware's stated concern was that
it was losing M&A dispute resolution share — both court (Chancery
litigation) AND arbitration (where parties seat the arb elsewhere).
DCAP and DRAA were defensive innovations meant to retain dispute
resolution market share for Delaware lawyers/judges.

For each agreement we construct the "primary dispute venue":
  - if arb=1 and seat is known: primary venue = arbitration seat
  - if arb=0 and court forum is known: primary venue = court forum
  - else: drop from this analysis

We then compute DE's share (DE-court forum + DE-seated arb) over time,
along with NY and London as comparison venues, and look for:
  (a) pre-DCAP downward trend (was DE actually losing share?)
  (b) any inflection at DCAP (2009), Strine (2012 district, 2013 3d Cir),
      or DRAA (2015)

USAGE:
  python3 de_dispute_share.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "de_dispute_share.csv"
OUT_TXT = DIR / "de_dispute_share.txt"
OUT_FIG = DIR / "de_dispute_share.png"


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def prop_diff_test(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    diff = p2 - p1
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = diff / se if se > 0 else float("nan")
    pval = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
    return diff, se, z, pval


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"]  = pd.to_numeric(df["arbAI"], errors="coerce")
    df["cofAI"]  = pd.to_numeric(df["cofAI"], errors="coerce")
    df["year"]   = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["arbAI", "year"]).copy()
    df["arbAI"] = df["arbAI"].astype(int)
    df["year"]  = df["year"].astype(int)
    df["de_law"] = (df["colAI"] == 1).astype(int)
    df["is_us_target"] = (df["target_country_combined"] == "United States").astype(int)

    seat = df["arb_seat_AI"].astype(str).str.lower()
    df["seat_known"]  = df["arb_seat_AI"].notna()
    df["seat_de"]     = seat.str.contains("delaware|wilmington", na=False)
    df["seat_ny"]     = seat.str.contains("new york", na=False)
    df["seat_london"] = seat.str.contains("london", na=False)
    df["seat_foreign_other"] = (
        seat.str.contains(
            "paris|france|germany|frankfurt|munich|zurich|switzerland|geneva|"
            "singapore|hong kong|tokyo|japan|amsterdam|netherlands|stockholm|"
            "sweden|copenhagen|denmark|finland|milan|italy|madrid|spain|"
            "brussels|belgium|seoul|korea|sydney|australia|mumbai|india|"
            "dubai|saudi|israel|tel aviv", na=False)
        & ~df["seat_london"]
    )

    # Construct "primary venue" classification
    has_forum = df["cofAI"].notna()
    has_seat  = df["seat_known"]
    # Inclusion criterion: we can determine the venue
    df["venue_known"] = (
        ((df["arbAI"] == 1) & has_seat) |
        ((df["arbAI"] == 0) & has_forum)
    )

    # DE primary: DE forum (cofAI in {1,3}) when not arb; DE seat when arb
    df["primary_de"] = (
        ((df["arbAI"] == 0) & df["cofAI"].isin([1, 3])) |
        ((df["arbAI"] == 1) & df["seat_de"])
    ).astype(int)
    df["primary_ny"] = (
        ((df["arbAI"] == 0) & (df["cofAI"] == 2)) |
        ((df["arbAI"] == 1) & df["seat_ny"])
    ).astype(int)
    df["primary_london"] = (
        ((df["arbAI"] == 1) & df["seat_london"])
    ).astype(int)
    # Among arb deals only: where did the arb seat go?
    # Among non-arb deals: where did the court forum go?

    # Restrict analysis sample to venue-known rows
    sample = df[df["venue_known"]].copy()
    us_sample = sample[sample["is_us_target"] == 1].copy()
    delaw_sample = sample[sample["de_law"] == 1].copy()

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 90)
    p("Delaware's share of M&A dispute resolution (court + arbitration combined)")
    p("=" * 90)
    p(f"Sample (venue known): N = {len(sample):,}")
    p(f"  Of which: US targets:                {len(us_sample):,}")
    p(f"            DE-law:                    {len(delaw_sample):,}")
    p(f"            arb=1 + seat known:        {((sample['arbAI']==1)).sum():,}")
    p(f"            arb=0 + forum known:       {((sample['arbAI']==0)).sum():,}")
    p("")

    # ----- Year-by-year DE share, US-target subsample -----
    p("Year-by-year DE / NY / London primary-venue share — US-target subsample:")
    p(f"  {'Year':<6}{'n':>6}{'DE %':>8}{'NY %':>8}{'London %':>10}")
    p("-" * 42)
    rows = []
    for y in range(2000, 2026):
        sub = us_sample[us_sample["year"] == y]
        n = len(sub)
        de_n = int(sub["primary_de"].sum())
        de_p = de_n / n * 100 if n else 0
        ny_p = sub["primary_ny"].mean() * 100 if n else 0
        ld_p = sub["primary_london"].mean() * 100 if n else 0
        rows.append({"year": y, "n": n, "de_n": de_n,
                     "de_share": de_p / 100, "ny_share": ny_p / 100,
                     "london_share": ld_p / 100})
        marker = ""
        if y == 2009: marker = "  <- DCAP"
        if y == 2012: marker = "  <- D.Del. (Aug)"
        if y == 2013: marker = "  <- 3d Cir. (Oct)"
        if y == 2015: marker = "  <- DRAA"
        if n:
            p(f"  {y:<6}{n:>6,}{de_p:>7.2f}%{ny_p:>7.2f}%{ld_p:>9.2f}%{marker}")

    # ----- (a) Pre-DCAP linear trend test (was DE losing share?) -----
    p("")
    p("=" * 90)
    p("(a) Pre-DCAP linear trend test (2000-2008): was DE losing share?")
    p("=" * 90)
    for label, samp in [("US-target", us_sample), ("DE-law", delaw_sample)]:
        pre = samp[(samp["year"] >= 2000) & (samp["year"] <= 2008)].copy()
        pre["year_c"] = pre["year"] - 2000
        m = smf.ols("primary_de ~ year_c", data=pre).fit(cov_type="HC1")
        slope = m.params["year_c"] * 100
        se = m.bse["year_c"] * 100
        pv = m.pvalues["year_c"]
        intercept = m.params["Intercept"] * 100
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  {label:<10} (N = {len(pre):,}): slope = {slope:+.4f}pp/year{star}  "
          f"SE = {se:.4f}  p = {pv:.4f}")
        p(f"            intercept (year=2000) = {intercept:.2f}%")

    # ----- (b) Pre/post pooled comparisons around each shock -----
    p("")
    p("=" * 90)
    p("(b) Pre/post pooled DE-primary share around each shock (US-target subsample)")
    p("=" * 90)
    for cut_year, label in [
        (2009, "DCAP enacted (Apr 2009)"),
        (2012, "D.Del. struck down DCAP (Aug 2012)"),
        (2013, "Third Circuit affirmed (Oct 2013)"),
        (2015, "DRAA enacted (May 2015)"),
    ]:
        pre_lo, pre_hi = cut_year - 4, cut_year - 1
        post_lo, post_hi = cut_year, cut_year + 3
        for samp_label, samp in [("US-target", us_sample), ("DE-law", delaw_sample)]:
            pre  = samp[(samp["year"] >= pre_lo)  & (samp["year"] <= pre_hi)]
            post = samp[(samp["year"] >= post_lo) & (samp["year"] <= post_hi)]
            for outcome, oname in [("primary_de", "DE"),
                                    ("primary_ny", "NY (control)"),
                                    ("primary_london", "London (control)")]:
                n1 = len(pre);  k1 = int(pre[outcome].sum())
                n2 = len(post); k2 = int(post[outcome].sum())
                p1 = k1/n1 if n1 else float("nan")
                p2 = k2/n2 if n2 else float("nan")
                diff, se, z, pv = prop_diff_test(k1, n1, k2, n2)
                star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
                p(f"  {label:<40} {samp_label:<10} {oname:<16}  "
                  f"pre {p1*100:>5.2f}% (n={n1:>5})  post {p2*100:>5.2f}% (n={n2:>5})  "
                  f"diff {diff*100:+5.2f}pp  z={z:+5.2f}  p={pv:.3f}{star}")
            p("")

    # ----- (c) Decomposition: in arb=0 (court) vs arb=1 (arb) cells -----
    p("")
    p("=" * 90)
    p("(c) DE share decomposition: court forum vs arb seat over time (US-target)")
    p("=" * 90)
    p(f"  {'Window':<14}{'n':>6}{'DE-fora share':>15}"
      f"{'arb-rate':>11}{'DE-seat|arb':>14}")
    p("-" * 62)
    windows = [(2000,2008), (2009,2011), (2012,2014), (2015,2018), (2019,2025)]
    for lo, hi in windows:
        sub = us_sample[(us_sample["year"] >= lo) & (us_sample["year"] <= hi)]
        n = len(sub)
        # DE forum share (among non-arb)
        ct = sub[sub["arbAI"] == 0]
        de_fora_share = ct["cofAI"].isin([1, 3]).mean() * 100 if len(ct) else 0
        # arb rate
        all_de_law_arb = (sub["arbAI"] == 1).mean() * 100
        # DE seat among arb deals
        arb_sub = sub[sub["arbAI"] == 1]
        de_seat_share = arb_sub["seat_de"].mean() * 100 if len(arb_sub) else 0
        p(f"  {lo}-{hi}    {n:>6,}{de_fora_share:>14.2f}%"
          f"{all_de_law_arb:>10.2f}%{de_seat_share:>13.2f}%")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    # ----- Figure: time series of DE share (combined court+arb) -----
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), dpi=140, sharex=True)

    # Panel A: DE / NY / London primary share, US-target subsample
    ax = axes[0]
    yrs = [r["year"] for r in rows if r["n"] >= 30]
    de_s = [r["de_share"] * 100 for r in rows if r["n"] >= 30]
    ny_s = [r["ny_share"] * 100 for r in rows if r["n"] >= 30]
    ld_s = [r["london_share"] * 100 for r in rows if r["n"] >= 30]
    ax.plot(yrs, de_s, marker='o', color='black', linewidth=2, label="Delaware")
    ax.plot(yrs, ny_s, marker='s', color='gray', linewidth=1.5, linestyle='--', label="New York")
    ax.plot(yrs, ld_s, marker='^', color='gray', linewidth=1.5, linestyle=':', label="London")
    for sx, slabel in [(2009, "DCAP"), (2012, "D.Del."), (2013, "3d Cir."), (2015, "DRAA")]:
        ax.axvline(sx, color='red' if sx in (2012, 2013) else 'blue',
                   linestyle='--', alpha=0.5, linewidth=1)
        ax.text(sx, ax.get_ylim()[1] * 0.95, slabel, fontsize=8,
                color='red' if sx in (2012, 2013) else 'blue',
                rotation=90, va='top', ha='right')
    ax.set_title("Panel A: US-target subsample — share of merger-dispute venue",
                 fontsize=11)
    ax.set_ylabel("Share (%)")
    ax.legend(fontsize=10, framealpha=1.0, loc='upper left')
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Panel B: same but DE-law subsample
    ax = axes[1]
    rows_de = []
    for y in range(2000, 2026):
        sub = delaw_sample[delaw_sample["year"] == y]
        if len(sub) < 20:
            continue
        rows_de.append({
            "year": y,
            "n": len(sub),
            "de_share": sub["primary_de"].mean() * 100,
            "ny_share": sub["primary_ny"].mean() * 100,
            "london_share": sub["primary_london"].mean() * 100,
        })
    yrs2 = [r["year"] for r in rows_de]
    de2 = [r["de_share"] for r in rows_de]
    ny2 = [r["ny_share"] for r in rows_de]
    ld2 = [r["london_share"] for r in rows_de]
    ax.plot(yrs2, de2, marker='o', color='black', linewidth=2, label="Delaware")
    ax.plot(yrs2, ny2, marker='s', color='gray', linewidth=1.5, linestyle='--', label="New York")
    ax.plot(yrs2, ld2, marker='^', color='gray', linewidth=1.5, linestyle=':', label="London")
    for sx, slabel in [(2009, "DCAP"), (2012, "D.Del."), (2013, "3d Cir."), (2015, "DRAA")]:
        ax.axvline(sx, color='red' if sx in (2012, 2013) else 'blue',
                   linestyle='--', alpha=0.5, linewidth=1)
    ax.set_title("Panel B: DE-law subsample — share of merger-dispute venue",
                 fontsize=11)
    ax.set_xlabel("Year of announcement")
    ax.set_ylabel("Share (%)")
    ax.legend(fontsize=10, framealpha=1.0, loc='upper left')
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    fig.suptitle("Delaware's combined court+arbitration share of M&A dispute venue\n"
                 "(red dashed: Strine litigation 2012-13; blue dashed: DCAP 2009 / DRAA 2015)",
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
