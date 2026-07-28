"""
Two Additional Shock Tests: Boilermakers (2013) and R&W Insurance Era

Tests two final candidate shocks before declaring the empirical work
complete.

TEST 1: Boilermakers v. Chevron (June 25, 2013)
  Delaware Chancery validated unilateral adoption of exclusive-forum
  bylaws. The contractual practice had been growing since ~2009-2011;
  Boilermakers was the doctrinal validation. Hypothesis: post-mid-
  2013, drafters become more comfortable writing DE-exclusive forum
  in M&A agreements, indirectly disfavoring arbitration.

  Outcomes: (a) DE-exclusive forum share, (b) arb rate.
  Sample: US-target deals (the natural at-risk population).
  Negative controls: NY forum, CA forum shares.
  Cut: 2013 (post = 2013-2016 because the case was decided in June).

TEST 2: R&W Insurance Era (~2014-2018 ramp-up)
  Reps & Warranty (R&W) insurance covers indemnification breaches and
  spread rapidly through private-target M&A from ~10% adoption in
  2013 to ~70-80% by 2019. Narrow arbitration mechanisms (purchase-
  price adjustment, indemnification) compete with R&W coverage —
  insured claims don't go to arbitration. Hypothesis: narrow arb
  declines post-2014 in private-target deals, while broad arb is
  unchanged.

  Outcomes: (a) arbAI_narrow rate, (b) arbAI (broad) rate.
  Sample: private-target US deals (the natural R&W population).
  Negative control: public-target US deals (R&W less common).
  Cut: 3-period split — pre-2014 / 2014-2018 / 2019+.

USAGE:
  python3 boilermakers_rwi_shocks.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_TXT = DIR / "boilermakers_rwi_shocks.txt"
OUT_BOIL_CSV = DIR / "boilermakers_year_series.csv"
OUT_RWI_CSV = DIR / "rwi_year_series.csv"


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def prop_diff(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan")
    p1, p2 = k1/n1, k2/n2
    se = np.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
    if se == 0:
        return p2 - p1, float("nan"), float("nan")
    z = (p2 - p1) / se
    pv = 2 * (1 - stats.norm.cdf(abs(z)))
    return p2 - p1, z, pv


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"]        = pd.to_numeric(df["arbAI"], errors="coerce")
    df["arbAI_narrow"] = pd.to_numeric(df["arbAI_narrow"], errors="coerce")
    df["cofAI"]        = pd.to_numeric(df["cofAI"], errors="coerce")
    df["colAI"]        = pd.to_numeric(df["colAI"], errors="coerce")
    df["year"]         = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)
    df["is_us_target"] = (df["target_country_combined"] == "United States").astype(int)

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    # =====================================================================
    # TEST 1: BOILERMAKERS
    # =====================================================================
    p("=" * 92)
    p("TEST 1: Boilermakers v. Chevron (June 25, 2013) shock")
    p("=" * 92)

    # Sample: US targets with both colAI and cofAI known and arbAI known
    us = df[(df["is_us_target"] == 1) & df["arbAI"].notna() & df["cofAI"].notna()].copy()
    us["arbAI"] = us["arbAI"].astype(int)
    p(f"Sample: US-target deals with arbAI + cofAI known, N = {len(us):,}")

    p("")
    p("Year-by-year DE-exclusive (cofAI=1), NY forum (cofAI=2), CA forum (cofAI=4),")
    p("and broad arb rate within the US-target sample:")
    p(f"  {'Year':<6}{'n':>6}{'DE-excl':>10}{'NY forum':>10}{'CA forum':>10}{'arb rate':>10}")
    p("-" * 60)
    yrs_boil = []
    for y in range(2000, 2026):
        sub = us[us["year"] == y]
        n = len(sub)
        if n < 20:
            continue
        de_excl = (sub["cofAI"] == 1).mean() * 100
        ny      = (sub["cofAI"] == 2).mean() * 100
        ca      = (sub["cofAI"] == 4).mean() * 100
        arb     = sub["arbAI"].mean() * 100
        yrs_boil.append({"year": y, "n": n, "de_excl": de_excl/100,
                         "ny_forum": ny/100, "ca_forum": ca/100,
                         "arb_rate": arb/100})
        marker = "  <- Boilermakers (Jun 2013)" if y == 2013 else ""
        p(f"  {y:<6}{n:>6,}{de_excl:>9.2f}%{ny:>9.2f}%{ca:>9.2f}%{arb:>9.2f}%{marker}")
    pd.DataFrame(yrs_boil).to_csv(OUT_BOIL_CSV, index=False)

    # Pre/post pooled comparison (4-year windows centered on Boilermakers)
    p("")
    p("Pre/post Boilermakers pooled comparison (2009-2012 vs 2013-2016):")
    p(f"  {'Outcome':<28}{'Pre':>13}{'Post':>13}{'Diff':>10}{'z':>8}{'p':>10}")
    p("-" * 82)
    pre  = us[(us["year"] >= 2009) & (us["year"] <= 2012)]
    post = us[(us["year"] >= 2013) & (us["year"] <= 2016)]
    for outcome_var, label in [
        ("de_excl",  "DE-exclusive forum"),
        ("ny",       "NY forum (neg. control)"),
        ("ca",       "CA forum (neg. control)"),
        ("arb",      "Broad arbitration"),
    ]:
        def code(s):
            if outcome_var == "de_excl":  return (s["cofAI"] == 1).astype(int)
            if outcome_var == "ny":       return (s["cofAI"] == 2).astype(int)
            if outcome_var == "ca":       return (s["cofAI"] == 4).astype(int)
            if outcome_var == "arb":      return s["arbAI"]
        c1 = code(pre); c2 = code(post)
        k1, n1 = int(c1.sum()), len(c1)
        k2, n2 = int(c2.sum()), len(c2)
        d, z, pv = prop_diff(k1, n1, k2, n2)
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  {label:<28}{k1/n1*100:>11.2f}% (n={n1:>5,})  "
          f"{k2/n2*100:>11.2f}% (n={n2:>5,})  "
          f"{d*100:+8.2f}pp  {z:+5.2f}  {pv:.3f}{star}")

    # Pre-trend check: was the DE-excl share already rising 2009-2012?
    p("")
    p("Pre-trend check: linear slope in DE-excl share, 2009-2012 vs 2013-2016:")
    for label, lo, hi in [("Pre  (2009-2012)", 2009, 2012),
                            ("Post (2013-2016)", 2013, 2016)]:
        sub = us[(us["year"] >= lo) & (us["year"] <= hi)].copy()
        sub["de_excl_int"] = (sub["cofAI"] == 1).astype(int)
        sub["year_c"] = sub["year"] - lo
        mm = smf.ols("de_excl_int ~ year_c", data=sub).fit(cov_type="HC1")
        slope = mm.params["year_c"] * 100
        se = mm.bse["year_c"] * 100
        pv = mm.pvalues["year_c"]
        intercept = mm.params["Intercept"] * 100
        p(f"  {label}: slope = {slope:+.3f}pp/year  SE = {se:.3f}  p = {pv:.3f}  "
          f"intercept @ year={lo}: {intercept:.2f}%")

    # =====================================================================
    # TEST 2: R&W INSURANCE ERA
    # =====================================================================
    p("")
    p("=" * 92)
    p("TEST 2: R&W Insurance Era (~2014-2018 ramp-up)")
    p("=" * 92)

    sample_rwi = df.dropna(subset=["arbAI", "arbAI_narrow", "target_type"]).copy()
    sample_rwi["arbAI"]        = sample_rwi["arbAI"].astype(int)
    sample_rwi["arbAI_narrow"] = sample_rwi["arbAI_narrow"].astype(int)
    p(f"Sample: deals with arbAI + arbAI_narrow + target_type known, N = {len(sample_rwi):,}")

    p("")
    p("Year-by-year narrow-arb and broad-arb rates, by target type:")
    p(f"  {'Year':<6}{'Private n':>10}{'Priv broad':>12}{'Priv narrow':>13}"
      f"{'Public n':>10}{'Pub broad':>11}{'Pub narrow':>12}")
    p("-" * 76)
    yrs_rwi = []
    for y in range(2005, 2026):
        priv = sample_rwi[(sample_rwi["year"] == y) & (sample_rwi["target_type"] == "private")]
        pub  = sample_rwi[(sample_rwi["year"] == y) & (sample_rwi["target_type"] == "public")]
        if len(priv) < 20 and len(pub) < 20:
            continue
        prv_b  = priv["arbAI"].mean() * 100 if len(priv) else float("nan")
        prv_n  = priv["arbAI_narrow"].mean() * 100 if len(priv) else float("nan")
        pub_b  = pub["arbAI"].mean() * 100 if len(pub) else float("nan")
        pub_n  = pub["arbAI_narrow"].mean() * 100 if len(pub) else float("nan")
        yrs_rwi.append({"year": y, "n_priv": len(priv), "n_pub": len(pub),
                        "priv_broad": prv_b/100, "priv_narrow": prv_n/100,
                        "pub_broad":  pub_b/100, "pub_narrow":  pub_n/100})
        marker = ""
        if y == 2014: marker = "  <- R&W adoption ramp begins"
        if y == 2019: marker = "  <- mature R&W era"
        p(f"  {y:<6}{len(priv):>10,}{prv_b:>11.2f}%{prv_n:>12.2f}%"
          f"{len(pub):>10,}{pub_b:>10.2f}%{pub_n:>11.2f}%{marker}")

    # Three-period pre/mid/post comparison
    p("")
    p("Three-period comparison: pre-2014 vs 2014-2018 vs 2019-2025")
    p("Outcome of interest: narrow arb rate within private-target deals")
    p("Negative control: same in public-target deals (R&W less common there)")
    p("")
    periods = [("Pre-R&W (2008-2013)", 2008, 2013),
                ("R&W ramp (2014-2018)", 2014, 2018),
                ("R&W mature (2019-2025)", 2019, 2025)]
    private = sample_rwi[sample_rwi["target_type"] == "private"]
    public  = sample_rwi[sample_rwi["target_type"] == "public"]
    p(f"  {'Period':<28}{'group':<8}{'n':>8}{'narrow':>10}{'broad':>10}")
    p("-" * 64)
    for label, lo, hi in periods:
        for gname, gdf in [("Private", private), ("Public", public)]:
            sub = gdf[(gdf["year"] >= lo) & (gdf["year"] <= hi)]
            n = len(sub)
            nr = sub["arbAI_narrow"].mean() * 100 if n else float("nan")
            br = sub["arbAI"].mean() * 100 if n else float("nan")
            p(f"  {label:<28}{gname:<8}{n:>8,}{nr:>9.2f}%{br:>9.2f}%")
        p("")

    # Pairwise z-tests on narrow arb in private deals
    p("Pairwise z-tests on narrow arb rate (private-target deals):")
    p("-" * 76)
    priv_pre  = private[(private["year"] >= 2008) & (private["year"] <= 2013)]
    priv_ramp = private[(private["year"] >= 2014) & (private["year"] <= 2018)]
    priv_mat  = private[(private["year"] >= 2019) & (private["year"] <= 2025)]
    pub_pre   = public [(public ["year"] >= 2008) & (public ["year"] <= 2013)]
    pub_ramp  = public [(public ["year"] >= 2014) & (public ["year"] <= 2018)]
    pub_mat   = public [(public ["year"] >= 2019) & (public ["year"] <= 2025)]

    for outcome_label, col in [("Narrow arb", "arbAI_narrow"), ("Broad arb", "arbAI")]:
        p(f"\n  Outcome: {outcome_label}")
        for (a_name, a_set), (b_name, b_set) in [
            (("Pre-R&W",       priv_pre),  ("R&W ramp",   priv_ramp)),
            (("R&W ramp",      priv_ramp), ("R&W mature", priv_mat)),
            (("Pre-R&W",       priv_pre),  ("R&W mature", priv_mat)),
        ]:
            k1 = int(a_set[col].sum()); n1 = len(a_set)
            k2 = int(b_set[col].sum()); n2 = len(b_set)
            d, z, pv = prop_diff(k1, n1, k2, n2)
            star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
            p(f"    Private {a_name:<12} ({k1/n1*100:>5.2f}%, n={n1:>5,})  vs  "
              f"{b_name:<12} ({k2/n2*100:>5.2f}%, n={n2:>5,}):  "
              f"diff {d*100:+5.2f}pp  z={z:+5.2f}  p={pv:.3f}{star}")

    # Negative-control DiD: compare diff in narrow arb (priv vs pub) pre vs post
    p("")
    p("Difference-in-differences (treated=private, control=public, "
      "shift point=2013/14):")
    for outcome_label, col in [("Narrow arb", "arbAI_narrow"), ("Broad arb", "arbAI")]:
        # private pre vs post (2008-2013 vs 2014-2018)
        d_priv = priv_ramp[col].mean() - priv_pre[col].mean()
        d_pub  = pub_ramp[col].mean()  - pub_pre[col].mean()
        did = d_priv - d_pub
        p(f"  {outcome_label}: Δprivate = {d_priv*100:+5.2f}pp;  "
          f"Δpublic = {d_pub*100:+5.2f}pp;  DiD = {did*100:+5.2f}pp")
        # Also same for ramp -> mature
        d_priv2 = priv_mat[col].mean() - priv_ramp[col].mean()
        d_pub2  = pub_mat[col].mean()  - pub_ramp[col].mean()
        did2 = d_priv2 - d_pub2
        p(f"  {outcome_label} (ramp→mature): Δprivate = {d_priv2*100:+5.2f}pp;  "
          f"Δpublic = {d_pub2*100:+5.2f}pp;  DiD = {did2*100:+5.2f}pp")

    pd.DataFrame(yrs_rwi).to_csv(OUT_RWI_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_BOIL_CSV}")
    p(f"Saved: {OUT_RWI_CSV}")


if __name__ == "__main__":
    main()
