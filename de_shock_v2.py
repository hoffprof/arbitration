"""
Delaware Arbitration Statute Shock Analysis — v2 (corrected at-risk population)

Reframes the analysis: DRAA and its predecessors are opt-in regimes
available to any contract. The right outcome is not "Delaware-seated
arbitration" (which captures only one drafting marker of uptake) but
the choice between arbitration and court for the population of deals
most likely to know about and elect a Delaware arbitration regime —
i.e., Delaware-law deals.

Two tests:

  (1) Within DE-law deals: pre/post arbitration rates around each
      shock. If the shocks moved arbitration choice for the
      most-likely-uptake population, we should see it here.

  (2) Regression-adjusted: add post-shock dummies and shock-period ×
      DE-law interactions to a Spec (7) regression. Controls for
      composition shifts and absorbs everything that moves all deals.

USAGE:
  python3 de_shock_v2.py

OUTPUT:
  - de_shock_v2.txt    formatted output of both tests
  - de_shock_v2.csv    per-year DE-law arb rates
"""

import re
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "de_shock_v2.csv"
OUT_TXT = DIR / "de_shock_v2.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10

SHOCKS = [
    (2009, "DCAP enacted (Apr 2009)"),
    (2013, "DCAP struck down (Oct 2013)"),
    (2015, "DRAA enacted (May 2015)"),
]



def _drop_singletons(sub, fe_cols):
    """Iteratively drop rows that are the sole member of any fixed-effect
    group (reghdfe behavior)."""
    import pandas as _pd
    while True:
        singleton = _pd.Series(False, index=sub.index)
        for col in fe_cols:
            counts = sub[col].value_counts()
            singleton |= sub[col].map(counts).eq(1)
        if not singleton.any():
            return sub
        sub = sub[~singleton]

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

    df["de_law"]  = (df["colAI"] == 1).astype(int)
    df["ny_law"]  = (df["colAI"] == 2).astype(int)
    df["ca_law"]  = (df["colAI"] == 3).astype(int)
    df["de_forum"] = df["cofAI"].isin([1, 3]).astype(int)
    df["ny_forum"] = (df["cofAI"] == 2).astype(int)
    df["ca_forum"] = (df["cofAI"] == 4).astype(int)

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    # ----- Test 1: DE-law subsample, year-by-year arb rate -----
    p("=" * 78)
    p("Test 1: Arbitration rate within DE-law deals, year by year")
    p("=" * 78)
    p(f"  {'Year':<6}{'n_DE-law':>10}{'arb':>6}{'arb rate':>10}{'95% CI':>22}")
    p("-" * 60)

    year_rows = []
    de_law_df = df[df["de_law"] == 1]
    for y in sorted(de_law_df["year"].unique()):
        if y < 2000 or y > 2025: continue
        sub = de_law_df[de_law_df["year"] == y]
        n = len(sub)
        k = int(sub["arbAI"].sum())
        rate = k / n if n else 0
        lo, hi = wilson_ci(k, n)
        year_rows.append({"year": int(y), "n_de_law": n, "arb": k,
                          "rate": rate, "ci_lo": lo, "ci_hi": hi})
        ci_str = f"[{lo*100:.2f}, {hi*100:.2f}]"
        marker = ""
        if y == 2009: marker = "  <- DCAP enacted"
        if y == 2013: marker = "  <- DCAP struck down"
        if y == 2015: marker = "  <- DRAA enacted"
        p(f"  {int(y):<6}{n:>10,}{k:>6}{rate*100:>9.2f}%{ci_str:>22}{marker}")

    pd.DataFrame(year_rows).to_csv(OUT_CSV, index=False)

    # ----- Pre/post for DE-law deals -----
    p("")
    p("Pre/post arb rates within DE-law deals (4-year windows):")
    p("-" * 78)
    for shock_year, shock_label in SHOCKS:
        p(f"\n{shock_label}")
        pre_window = de_law_df[(de_law_df["year"] >= shock_year - 4) &
                                (de_law_df["year"] < shock_year)]
        post_window = de_law_df[(de_law_df["year"] >= shock_year) &
                                 (de_law_df["year"] < shock_year + 4)]
        for label, sub in [(f"PRE  ({shock_year-4}-{shock_year-1})", pre_window),
                           (f"POST ({shock_year}-{shock_year+3})", post_window)]:
            n = len(sub); k = int(sub["arbAI"].sum())
            rate = k / n if n else 0
            lo, hi = wilson_ci(k, n)
            p(f"  {label}: n={n:>5,}  arb={k:>4}  rate={rate*100:>5.2f}%  "
              f"[{lo*100:.2f}, {hi*100:.2f}]")
        # Difference
        pre_k = int(pre_window["arbAI"].sum()); pre_n = len(pre_window)
        post_k = int(post_window["arbAI"].sum()); post_n = len(post_window)
        if pre_n > 0 and post_n > 0:
            diff_pp = (post_k/post_n - pre_k/pre_n) * 100
            # SE of difference of two proportions
            p1, p2 = pre_k/pre_n, post_k/post_n
            se_diff = np.sqrt(p1*(1-p1)/pre_n + p2*(1-p2)/post_n) * 100
            z = diff_pp / se_diff
            from scipy import stats
            pval = 2 * (1 - stats.norm.cdf(abs(z)))
            p(f"  DIFF = {diff_pp:+.2f}pp   SE = {se_diff:.2f}   z = {z:.2f}   p = {pval:.3f}")

    # ----- Test 2: Regression with shock-period × DE-law interactions -----
    p("")
    p("=" * 78)
    p("Test 2: Regression with shock-period dummies and DE-law interactions")
    p("=" * 78)
    p("Specification: arbAI ~ Spec (7) covariates + post-DCAP × DE-law")
    p("            + post-Strine × DE-law + post-DRAA × DE-law")
    p("If the shocks affected DE-law deals' arbitration choice differently")
    p("from non-DE-law deals, interaction coefficients should be significant.")
    p("")

    # Build Spec (7) covariates
    out = pd.DataFrame()
    out["arbAI"] = df["arbAI"]
    out["price_M"] = df["transaction_price_total"] / 1e6
    out["log_size"] = np.log(out["price_M"].clip(lower=0) + 1)
    # 1 if public, 0 if private, missing if blank (per Appendix A definition)
    out["target_is_public"] = df["target_type"].map({"public": 1.0, "private": 0.0})
    has_country = df["target_country_combined"].notna()
    out["target_is_foreign"] = (has_country & ~df["target_country_combined"].isin(US_UK_CAN)).astype(int)
    out.loc[~has_country, "target_is_foreign"] = np.nan
    out["target_is_pe"] = pd.to_numeric(df["target_pe"], errors="coerce")
    has_industry = df["target_industry"].notna()
    industry_int = df["target_industry"].where(has_industry).astype("Int64")
    out["ip_intensive"] = industry_int.isin(IP_INTENSIVE_NAICS).astype(int)
    out.loc[~has_industry, "ip_intensive"] = np.nan
    out["de_law"]    = df["de_law"]
    out["ny_law"]    = df["ny_law"]
    out["ca_law"]    = df["ca_law"]
    out["de_forum"]  = df["de_forum"]
    out["ny_forum"]  = df["ny_forum"]
    out["ca_forum"]  = df["ca_forum"]
    out["acquirer_is_public"] = df["acquirer_type"].map({"public": 1.0, "private": 0.0})
    out["stock_deal"] = (df["transaction_consideration"] == "stock").astype(int)
    out["mixed_deal"] = (df["transaction_consideration"] == "mixed").astype(int)
    out["year"] = df["year"]
    out["industry"] = industry_int.astype("string")
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")

    # Shock-period dummies
    out["post_dcap"]   = (out["year"] >= 2009).astype(int)
    out["post_strine"] = (out["year"] >= 2013).astype(int)
    out["post_draa"]   = (out["year"] >= 2015).astype(int)

    # Interaction terms
    out["post_dcap_x_delaw"]   = out["post_dcap"]   * out["de_law"]
    out["post_strine_x_delaw"] = out["post_strine"] * out["de_law"]
    out["post_draa_x_delaw"]   = out["post_draa"]   * out["de_law"]

    # Note: post-shock main effects are colinear with year FE (year FE absorb
    # all common time variation), so we leave them out of the formula and
    # let the interactions identify off DE-law × time variation.
    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    formula = ("arbAI ~ log_size + target_is_public + target_is_foreign + "
               "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + "
               "ca_forum + acquirer_is_public + stock_deal + mixed_deal + "
               "post_dcap_x_delaw + post_strine_x_delaw + post_draa_x_delaw + "
               "C(year) + C(industry) + C(counsel_cat)")
    vars_in = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in if v in out.columns]
    s = out.dropna(subset=relevant + ["year"]).copy()
    s = _drop_singletons(s, ["year", "industry", "counsel_cat"])
    m = smf.ols(formula, data=s).fit(cov_type="cluster", cov_kwds={"groups": s["year"]})

    p(f"N = {len(s):,}   R² = {m.rsquared:.4f}")
    p("")
    p("Shock × DE-law interaction coefficients:")
    p(f"  {'Variable':<35}{'Coef (pp)':>12}{'SE (pp)':>11}{'p':>8}")
    p("-" * 66)
    for v, lbl in [
        ("post_dcap_x_delaw",   "(Post 2009 DCAP)   × DE-law"),
        ("post_strine_x_delaw", "(Post 2013 Strine) × DE-law"),
        ("post_draa_x_delaw",   "(Post 2015 DRAA)   × DE-law"),
    ]:
        if v in m.params.index:
            c = m.params[v] * 100
            se = m.bse[v] * 100
            pv = m.pvalues[v]
            star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
            p(f"  {lbl:<35}{c:>+10.3f}pp{star:<3}{se:>9.3f}{pv:>8.3f}")

    p("")
    p("DE-law main effect (with all interactions in the model):")
    c = m.params["de_law"] * 100
    se = m.bse["de_law"] * 100
    pv = m.pvalues["de_law"]
    p(f"  de_law:  {c:+.3f}pp  (SE {se:.3f}, p = {pv:.3f})")
    p("  ↑ This is the DE-law effect *before* DCAP (pre-2009 baseline).")
    p("  The three interactions then add to this for each post-shock period.")

    p("")
    p("Joint Wald test: are all three shock-interaction coefficients = 0?")
    wald = m.wald_test(("post_dcap_x_delaw = 0, post_strine_x_delaw = 0, "
                        "post_draa_x_delaw = 0"), scalar=True, use_f=True)
    p(f"  F = {wald.statistic:.3f}   p = {wald.pvalue:.4g}")

    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
