"""
Drill-down on the "Missing Arbitration" set

Among deals where the Spec (7) LPM predicts Pr(arb) ≥ 25%, some did
include arbitration and some did not. The "missing-arb" set is the
latter group. This script characterizes the missing-arb deals by
comparing them to the "matched" group (also high-pred, also arb=1)
along multiple dimensions:

  (1) Time trend — is the missing-arb rate among high-pred deals
      stable, rising, or falling?
  (2) Country composition — for foreign-target missing-arb deals,
      which countries are over-represented?
  (3) Industry composition — any concentrated industries?
  (4) Deal characteristics — size, target type, PE-target, etc.
  (5) Specific counsel patterns within the counsel-known subset
  (6) Top 20 specific missing-arb deals by predicted Pr(arb) — for
      possible hand-check / qualitative inspection

USAGE:
  python3 nyarko_drilldown.py
"""

import re
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_TXT = DIR / "nyarko_drilldown.txt"
OUT_TOP_CSV = DIR / "nyarko_top_missing_arb.csv"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10

NAICS_LABELS = {
    211: "Oil & Gas Extraction", 212: "Mining (excl. Oil & Gas)",
    221: "Utilities", 311: "Food Mfg", 312: "Beverage & Tobacco Mfg",
    315: "Apparel Mfg", 322: "Paper Mfg", 325: "Chemical Mfg (incl. Pharma)",
    326: "Plastics & Rubber Mfg", 327: "Nonmetallic Mineral Mfg",
    331: "Primary Metal Mfg", 332: "Fabricated Metal Mfg",
    333: "Machinery Mfg", 334: "Computer & Electronic Mfg",
    335: "Electrical Equipment Mfg", 336: "Transportation Equipment Mfg",
    337: "Furniture Mfg", 339: "Misc Mfg (incl. Medical Devices)",
    423: "Wholesale Trade (Durable)", 424: "Wholesale (Nondurable)",
    441: "Motor Vehicle Dealers", 444: "Building Material Stores",
    445: "Food & Beverage Stores", 446: "Health & Personal Care Stores",
    452: "General Merchandise Stores", 453: "Misc Retailers",
    454: "Nonstore Retailers", 481: "Air Transport", 484: "Truck Transport",
    488: "Support Activities Transport", 493: "Warehousing & Storage",
    511: "Publishing (incl. Software)", 512: "Motion Picture/Sound",
    515: "Broadcasting", 517: "Telecommunications",
    518: "Data Processing & Hosting", 519: "Other Information Services",
    522: "Credit Intermediation (Banks)", 523: "Securities & Commodity",
    524: "Insurance Carriers", 525: "Funds & Trusts",
    531: "Real Estate", 532: "Rental & Leasing",
    533: "Lessors of Nonfinancial Intangibles",
    541: "Professional, Scientific, Technical",
    551: "Management of Companies",
    561: "Administrative & Support",
    562: "Waste Management",
    611: "Educational Services", 621: "Ambulatory Health Care",
    622: "Hospitals", 623: "Nursing & Residential Care",
    624: "Social Assistance", 711: "Performing Arts & Sports",
    713: "Amusement & Recreation", 721: "Accommodation",
    722: "Food Services & Drinking Places", 811: "Repair & Maintenance",
    812: "Personal & Laundry Services",
}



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

def build_analysis_df(df: pd.DataFrame):
    out = pd.DataFrame(index=df.index)
    out["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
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
    out["de_law"]   = (df["colAI"] == 1).astype(int)
    out["ny_law"]   = (df["colAI"] == 2).astype(int)
    out["ca_law"]   = (df["colAI"] == 3).astype(int)
    out["de_forum"] = df["cofAI"].isin([1, 3]).astype(int)
    out["ny_forum"] = (df["cofAI"] == 2).astype(int)
    out["ca_forum"] = (df["cofAI"] == 4).astype(int)
    out["acquirer_is_public"] = df["acquirer_type"].map({"public": 1.0, "private": 0.0})
    out["stock_deal"] = (df["transaction_consideration"] == "stock").astype(int)
    out["mixed_deal"] = (df["transaction_consideration"] == "mixed").astype(int)
    out["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    out["industry"] = industry_int.astype("string")
    out["industry_int"] = industry_int
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")
    out["acquirer"] = df["acquirer"]
    out["target"] = df["target"]
    out["target_country"] = df["target_country_combined"]
    out["url"] = df.get("url", pd.Series("", index=df.index))
    return out, top_firms


def main() -> None:
    df_raw = pd.read_csv(INPUT_CSV, low_memory=False)
    df, top_firms = build_analysis_df(df_raw)

    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    formula = ("arbAI ~ log_size + target_is_public + target_is_foreign + "
               "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + ca_forum + "
               "acquirer_is_public + stock_deal + mixed_deal + "
               "C(year) + C(industry) + C(counsel_cat)")
    vars_in = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in if v in df.columns]
    fit_df = df.dropna(subset=relevant + ["year"]).copy()
    fit_df = _drop_singletons(fit_df, ["year", "industry", "counsel_cat"])
    m = smf.ols(formula, data=fit_df).fit(cov_type="cluster", cov_kwds={"groups": fit_df["year"]})
    fit_df["pred_arb"] = m.fittedvalues
    fit_df["arbAI_int"] = fit_df["arbAI"].astype(int)
    high_pred = fit_df[fit_df["pred_arb"] >= 0.25].copy()
    high_pred["group"] = np.where(high_pred["arbAI_int"] == 1, "matched", "missing")

    matched_n = (high_pred["group"] == "matched").sum()
    missing_n = (high_pred["group"] == "missing").sum()

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 92)
    p("Drill-down on the 'missing arb' set among high-prediction deals")
    p("=" * 92)
    p(f"Spec (7) refit on N = {len(fit_df):,}; R² = {m.rsquared:.4f}")
    p(f"High-prediction subsample (pred ≥ 25%): N = {len(high_pred):,}")
    p(f"  Matched (high pred + actual arb=1):   n = {matched_n:>4,}  ({matched_n/len(high_pred)*100:.2f}%)")
    p(f"  Missing (high pred + actual arb=0):   n = {missing_n:>4,}  ({missing_n/len(high_pred)*100:.2f}%)")

    # ============ (1) Time trend ============
    p("")
    p("=" * 92)
    p("(1) Time trend: missing-arb rate within high-pred deals, by year")
    p("=" * 92)
    p(f"  {'Year':<6}{'n_high_pred':>14}{'matched':>10}{'missing':>10}{'missing %':>12}")
    p("-" * 56)
    yrs = []
    for y in sorted(high_pred["year"].unique()):
        if y < 2000 or y > 2025: continue
        sub = high_pred[high_pred["year"] == y]
        n = len(sub); m_n = int((sub["group"] == "matched").sum())
        mi_n = n - m_n
        if n == 0: continue
        yrs.append({"year": int(y), "n": n, "matched": m_n, "missing": mi_n,
                    "missing_rate": mi_n / n})
        p(f"  {int(y):<6}{n:>14,}{m_n:>10,}{mi_n:>10,}{mi_n/n*100:>11.2f}%")
    # Linear trend on missing rate
    yr_df = pd.DataFrame(yrs)
    if len(yr_df) >= 5:
        yr_df["year_c"] = yr_df["year"] - 2010
        m_trend = smf.wls("missing_rate ~ year_c", data=yr_df,
                            weights=yr_df["n"]).fit(cov_type="HC1")
        slope = m_trend.params["year_c"] * 100
        se = m_trend.bse["year_c"] * 100
        pv = m_trend.pvalues["year_c"]
        p(f"\n  Weighted linear trend in missing-rate: slope = {slope:+.3f}pp/year  "
          f"SE = {se:.3f}  p = {pv:.3f}")

    # ============ (2) Country composition of foreign missing-arb ============
    p("")
    p("=" * 92)
    p("(2) Foreign-target missing-arb: country composition")
    p("=" * 92)
    foreign_hp = high_pred[high_pred["target_is_foreign"] == 1].copy()
    p(f"Foreign-target deals in high-pred set: N = {len(foreign_hp):,}")
    p(f"  Matched (arbitrated):    n = {(foreign_hp['group']=='matched').sum():,}")
    p(f"  Missing (didn't arb):    n = {(foreign_hp['group']=='missing').sum():,}")
    p(f"  Foreign-missing rate:    {(foreign_hp['group']=='missing').mean()*100:.2f}%")
    p("")
    p(f"  {'Country':<28}{'total':>8}{'arb=1':>8}{'arb=0':>8}{'arb rate':>11}{'missing %':>12}")
    p("-" * 76)
    country_counts = foreign_hp["target_country"].value_counts()
    rows = []
    for country, ct in country_counts.head(20).items():
        sub = foreign_hp[foreign_hp["target_country"] == country]
        n = len(sub)
        arb1 = int((sub["group"] == "matched").sum())
        arb0 = n - arb1
        if n < 5: continue
        rate = arb1 / n
        miss = arb0 / n
        rows.append({"country": country, "n": n, "arb": arb1,
                     "miss": arb0, "arb_rate": rate, "miss_rate": miss})
        p(f"  {country[:27]:<28}{n:>8}{arb1:>8}{arb0:>8}{rate*100:>10.2f}%{miss*100:>11.2f}%")

    # Test: do high-arb-rate countries have higher missing rates?
    # Compute correlation between expected country arb rate (from full sample)
    # and observed missing rate among high-pred deals.

    # ============ (3) Industry composition of missing arb ============
    p("")
    p("=" * 92)
    p("(3) Industry composition of missing-arb (NAICS-3)")
    p("=" * 92)
    miss = high_pred[high_pred["group"] == "missing"]
    matched = high_pred[high_pred["group"] == "matched"]
    p(f"  {'NAICS':>6}  {'Industry':<42}{'missing':>10}{'matched':>10}{'miss %':>10}")
    p("-" * 80)
    ind_counts_miss = miss["industry_int"].value_counts().head(15)
    for naics, ct in ind_counts_miss.items():
        if pd.isna(naics): continue
        n_miss = ct
        n_match = int((matched["industry_int"] == naics).sum())
        total = n_miss + n_match
        if total < 10: continue
        miss_pct = n_miss / total * 100
        label = NAICS_LABELS.get(int(naics), "(unknown)")
        p(f"  {int(naics):>6}  {label[:42]:<42}{n_miss:>10,}{n_match:>10,}{miss_pct:>9.2f}%")

    # ============ (4) Deal characteristics: missing vs matched ============
    p("")
    p("=" * 92)
    p("(4) Deal characteristics: missing vs. matched (high-pred subset)")
    p("=" * 92)
    p(f"  {'Variable':<35}{'matched mean':>16}{'missing mean':>16}{'diff':>10}{'p':>10}")
    p("-" * 87)
    for v, lbl, fmt in [
        ("pred_arb",            "Predicted Pr(arb=1)",           "{:.4f}"),
        ("log_size",            "log(size+1) [M]",               "{:.4f}"),
        ("price_M",             "Deal price ($M, mean)",         "{:.1f}"),
        ("target_is_foreign",   "Foreign target share",          "{:.4f}"),
        ("target_is_public",    "Public target share",           "{:.4f}"),
        ("target_is_pe",        "PE-owned target share",         "{:.4f}"),
        ("acquirer_is_public",  "Public acquirer share",         "{:.4f}"),
        ("ip_intensive",        "IP-intensive industry share",   "{:.4f}"),
        ("de_law",              "DE law share",                  "{:.4f}"),
        ("ny_law",              "NY law share",                  "{:.4f}"),
        ("ca_law",              "CA law share",                  "{:.4f}"),
        ("de_forum",            "DE forum share",                "{:.4f}"),
        ("ny_forum",            "NY forum share",                "{:.4f}"),
        ("ca_forum",            "CA forum share",                "{:.4f}"),
        ("stock_deal",          "Stock-only consideration",      "{:.4f}"),
        ("mixed_deal",          "Mixed consideration",           "{:.4f}"),
        ("year",                "Year (mean)",                   "{:.1f}"),
    ]:
        if v not in high_pred.columns: continue
        a = matched[v].dropna()
        b = miss[v].dropna()
        if len(a) == 0 or len(b) == 0: continue
        ma, mb = a.mean(), b.mean()
        if ma == 0 and mb == 0: continue
        # Welch's t-test for difference
        t, pval = stats.ttest_ind(a, b, equal_var=False)
        diff = mb - ma
        star = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
        p(f"  {lbl:<35}{fmt.format(ma):>16}{fmt.format(mb):>16}{diff:+10.4f}{f'{pval:.3f}{star}':>10}")

    # ============ (5) Counsel-known subset ============
    p("")
    p("=" * 92)
    p("(5) Counsel breakdown WITHIN the counsel-known subset of missing-arb")
    p("=" * 92)
    miss_counsel_known = miss[miss["counsel_cat"] != "__MISSING__"]
    matched_counsel_known = matched[matched["counsel_cat"] != "__MISSING__"]
    p(f"Missing-arb counsel-known: n = {len(miss_counsel_known):,} (of {len(miss):,})")
    p(f"Matched counsel-known:     n = {len(matched_counsel_known):,} (of {len(matched):,})")
    p(f"  {'Counsel cat':<55}{'missing':>10}{'matched':>10}{'miss %':>10}")
    p("-" * 92)
    for firm in top_firms + ["__OTHER__"]:
        n_miss = int((miss_counsel_known["counsel_cat"] == firm).sum())
        n_match = int((matched_counsel_known["counsel_cat"] == firm).sum())
        total = n_miss + n_match
        if total == 0: continue
        miss_pct = n_miss / total * 100
        p(f"  {str(firm)[:53]:<55}{n_miss:>10,}{n_match:>10,}{miss_pct:>9.2f}%")

    # ============ (6) Top missing-arb deals by predicted Pr(arb) ============
    p("")
    p("=" * 92)
    p("(6) Top 20 missing-arb deals by predicted Pr(arb) — possible hand-check")
    p("=" * 92)
    top_miss = miss.sort_values("pred_arb", ascending=False).head(20).copy()
    out_cols = ["pred_arb", "year", "acquirer", "target", "target_country",
                "counsel_cat", "url"]
    p(f"  {'pred':>6}  {'year':>4}  {'acquirer':<32}  {'target':<28}  {'country':<18}  counsel")
    p("-" * 130)
    for _, r in top_miss.iterrows():
        p(f"  {r['pred_arb']:>5.1%}  {int(r['year']):>4}  "
          f"{str(r['acquirer'])[:30]:<32}  "
          f"{str(r['target'])[:26]:<28}  "
          f"{str(r['target_country'])[:16]:<18}  "
          f"{str(r['counsel_cat'])[:30]}")
    top_miss[out_cols].to_csv(OUT_TOP_CSV, index=False)

    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_TOP_CSV}")


if __name__ == "__main__":
    main()
