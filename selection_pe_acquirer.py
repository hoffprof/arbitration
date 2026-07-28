"""
Selection Follow-up B: PE-Acquirer Subsample as a Separate Proxy

The within-EDGAR private-target × private-acquirer cell is one proxy
for the missing private-private population. A complementary proxy is
the PE-acquirer subsample: PE buyers are private LPs by structure, and
PE-led deals are the modal "private acquirer" category. If PE-acquirer
deals systematically arbitrate more than non-PE-acquirer deals (within
target-type strata, so we are not just picking up target-type
composition), that strengthens the selection concern.

We also estimate the Spec (7) LPM with `acquirer_pe` as an additional
covariate, to see whether the within-EDGAR coefficient on PE-acquirer
is sizeable and significant.

USAGE:
  python3 selection_pe_acquirer.py

OUTPUT:
  - selection_pe_acquirer.csv
  - selection_pe_acquirer.txt
"""

from pathlib import Path
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUT_CSV = Path(__file__).resolve().parent / "selection_pe_acquirer.csv"
OUT_TXT = Path(__file__).resolve().parent / "selection_pe_acquirer.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10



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

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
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
    df["acquirer_pe"] = pd.to_numeric(df["acquirer_pe"], errors="coerce")
    df["target_pe_num"] = pd.to_numeric(df["target_pe"], errors="coerce")
    df = df.dropna(subset=["arbAI", "acquirer_pe", "target_type"])
    df["arbAI"] = df["arbAI"].astype(int)

    lines = []

    def p(s: str = "") -> None:
        lines.append(s)
        print(s)

    # ----- Block 1: Overall and by target type -----
    p("=" * 78)
    p("Selection follow-up B: arb rates by acquirer_pe")
    p("=" * 78)
    p(f"Sample with arbAI + acquirer_pe + target_type non-null: N = {len(df):,}")
    p(f"  acquirer_pe = 1: n = {int(df['acquirer_pe'].sum()):,}  ({df['acquirer_pe'].mean()*100:.1f}% of sample)")
    p(f"  acquirer_pe = 0: n = {int((df['acquirer_pe']==0).sum()):,}")
    p("")
    p("Arb rates by PE-acquirer status (overall and by target type):")
    p(f"  {'Group':<40}{'n':>8}{'arb_n':>8}{'rate':>10}{'95% CI':>22}")
    p("-" * 78)

    rows = []
    for label, mask in [
        ("All",                                          df["acquirer_pe"].isin([0, 1])),
        ("  PE acquirer (acquirer_pe = 1)",              df["acquirer_pe"] == 1),
        ("  Non-PE acquirer (acquirer_pe = 0)",          df["acquirer_pe"] == 0),
        ("Public target",                                df["target_type"] == "public"),
        ("  Public tgt × PE acq",                        (df["target_type"] == "public") & (df["acquirer_pe"] == 1)),
        ("  Public tgt × Non-PE acq",                    (df["target_type"] == "public") & (df["acquirer_pe"] == 0)),
        ("Private target",                               df["target_type"] == "private"),
        ("  Private tgt × PE acq",                       (df["target_type"] == "private") & (df["acquirer_pe"] == 1)),
        ("  Private tgt × Non-PE acq",                   (df["target_type"] == "private") & (df["acquirer_pe"] == 0)),
    ]:
        sub = df[mask]
        s = cell_stats(sub)
        rows.append({"group": label.strip(), **s})
        ci = f"[{s['ci_lo']*100:5.2f}%, {s['ci_hi']*100:5.2f}%]"
        p(f"  {label:<40}{s['n']:>8,}{s['arb_n']:>8,}{s['rate']*100:>9.2f}%{ci:>22}")

    # ----- Block 2: same breakdown by target country (US vs non-US) -----
    p("")
    p("Arb rates by PE-acquirer status × target country (US vs non-US):")
    p(f"  {'Group':<40}{'n':>8}{'arb_n':>8}{'rate':>10}{'95% CI':>22}")
    p("-" * 78)
    for label, mask in [
        ("US target × PE acq",       (df["target_country_combined"] == "United States") & (df["acquirer_pe"] == 1)),
        ("US target × Non-PE acq",   (df["target_country_combined"] == "United States") & (df["acquirer_pe"] == 0)),
        ("Non-US target × PE acq",   (df["target_country_combined"].notna() &
                                      (df["target_country_combined"] != "United States") &
                                      (df["acquirer_pe"] == 1))),
        ("Non-US target × Non-PE acq", (df["target_country_combined"].notna() &
                                        (df["target_country_combined"] != "United States") &
                                        (df["acquirer_pe"] == 0))),
    ]:
        sub = df[mask]
        s = cell_stats(sub)
        rows.append({"group": label, **s})
        ci = f"[{s['ci_lo']*100:5.2f}%, {s['ci_hi']*100:5.2f}%]"
        p(f"  {label:<40}{s['n']:>8,}{s['arb_n']:>8,}{s['rate']*100:>9.2f}%{ci:>22}")

    # ----- Block 3: regression — add acquirer_pe to Spec (7) -----
    p("")
    p("=" * 78)
    p("Regression: add acquirer_pe to Spec (7) of Table 6")
    p("=" * 78)

    out = pd.DataFrame()
    out["arbAI"] = df["arbAI"]
    out["price_M"] = df["transaction_price_total"] / 1e6
    out["log_size"] = np.log(out["price_M"].clip(lower=0) + 1)
    # 1 if public, 0 if private, missing if blank (per Appendix A definition)
    out["target_is_public"] = df["target_type"].map({"public": 1.0, "private": 0.0})
    has_country = df["target_country_combined"].notna()
    out["target_is_foreign"] = (has_country & ~df["target_country_combined"].isin(US_UK_CAN)).astype(int)
    out.loc[~has_country, "target_is_foreign"] = np.nan
    out["target_is_pe"] = df["target_pe_num"]
    out["acquirer_is_pe"] = df["acquirer_pe"]
    has_industry = df["target_industry"].notna()
    industry_int = df["target_industry"].where(has_industry).astype("Int64")
    out["ip_intensive"] = industry_int.isin(IP_INTENSIVE_NAICS).astype(int)
    out.loc[~has_industry, "ip_intensive"] = np.nan
    out["de_law"] = (df["colAI"] == 1).astype(int)
    out["ny_law"] = (df["colAI"] == 2).astype(int)
    out["ca_law"] = (df["colAI"] == 3).astype(int)
    out["de_forum"] = df["cofAI"].isin([1, 3]).astype(int)
    out["ny_forum"] = (df["cofAI"] == 2).astype(int)
    out["ca_forum"] = (df["cofAI"] == 4).astype(int)
    out["acquirer_is_public"] = df["acquirer_type"].map({"public": 1.0, "private": 0.0})
    out["stock_deal"] = (df["transaction_consideration"] == "stock").astype(int)
    out["mixed_deal"] = (df["transaction_consideration"] == "mixed").astype(int)
    out["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    out["industry"] = industry_int.astype("string")
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")

    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    formula = ("arbAI ~ log_size + target_is_public + target_is_foreign + "
               "target_is_pe + acquirer_is_pe + de_law + ny_law + ca_law + "
               "de_forum + ny_forum + ca_forum + acquirer_is_public + stock_deal + "
               "mixed_deal + C(year) + C(industry) + C(counsel_cat)")
    vars_in_formula = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in_formula if v in out.columns]
    s = out.dropna(subset=relevant + ["year"]).copy()
    s = _drop_singletons(s, ["year", "industry", "counsel_cat"])
    model = smf.ols(formula, data=s).fit(cov_type="cluster", cov_kwds={"groups": s["year"]})
    p(f"N = {len(s):,}")
    p(f"R² = {model.rsquared:.3f}")
    p("")
    p("Selected coefficients (full Spec 7 + acquirer_is_pe):")
    for var, label in [
        ("acquirer_is_pe",       "Acquirer is PE-owned         "),
        ("target_is_pe",         "Target is PE-owned           "),
        ("target_is_public",     "Target is public             "),
        ("target_is_foreign",    "Target is foreign            "),
        ("log_size",             "log(deal size + 1) [$M]      "),
        ("de_law",               "Delaware law                 "),
        ("de_forum",             "Delaware forum               "),
    ]:
        c = model.params[var]; se = model.bse[var]; pv = model.pvalues[var]
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  {label}{c*100:+8.4f}pp{star:<4}  (SE {se*100:.4f})  p = {pv:.4f}")

    p("")
    p("Note: acquirer_is_pe and acquirer_is_public are not orthogonal —")
    p("most acquirer_pe = 1 deals also have acquirer_type = private. Coefficient")
    p("on acquirer_is_pe should be interpreted as PE-acquirer effect *holding")
    p("acquirer_is_public constant*, i.e., comparing two private-acquirer deals,")
    p("one PE and one non-PE.")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
