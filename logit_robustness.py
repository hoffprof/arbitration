"""
Logit Robustness Check for Spec (7) of Table 6

The main paper uses a linear probability model (LPM) for interpretability.
The well-known concern with LPM is that fitted probabilities can fall
outside [0, 1] and that the linearity assumption can distort coefficients
near 0 or 1. This script estimates the Spec (7) specification as a logit
and reports Average Marginal Effects (AMEs), which are directly comparable
to LPM coefficients in units of percentage-point change in Pr(arbAI = 1).

NOTES:
  The full Spec (7) specification with year + industry + counsel fixed
  effects induces numerical singularity in maximum-likelihood estimation
  (some industry × year cells have zero or full variance in arbAI). We
  therefore fit logit with year fixed effects only — the standard
  robustness-check practice when full-FE logit fails to converge. The
  comparison LPM is also re-fit with year FE only so coefficients are on
  a like-for-like footing. The full Spec (7) LPM is in Table 6 / Appendix
  B and uses cluster-robust SEs by year.

USAGE:
  python3 logit_robustness.py

OUTPUT:
  - logit_robustness.csv    LPM vs Logit AME comparison (year-FE spec)
  - logit_robustness.txt    formatted text output
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from patsy import dmatrices

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUT_CSV = Path(__file__).resolve().parent / "logit_robustness.csv"
OUT_TXT = Path(__file__).resolve().parent / "logit_robustness.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10

MAIN_COEFS = [
    ("log_size",            "log(deal size + 1) [in $M]"),
    ("target_is_public",    "Target is public"),
    ("acquirer_is_public",  "Acquirer is public"),
    ("target_is_foreign",   "Target is foreign (non US/UK/CA)"),
    ("ip_intensive",        "Target in IP-intensive industry"),
    ("target_is_pe",        "PE-owned target"),
    ("de_law",              "Delaware law"),
    ("ny_law",              "New York law"),
    ("ca_law",              "California law"),
    ("de_forum",            "Delaware forum"),
    ("ny_forum",            "New York forum"),
    ("ca_forum",            "California forum"),
    ("stock_deal",          "Stock-only consideration"),
    ("mixed_deal",          "Mixed (cash + stock) consideration"),
]


def build() -> pd.DataFrame:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    out = pd.DataFrame()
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
    out["acq_counsel"] = df["acquirer_counsel_combined"].fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")
    return out


def main() -> None:
    df = build()

    # Year FE only — industry + counsel FE induce singularity in logit MLE.
    # This compact spec is the comparison spec for both LPM and logit.
    rhs = ("log_size + target_is_public + target_is_foreign + ip_intensive + "
           "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + "
           "ca_forum + acquirer_is_public + stock_deal + mixed_deal + "
           "C(year)")
    formula = f"arbAI ~ {rhs}"

    vars_in = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in if v in df.columns]
    sub = df.dropna(subset=relevant + ["year"]).copy()
    # Drop year-FE singletons iteratively (reghdfe behavior)
    while True:
        counts = sub["year"].value_counts()
        singleton = sub["year"].map(counts).eq(1)
        if not singleton.any():
            break
        sub = sub[~singleton]

    # --- LPM (replicates Spec 7 of Table 6) ---
    lpm = smf.ols(formula, data=sub).fit(cov_type="cluster",
                                          cov_kwds={"groups": sub["year"]})

    # --- Logit ---
    # Patsy design matrices for consistent variable ordering
    y, X = dmatrices(formula, data=sub, return_type="dataframe")
    logit_res = sm.Logit(y, X).fit(disp=False, method="bfgs", maxiter=2000,
                                    cov_type="cluster",
                                    cov_kwds={"groups": sub["year"]})
    # Average marginal effects (AMEs)
    margeff = logit_res.get_margeff(at="overall", method="dydx")

    # Build labeled comparison: only continuous + binary regressors of interest
    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 90)
    p("Logit robustness check: Spec (7) of Table 6 — LPM vs Logit AME")
    p("=" * 90)
    p(f"N (analysis sample) = {len(sub):,}")
    p(f"LPM R²              = {lpm.rsquared:.4f}")
    p(f"Logit pseudo-R²     = {logit_res.prsquared:.4f}")
    p(f"Logit log-likelihood = {logit_res.llf:,.2f}")
    p("")

    # Map LPM coefficient names to logit AME names (patsy includes intercept;
    # margeff drops it; numeric variables appear by name, with dummies as
    # "ip_intensive[T.1]" etc. for categorical, plain name for numeric).
    # Build a lookup: variable name -> (lpm_coef, lpm_se, lpm_pval, ame, ame_se, ame_pval)
    ame_series = pd.Series(margeff.margeff, index=margeff.results.model.exog_names[1:])
    ame_se     = pd.Series(margeff.margeff_se, index=margeff.results.model.exog_names[1:])
    ame_pv     = pd.Series(margeff.pvalues, index=margeff.results.model.exog_names[1:])

    rows = []
    p(f"  {'Variable':<35}{'LPM coef':>14}{'Logit AME':>14}{'Δ (AME-LPM)':>16}")
    p("-" * 79)
    for var, label in MAIN_COEFS:
        if var not in lpm.params.index:
            continue
        l_c = lpm.params[var] * 100
        l_se = lpm.bse[var] * 100
        l_p = lpm.pvalues[var]
        # In statsmodels, get_margeff returns AME in raw units; for binary
        # X this is dF/dX averaged, which is the appropriate comparator.
        if var in ame_series.index:
            a_c = ame_series[var] * 100
            a_se = ame_se[var] * 100
            a_p = ame_pv[var]
        else:
            a_c = a_se = a_p = np.nan
        diff = a_c - l_c
        rows.append({
            "variable": label,
            "lpm_coef_pp": l_c, "lpm_se_pp": l_se, "lpm_p": l_p,
            "logit_ame_pp": a_c, "logit_ame_se_pp": a_se, "logit_ame_p": a_p,
            "diff_pp": diff,
        })
        l_star = "***" if l_p < 0.01 else "**" if l_p < 0.05 else "*" if l_p < 0.10 else ""
        a_star = "***" if a_p < 0.01 else "**" if a_p < 0.05 else "*" if a_p < 0.10 else ""
        p(f"  {label:<35}{l_c:>11.3f}pp{l_star:<3}{a_c:>11.3f}pp{a_star:<3}{diff:>+13.3f}pp")

    # Sanity check: any fitted probability outside [0,1]?
    p("")
    p("Fitted-value diagnostic (does LPM produce out-of-range predictions?):")
    fitted = lpm.fittedvalues
    p(f"  LPM fitted range: [{fitted.min():.3f}, {fitted.max():.3f}]")
    p(f"  Fitted < 0:  {(fitted < 0).sum():,} obs   ({(fitted < 0).mean()*100:.2f}%)")
    p(f"  Fitted > 1:  {(fitted > 1).sum():,} obs   ({(fitted > 1).mean()*100:.2f}%)")
    p(f"  LPM is well-behaved (most fitted values in plausible range) if these counts are small.")
    p("")
    p("Interpretation:")
    p("  - Logit AME and LPM coefficient should agree closely if the LPM is not")
    p("    being distorted by the linearity assumption. We treat differences")
    p("    smaller than 2pp (or smaller than one LPM standard error) as immaterial.")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
