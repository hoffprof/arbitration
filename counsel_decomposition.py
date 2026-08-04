"""
Law-Firm Effects: How much of the arbitration story do counsel choices drive?

Acquirer-counsel is endogenous to deal characteristics — sophisticated
cross-border deals go to sophisticated cross-border firms, PE deals
go to PE-heavy firms. The question is whether, after controlling for
the deal characteristics we observe, there remains a meaningful
*residual* firm component. The procedure:

1. Run Spec (7) of Table 6 and report the counsel fixed-effect
   coefficients (each top firm's effect relative to the __OTHER__
   reference, conditional on deal characteristics).
2. Run the same specification WITHOUT counsel FE and compare the
   main coefficients. If deal-characteristic coefficients change very
   little when counsel FE are dropped, counsel composition is doing
   little of the explanatory work.
3. Run a joint F-test on the counsel FE coefficients (is the firm
   set, taken together, statistically significant after controls?).
4. For each top firm, decompose: raw arb rate vs predicted-from-mix
   vs residual (firm FE coefficient). The decomposition tells us how
   much of each firm's raw arb rate comes from the deals they pick
   vs their own drafting tendencies.

USAGE:
  python3 counsel_decomposition.py

OUTPUT:
  - counsel_decomposition.csv      per-firm decomposition table
  - counsel_decomposition.txt      formatted text
"""

import re
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUT_CSV = Path(__file__).resolve().parent / "counsel_decomposition.csv"
OUT_TXT = Path(__file__).resolve().parent / "counsel_decomposition.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10


def build_df() -> pd.DataFrame:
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
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")
    return out, top_firms


def drop_singletons(sub: pd.DataFrame, fe_cols: list) -> pd.DataFrame:
    """Iteratively drop rows that are the sole member of any fixed-effect
    group (reghdfe behavior)."""
    while True:
        singleton = pd.Series(False, index=sub.index)
        for col in fe_cols:
            counts = sub[col].value_counts()
            singleton |= sub[col].map(counts).eq(1)
        if not singleton.any():
            return sub
        sub = sub[~singleton]


def fit(formula: str, df: pd.DataFrame, fe_cols: list | None = None):
    vars_in = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in if v in df.columns]
    sub = df.dropna(subset=relevant + ["year"]).copy()
    if fe_cols:
        sub = drop_singletons(sub, fe_cols)
    m = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["year"]})
    return m, sub


def main() -> None:
    df, top_firms = build_df()

    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    rhs = ("log_size + target_is_public + target_is_foreign + "
           "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + "
           "ca_forum + acquirer_is_public + stock_deal + mixed_deal + "
           "C(year) + C(industry)")
    rhs_with_counsel = rhs + " + C(counsel_cat)"
    f_no = f"arbAI ~ {rhs}"
    f_yes = f"arbAI ~ {rhs_with_counsel}"

    # Absorbed FEs are year + industry (counsel enters as testable dummies,
    # mirroring Stata's testparm design); singleton drops on those two keep
    # both models on the identical nested-comparison sample.
    m_no, _ = fit(f_no, df, fe_cols=["year", "industry"])
    m_yes, s = fit(f_yes, df, fe_cols=["year", "industry"])

    lines = []
    def p(x: str = ""):
        lines.append(x)
        print(x)

    p("=" * 100)
    p("Law-firm effects: how much do counsel fixed effects do?")
    p("=" * 100)
    p(f"N (analysis sample) = {len(s):,}")
    p(f"R² without counsel FE: {m_no.rsquared:.4f}")
    p(f"R² with    counsel FE: {m_yes.rsquared:.4f}")
    p(f"ΔR² attributable to counsel FE: {m_yes.rsquared - m_no.rsquared:+.4f}")
    p("")

    # --- (1) Compare main coefficients with and without counsel FE ---
    p("Main coefficient changes when counsel FE are added:")
    p(f"  {'Variable':<35}{'Without FE':>14}{'With FE':>14}{'Δ (with-without)':>20}")
    p("-" * 83)
    main_vars = [
        ("log_size",            "log(deal size + 1) [$M]"),
        ("target_is_public",    "Target is public"),
        ("target_is_foreign",   "Target is foreign"),
        ("target_is_pe",        "Target is PE-owned"),
        ("de_law",              "Delaware law"),
        ("ny_law",              "New York law"),
        ("ca_law",              "California law"),
        ("de_forum",            "Delaware forum"),
        ("ny_forum",            "New York forum"),
        ("ca_forum",            "California forum"),
    ]
    for var, label in main_vars:
        a = m_no.params[var] * 100
        b = m_yes.params[var] * 100
        d = b - a
        p(f"  {label:<35}{a:>13.4f}pp{b:>12.4f}pp{d:>+18.4f}pp")

    # --- (2) Joint F-test on counsel FE ---
    counsel_terms = [t for t in m_yes.params.index if "counsel_cat" in t]
    if counsel_terms:
        # Wald test: all counsel FE = 0 jointly
        wald = m_yes.wald_test(" = 0, ".join(counsel_terms) + " = 0",
                                scalar=True, use_f=True)
        p("")
        p(f"Joint Wald F-test on counsel FE = 0 (all {len(counsel_terms)} firm dummies jointly):")
        p(f"  F = {wald.statistic:.3f}   p = {wald.pvalue:.4g}")

    # --- (3) Per-firm decomposition ---
    p("")
    p("Per-firm decomposition (top-10 acquirer-counsel firms):")
    p(f"  {'Firm':<46}{'N':>6}{'Raw rate':>10}{'Predicted':>12}{'Residual':>12}")
    p("-" * 86)

    # Build predicted-without-counsel for each row
    # Use m_no's prediction (Spec 7 without counsel FE, i.e., counsel-blind model)
    pred_no_counsel = m_no.predict(s)
    decomp_rows = []
    for firm in top_firms:
        sub = s[s["counsel_cat"] == firm]
        if len(sub) == 0:
            continue
        raw = sub["arbAI"].mean()
        pred = pred_no_counsel.loc[sub.index].mean()
        residual = raw - pred
        # Pull firm FE coefficient from m_yes for completeness
        term = f"C(counsel_cat)[T.{firm}]"
        fe_coef = m_yes.params.get(term, np.nan)
        fe_se = m_yes.bse.get(term, np.nan)
        fe_p = m_yes.pvalues.get(term, np.nan)
        decomp_rows.append({
            "firm": firm,
            "n": len(sub),
            "raw_arb_rate": raw,
            "predicted_arb_rate": pred,
            "residual": residual,
            "counsel_fe_coef": fe_coef,
            "counsel_fe_se": fe_se,
            "counsel_fe_p": fe_p,
        })
        # Pretty short name (first 44 chars)
        short = firm if len(firm) <= 44 else firm[:42] + "…"
        p(f"  {short:<46}{len(sub):>6,}{raw*100:>9.2f}%{pred*100:>11.2f}%{residual*100:>+11.2f}pp")

    # Also report the __OTHER__ and __MISSING__ buckets for context
    p("")
    p("Reference categories (not in top-10):")
    for cat in ["__OTHER__", "__MISSING__"]:
        sub = s[s["counsel_cat"] == cat]
        if len(sub) == 0:
            continue
        raw = sub["arbAI"].mean()
        pred = pred_no_counsel.loc[sub.index].mean()
        p(f"  {cat:<46}{len(sub):>6,}{raw*100:>9.2f}%{pred*100:>11.2f}%{(raw-pred)*100:>+11.2f}pp")

    p("")
    p("Interpretation:")
    p("  Raw rate     = unconditional arb rate among this firm's deals")
    p("  Predicted    = arb rate the firm would have if its deals had average drafting tendencies")
    p("                 (predicted from deal characteristics, with counsel FE excluded)")
    p("  Residual     = Raw − Predicted = the part of the firm's arb rate not explained by")
    p("                 its deal mix. A near-zero residual means the firm follows the deal-mix")
    p("                 story; a large positive/negative residual is firm-level drafting preference.")

    pd.DataFrame(decomp_rows).to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
