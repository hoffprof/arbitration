"""
Table 7: Broad vs Narrow Arbitration — Same Specification, Three DVs

Re-estimates the Spec (7) Linear Probability Model from Table 6 with three
different dependent variables to test whether predictors of *broad-scope*
whole-contract arbitration also drive *narrow-scope* arbitration mechanisms
(purchase-price adjustments, indemnification arbitration, expert determination,
etc.). If the drivers diverge, broad and narrow arbitration serve different
functions in M&A practice; if they converge, the same forces select for both.

USAGE:
  python3 table7_broad_vs_narrow.py

OUTPUT:
  - table7.csv             machine-readable coefficient table
  - table7.txt             formatted text table for paper
  - prints summary to stdout

DEPENDENT VARIABLES:
  (1) arbAI            broad-scope (whole-contract) arbitration = 1
  (2) arbAI_narrow     any narrow-scope binding arbitration / expert
                       determination mechanism = 1 (independent of broad)
  (3) any_arb          arbAI = 1 OR arbAI_narrow = 1

SPECIFICATION (identical across all three columns — Spec 7 from Table 6):
  arbAI/narrow/any_arb ~ log_size + target_is_public + target_is_foreign
                       + ip_intensive + target_is_pe
                       + de_law + ny_law + ca_law
                       + de_forum + ny_forum + ca_forum
                       + acquirer_is_public + stock_deal + mixed_deal
                       + C(year) + C(industry) + C(counsel_cat)

NOTES:
  - Standard errors clustered by announcement year.
  - Sample identical across columns (drops any row missing a covariate);
    differences across columns reflect DV variation, not sample composition.
"""

import re
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "table7.csv"
OUTPUT_TXT = OUTPUT_DIR / "table7.txt"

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


def build_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    out["arbAI_narrow"] = pd.to_numeric(df["arbAI_narrow"], errors="coerce")
    # any_arb = arbAI OR arbAI_narrow (treat NaN as missing — drop if either NaN)
    out["any_arb"] = ((out["arbAI"] == 1) | (out["arbAI_narrow"] == 1)).astype(float)
    out.loc[out["arbAI"].isna() | out["arbAI_narrow"].isna(), "any_arb"] = np.nan

    out["price_M"] = df["transaction_price_total"] / 1e6
    out["log_size"] = np.log(out["price_M"].clip(lower=0) + 1)
    # 1 if public, 0 if private, missing if blank (per Appendix A definition)
    out["target_is_public"] = df["target_type"].map({"public": 1.0, "private": 0.0})

    has_country = df["target_country_combined"].notna()
    out["target_is_foreign"] = (
        has_country & ~df["target_country_combined"].isin(US_UK_CAN)
    ).astype(int)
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
    return out


def assign_counsel_categories(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    counts = df.loc[df["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(top_n).index.tolist()
    df["counsel_cat"] = df["acq_counsel"].where(
        df["acq_counsel"].isin(top_firms + ["__MISSING__"]),
        "__OTHER__"
    )
    return df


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


def fit_lpm(formula: str, df: pd.DataFrame, cluster_col: str = "year"):
    vars_in_formula = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant_cols = [v for v in vars_in_formula if v in df.columns]
    sub = df.dropna(subset=relevant_cols + [cluster_col]).copy()
    model = smf.ols(formula, data=sub).fit(
        cov_type='cluster',
        cov_kwds={'groups': sub[cluster_col]},
    )
    return model, len(sub)


def stars(p: float) -> str:
    if p < 0.01:  return "***"
    if p < 0.05:  return "**"
    if p < 0.10:  return "*"
    return ""


def main() -> None:
    df_full = pd.read_csv(INPUT_CSV, low_memory=False)
    df = build_analysis_df(df_full)
    df = assign_counsel_categories(df, top_n=TOP_N_COUNSEL)

    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    rhs = ("log_size + target_is_public + target_is_foreign + "
           "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + "
           "ca_forum + acquirer_is_public + stock_deal + mixed_deal + "
           "C(year) + C(industry) + C(counsel_cat)")

    dvs = [
        ("(1) Broad arb",  "arbAI",         f"arbAI ~ {rhs}"),
        ("(2) Narrow arb", "arbAI_narrow",  f"arbAI_narrow ~ {rhs}"),
        ("(3) Any arb",    "any_arb",       f"any_arb ~ {rhs}"),
    ]

    # Restrict to a common analysis sample — same N across columns to make the
    # cross-column comparison clean (otherwise differences could come from
    # sample composition rather than DV differences).
    common_cols = ["arbAI", "arbAI_narrow", "any_arb", "log_size",
                   "target_is_public", "target_is_foreign", "ip_intensive",
                   "target_is_pe", "de_law", "ny_law", "ca_law", "de_forum",
                   "ny_forum", "ca_forum", "acquirer_is_public", "stock_deal",
                   "mixed_deal", "year", "industry", "counsel_cat"]
    df_common = df.dropna(subset=common_cols).copy()
    # Drop fixed-effect singletons (reghdfe behavior); FEs identical across
    # the three columns, so the common sample stays common.
    df_common = drop_singletons(df_common, ["year", "industry", "counsel_cat"])

    results = {}
    n_obs = {}
    dv_means = {}
    for label, dv, formula in dvs:
        print(f"Fitting {label}…")
        model, n = fit_lpm(formula, df_common)
        results[label] = model
        n_obs[label] = n
        dv_means[label] = df_common[dv].mean()

    col_width = 18
    sep_w = 30 + col_width * len(dvs)
    print()
    print("=" * sep_w)
    print("Table 7: Same Specification, Different Arbitration DVs")
    print("=" * sep_w)
    header = f"{'':<30}" + "".join(f"{lbl:>{col_width}}" for lbl, _, _ in dvs)
    print(header)
    dv_row = f"  {'Dependent variable mean':<28}" + "".join(
        f"{f'{dv_means[lbl]*100:.1f}%':>{col_width}}" for lbl, _, _ in dvs)
    print(dv_row)
    print("-" * sep_w)

    rows_out = []
    for var, label in MAIN_COEFS:
        coef_row = f"  {label:<28}"
        se_row   = f"  {'':<28}"
        for dv_label, _, _ in dvs:
            model = results[dv_label]
            if var in model.params.index:
                coef = model.params[var]
                se = model.bse[var]
                p = model.pvalues[var]
                cell = f"{coef:>10.4f}{stars(p):<4}"
                coef_row += f"{cell:>{col_width}}"
                se_row   += f"{f'({se:.4f})':>{col_width}}"
            else:
                coef_row += f"{'':>{col_width}}"
                se_row   += f"{'':>{col_width}}"
        print(coef_row)
        print(se_row)
        rows_out.append((label, coef_row, se_row))

    print("-" * sep_w)
    n_line  = f"  {'N (observations)':<28}" + "".join(
        f"{f'{n_obs[lbl]:,}':>{col_width}}" for lbl, _, _ in dvs)
    r2_line = f"  {'R-squared':<28}" + "".join(
        f"{f'{results[lbl].rsquared:.3f}':>{col_width}}" for lbl, _, _ in dvs)
    fe_line = f"  {'Year + Industry + Counsel FE':<28}" + "".join(
        f"{'Yes':>{col_width}}" for _ in dvs)
    for line in (n_line, r2_line, fe_line):
        print(line)

    print()
    print("Standard errors clustered by year, in parentheses.")
    print("* p < 0.10, ** p < 0.05, *** p < 0.01")

    csv_rows = []
    for var, label in MAIN_COEFS:
        for dv_label, _, _ in dvs:
            model = results[dv_label]
            csv_rows.append({
                "dv": dv_label,
                "variable": label,
                "coef": model.params.get(var, np.nan),
                "se":   model.bse.get(var, np.nan),
                "pval": model.pvalues.get(var, np.nan),
            })
    pd.DataFrame(csv_rows).to_csv(OUTPUT_CSV, index=False)

    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 7: Same Specification, Different Arbitration DVs\n")
        f.write("=" * sep_w + "\n")
        f.write(header + "\n")
        f.write(dv_row + "\n")
        f.write("-" * sep_w + "\n")
        for label, coef_row, se_row in rows_out:
            f.write(coef_row + "\n")
            f.write(se_row + "\n")
        f.write("-" * sep_w + "\n")
        for line in (n_line, r2_line, fe_line):
            f.write(line + "\n")
        f.write("\nStandard errors clustered by year, in parentheses.\n")
        f.write("* p < 0.10, ** p < 0.05, *** p < 0.01\n")

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
