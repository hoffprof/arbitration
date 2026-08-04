"""
Table 6: Main Regression — Predictors of Whole-Contract Arbitration

Linear Probability Model with arbAI (0/1) as the dependent variable.
Six progressive specifications add controls cumulatively.

USAGE:
  python3 table6_main_regression.py

OUTPUT:
  - table6.csv             machine-readable coefficient table
  - table6.txt             formatted text table for paper
  - prints summary to stdout

REQUIREMENTS:
  - pandas, numpy, statsmodels (pip3 install statsmodels)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

SPECIFICATIONS:
  (1) log(size) + public + foreign
  (2) (1) + IP-intensive industry + PE-owned target
  (3) (2) + DE law + DE forum
  (4) (3) + year FE
  (5) (4) + industry FE (NAICS 3-digit)
  (6) (5) + acquirer-counsel FE (top 10 firms + "Other"; "Missing" reference)

NOTES:
  - Standard errors clustered by year (panel structure of M&A data).
  - log(size) uses log(transaction_price_total / 1M + 1) — drops rows without
    a price; documented in the N row of each spec.
  - DE law dummy = 1 if colAI==1, else 0 (rows with no choice-of-law clause
    are treated as "not Delaware"). Same logic for DE forum (cofAI ∈ {1,3}).
  - Foreign target = target_country_combined ∉ {US, UK, Canada}.
  - IP-intensive industry: NAICS in {325, 334, 339, 511, 517, 518, 541, 621}.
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
OUTPUT_CSV = OUTPUT_DIR / "table6.csv"
OUTPUT_TXT = OUTPUT_DIR / "table6.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10

# Variables shown in the formatted output (in display order, with labels)
MAIN_COEFS = [
    ("log_size",            "log(deal size + 1) [in $M]"),
    ("target_is_public",    "Target is public"),
    ("acquirer_is_public",  "Acquirer is public"),
    ("target_is_foreign",   "Target is foreign (non US/UK/CA)"),
    ("cross_border",        "Cross-border deal (target ≠ acquirer country)"),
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
    out["price_M"] = df["transaction_price_total"] / 1e6
    out["log_size"] = np.log(out["price_M"].clip(lower=0) + 1)
    # 1 if public, 0 if private, missing if blank (per Appendix A definition;
    # blank-type rows drop from any spec that uses this covariate)
    out["target_is_public"] = df["target_type"].map({"public": 1.0, "private": 0.0})
    # Foreign target — needs target_country_combined non-null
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
    # Acquirer-side variables (parallel to target)
    out["acquirer_is_public"] = df["acquirer_type"].map({"public": 1.0, "private": 0.0})
    # Consideration type — explicit dummies; cash + assets + other = reference
    out["stock_deal"] = (df["transaction_consideration"] == "stock").astype(int)
    out["mixed_deal"] = (df["transaction_consideration"] == "mixed").astype(int)
    # Cross-border = target country ≠ acquirer country (both must be known)
    both_country = (df["target_country_combined"].notna() &
                    df["acquirer_country_combined"].notna())
    out["cross_border"] = (
        both_country &
        (df["target_country_combined"] != df["acquirer_country_combined"])
    ).astype(int)
    out.loc[~both_country, "cross_border"] = np.nan
    out["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    out["industry"] = industry_int.astype("string")
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    return out


def assign_counsel_categories(df: pd.DataFrame, top_n: int) -> tuple[pd.DataFrame, list]:
    counts = df.loc[df["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(top_n).index.tolist()
    df["counsel_cat"] = df["acq_counsel"].where(
        df["acq_counsel"].isin(top_firms + ["__MISSING__"]),
        "__OTHER__"
    )
    return df, top_firms


def drop_singletons(sub: pd.DataFrame, fe_cols: list) -> pd.DataFrame:
    """Iteratively drop rows that are the sole member of any fixed-effect
    group (reghdfe behavior): a singleton's FE absorbs it completely, so it
    contributes nothing but an inflated N. Repeat until stable, since a drop
    can create new singletons."""
    while True:
        singleton = pd.Series(False, index=sub.index)
        for col in fe_cols:
            counts = sub[col].value_counts()
            singleton |= sub[col].map(counts).eq(1)
        if not singleton.any():
            return sub
        sub = sub[~singleton]


def fit_lpm(formula: str, df: pd.DataFrame, cluster_col: str = "year"):
    """Fit LPM with cluster-robust SEs. Per-spec sample: drops rows with any
    NaN in that spec's variables, then drops fixed-effect singletons for the
    FEs the spec absorbs (matching Stata's reghdfe)."""
    vars_in_formula = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant_cols = [v for v in vars_in_formula if v in df.columns]
    sub = df.dropna(subset=relevant_cols + [cluster_col]).copy()
    fe_cols = [c for c in re.findall(r"C\((\w+)\)", formula)]
    if fe_cols:
        sub = drop_singletons(sub, fe_cols)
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
    df, top_firms = assign_counsel_categories(df, top_n=TOP_N_COUNSEL)

    base = ("log_size + target_is_public + target_is_foreign + ip_intensive + "
            "target_is_pe + de_law + de_forum")
    full = (base + " + ny_law + ca_law + ny_forum + ca_forum + "
                   "acquirer_is_public + stock_deal + mixed_deal")
    # ip_intensive is a deterministic function of the NAICS-3 industry code,
    # so it is exactly collinear with the industry fixed effects. Specs that
    # absorb C(industry) therefore omit it (as Stata's reghdfe does
    # automatically). The estimation sample is unchanged: C(industry) already
    # requires a non-missing industry, which is the same condition.
    base_fe = base.replace("ip_intensive + ", "")
    full_fe = full.replace("ip_intensive + ", "")
    specs = {
        "(1)": "arbAI ~ log_size + target_is_public + target_is_foreign",
        "(2)": "arbAI ~ log_size + target_is_public + target_is_foreign + ip_intensive + target_is_pe",
        "(3)": f"arbAI ~ {base}",
        "(4)": f"arbAI ~ {base} + C(year)",
        "(5)": f"arbAI ~ {base_fe} + C(year) + C(industry)",
        "(6)": f"arbAI ~ {base_fe} + C(year) + C(industry) + C(counsel_cat)",
        "(7)": f"arbAI ~ {full_fe} + C(year) + C(industry) + C(counsel_cat)",
        "(8)": f"arbAI ~ {full_fe} + cross_border + C(year) + C(industry) + C(counsel_cat)",
    }
    fe_flags = {
        # (year_fe, industry_fe, counsel_fe, full_legal, cross_border)
        "(1)": (False, False, False, False, False),
        "(2)": (False, False, False, False, False),
        "(3)": (False, False, False, False, False),
        "(4)": (True,  False, False, False, False),
        "(5)": (True,  True,  False, False, False),
        "(6)": (True,  True,  True,  False, False),
        "(7)": (True,  True,  True,  True,  False),
        "(8)": (True,  True,  True,  True,  True),
    }

    results = {}
    n_obs = {}
    for label, formula in specs.items():
        print(f"Fitting {label}…")
        model, n = fit_lpm(formula, df)
        results[label] = model
        n_obs[label] = n

    # Build formatted table
    col_width = 15
    print()
    print("=" * (24 + col_width * len(specs)))
    print("Table 6: Linear Probability Model — Pr(arbAI = 1)")
    print("=" * (24 + col_width * len(specs)))
    header = f"{'':<26}" + "".join(f"{lbl:>{col_width}}" for lbl in specs)
    print(header)
    print("-" * (24 + col_width * len(specs)))

    rows_out = []
    for var, label in MAIN_COEFS:
        coef_row = f"  {label:<24}"
        se_row = f"  {'':<24}"
        for spec_label, model in results.items():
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
        rows_out.append((label, coef_row.strip(), se_row.strip()))

    print("-" * (24 + col_width * len(specs)))
    # Bottom rows: FE + N + R²
    n_line = f"  {'N (observations)':<24}" + "".join(
        f"{f'{n_obs[lbl]:,}':>{col_width}}" for lbl in specs)
    r2_line = f"  {'R-squared':<24}" + "".join(
        f"{f'{results[lbl].rsquared:.3f}':>{col_width}}" for lbl in specs)
    yr_line  = f"  {'Year FE':<24}" + "".join(
        f"{('Yes' if fe_flags[lbl][0] else 'No'):>{col_width}}" for lbl in specs)
    ind_line = f"  {'Industry FE (NAICS-3)':<24}" + "".join(
        f"{('Yes' if fe_flags[lbl][1] else 'No'):>{col_width}}" for lbl in specs)
    co_line  = f"  {'Counsel FE (top 10)':<24}" + "".join(
        f"{('Yes' if fe_flags[lbl][2] else 'No'):>{col_width}}" for lbl in specs)
    legal_line = f"  {'NY/CA law + forum':<24}" + "".join(
        f"{('Yes' if fe_flags[lbl][3] else 'No'):>{col_width}}" for lbl in specs)
    cb_line = f"  {'Cross-border sample':<24}" + "".join(
        f"{('Yes' if fe_flags[lbl][4] else 'No'):>{col_width}}" for lbl in specs)
    for line in (n_line, r2_line, yr_line, ind_line, co_line, legal_line, cb_line):
        print(line)

    print()
    print("Standard errors clustered by year, in parentheses.")
    print("* p < 0.10, ** p < 0.05, *** p < 0.01")

    # Save machine-readable
    csv_rows = []
    for var, label in MAIN_COEFS:
        for lbl, model in results.items():
            csv_rows.append({
                "spec": lbl,
                "variable": label,
                "coef": model.params.get(var, np.nan),
                "se":   model.bse.get(var, np.nan),
                "pval": model.pvalues.get(var, np.nan),
            })
    pd.DataFrame(csv_rows).to_csv(OUTPUT_CSV, index=False)

    # Save text version
    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 6: Linear Probability Model — Pr(arbAI = 1)\n")
        f.write("=" * (24 + col_width * len(specs)) + "\n")
        f.write(header + "\n")
        f.write("-" * (24 + col_width * len(specs)) + "\n")
        for label, coef_row, se_row in rows_out:
            f.write("  " + coef_row + "\n")
            f.write("  " + se_row + "\n")
        f.write("-" * (24 + col_width * len(specs)) + "\n")
        for line in (n_line, r2_line, yr_line, ind_line, co_line, legal_line, cb_line):
            f.write(line + "\n")
        f.write("\nStandard errors clustered by year, in parentheses.\n")
        f.write("* p < 0.10, ** p < 0.05, *** p < 0.01\n")

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
