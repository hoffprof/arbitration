"""
Table 8: Subsample Regressions — Where the Main Effects Live

Re-estimates the Spec (7) Linear Probability Model from Table 6 on
substantively interesting subsamples, with broad-scope arbitration
(arbAI) as the dependent variable. The point is to interrogate the main
findings:
  - Is the foreign-target effect concentrated in private deals (or does
    it appear in public deals too)?
  - Do the state-law / state-forum effects look the same for US targets
    as for non-US targets?
  - Have the predictors shifted over time (early vs. late period)?

USAGE:
  python3 table8_subsamples.py

OUTPUT:
  - table8.csv             machine-readable coefficient table
  - table8.txt             formatted text table for paper
  - prints summary to stdout

SUBSAMPLES (all use arbAI as DV, identical Spec 7 covariates + FE):
  (1) Private target          target_type == "private"
  (2) Public target           target_type == "public"
  (3) US target               target_country_combined == "United States"
  (4) Non-US target           target_country_combined ≠ "United States" (& known)
  (5) Early period            announce year ≤ 2017
  (6) Late period             announce year ≥ 2018

NOTES:
  - In subsamples where a covariate is constant (e.g., target_is_public
    in cols 1-2; target_is_foreign in cols 3-4), that covariate is
    dropped automatically by statsmodels (colinear with intercept) — the
    cell appears blank in the output.
  - Standard errors clustered by announcement year.
  - Same DV (arbAI = broad-scope whole-contract arbitration) across
    columns. For the broad/narrow comparison, see Table 7.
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
OUTPUT_CSV = OUTPUT_DIR / "table8.csv"
OUTPUT_TXT = OUTPUT_DIR / "table8.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10
YEAR_SPLIT = 2018  # late = >= 2018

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
    out["target_type"] = df["target_type"]
    out["target_country"] = df["target_country_combined"]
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
    fe_cols = re.findall(r"C\((\w+)\)", formula)
    if fe_cols:
        sub = drop_singletons(sub, fe_cols)
    # Drop constant columns (subsamples may make some covariates degenerate)
    drop_cols = []
    for c in relevant_cols:
        if c in sub.columns and sub[c].nunique() < 2:
            drop_cols.append(c)
    # Build formula with degenerate covariates removed
    if drop_cols:
        new_formula = formula
        for c in drop_cols:
            # remove " + c" or "c + " or just "c" patterns (in RHS)
            new_formula = re.sub(rf"\s*\+\s*\b{c}\b", "", new_formula)
            new_formula = re.sub(rf"\b{c}\b\s*\+\s*", "", new_formula)
        formula = new_formula
    model = smf.ols(formula, data=sub).fit(
        cov_type='cluster',
        cov_kwds={'groups': sub[cluster_col]},
    )
    return model, len(sub), drop_cols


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
    formula = f"arbAI ~ {rhs}"

    subsamples = [
        ("(1) Private", df[df["target_type"] == "private"]),
        ("(2) Public",  df[df["target_type"] == "public"]),
        ("(3) US tgt",  df[df["target_country"] == "United States"]),
        ("(4) Non-US",  df[df["target_country"].notna() &
                          (df["target_country"] != "United States")]),
        ("(5) ≤2017",   df[df["year"] <= 2017]),
        ("(6) ≥2018",   df[df["year"] >= YEAR_SPLIT]),
    ]

    results = {}
    n_obs = {}
    dv_means = {}
    dropped_in = {}
    for label, sub_df in subsamples:
        print(f"Fitting {label}…  (raw N = {len(sub_df):,})")
        model, n, dropped = fit_lpm(formula, sub_df)
        results[label] = model
        n_obs[label] = n
        # DV mean over the estimation sample (post covariate-dropna and
        # FE-singleton drops) — the same N reported in the table, matching
        # Table 7's convention. The unconditional subsample rates live in
        # Appendix B's separate context table (verify_appendix_B.py §(e)).
        dv_means[label] = model.model.endog.mean()
        dropped_in[label] = dropped
        if dropped:
            print(f"    dropped constant covariates: {dropped}")

    col_width = 14
    sep_w = 30 + col_width * len(subsamples)
    print()
    print("=" * sep_w)
    print("Table 8: Subsample Regressions — Pr(arbAI = 1)")
    print("=" * sep_w)
    header = f"{'':<30}" + "".join(f"{lbl:>{col_width}}" for lbl, _ in subsamples)
    print(header)
    dv_row = f"  {'DV mean':<28}" + "".join(
        f"{f'{dv_means[lbl]*100:.1f}%':>{col_width}}" for lbl, _ in subsamples)
    print(dv_row)
    print("-" * sep_w)

    rows_out = []
    for var, label in MAIN_COEFS:
        coef_row = f"  {label:<28}"
        se_row   = f"  {'':<28}"
        for sub_label, _ in subsamples:
            model = results[sub_label]
            if var in dropped_in[sub_label]:
                coef_row += f"{'—':>{col_width}}"
                se_row   += f"{'':>{col_width}}"
            elif var in model.params.index:
                coef = model.params[var]
                se = model.bse[var]
                p = model.pvalues[var]
                cell = f"{coef:>8.4f}{stars(p):<4}"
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
        f"{f'{n_obs[lbl]:,}':>{col_width}}" for lbl, _ in subsamples)
    r2_line = f"  {'R-squared':<28}" + "".join(
        f"{f'{results[lbl].rsquared:.3f}':>{col_width}}" for lbl, _ in subsamples)
    fe_line = f"  {'Year + Industry + Counsel FE':<28}" + "".join(
        f"{'Yes':>{col_width}}" for _ in subsamples)
    for line in (n_line, r2_line, fe_line):
        print(line)

    print()
    print("Standard errors clustered by year, in parentheses.")
    print("Em-dash (—) indicates a covariate dropped because it is constant in the subsample.")
    print("* p < 0.10, ** p < 0.05, *** p < 0.01")

    csv_rows = []
    for var, label in MAIN_COEFS:
        for sub_label, _ in subsamples:
            model = results[sub_label]
            if var in dropped_in[sub_label]:
                csv_rows.append({
                    "subsample": sub_label, "variable": label,
                    "coef": np.nan, "se": np.nan, "pval": np.nan,
                    "note": "constant in subsample",
                })
            else:
                csv_rows.append({
                    "subsample": sub_label, "variable": label,
                    "coef": model.params.get(var, np.nan),
                    "se":   model.bse.get(var, np.nan),
                    "pval": model.pvalues.get(var, np.nan),
                    "note": "",
                })
    pd.DataFrame(csv_rows).to_csv(OUTPUT_CSV, index=False)

    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 8: Subsample Regressions — Pr(arbAI = 1)\n")
        f.write("=" * sep_w + "\n")
        f.write(header + "\n")
        f.write(dv_row + "\n")
        f.write("-" * sep_w + "\n")
        for _, coef_row, se_row in rows_out:
            f.write(coef_row + "\n")
            f.write(se_row + "\n")
        f.write("-" * sep_w + "\n")
        for line in (n_line, r2_line, fe_line):
            f.write(line + "\n")
        f.write("\nStandard errors clustered by year, in parentheses.\n")
        f.write("Em-dash (—) = covariate dropped because constant in subsample.\n")
        f.write("* p < 0.10, ** p < 0.05, *** p < 0.01\n")

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
