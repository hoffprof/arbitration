"""
Selection Follow-up A: Representativeness of the Leaked Private-Private Cell

How representative is the within-EDGAR private-target × private-acquirer
cell of "true" private-private M&A? We cannot answer this directly
(true private-private is unobserved), but we can ask whether the
leaked cell looks similar to the broader private-target population on
observable dimensions where we have ground truth (size, country,
industry, legal regime, consideration, counsel-known rate, time).

If the leaked cell looks broadly similar, treating it as a proxy for
the missing population is defensible. If it differs systematically,
the proxy is less reliable in those specific ways.

USAGE:
  python3 selection_observables.py

OUTPUT:
  - selection_observables.csv  side-by-side comparison table
  - selection_observables.txt  formatted text version
"""

from pathlib import Path
import numpy as np
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUT_CSV = Path(__file__).resolve().parent / "selection_observables.csv"
OUT_TXT = Path(__file__).resolve().parent / "selection_observables.txt"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}


def describe_cell(sub: pd.DataFrame) -> dict:
    n = len(sub)
    price_M = sub["transaction_price_total"] / 1e6
    industry_int = sub["target_industry"].where(sub["target_industry"].notna()).astype("Int64")
    has_country = sub["target_country_combined"].notna()
    year = pd.to_datetime(sub["announce_date"], errors="coerce").dt.year
    return {
        "N": n,
        "arb_rate":                  sub["arbAI"].mean() * 100,
        "deal_size_median_M":        price_M.median(),
        "deal_size_mean_M":          price_M.mean(),
        "pct_size_known":            price_M.notna().mean() * 100,
        "pct_foreign_target":        (has_country & ~sub["target_country_combined"].isin(US_UK_CAN)).mean() * 100,
        "pct_us_target":             (sub["target_country_combined"] == "United States").mean() * 100,
        "pct_country_known":         has_country.mean() * 100,
        "pct_ip_intensive_industry": industry_int.isin(IP_INTENSIVE_NAICS).mean() * 100,
        "pct_industry_known":        sub["target_industry"].notna().mean() * 100,
        "pct_target_pe":             pd.to_numeric(sub["target_pe"], errors="coerce").mean() * 100,
        "pct_acquirer_pe":           pd.to_numeric(sub["acquirer_pe"], errors="coerce").mean() * 100,
        "pct_de_law":                (sub["colAI"] == 1).mean() * 100,
        "pct_ny_law":                (sub["colAI"] == 2).mean() * 100,
        "pct_ca_law":                (sub["colAI"] == 3).mean() * 100,
        "pct_law_known":             sub["colAI"].notna().mean() * 100,
        "pct_de_forum":              sub["cofAI"].isin([1, 3]).mean() * 100,
        "pct_ny_forum":              (sub["cofAI"] == 2).mean() * 100,
        "pct_ca_forum":              (sub["cofAI"] == 4).mean() * 100,
        "pct_forum_known":           sub["cofAI"].notna().mean() * 100,
        "pct_cash_consideration":    (sub["transaction_consideration"] == "cash").mean() * 100,
        "pct_stock_consideration":   (sub["transaction_consideration"] == "stock").mean() * 100,
        "pct_mixed_consideration":   (sub["transaction_consideration"] == "mixed").mean() * 100,
        "pct_counsel_known":         sub["acquirer_counsel_combined"].notna().mean() * 100,
        "year_median":               year.median(),
        "year_mean":                 year.mean(),
        "pct_year_le_2017":          (year <= 2017).mean() * 100,
    }


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    df = df.dropna(subset=["arbAI", "target_type", "acquirer_type"])

    cells = {
        "Pub tgt × Pub acq":  df[(df.target_type == "public")  & (df.acquirer_type == "public")],
        "Pub tgt × Priv acq": df[(df.target_type == "public")  & (df.acquirer_type == "private")],
        "Priv tgt × Pub acq": df[(df.target_type == "private") & (df.acquirer_type == "public")],
        "Priv tgt × Priv acq (LEAKED)": df[(df.target_type == "private") & (df.acquirer_type == "private")],
        "All private targets":  df[df.target_type == "private"],
    }

    stats = {name: describe_cell(sub) for name, sub in cells.items()}
    out = pd.DataFrame(stats)
    out.to_csv(OUT_CSV)

    lines = []
    lines.append("=" * 110)
    lines.append("Selection follow-up A: Observable characteristics of each cell")
    lines.append("=" * 110)
    lines.append("Compare the LEAKED private-private cell against the broader private-target population")
    lines.append("(rightmost column) to assess whether the leaked cell is representative on observables.")
    lines.append("")

    fields = [
        ("N",                        "{:>10,.0f}"),
        ("arb_rate",                 "{:>9.2f}%"),
        ("deal_size_median_M",       "{:>10,.1f}"),
        ("deal_size_mean_M",         "{:>10,.1f}"),
        ("pct_size_known",           "{:>9.1f}%"),
        ("pct_foreign_target",       "{:>9.2f}%"),
        ("pct_us_target",            "{:>9.2f}%"),
        ("pct_country_known",        "{:>9.1f}%"),
        ("pct_ip_intensive_industry","{:>9.2f}%"),
        ("pct_target_pe",            "{:>9.2f}%"),
        ("pct_acquirer_pe",          "{:>9.2f}%"),
        ("pct_de_law",               "{:>9.2f}%"),
        ("pct_ny_law",               "{:>9.2f}%"),
        ("pct_ca_law",               "{:>9.2f}%"),
        ("pct_de_forum",             "{:>9.2f}%"),
        ("pct_ny_forum",             "{:>9.2f}%"),
        ("pct_ca_forum",             "{:>9.2f}%"),
        ("pct_cash_consideration",   "{:>9.2f}%"),
        ("pct_stock_consideration",  "{:>9.2f}%"),
        ("pct_mixed_consideration",  "{:>9.2f}%"),
        ("pct_counsel_known",        "{:>9.1f}%"),
        ("year_median",              "{:>10.0f}"),
        ("year_mean",                "{:>10.1f}"),
        ("pct_year_le_2017",         "{:>9.1f}%"),
    ]

    col_w = 25
    header = " " * 28 + "".join(f"{name:>{col_w}}" for name in cells)
    lines.append(header)
    lines.append("-" * len(header))
    for field, fmt in fields:
        cells_str = []
        for name in cells:
            v = stats[name][field]
            cells_str.append(fmt.format(v) if pd.notna(v) else "       —")
        lines.append(f"  {field:<26}" + "".join(f"{c:>{col_w}}" for c in cells_str))

    txt = "\n".join(lines)
    print(txt)
    OUT_TXT.write_text(txt + "\n")
    print(f"\nSaved: {OUT_CSV}")
    print(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
