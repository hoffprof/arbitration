"""
Verify the "Chancery default" subset claim from the paper.

Original paper text:
  "a sample that only looked at deals between domestic companies choosing
   Delaware law and using Chancery as a backup forum—amounting to more than
   half of our total data—would find a rate of arbitration of around 2.8%."

This script computes the arbitration rate within that subset using the
expanded dataset (13,962 rows) and AI-generated strict-rule arb labels.

Three operational definitions are reported because "domestic companies" is
ambiguous in the original text:
  A: Target country = United States, DE Law, DE Forum (incl. non-exclusive)
  B: Target country = United States, DE Law, DE Forum EXCLUSIVE only
  C: Target AND acquirer = United States, DE Law, DE Forum (most stringent;
     limited by acquirer-country coverage)

USAGE:
  python3 verify_de_subset.py

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

OUTPUT:
  - verify_de_subset.csv  (subset_definition, n, pct_of_total, arb_count, arb_rate)
  - prints summary to stdout
"""

from pathlib import Path
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "verify_de_subset.csv"


def subset_stats(label: str, mask: pd.Series, df: pd.DataFrame, N_total: int) -> dict:
    sub = df[mask & df["arbAI"].notna()]
    n = len(sub)
    arb = int((sub["arbAI"] == 1).sum())
    return {
        "definition": label,
        "n": n,
        "pct_of_total": f"{n/N_total*100:.1f}%",
        "arb_count": arb,
        "arb_rate": f"{arb/n*100:.2f}%" if n else "—",
    }


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    N = len(df)

    rows = [
        subset_stats(
            "A: Target=US, DE Law, DE Forum (excl. or non-excl.)",
            (df["target_country_combined"] == "United States")
            & (df["colAI"] == 1)
            & df["cofAI"].isin([1, 3]),
            df, N,
        ),
        subset_stats(
            "B: Target=US, DE Law, DE Forum EXCLUSIVE only",
            (df["target_country_combined"] == "United States")
            & (df["colAI"] == 1)
            & (df["cofAI"] == 1),
            df, N,
        ),
        subset_stats(
            "C: Both target AND acquirer = US, DE Law, DE Forum (acq. coverage ~6k)",
            (df["target_country_combined"] == "United States")
            & (df["acquirer_country_combined"] == "United States")
            & (df["colAI"] == 1)
            & df["cofAI"].isin([1, 3]),
            df, N,
        ),
    ]

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False)

    print("=" * 88)
    print("Verification: Domestic / DE Law / DE Forum 'Chancery Default' Subset")
    print("=" * 88)
    print(f"Total deals: {N:,}\n")
    for r in rows:
        print(f"  {r['definition']}")
        print(f"    n = {r['n']:>6,}   ({r['pct_of_total']} of total)   "
              f"arb=1 rows: {r['arb_count']}   arb rate: {r['arb_rate']}")
        print()

    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
