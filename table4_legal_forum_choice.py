"""
Table 4: Arbitration Rates by Legal Regime and Forum Choice

Pairwise comparisons of arbitration rates conditional on choice of law
and choice of forum for the three jurisdictions that dominate M&A
contracting: Delaware, New York, and California.

USAGE:
  python3 table4_legal_forum_choice.py

OUTPUT:
  - table4.csv (machine-readable)
  - table4.txt (formatted)
  - prints formatted table to stdout

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - colAI codes: 0=Other, 1=Delaware, 2=New York, 3=California (NaN=no clause)
  - cofAI codes: 0=Other, 1=Delaware exclusive, 2=New York, 3=Delaware
    non-exclusive, 4=California (NaN=no clause)
  - "DE Forum" includes both exclusive (cofAI=1) and non-exclusive (cofAI=3).
  - All rates computed conditional on having a clause (denominator = rows
    with a non-null colAI / cofAI). The paper discusses non-causality and
    self-selection concerns.
"""

from pathlib import Path
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "table4.csv"
OUTPUT_TXT = OUTPUT_DIR / "table4.txt"


def comparison_row(label_a: str, mask_a: pd.Series,
                   label_b: str, mask_b: pd.Series,
                   df: pd.DataFrame) -> dict:
    valid = df["arbAI"].notna()
    a = df[mask_a & valid]
    b = df[mask_b & valid]
    rate_a = (a["arbAI"] == 1).mean() if len(a) else 0.0
    rate_b = (b["arbAI"] == 1).mean() if len(b) else 0.0
    return {
        "Variable": f"{label_a} (versus {label_b})",
        "Difference in Arbitration Uptake":
            f"{rate_a*100:.1f}% ({label_a}) versus "
            f"{rate_b*100:.1f}% ({label_b})",
    }


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)

    # Conditional on having a choice-of-law clause
    has_col = df["colAI"].notna()
    # Conditional on having a choice-of-forum clause
    has_cof = df["cofAI"].notna()

    rows = [
        # Delaware Law
        comparison_row(
            "DE Law", has_col & (df["colAI"] == 1),
            "not DE Law", has_col & (df["colAI"] != 1),
            df,
        ),
        # Delaware Forum (codes 1 and 3 = exclusive + non-exclusive Delaware)
        comparison_row(
            "DE Forum", has_cof & df["cofAI"].isin([1, 3]),
            "not DE Forum", has_cof & ~df["cofAI"].isin([1, 3]),
            df,
        ),
        # New York Law
        comparison_row(
            "NY Law", has_col & (df["colAI"] == 2),
            "not NY Law", has_col & (df["colAI"] != 2),
            df,
        ),
        # New York Forum
        comparison_row(
            "NY Forum", has_cof & (df["cofAI"] == 2),
            "not NY Forum", has_cof & (df["cofAI"] != 2),
            df,
        ),
        # California Law
        comparison_row(
            "CA Law", has_col & (df["colAI"] == 3),
            "not CA Law", has_col & (df["colAI"] != 3),
            df,
        ),
        # California Forum
        comparison_row(
            "CA Forum", has_cof & (df["cofAI"] == 4),
            "not CA Forum", has_cof & (df["cofAI"] != 4),
            df,
        ),
    ]
    table = pd.DataFrame(rows)

    print("=" * 88)
    print("Table 4: Difference in Arbitration Rates by Legal/Forum Choice")
    print("=" * 88)
    width = max(len(r["Variable"]) for _, r in table.iterrows()) + 2
    lines = []
    for _, r in table.iterrows():
        line = f"  {r['Variable']:<{width}} {r['Difference in Arbitration Uptake']}"
        print(line)
        lines.append(line)
    print()
    print("Note: Conditional on the agreement having a choice-of-law / "
          "choice-of-forum clause. Differences are not causal — parties "
          "self-select into jurisdictions.")

    table.to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 4: Difference in Arbitration Rates by Legal/Forum Choice\n")
        f.write("=" * 88 + "\n")
        for line in lines:
            f.write(line + "\n")

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
