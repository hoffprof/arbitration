"""
Table 2: Arbitration Incidence by Target Type and Deal Size

Reports the count and arbitration rate for two key partitions of the data:
  - Target public/private status (target_type)
  - Deal size bucket (< $100M / $100M-$1B / > $1B)

This table appears in the paper right after the time-trend / composition
discussion, illustrating the largest within-sample drivers of arb-rate
variation.

USAGE:
  python3 table2_arb_by_type_and_size.py

OUTPUT:
  - table2.csv  (machine-readable)
  - table2.txt  (formatted)
  - prints formatted table to stdout

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - arbAI = AI-generated strict-rule arbitration label (~97% precision per audit).
  - target_type from FactSet/pandects metadata (100% coverage).
  - Deal size from transaction_price_total / 1M (87% coverage; missing dropped
    from the size partition only).
"""

from pathlib import Path
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "table2.csv"
OUTPUT_TXT = OUTPUT_DIR / "table2.txt"

SIZE_BUCKETS = [
    ("< $100M Deal",  lambda m: m < 100),
    ("$100M-$1B Deal", lambda m: (m >= 100) & (m < 1_000)),
    ("> $1B Deal",     lambda m: m >= 1_000),
]


def row(label: str, mask: pd.Series, df: pd.DataFrame):
    sub = df[mask & df["arbAI"].notna()]
    n = len(sub)
    arb = int((sub["arbAI"] == 1).sum())
    rate = arb / n if n else 0.0
    return (label, f"{n:,} / {rate*100:.1f}%", n, arb)


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["price_M"] = df["transaction_price_total"] / 1_000_000

    rows = []
    # Target-type partition
    rows.append(row("Private Target", df["target_type"] == "private", df))
    rows.append(row("Public Target",  df["target_type"] == "public",  df))
    # Deal-size partition (drop rows without price)
    has_price = df["price_M"].notna()
    for label, criterion in SIZE_BUCKETS:
        rows.append(row(label, criterion(df["price_M"]) & has_price, df))

    table = pd.DataFrame(rows, columns=["Type", "Deals / Arbitration Rate",
                                          "_n", "_arb"])

    # Console + file output
    print("=" * 78)
    print("Table 2: Arbitration Incidence by Target Type and Deal Size")
    print("=" * 78)
    width = max(len(r["Type"]) for _, r in table.iterrows()) + 2
    lines = []
    for _, r in table.iterrows():
        line = f"  {r['Type']:<{width}} {r['Deals / Arbitration Rate']:>22}"
        print(line)
        lines.append(line)

    table[["Type", "Deals / Arbitration Rate"]].to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 2: Arbitration Incidence by Target Type and Deal Size\n")
        f.write("=" * 78 + "\n")
        for line in lines:
            f.write(line + "\n")

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
