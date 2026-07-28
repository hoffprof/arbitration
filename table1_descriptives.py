"""
Table 1: Sample Descriptive Statistics

Produces the descriptive-statistics table for the full dataset
(n = 13,962 merger agreements filed with the SEC, ~year range goes in caption).

USAGE:
  python3 table1_descriptives.py

OUTPUT:
  - Prints formatted table to stdout
  - Writes table1.csv (machine-readable) and table1.txt (formatted)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

VARIABLE NOTES:
  - arb labels: AI-generated strict-rule classification (~97% precision on
    audit). See arb_classifier.py for the classification rubric.
  - target_country: combined (FactSet enrichment for hand-coded subset,
    AI-extracted from agreement recitals for the rest; see extract_metadata.py).
  - Civil-law classification follows LLSV (La Porta-Lopez-de-Silanes-Shleifer-
    Vishny) legal origins literature: countries with French, German, or
    Scandinavian civil-law tradition; excludes common-law jurisdictions
    (US/UK/Canada/Australia/NZ/Ireland/India/Singapore/HK/Israel/Bermuda/
    Cayman/BVI etc.). Israel classified as common law per LLSV.
  - Cross-border = target country differs from acquirer country (both required).
  - Deal size from `transaction_price_total` (raw USD, divided by 1M to report
    in $M). 87% coverage; missing values excluded from the mean/median.
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_DIR / "table1.csv"
OUTPUT_TXT = OUTPUT_DIR / "table1.txt"

# Civil-law countries — LLSV legal-origins classification (French/German/
# Scandinavian civil law). Common-law jurisdictions excluded. Israel listed
# as common law per LLSV.
CIVIL_LAW_COUNTRIES = {
    # French civil law
    "France", "Italy", "Spain", "Belgium", "Netherlands", "Luxembourg",
    "Portugal", "Greece",
    "Brazil", "Mexico", "Argentina", "Chile", "Colombia", "Peru",
    "Venezuela", "Uruguay", "Ecuador", "Costa Rica", "Panama",
    "Morocco", "Tunisia", "Algeria", "Egypt",
    # German civil law
    "Germany", "Austria", "Switzerland",
    "Japan", "South Korea", "Taiwan",
    # Scandinavian civil law
    "Sweden", "Norway", "Denmark", "Finland", "Iceland",
    # Other civil-law jurisdictions
    "Poland", "Czech Republic", "Hungary", "Slovakia", "Slovenia",
    "Croatia", "Romania", "Bulgaria", "Estonia", "Latvia", "Lithuania",
    "Russia", "Ukraine", "Belarus", "Turkey",
    "China", "Indonesia", "Thailand", "Vietnam", "Philippines",
    "United Arab Emirates", "Saudi Arabia", "Lebanon", "Jordan",
}

# Common-law jurisdictions for the "US/Canadian/UK Targets" row
US_CAN_UK = {"United States", "Canada", "United Kingdom"}


# ---------------------------------------------------------------------------
# Helper for formatting table rows
# ---------------------------------------------------------------------------
def fmt_count_pct(numerator: int, denominator: int) -> str:
    """Format as 'N (XX.X%)' against a stated denominator."""
    if denominator == 0:
        return f"{numerator} (—)"
    return f"{numerator:,} ({numerator/denominator*100:.1f}%)"


def fmt_mean_sd(series: pd.Series, decimals: int = 0) -> str:
    s = series.dropna()
    if len(s) == 0:
        return "—"
    return f"{s.mean():,.{decimals}f} (sd {s.std():,.{decimals}f})"


def fmt_median(series: pd.Series, decimals: int = 0) -> str:
    s = series.dropna()
    if len(s) == 0:
        return "—"
    return f"{s.median():,.{decimals}f}"


# ---------------------------------------------------------------------------
# Row computations (each function returns (label, value_string, raw_count, denom))
# ---------------------------------------------------------------------------
def row_number_of_deals(df: pd.DataFrame):
    n = len(df)
    return ("Number of Deals", f"{n:,}", n, n)


def row_mean_deal_size(df: pd.DataFrame):
    price_m = df["transaction_price_total"] / 1_000_000
    return ("Average Deal Size (M) (sd)", fmt_mean_sd(price_m, 0),
            int(price_m.notna().sum()), len(df))


def row_median_deal_size(df: pd.DataFrame):
    price_m = df["transaction_price_total"] / 1_000_000
    return ("Median Deal Size (M)", fmt_median(price_m, 0),
            int(price_m.notna().sum()), len(df))


def row_total_arbitration(df: pd.DataFrame):
    n = int((df["arbAI"] == 1).sum())
    d = int(df["arbAI"].notna().sum())
    return (f"Total Whole Deal Arbitration (% of n={d:,} coded)",
            fmt_count_pct(n, d), n, d)


def row_narrow_arbitration(df: pd.DataFrame):
    n = int((df["arbAI_narrow"] == 1).sum())
    d = int(df["arbAI_narrow"].notna().sum())
    return (f"Narrow Carve-Out Arbitration (% of n={d:,} coded)",
            fmt_count_pct(n, d), n, d)


def row_non_us_targets(df: pd.DataFrame):
    """Non-US = target country KNOWN and not the United States.

    NOT the complement of the US/Can/UK row: the 416 Canadian and 269 UK
    targets are counted here as well. The paper's foreign-target cut is the
    separate 'non-US/UK/Canada' split (Table 3 row 3; Table 7/8 'Target is
    foreign (non US/UK/CA)'). Base = deals with a known target country
    (13,481); the 481 deals with no country are excluded, not assumed US."""
    country = df["target_country_combined"]
    have = country.notna()
    non_us = int(((country != "United States") & have).sum())
    return ("Non-US Targets (% of known-country deals)",
            fmt_count_pct(non_us, int(have.sum())),
            non_us, int(have.sum()))


def row_us_can_uk_targets(df: pd.DataFrame):
    """US/Canadian/UK = the common-law-jurisdiction cut. Its TRUE complement
    is the foreign 'non-US/UK/Canada' row (Table 3 row 3; Table 7/8 'Target is
    foreign'), NOT the 'Non-US Targets' row above (which double-counts UK &
    Canada). Independently corroborated by foreign_target_period.csv
    (US/UK/CA = 6,153 + 6,047 = 12,200). Base = known-country deals (13,481)."""
    country = df["target_country_combined"]
    have = country.notna()
    in_set = int(country.isin(US_CAN_UK).sum())
    return ("US/Canadian/UK Targets (% of known-country deals)",
            fmt_count_pct(in_set, int(have.sum())),
            in_set, int(have.sum()))


def row_civil_law_targets(df: pd.DataFrame):
    country = df["target_country_combined"]
    have = country.notna()
    civil = int(country.isin(CIVIL_LAW_COUNTRIES).sum())
    return ("Civil Law Targets (%)", fmt_count_pct(civil, int(have.sum())),
            civil, int(have.sum()))


def row_cross_border(df: pd.DataFrame):
    """Cross-border = target country differs from acquirer country.
    Denominator restricted to rows where BOTH countries are known."""
    tc = df["target_country_combined"]
    ac = df["acquirer_country_combined"]
    both = tc.notna() & ac.notna()
    cross = int((both & (tc != ac)).sum())
    n_both = int(both.sum())
    # CAVEAT: acquirer country is populated for only ~5,997/13,962 deals
    # (~43%). This rate is conditional on that ~43% subsample and is NOT
    # comparable to the 13,481/13,962-based rows. Same both-known rule as
    # table6_main_regression.py:103-110; cf. table6.txt col (8) (N=4,478).
    return (f"Cross-Border Target (% of deals with both countries known; "
            f"n={n_both:,})",
            fmt_count_pct(cross, n_both), cross, n_both)


def row_delaware_law(df: pd.DataFrame):
    """% of deals with a choice-of-law clause where the law is Delaware."""
    has_law = df["colAI"].notna()  # any choice-of-law value (0/1/2/3) means a clause exists
    de = int((df["colAI"] == 1).sum())
    return ("Delaware Law Choice (% of those choosing law)",
            fmt_count_pct(de, int(has_law.sum())), de, int(has_law.sum()))


def row_delaware_forum(df: pd.DataFrame):
    """% of deals with a choice-of-forum clause where the forum is Delaware
    (codes 1 = exclusive Delaware, 3 = non-exclusive Delaware)."""
    has_forum = df["cofAI"].notna()
    de = int(df["cofAI"].isin([1, 3]).sum())
    return ("Delaware Forum Choice (% of those choosing forum)",
            fmt_count_pct(de, int(has_forum.sum())), de, int(has_forum.sum()))


def row_pe_target(df: pd.DataFrame):
    """PE-owned target = target_pe == 1. Base = deals with PE status known
    (13,444); the 518 missing rows are genuinely unknown and excluded, NOT
    assumed non-PE (diluting to /13,962 would understate the share as 15.0%).
    Coverage corroborated by appendix_A_variables.md:30 (96.29%, 518 missing)."""
    n = int((df["target_pe"] == 1).sum())
    d = int(df["target_pe"].notna().sum())
    return (f"PE-Owned Target (% of deals with PE status known; n={d:,})",
            fmt_count_pct(n, d), n, d)


def row_public_target(df: pd.DataFrame):
    """Public target = target_type == 'public'. Base = deals with target
    type known (13,942; only 20 missing, so /13,962 gives the same 43.1%).
    Count independently corroborated by table2.txt (Public Target 6,013)."""
    n = int((df["target_type"] == "public").sum())
    d = int(df["target_type"].notna().sum())
    return (f"Public Targets (% of deals with target type known; n={d:,})",
            fmt_count_pct(n, d), n, d)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_table(df: pd.DataFrame) -> pd.DataFrame:
    # Civil Law Targets is computed but not shown in Table 1 (moved to Table 3
    # discussion). Cross-Border is the more useful descriptive here.
    rows = [
        row_number_of_deals(df),
        row_mean_deal_size(df),
        row_median_deal_size(df),
        row_total_arbitration(df),
        row_narrow_arbitration(df),
        row_non_us_targets(df),
        row_us_can_uk_targets(df),
        row_cross_border(df),
        row_delaware_law(df),
        row_delaware_forum(df),
        row_pe_target(df),
        row_public_target(df),
    ]
    return pd.DataFrame(rows, columns=["Variable", "Value", "Count", "Denominator"])


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    table = build_table(df)

    # Console formatting
    print("=" * 78)
    print("Table 1: Sample Descriptive Statistics")
    print("=" * 78)
    # Two-column print: Variable / Value
    width_var = max(len(r["Variable"]) for _, r in table.iterrows()) + 2
    for _, r in table.iterrows():
        print(f"  {r['Variable']:<{width_var}} {r['Value']:>20}")
    print()
    print(f"Note: Universe = {len(df):,} agreements. Each percentage is taken "
          f"over the denominator stated in its row label (full sample unless "
          f"a conditional base is shown). 'Non-US' and 'US/Canadian/UK' are "
          f"NOT complementary — UK & Canadian targets fall in both; the "
          f"paper's foreign-target cut is the separate non-US/UK/Canada split.")

    # Save outputs
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_TXT, "w") as f:
        f.write("Table 1: Sample Descriptive Statistics\n")
        f.write("=" * 78 + "\n")
        for _, r in table.iterrows():
            f.write(f"  {r['Variable']:<{width_var}} {r['Value']:>20}\n")
    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
