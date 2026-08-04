"""
Appendix: Arbitration Rate by NAICS 3-Digit Industry

Quick descriptive check on whether the "IP/confidentiality drives arbitration"
theory has visual support before adding `target_is_ip_intensive` to the main
regression. Computes arb rates for each 3-digit NAICS industry, marks
IP-intensive industries, and reports aggregate IP-intensive vs not-IP-intensive
arb rates.

USAGE:
  python3 appendix_arb_by_industry.py

OUTPUT:
  - arb_by_industry.csv (full table)
  - prints top-25 industries by deal count to stdout

NOTES:
  - target_industry from FactSet/pandects = 3-digit NAICS code.
  - IP-intensive industries defined as: 325 (Chemicals/Pharma), 334 (Computer
    & Electronics), 511 (Publishing/Software), 517 (Telecom), 518 (Data
    Processing), 541 (Prof./Sci./Technical Services), 339 (Misc Mfg incl.
    Medical Devices), 621 (Ambulatory Health). This is a defensible but
    inclusive list — narrower lists (e.g., software + pharma only) would
    further sharpen the IP signal.
"""

from pathlib import Path
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_CSV = Path(__file__).resolve().parent / "arb_by_industry.csv"

# NAICS 3-digit code → label (subset; covers all common M&A codes)
NAICS_LABELS = {
    211: "Oil & Gas Extraction",
    212: "Mining (excl. Oil & Gas)",
    221: "Utilities",
    236: "Construction of Buildings",
    237: "Heavy & Civil Engineering Construction",
    238: "Specialty Trade Contractors",
    311: "Food Manufacturing",
    312: "Beverage & Tobacco Mfg",
    315: "Apparel Manufacturing",
    321: "Wood Product Mfg",
    322: "Paper Manufacturing",
    323: "Printing & Related Services",
    324: "Petroleum & Coal Mfg",
    325: "Chemical Mfg (incl. Pharma)",
    326: "Plastics & Rubber Mfg",
    327: "Nonmetallic Mineral Mfg",
    331: "Primary Metal Mfg",
    332: "Fabricated Metal Mfg",
    333: "Machinery Manufacturing",
    334: "Computer & Electronic Mfg",
    335: "Electrical Equipment Mfg",
    336: "Transportation Equipment Mfg",
    337: "Furniture Manufacturing",
    339: "Misc Mfg (incl. Medical Devices)",
    423: "Wholesale Trade (Durable)",
    424: "Wholesale Trade (Nondurable)",
    441: "Motor Vehicle Dealers",
    442: "Furniture & Home Furnishings Stores",
    443: "Electronics & Appliance Stores",
    444: "Building Material Stores",
    445: "Food & Beverage Stores",
    446: "Health & Personal Care Stores",
    447: "Gasoline Stations",
    448: "Clothing Stores",
    451: "Sporting Goods Stores",
    452: "General Merchandise Stores",
    453: "Misc Retailers",
    454: "Nonstore Retailers",
    481: "Air Transportation",
    482: "Rail Transportation",
    483: "Water Transportation",
    484: "Truck Transportation",
    485: "Transit Ground Passenger Transportation",
    486: "Pipeline Transportation",
    488: "Support Activities for Transportation",
    492: "Couriers & Messengers",
    493: "Warehousing & Storage",
    511: "Publishing (incl. Software)",
    512: "Motion Picture & Sound Recording",
    515: "Broadcasting",
    517: "Telecommunications",
    518: "Data Processing & Hosting",
    519: "Other Information Services",
    521: "Monetary Authorities (Central Bank)",
    522: "Credit Intermediation (Banks)",
    523: "Securities & Commodity Contracts",
    524: "Insurance Carriers",
    525: "Funds, Trusts, Financial Vehicles",
    531: "Real Estate",
    532: "Rental & Leasing Services",
    533: "Lessors of Nonfinancial Intangibles",
    541: "Professional, Scientific, Technical Services",
    551: "Management of Companies & Enterprises",
    561: "Administrative & Support Services",
    562: "Waste Management & Remediation",
    611: "Educational Services",
    621: "Ambulatory Health Care",
    622: "Hospitals",
    623: "Nursing & Residential Care",
    624: "Social Assistance",
    711: "Performing Arts & Spectator Sports",
    712: "Museums, Historical Sites",
    713: "Amusement, Gambling, Recreation",
    721: "Accommodation",
    722: "Food Services & Drinking Places",
    811: "Repair & Maintenance",
    812: "Personal & Laundry Services",
    813: "Religious, Civic, Professional Orgs",
    814: "Private Households",
}

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    valid = df[df["target_industry"].notna() & df["arbAI"].notna()].copy()
    valid["target_industry"] = valid["target_industry"].astype(int)
    valid["arbAI"] = valid["arbAI"].astype(int)

    print(f"Total rows with industry + arbAI: {len(valid):,}\n")

    # Per-industry stats
    g = valid.groupby("target_industry")["arbAI"].agg(["count", "sum"]).rename(
        columns={"count": "n", "sum": "arb_count"})
    g["arb_rate"] = g["arb_count"] / g["n"]
    g = g.reset_index()
    g["label"] = g["target_industry"].apply(
        lambda c: NAICS_LABELS.get(int(c), "(unknown)"))
    g["is_ip_intensive"] = g["target_industry"].isin(IP_INTENSIVE_NAICS)

    # Top 25 industries by deal count
    top25 = g.sort_values("n", ascending=False).head(25)
    print("=" * 90)
    print("Top 25 industries by deal count — arb rate")
    print("=" * 90)
    print(f"  {'NAICS':>5} {'Label':<46} {'n':>5} {'arb=1':>6} {'rate':>7}  IP?")
    for _, r in top25.iterrows():
        ip = "★" if r["is_ip_intensive"] else ""
        print(f"  {int(r['target_industry']):>5} {r['label'][:46]:<46} "
              f"{int(r['n']):>5} {int(r['arb_count']):>6} "
              f"{r['arb_rate']*100:>6.1f}%  {ip}")

    # Aggregate IP-intensive vs not
    ip_mask = valid["target_industry"].isin(IP_INTENSIVE_NAICS)
    print()
    print("=" * 90)
    print("IP-intensive industries vs all others")
    print("=" * 90)
    for label, subset in [("IP-intensive (★)", valid[ip_mask]),
                           ("Not IP-intensive", valid[~ip_mask])]:
        n = len(subset)
        arb = int(subset["arbAI"].sum())
        rate = arb / n if n else 0
        print(f"  {label:<25} n={n:>6,}  arb=1: {arb:>5}  rate: {rate*100:>5.1f}%")

    # Difference
    ip_rate = valid[ip_mask]["arbAI"].mean()
    nip_rate = valid[~ip_mask]["arbAI"].mean()
    print(f"\n  Difference: {(ip_rate - nip_rate)*100:+.1f}pp")

    # Top 10 by arb rate (with n≥50)
    high_arb = g[g["n"] >= 50].sort_values("arb_rate", ascending=False).head(10)
    print()
    print("=" * 90)
    print("Top 10 industries by ARB RATE (filtered to industries with ≥ 50 deals)")
    print("=" * 90)
    print(f"  {'NAICS':>5} {'Label':<46} {'n':>5} {'rate':>7}  IP?")
    for _, r in high_arb.iterrows():
        ip = "★" if r["is_ip_intensive"] else ""
        print(f"  {int(r['target_industry']):>5} {r['label'][:46]:<46} "
              f"{int(r['n']):>5} {r['arb_rate']*100:>6.1f}%  {ip}")

    g.sort_values("n", ascending=False).to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
