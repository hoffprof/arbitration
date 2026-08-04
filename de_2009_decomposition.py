"""
What drove the 2009 jump in DE dispute-venue share?

The competing hypotheses are:
  (1) DCAP — Delaware's new arbitration product enacted April 2009.
  (2) Exclusive-forum bylaw movement — companies began writing
      Delaware exclusive forum into their corporate charters/bylaws
      around 2009-2010, pushing fiduciary disputes to Delaware courts.
      This was later validated by Boilermakers v. Chevron in June 2013
      but the contractual practice ramped up earlier.

These predict different decomposition patterns in our data:

  - DCAP would push arbitration deals toward DE seat (a small slice).
  - The bylaw movement would push court-forum deals toward DE
    EXCLUSIVE (cofAI=1) specifically, and would concentrate in
    public-target deals (since exclusive forum bylaws live in
    corporate charters/bylaws).

Tests:
  (A) Decompose DE court forum into exclusive (cofAI=1) vs
      non-exclusive (cofAI=3). If 2009 jump is in cofAI=1 only, the
      bylaw story wins.
  (B) Split DE share by target type (public vs private). If 2009 jump
      is concentrated in public targets, the bylaw story wins.

USAGE:
  python3 de_2009_decomposition.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_TXT = DIR / "de_2009_decomposition.txt"
OUT_CSV = DIR / "de_2009_decomposition.csv"


def prop_diff_test(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    se = np.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
    if se == 0:
        return p2 - p1, float("nan")
    z = (p2 - p1) / se
    pv = 2 * (1 - stats.norm.cdf(abs(z)))
    return p2 - p1, pv


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["arbAI"]  = pd.to_numeric(df["arbAI"], errors="coerce")
    df["cofAI"]  = pd.to_numeric(df["cofAI"], errors="coerce")
    df["year"]   = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df.dropna(subset=["arbAI", "year"]).copy()
    df["arbAI"] = df["arbAI"].astype(int)
    df["year"] = df["year"].astype(int)
    df["is_us_target"] = (df["target_country_combined"] == "United States").astype(int)

    # Restrict to US-target deals with arb=0 + forum known
    # (this isolates the court-forum channel, where the bylaw story would land)
    court = df[(df["arbAI"] == 0) & df["cofAI"].notna() &
               (df["is_us_target"] == 1)].copy()

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 88)
    p("What drove the 2009 DE share jump? Court-forum decomposition (US-target deals)")
    p("=" * 88)
    p(f"Sample: arb=0 + court forum known + US target, N = {len(court):,}")
    p("")

    # ----- Test A: DE exclusive vs DE non-exclusive vs all-DE -----
    p("Test A: Year-by-year share of court-forum cells")
    p(f"  {'Year':<6}{'n':>7}{'DE excl':>10}{'DE n-excl':>12}"
      f"{'all-DE':>9}{'NY':>8}{'CA':>8}{'Other':>8}")
    p("-" * 66)
    rows = []
    for y in range(2000, 2026):
        sub = court[court["year"] == y]
        n = len(sub)
        if n == 0:
            continue
        de_excl  = (sub["cofAI"] == 1).mean() * 100
        de_nexcl = (sub["cofAI"] == 3).mean() * 100
        all_de   = de_excl + de_nexcl
        ny       = (sub["cofAI"] == 2).mean() * 100
        ca       = (sub["cofAI"] == 4).mean() * 100
        other    = (sub["cofAI"] == 0).mean() * 100
        rows.append({"year": y, "n": n,
                     "de_excl_pct": de_excl, "de_nexcl_pct": de_nexcl,
                     "ny_pct": ny, "ca_pct": ca, "other_pct": other})
        marker = "  <- DCAP" if y == 2009 else ""
        p(f"  {y:<6}{n:>7,}{de_excl:>9.1f}%{de_nexcl:>11.1f}%"
          f"{all_de:>8.1f}%{ny:>7.1f}%{ca:>7.1f}%{other:>7.1f}%{marker}")

    # Pre/post 2009 for each cofAI value
    pre  = court[(court["year"] >= 2005) & (court["year"] <= 2008)]
    post = court[(court["year"] >= 2009) & (court["year"] <= 2012)]
    p("")
    p("Pre/post pooled (2005-2008 vs 2009-2012):")
    for val, label in [(1, "DE exclusive (cofAI=1)"),
                       (3, "DE non-exclusive (cofAI=3)"),
                       (2, "New York (cofAI=2)"),
                       (4, "California (cofAI=4)"),
                       (0, "Other / no clause (cofAI=0)")]:
        k1 = int((pre["cofAI"] == val).sum()); n1 = len(pre)
        k2 = int((post["cofAI"] == val).sum()); n2 = len(post)
        p1 = k1/n1; p2 = k2/n2
        diff, pv = prop_diff_test(k1, n1, k2, n2)
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  {label:<32}  pre {p1*100:>5.2f}% (n={n1:,})  "
          f"post {p2*100:>5.2f}% (n={n2:,})  diff {diff*100:+5.2f}pp  p = {pv:.4f}{star}")

    # ----- Test B: DE share split by target type -----
    p("")
    p("=" * 88)
    p("Test B: DE primary-venue share by target type, around 2009")
    p("=" * 88)
    # Reconstruct primary_de on full data, then split by target_type
    seat = df["arb_seat_AI"].astype(str).str.lower()
    df["seat_de"] = seat.str.contains("delaware|wilmington", na=False)
    df["primary_de"] = (
        ((df["arbAI"] == 0) & df["cofAI"].isin([1, 3])) |
        ((df["arbAI"] == 1) & df["seat_de"])
    ).astype(int)
    df["venue_known"] = (
        ((df["arbAI"] == 1) & df["arb_seat_AI"].notna()) |
        ((df["arbAI"] == 0) & df["cofAI"].notna())
    )
    us_known = df[(df["is_us_target"] == 1) & df["venue_known"]].copy()

    for tt_label, tt_filter in [("Public targets", us_known["target_type"] == "public"),
                                  ("Private targets", us_known["target_type"] == "private")]:
        p(f"\n{tt_label}:")
        sub = us_known[tt_filter]
        for window_label, lo, hi in [("Pre  2005-2008", 2005, 2008),
                                       ("Post 2009-2012", 2009, 2012)]:
            w = sub[(sub["year"] >= lo) & (sub["year"] <= hi)]
            n = len(w); k = int(w["primary_de"].sum())
            r = k/n*100 if n else 0
            p(f"  {window_label}: n = {n:>5,}  DE share = {r:>5.2f}%")
        pre_w  = sub[(sub["year"] >= 2005) & (sub["year"] <= 2008)]
        post_w = sub[(sub["year"] >= 2009) & (sub["year"] <= 2012)]
        diff, pv = prop_diff_test(int(pre_w["primary_de"].sum()), len(pre_w),
                                   int(post_w["primary_de"].sum()), len(post_w))
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        p(f"  Diff = {diff*100:+5.2f}pp  p = {pv:.4f}{star}")

    # Public-target detail: DE exclusive vs non-exclusive (the bylaw signal)
    p("")
    p("Public-target deals, court-forum cells around 2009:")
    pub_court = court[court["target_type"] == "public"]
    for window_label, lo, hi in [("Pre  2005-2008", 2005, 2008),
                                   ("Post 2009-2012", 2009, 2012)]:
        w = pub_court[(pub_court["year"] >= lo) & (pub_court["year"] <= hi)]
        n = len(w)
        de_excl  = int((w["cofAI"] == 1).sum())
        de_nexcl = int((w["cofAI"] == 3).sum())
        ny       = int((w["cofAI"] == 2).sum())
        p(f"  {window_label}: n={n:>5,}  DE-excl={de_excl/n*100:>5.2f}%  "
          f"DE-non-excl={de_nexcl/n*100:>5.2f}%  NY={ny/n*100:>5.2f}%")

    # Same for private targets
    p("")
    p("Private-target deals, court-forum cells around 2009:")
    priv_court = court[court["target_type"] == "private"]
    for window_label, lo, hi in [("Pre  2005-2008", 2005, 2008),
                                   ("Post 2009-2012", 2009, 2012)]:
        w = priv_court[(priv_court["year"] >= lo) & (priv_court["year"] <= hi)]
        n = len(w)
        de_excl  = int((w["cofAI"] == 1).sum())
        de_nexcl = int((w["cofAI"] == 3).sum())
        ny       = int((w["cofAI"] == 2).sum())
        p(f"  {window_label}: n={n:>5,}  DE-excl={de_excl/n*100:>5.2f}%  "
          f"DE-non-excl={de_nexcl/n*100:>5.2f}%  NY={ny/n*100:>5.2f}%")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_CSV}")
    p(f"Saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
