"""
Figure 3: Compositional Decomposition of Arbitration Rates Over Time

Two-panel figure designed to explain the apparent rise in M&A arbitration
incidence over time as a compositional artifact rather than a real shift.

  Panel A: Sample composition over time. Stacked area chart showing the
           share of each year's announced deals with a private vs public
           target. Demonstrates that the data composition has shifted
           toward private-target deals in more recent years.

  Panel B: Arbitration rates over time, computed separately for private
           targets, public targets, and overall (all deals). Visually
           shows that within-stratum rates are stable while the overall
           rate moves — therefore the aggregate trend is compositional.

USAGE:
  python3 figure3_composition_story.py

OUTPUT:
  - figure3_composition_story.pdf  (vector for paper)
  - figure3_composition_story.png  (raster for preview)
  - figure3_panelA_data.csv        (composition shares by year)
  - figure3_panelB_data.csv        (arb rates by year × stratum)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - Year derived from `announce_date`.
  - Public/private from `target_type` (pandects/FactSet metadata, ~100% coverage).
  - 2000-2026 range; 2026 is a partial year (deals announced through May),
    included per the paper's endpoint policy so the figure matches the text.
  - Drops years with fewer than MIN_N_PER_YEAR deals in a given stratum.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = OUTPUT_DIR / "figure3_composition_story.pdf"
OUTPUT_PNG = OUTPUT_DIR / "figure3_composition_story.png"
OUTPUT_PANEL_A_CSV = OUTPUT_DIR / "figure3_panelA_data.csv"
OUTPUT_PANEL_B_CSV = OUTPUT_DIR / "figure3_panelB_data.csv"

YEAR_MIN = 2000
YEAR_MAX = 2026  # partial year (through May); included per endpoint policy
MIN_N_PER_YEAR = 30


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def yearly_arb_rate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("year")["arbAI"].agg(["sum", "count"]).rename(
        columns={"sum": "k", "count": "n"})
    g["rate"] = g["k"] / g["n"]
    cis = [wilson_ci(int(k), int(n)) for k, n in zip(g["k"], g["n"])]
    g["ci_lo"] = [c[0] for c in cis]
    g["ci_hi"] = [c[1] for c in cis]
    return g.reset_index()


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    df = df[
        df["year"].notna() & df["arbAI"].notna() & df["target_type"].notna()
        & (df["year"] >= YEAR_MIN) & (df["year"] <= YEAR_MAX)
    ].copy()
    df["year"] = df["year"].astype(int)
    df["arbAI"] = df["arbAI"].astype(int)

    # === Panel A: composition shares by year ===
    comp = df.groupby(["year", "target_type"]).size().unstack(fill_value=0)
    if "private" not in comp.columns: comp["private"] = 0
    if "public" not in comp.columns:  comp["public"] = 0
    comp["total"] = comp["private"] + comp["public"]
    comp = comp[comp["total"] >= MIN_N_PER_YEAR].copy()
    comp["pct_private"] = comp["private"] / comp["total"] * 100
    comp["pct_public"] = comp["public"] / comp["total"] * 100
    comp = comp.reset_index()

    # === Panel B: arb rates by year × stratum ===
    overall = yearly_arb_rate(df).rename(columns={"k": "k_all", "n": "n_all",
                                                    "rate": "rate_all",
                                                    "ci_lo": "ci_lo_all",
                                                    "ci_hi": "ci_hi_all"})
    private = yearly_arb_rate(df[df["target_type"] == "private"]).rename(
        columns={"k": "k_priv", "n": "n_priv", "rate": "rate_priv",
                 "ci_lo": "ci_lo_priv", "ci_hi": "ci_hi_priv"})
    public_ = yearly_arb_rate(df[df["target_type"] == "public"]).rename(
        columns={"k": "k_pub", "n": "n_pub", "rate": "rate_pub",
                 "ci_lo": "ci_lo_pub", "ci_hi": "ci_hi_pub"})
    panel_b = overall.merge(private, on="year", how="outer").merge(
        public_, on="year", how="outer").sort_values("year")
    panel_b = panel_b[(panel_b["n_priv"] >= MIN_N_PER_YEAR) &
                        (panel_b["n_pub"]  >= MIN_N_PER_YEAR)].reset_index(drop=True)

    # ---- Plotting ----
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    })
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    # ----- Panel A: composition stacked area -----
    years_a = comp["year"].values
    axA.fill_between(years_a, 0, comp["pct_private"], color="0.25",
                     edgecolor="none", alpha=0.85)
    axA.fill_between(years_a, comp["pct_private"],
                     comp["pct_private"] + comp["pct_public"],
                     color="0.75", edgecolor="none", alpha=0.85)
    # In-plot labels
    mid_priv = comp["pct_private"].iloc[len(comp) // 2] / 2
    mid_pub  = comp["pct_private"].iloc[len(comp) // 2] + comp["pct_public"].iloc[len(comp) // 2] / 2
    label_year = comp["year"].iloc[len(comp) // 2]
    axA.text(label_year, mid_priv, "Private targets",
             color="white", ha="center", va="center", fontsize=11, fontweight="bold")
    axA.text(label_year, mid_pub, "Public targets",
             color="black", ha="center", va="center", fontsize=11, fontweight="bold")
    axA.set_ylabel("Share of deals (%)")
    axA.set_ylim(0, 100)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_title("Panel A. Sample Composition by Year",
                  loc="left", fontsize=11, pad=8, fontweight="bold")

    # ----- Panel B: arb rates -----
    years_b = panel_b["year"].values
    # Private target — solid dark
    axB.plot(years_b, panel_b["rate_priv"] * 100,
             color="0.20", linestyle="-", linewidth=1.8,
             marker="o", markersize=3, label="Private targets")
    # Public target — dashed light
    axB.plot(years_b, panel_b["rate_pub"] * 100,
             color="0.55", linestyle="--", linewidth=1.5,
             marker="s", markersize=3, label="Public targets")
    # Overall — heavy black
    axB.plot(years_b, panel_b["rate_all"] * 100,
             color="black", linestyle="-", linewidth=2.4,
             marker="", label="All deals (overall)")
    axB.set_ylabel("% of deals with whole-contract arbitration")
    axB.set_xlabel("Year of Announcement")
    axB.set_ylim(0, max(20, (panel_b["rate_priv"].max() * 100) * 1.15))
    axB.set_title("Panel B. Within-Stratum vs. Overall Arbitration Rates",
                  loc="left", fontsize=11, pad=8, fontweight="bold")
    axB.grid(True, axis="y", alpha=0.25, linestyle=":")
    # Direct labels at right end of each line
    last = panel_b.iloc[-1]
    x_label = last["year"] + 0.3
    axB.text(x_label, last["rate_priv"] * 100, "Private",
             va="center", fontsize=9, color="0.20")
    axB.text(x_label, last["rate_pub"] * 100, "Public",
             va="center", fontsize=9, color="0.55")
    axB.text(x_label, last["rate_all"] * 100, "Overall",
             va="center", fontsize=9, color="black", fontweight="bold")

    # X ticks every 5 years
    xticks = list(range(YEAR_MIN, YEAR_MAX + 1, 5))
    # only add a terminal tick if it won't collide with the last 5-year tick
    if YEAR_MAX not in xticks and YEAR_MAX - xticks[-1] >= 2:
        xticks.append(YEAR_MAX)
    axB.set_xticks(xticks)
    axB.set_xlim(YEAR_MIN - 0.5, YEAR_MAX + 2.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_PDF)
    plt.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)

    # Save underlying data
    comp.to_csv(OUTPUT_PANEL_A_CSV, index=False)
    panel_b.to_csv(OUTPUT_PANEL_B_CSV, index=False)

    # Console summary
    print("=" * 78)
    print("Figure 3: Compositional Decomposition of Arb Rates over Time")
    print("=" * 78)
    print(f"  Year range: {YEAR_MIN}-{YEAR_MAX}")
    print(f"  Total observations: {len(df):,}")
    print()
    print("Panel A: Composition shift in private-target share")
    print(f"  Earliest year ({comp['year'].iloc[0]}):  {comp['pct_private'].iloc[0]:.1f}% private")
    print(f"  Latest year   ({comp['year'].iloc[-1]}): {comp['pct_private'].iloc[-1]:.1f}% private")
    delta = comp['pct_private'].iloc[-1] - comp['pct_private'].iloc[0]
    print(f"  Change:                {delta:+.1f}pp")
    print()
    print("Panel B: Arb rate change (early → late) by stratum")
    early = panel_b[panel_b["year"] <= 2010]
    late  = panel_b[panel_b["year"] >= 2016]
    for col, name in [("rate_priv", "Private"), ("rate_pub", "Public"), ("rate_all", "Overall")]:
        if col == "rate_priv":
            n_e, n_l = early["n_priv"].sum(), late["n_priv"].sum()
            k_e, k_l = early["k_priv"].sum(), late["k_priv"].sum()
        elif col == "rate_pub":
            n_e, n_l = early["n_pub"].sum(), late["n_pub"].sum()
            k_e, k_l = early["k_pub"].sum(), late["k_pub"].sum()
        else:
            n_e, n_l = early["n_all"].sum(), late["n_all"].sum()
            k_e, k_l = early["k_all"].sum(), late["k_all"].sum()
        r_e = k_e / max(1, n_e) * 100
        r_l = k_l / max(1, n_l) * 100
        print(f"  {name:>8s}:  early {r_e:>5.1f}% (n={n_e:>5})  →  late {r_l:>5.1f}% (n={n_l:>5})  Δ={r_l - r_e:+.1f}pp")

    print(f"\nSaved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
