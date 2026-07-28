"""
Table 5 + Figure 4: Law Firm Patterns in Arbitration

Computes per-firm deal counts and arbitration rates from the merged
counsel data (target_counsel_combined + acquirer_counsel_combined).
Produces:

  Table 5: top firms by arb rate (among firms with ≥ MIN_N deals) AND
           top 5 acquirer-side firms by deal count with their arb rates.

  Figure 4: scatter of firm-deal-count (log scale) vs firm-arb-rate,
            illustrating the "more repeat play → less arbitration" pattern.

USAGE:
  python3 table5_counsel_patterns.py

OUTPUT:
  - table5.csv                            (firm-level stats for cited firms)
  - table5_full_firm_list.csv             (all firms with n ≥ MIN_N)
  - figure4_firm_scatter.{pdf,png}
  - figure4_firm_data.csv                 (data behind scatter)

INPUTS:
  - classifier_out/merged_output_with_AI_metadata.csv

NOTES:
  - "Deal involvement" = a firm appears as target_counsel OR acquirer_counsel
    on a given deal. If a firm represents both sides of one deal (rare), it
    counts twice for total involvement count but the deal-rate is computed
    consistently.
  - Uses canonicalized counsel columns (target_counsel_combined,
    acquirer_counsel_combined), which prefer FactSet/pandects names where
    available and fall back to fuzzy-matched AI extractions otherwise.
  - MIN_N_FOR_RATES = 10 — minimum deal involvements before a per-firm rate
    is reported (avoids singleton firms dominating).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
TABLE5_CSV = OUTPUT_DIR / "table5.csv"
TABLE5_FULL_CSV = OUTPUT_DIR / "table5_full_firm_list.csv"
FIGURE4_PDF = OUTPUT_DIR / "figure4_firm_scatter.pdf"
FIGURE4_PNG = OUTPUT_DIR / "figure4_firm_scatter.png"
FIGURE4_CSV = OUTPUT_DIR / "figure4_firm_data.csv"

MIN_N_FOR_RATES = 10
MIN_N_FOR_SCATTER = 10

# Firm-name canonicalization: the hand-curated map lives in
# counsel_canonical.py (audit-approved; includes the A&O Shearman ->
# Allen & Overy treatment the paper discloses). Multi-firm strings
# ("X; Y") are split so each firm is credited with the deal.
from counsel_canonical import all_firms


def build_firm_stats(df: pd.DataFrame, side: str | None = None) -> pd.DataFrame:
    """Build per-firm DEAL counts and arb rates.

    side=None: combine target + acquirer sides
    side="target":   target counsel only
    side="acquirer": acquirer counsel only

    A deal counts once per firm no matter how it is involved: if the same
    firm appears on both sides of a deal (or twice within one multi-firm
    string), it still contributes a single deal to that firm's n.
    """
    if side == "target":
        pairs = df[["target_counsel_combined", "arbAI"]].rename(
            columns={"target_counsel_combined": "firm"}).copy()
        pairs["deal_id"] = df.index
    elif side == "acquirer":
        pairs = df[["acquirer_counsel_combined", "arbAI"]].rename(
            columns={"acquirer_counsel_combined": "firm"}).copy()
        pairs["deal_id"] = df.index
    else:
        a = df[["target_counsel_combined", "arbAI"]].rename(
            columns={"target_counsel_combined": "firm"})
        a = a.assign(deal_id=df.index)
        b = df[["acquirer_counsel_combined", "arbAI"]].rename(
            columns={"acquirer_counsel_combined": "firm"})
        b = b.assign(deal_id=df.index)
        pairs = pd.concat([a, b], ignore_index=True)

    pairs["firm"] = pairs["firm"].apply(all_firms)
    pairs = pairs.explode("firm")
    pairs = pairs[pairs["firm"].notna() & (pairs["firm"] != "")
                   & pairs["arbAI"].notna()].copy()
    # one row per (firm, deal): dedupe both-sides and within-string repeats
    pairs = pairs.drop_duplicates(subset=["firm", "deal_id"])
    pairs["arbAI"] = pairs["arbAI"].astype(int)

    g = pairs.groupby("firm")["arbAI"].agg(["count", "sum"]).rename(
        columns={"count": "n", "sum": "arb_count"})
    g["arb_rate"] = g["arb_count"] / g["n"]
    return g.reset_index().sort_values("n", ascending=False)


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)

    # ---- Combined (target OR acquirer side) for the "high-arb-rate firms" para ----
    combined = build_firm_stats(df, side=None)
    eligible = combined[combined["n"] >= MIN_N_FOR_RATES].copy()
    top_arb = eligible.sort_values("arb_rate", ascending=False).head(15)

    print("=" * 88)
    print(f"Top firms by ARB RATE (firms with ≥ {MIN_N_FOR_RATES} deal involvements)")
    print("=" * 88)
    print(f"  {'Firm':<55} {'n':>6} {'arb=1':>6} {'rate':>7}")
    for _, r in top_arb.iterrows():
        print(f"  {r['firm']:<55} {int(r['n']):>6} {int(r['arb_count']):>6} "
              f"{r['arb_rate']*100:>6.1f}%")

    # ---- "Wall Street titans" para ----
    # Firms are IDENTIFIED by acquirer-side deal volume (that is what "most
    # commonly represented acquirer law firms" means), but their deal counts
    # and arbitration rates are computed over ALL deal involvements (either
    # side) — per the audit ruling, consistent with the Magic Circle firms
    # above. Previously rates here were acquirer-side only.
    acq = build_firm_stats(df, side="acquirer")
    top_acq_names = acq.sort_values("n", ascending=False).head(5)["firm"].tolist()
    acq_rank = {f: i for i, f in enumerate(top_acq_names)}
    top_acq = combined[combined["firm"].isin(top_acq_names)].copy()
    top_acq = top_acq.sort_values("firm", key=lambda s: s.map(acq_rank))

    print()
    print("=" * 88)
    print("Top 5 firms by ACQUIRER-side volume (rates over all involvements)")
    print("=" * 88)
    print(f"  {'Firm':<55} {'n':>6} {'arb=1':>6} {'rate':>7}")
    for _, r in top_acq.iterrows():
        print(f"  {r['firm']:<55} {int(r['n']):>6} {int(r['arb_count']):>6} "
              f"{r['arb_rate']*100:>6.1f}%")

    # Save table5: top-arb firms + top-acquirer firms together
    output = pd.concat([
        top_arb.assign(category="High arbitration rate (combined)"),
        top_acq.assign(category="Top 5 acquirer-side by volume"),
    ], ignore_index=True)
    output[["category", "firm", "n", "arb_count", "arb_rate"]].to_csv(
        TABLE5_CSV, index=False)
    eligible.sort_values("n", ascending=False).to_csv(TABLE5_FULL_CSV, index=False)

    # ---- Figure 4: scatter of deal count vs arb rate (linear scale) ----
    scatter = combined[combined["n"] >= MIN_N_FOR_SCATTER].copy()
    scatter.to_csv(FIGURE4_CSV, index=False)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(8, 5))

    # Scatter — translucent dots, no labels (most points unlabeled)
    ax.scatter(scatter["n"], scatter["arb_rate"] * 100,
               s=22, alpha=0.45, color="0.30", edgecolor="none", zorder=2)

    # Binned-mean trend line on linear bins
    n_bins = 10
    n_max = scatter["n"].max()
    bin_edges = np.linspace(MIN_N_FOR_SCATTER, n_max, n_bins + 1)
    binned = pd.cut(scatter["n"], bins=bin_edges, include_lowest=True)
    bin_mean = scatter.groupby(binned, observed=True)["arb_rate"].mean() * 100
    bin_center = [(b.left + b.right) / 2 for b in bin_mean.index]
    ax.plot(bin_center, bin_mean.values, color="black", linewidth=1.8,
            linestyle="-", marker="", zorder=3, label="Binned mean")

    # Annotate a small handful of OUTLIER firms only — those that visually
    # depart from the trend OR are unusually high-volume. Keep labels sparse.
    NOTABLE_FIRMS = {
        # Specifically-named in paper text:
        "Skadden, Arps, Slate, Meagher & Flom LLP",
        "Kirkland & Ellis LLP",
        "Wachtell, Lipton, Rosen & Katz",
        "Latham & Watkins LLP",
        "Allen & Overy LLP",
        "Linklaters LLP",
        "Freshfields Bruckhaus Deringer US LLP",
    }

    # Pre-compute short labels and avoid overlapping placement with simple
    # vertical offset adjustment for nearby points.
    short_label = lambda f: f.split(",")[0].replace(" LLP", "").replace(" LLC", "").strip()
    annotated = scatter[scatter["firm"].isin(NOTABLE_FIRMS)].copy()
    annotated = annotated.sort_values("n")
    for _, r in annotated.iterrows():
        ax.annotate(
            short_label(r["firm"]),
            xy=(r["n"], r["arb_rate"] * 100),
            xytext=(8, 8), textcoords="offset points",
            fontsize=8.5, color="0.05",
            arrowprops=dict(arrowstyle="-", color="0.6", linewidth=0.5,
                            shrinkA=0, shrinkB=2),
        )

    ax.set_xlabel("Total Deal Involvements (firm appears as target or acquirer counsel)")
    ax.set_ylabel("% of Deals with Whole-Contract Arbitration")
    ax.set_title("Figure 4. Firm Repeat-Play vs. Arbitration Use",
                 loc="left", fontsize=11, pad=8, fontweight="bold")
    ax.set_xlim(0, n_max * 1.05)
    ax.set_ylim(0, max(75, scatter["arb_rate"].max() * 100 * 1.05))
    ax.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE4_PDF)
    plt.savefig(FIGURE4_PNG, dpi=150)
    plt.close(fig)

    print()
    print(f"Saved: {TABLE5_CSV}")
    print(f"Saved: {TABLE5_FULL_CSV}")
    print(f"Saved: {FIGURE4_PDF}")
    print(f"Saved: {FIGURE4_PNG}")


if __name__ == "__main__":
    main()
