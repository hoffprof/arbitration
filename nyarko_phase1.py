"""
Nyarko Phase 1: Three Stickiness Tests Adapted for M&A Arbitration

Adapts Nyarko (Stickiness and Incomplete Contracts, 2019) and Coyle
(Mystery of the Missing Choice-of-Law Clause, 2022) to M&A
arbitration choice in our EDGAR sample.

Three tests:

  (1) Within-company consistency. For repeat acquirers (≥5 deals),
      compute the within-company arb rate. If acquirers are
      inconsistent — some of their deals arbitrate, some don't —
      then the *company* isn't driving the choice. Nyarko's Figure 2
      analogue.

  (2) Predicted-vs-actual anomalies. Fit Spec (7) LPM; predict
      Pr(arb=1) for every deal; characterize:
        - "Missing arb": top decile of predicted but actual = 0
        - "Surprise arb": bottom quartile of predicted but actual = 1
      For each group: counsel composition, deal characteristics,
      whether counsel is missing (proxy for less sophisticated
      drafting).

  (3) Forum-law mismatch as a drafting-care index. Following Nyarko's
      "Stipulating Jurisdiction" logic: matched (e.g., DE law + DE
      forum) reflects deliberate choice; mismatched (e.g., NY law +
      DE forum) reflects template-inheritance / inattention. Compute
      mismatch rate by top-10 firm. Then ask whether firms with high
      mismatch rates also have high predicted-vs-actual anomaly rates.

USAGE:
  python3 nyarko_phase1.py
"""

import re
# Lead (first-listed) canonical firm for the counsel FE — audit ruling
from counsel_canonical import lead_firm
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUT_TXT = DIR / "nyarko_phase1.txt"
OUT_CONSISTENCY_CSV = DIR / "nyarko_consistency.csv"
OUT_ANOMALIES_CSV = DIR / "nyarko_anomalies.csv"
OUT_MISMATCH_CSV = DIR / "nyarko_mismatch.csv"

IP_INTENSIVE_NAICS = {325, 334, 339, 511, 517, 518, 541, 621}
US_UK_CAN = {"United States", "United Kingdom", "Canada"}
TOP_N_COUNSEL = 10



def _drop_singletons(sub, fe_cols):
    """Iteratively drop rows that are the sole member of any fixed-effect
    group (reghdfe behavior)."""
    import pandas as _pd
    while True:
        singleton = _pd.Series(False, index=sub.index)
        for col in fe_cols:
            counts = sub[col].value_counts()
            singleton |= sub[col].map(counts).eq(1)
        if not singleton.any():
            return sub
        sub = sub[~singleton]

def build_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["arbAI"] = pd.to_numeric(df["arbAI"], errors="coerce")
    out["price_M"] = df["transaction_price_total"] / 1e6
    out["log_size"] = np.log(out["price_M"].clip(lower=0) + 1)
    # 1 if public, 0 if private, missing if blank (per Appendix A definition)
    out["target_is_public"] = df["target_type"].map({"public": 1.0, "private": 0.0})
    has_country = df["target_country_combined"].notna()
    out["target_is_foreign"] = (has_country & ~df["target_country_combined"].isin(US_UK_CAN)).astype(int)
    out.loc[~has_country, "target_is_foreign"] = np.nan
    out["target_is_pe"] = pd.to_numeric(df["target_pe"], errors="coerce")
    has_industry = df["target_industry"].notna()
    industry_int = df["target_industry"].where(has_industry).astype("Int64")
    out["ip_intensive"] = industry_int.isin(IP_INTENSIVE_NAICS).astype(int)
    out.loc[~has_industry, "ip_intensive"] = np.nan
    out["de_law"]   = (df["colAI"] == 1).astype(int)
    out["ny_law"]   = (df["colAI"] == 2).astype(int)
    out["ca_law"]   = (df["colAI"] == 3).astype(int)
    out["de_forum"] = df["cofAI"].isin([1, 3]).astype(int)
    out["ny_forum"] = (df["cofAI"] == 2).astype(int)
    out["ca_forum"] = (df["cofAI"] == 4).astype(int)
    out["acquirer_is_public"] = df["acquirer_type"].map({"public": 1.0, "private": 0.0})
    out["stock_deal"] = (df["transaction_consideration"] == "stock").astype(int)
    out["mixed_deal"] = (df["transaction_consideration"] == "mixed").astype(int)
    out["year"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.year
    out["industry"] = industry_int.astype("string")
    out["acq_counsel"] = df["acquirer_counsel_combined"].map(lead_firm).fillna("__MISSING__")
    counts = out.loc[out["acq_counsel"] != "__MISSING__", "acq_counsel"].value_counts()
    top_firms = counts.head(TOP_N_COUNSEL).index.tolist()
    out["counsel_cat"] = out["acq_counsel"].where(
        out["acq_counsel"].isin(top_firms + ["__MISSING__"]), "__OTHER__")
    # Pass-through columns we need for diagnostics
    out["acquirer"] = df["acquirer"]
    out["target"] = df["target"]
    out["target_country"] = df["target_country_combined"]
    out["colAI"] = pd.to_numeric(df["colAI"], errors="coerce")
    out["cofAI"] = pd.to_numeric(df["cofAI"], errors="coerce")
    return out, top_firms


def main() -> None:
    df_raw = pd.read_csv(INPUT_CSV, low_memory=False)
    df, top_firms = build_analysis_df(df_raw)

    lines = []
    def p(s: str = "") -> None:
        lines.append(s); print(s)

    p("=" * 92)
    p("Nyarko Phase 1: Three Stickiness Tests Adapted for M&A Arbitration")
    p("=" * 92)
    p(f"Total rows: {len(df):,}   Arb=1: {int(df['arbAI'].sum())}   Arb rate: {df['arbAI'].mean()*100:.2f}%")

    # ============ TEST 1: Within-company consistency ============
    p("")
    p("=" * 92)
    p("Test 1: Within-company arbitration consistency (Nyarko Figure 2 analogue)")
    p("=" * 92)
    sub = df.dropna(subset=["arbAI", "acquirer"]).copy()
    sub["arbAI"] = sub["arbAI"].astype(int)
    grp = sub.groupby("acquirer")["arbAI"].agg(["count", "mean", "sum"])
    grp.columns = ["n_deals", "arb_rate", "n_arb"]

    p(f"Total distinct acquirers with arbAI known: {len(grp):,}")
    p(f"Acquirers with ≥ 2 deals: {(grp['n_deals'] >= 2).sum():,}")
    p(f"Acquirers with ≥ 5 deals: {(grp['n_deals'] >= 5).sum():,}")
    p(f"Acquirers with ≥10 deals: {(grp['n_deals'] >= 10).sum():,}")

    repeat5 = grp[grp["n_deals"] >= 5].copy()
    p("")
    p("Distribution of arb rate among acquirers with ≥ 5 deals:")
    p(f"  N acquirers in this set: {len(repeat5):,}  (total deals: {int(repeat5['n_deals'].sum()):,})")
    p(f"  Acquirers with arb rate exactly 0% (never arbitrate):  {(repeat5['arb_rate'] == 0).sum():,}  ({(repeat5['arb_rate']==0).mean()*100:.1f}% of repeat acquirers)")
    p(f"  Acquirers with arb rate strictly > 0 and < 1:          {((repeat5['arb_rate'] > 0) & (repeat5['arb_rate'] < 1)).sum():,}  ({((repeat5['arb_rate']>0)&(repeat5['arb_rate']<1)).mean()*100:.1f}%)")
    p(f"  Acquirers with arb rate exactly 1 (always arbitrate):  {(repeat5['arb_rate'] == 1).sum():,}  ({(repeat5['arb_rate']==1).mean()*100:.1f}%)")
    p("")
    p("Histogram of repeat-acquirer arb rate (binned, ≥5 deals):")
    bins = [-0.01, 0.001, 0.10, 0.25, 0.50, 0.75, 0.99, 1.01]
    labels = ["0%", "0-10%", "10-25%", "25-50%", "50-75%", "75-99%", "100%"]
    binned = pd.cut(repeat5["arb_rate"], bins=bins, labels=labels)
    counts = binned.value_counts().reindex(labels)
    for lab, ct in counts.items():
        bar = "█" * min(int(ct / 5), 60) if ct > 0 else ""
        p(f"  {lab:<10} {ct:>5}   {bar}")

    p("")
    p("Among repeat acquirers (≥5 deals) who arbitrate at least once,")
    p("what fraction of their deals arbitrate? (sharper Nyarko-style test)")
    has_any_arb = repeat5[repeat5["n_arb"] >= 1]
    p(f"  N acquirers with ≥1 arb=1 deal: {len(has_any_arb):,}")
    if len(has_any_arb) > 0:
        p(f"  Mean within-acquirer arb rate (conditional on ≥1):  {has_any_arb['arb_rate'].mean()*100:.2f}%")
        p(f"  Median:  {has_any_arb['arb_rate'].median()*100:.2f}%")
        p(f"  IQR:     [{has_any_arb['arb_rate'].quantile(0.25)*100:.2f}, {has_any_arb['arb_rate'].quantile(0.75)*100:.2f}]")

    p("")
    p("Top 15 most prolific acquirers (by deal count) and their arb rates:")
    p(f"  {'Acquirer':<55}{'n':>5}{'arb=1':>7}{'rate':>9}")
    p("-" * 75)
    top_acq = grp.sort_values("n_deals", ascending=False).head(15)
    for acq, row in top_acq.iterrows():
        nm = str(acq)[:53]
        p(f"  {nm:<55}{int(row['n_deals']):>5}{int(row['n_arb']):>7}{row['arb_rate']*100:>8.2f}%")

    repeat5.to_csv(OUT_CONSISTENCY_CSV)

    # ============ TEST 2: Predicted-vs-actual anomalies ============
    p("")
    p("=" * 92)
    p("Test 2: Predicted-vs-actual anomalies (Spec 7 LPM predictions)")
    p("=" * 92)
    # ip_intensive omitted: deterministic function of the NAICS-3 industry
    # code, hence exactly collinear with C(industry) (reghdfe omits it too).
    formula = ("arbAI ~ log_size + target_is_public + target_is_foreign + "
               "target_is_pe + de_law + ny_law + ca_law + de_forum + ny_forum + ca_forum + "
               "acquirer_is_public + stock_deal + mixed_deal + "
               "C(year) + C(industry) + C(counsel_cat)")
    vars_in = set(re.findall(r"\b[a-zA-Z_]+\b", formula)) - {"C"}
    relevant = [v for v in vars_in if v in df.columns]
    fit_df = df.dropna(subset=relevant + ["year"]).copy()
    fit_df = _drop_singletons(fit_df, ["year", "industry", "counsel_cat"])
    m = smf.ols(formula, data=fit_df).fit(cov_type="cluster", cov_kwds={"groups": fit_df["year"]})
    fit_df["pred_arb"] = m.fittedvalues
    p(f"Spec (7) refit on N = {len(fit_df):,}; R² = {m.rsquared:.4f}")

    # Identify anomalies
    fit_df["arbAI_int"] = fit_df["arbAI"].astype(int)
    missing_arb  = fit_df[(fit_df["pred_arb"] >= 0.25) & (fit_df["arbAI_int"] == 0)]
    surprise_arb = fit_df[(fit_df["pred_arb"] <= 0.05) & (fit_df["arbAI_int"] == 1)]
    p(f"  'Missing arb' (predicted ≥ 25%, actual = 0):  n = {len(missing_arb):,}")
    p(f"  'Surprise arb' (predicted ≤ 5%, actual = 1):  n = {len(surprise_arb):,}")

    def describe_anomalies(sub: pd.DataFrame, name: str):
        p(f"\n--- {name} (n = {len(sub):,}) ---")
        p(f"  Mean predicted Pr(arb=1):    {sub['pred_arb'].mean()*100:.2f}%")
        p(f"  Median predicted Pr(arb=1):  {sub['pred_arb'].median()*100:.2f}%")
        p(f"  Foreign target share:        {sub['target_is_foreign'].mean()*100:.2f}%")
        p(f"  Public target share:         {sub['target_is_public'].mean()*100:.2f}%")
        p(f"  DE law share:                {sub['de_law'].mean()*100:.2f}%")
        p(f"  DE forum share:              {sub['de_forum'].mean()*100:.2f}%")
        p(f"  Counsel-known rate:          {(sub['counsel_cat'] != '__MISSING__').mean()*100:.2f}%")
        p(f"  Mean year:                   {sub['year'].mean():.1f}")
        p("  Counsel breakdown:")
        cc = sub["counsel_cat"].value_counts()
        for firm, ct in cc.head(12).items():
            nm = str(firm)[:50]
            p(f"    {nm:<55}{ct:>5,}  ({ct/len(sub)*100:>5.1f}%)")

    describe_anomalies(missing_arb, "Missing arb (high prediction, no clause)")
    describe_anomalies(surprise_arb, "Surprise arb (low prediction, has clause)")

    # Save anomalies CSVs
    anom_cols = ["acquirer", "target", "target_country", "year", "pred_arb",
                 "arbAI_int", "counsel_cat", "target_is_foreign", "target_is_public",
                 "de_law", "de_forum"]
    missing_arb.assign(anomaly="missing_arb")[anom_cols + ["anomaly"]] \
        .to_csv(OUT_ANOMALIES_CSV, index=False)
    surprise_arb.assign(anomaly="surprise_arb")[anom_cols + ["anomaly"]] \
        .to_csv(DIR / "nyarko_anomalies_surprise.csv", index=False)

    # ============ TEST 3: Forum-law mismatch by firm ============
    p("")
    p("=" * 92)
    p("Test 3: Forum-law mismatch as drafting-care index (Nyarko style)")
    p("=" * 92)
    p("Definitions (among deals with both colAI and cofAI non-null):")
    p("  MATCHED:    (DE law + DE forum), (NY law + NY forum), (CA law + CA forum)")
    p("  MISMATCHED: any other combination of (major law) × (major forum) where")
    p("              the law and forum jurisdictions disagree, e.g.")
    p("              DE law + NY forum, NY law + DE forum, CA law + DE forum, etc.")
    p("  EXCLUDED:   deals where law or forum is missing, or where law/forum is")
    p("              'Other' (cof=0 / col=0) — these are non-major and don't")
    p("              represent a clean mismatch test.")

    mm = df.dropna(subset=["colAI", "cofAI"]).copy()
    # Restrict to deals where law is major AND forum is major
    major_law = mm["colAI"].isin([1, 2, 3])
    major_forum = mm["cofAI"].isin([1, 2, 3, 4])
    mm = mm[major_law & major_forum].copy()
    # Determine match/mismatch
    def match_label(row):
        law_j = {1: "DE", 2: "NY", 3: "CA"}.get(row["colAI"], None)
        forum_j = {1: "DE", 2: "NY", 3: "DE", 4: "CA"}.get(row["cofAI"], None)
        if law_j is None or forum_j is None:
            return "Other"
        return "Match" if law_j == forum_j else "Mismatch"
    mm["match_status"] = mm.apply(match_label, axis=1)
    p("")
    p(f"Major-law × major-forum subsample: N = {len(mm):,}")
    p(f"  Matched:    {int((mm['match_status'] == 'Match').sum()):,}  ({(mm['match_status']=='Match').mean()*100:.2f}%)")
    p(f"  Mismatched: {int((mm['match_status'] == 'Mismatch').sum()):,}  ({(mm['match_status']=='Mismatch').mean()*100:.2f}%)")

    # Cross-tab law × forum
    p("")
    p("Law (rows) × Forum (cols) cross-tab (major × major):")
    law_lbl = {1: "DE law", 2: "NY law", 3: "CA law"}
    for_lbl = {1: "DE forum (excl)", 2: "NY forum", 3: "DE forum (non-excl)", 4: "CA forum"}
    p(f"  {'':<10}{'DE excl':>10}{'NY':>8}{'DE n-excl':>12}{'CA':>8}{'Total':>10}")
    for law_v, law_n in law_lbl.items():
        sub = mm[mm["colAI"] == law_v]
        row = [f"  {law_n:<10}"]
        total = len(sub)
        for forum_v in [1, 2, 3, 4]:
            row.append(f"{int((sub['cofAI'] == forum_v).sum()):>{12 if forum_v == 3 else 8 if forum_v != 1 else 10}}")
        row.append(f"{total:>10,}")
        p("".join(row))

    # Per-firm mismatch rate (top 10 + Other + Missing)
    p("")
    p("Mismatch rate by acquirer counsel (top-10 firms + Other + Missing):")
    p(f"  {'Firm':<55}{'n':>6}{'mismatch':>11}{'rate':>9}")
    p("-" * 81)
    # counsel_cat is already in mm (inherited from df via .dropna().copy())
    firm_rows = []
    for firm in top_firms + ["__OTHER__", "__MISSING__"]:
        sub = mm[mm["counsel_cat"] == firm]
        n = len(sub)
        if n == 0:
            continue
        mismatch_n = int((sub["match_status"] == "Mismatch").sum())
        rate = mismatch_n / n
        firm_rows.append({"firm": firm, "n_major_x_major": n,
                          "mismatch_n": mismatch_n, "mismatch_rate": rate})
        nm = str(firm)[:53]
        p(f"  {nm:<55}{n:>6,}{mismatch_n:>10,}{rate*100:>8.2f}%")

    pd.DataFrame(firm_rows).to_csv(OUT_MISMATCH_CSV, index=False)

    # ============ Correlation: mismatch rate × predicted-vs-actual anomaly rate ============
    p("")
    p("=" * 92)
    p("Tests 2 × 3: Do firms with high mismatch rates also have more anomalies?")
    p("=" * 92)
    # For each firm, compute the missing-arb rate (share of their deals that fall in the
    # "predicted high but actual=0" bucket — but normalized by their share in the
    # high-predicted population, not by all their deals)
    # Simpler: for each firm, compute among their deals with predicted >= 25%, what
    # fraction have actual = 0?  This is the firm-specific missing-arb rate.

    # Merge predictions back to firm assignment
    fit_df["counsel_for_join"] = fit_df["counsel_cat"]
    by_firm_anom = []
    for firm in top_firms + ["__OTHER__", "__MISSING__"]:
        sub = fit_df[fit_df["counsel_cat"] == firm]
        high_pred = sub[sub["pred_arb"] >= 0.25]
        n_hp = len(high_pred)
        missing = int((high_pred["arbAI_int"] == 0).sum())
        rate_missing = missing / n_hp if n_hp > 0 else float("nan")
        # And firm's overall arb rate vs prediction
        by_firm_anom.append({
            "firm": firm,
            "n_high_pred": n_hp,
            "n_missing_at_high_pred": missing,
            "missing_arb_rate_among_high_pred": rate_missing,
            "overall_arb_rate": sub["arbAI"].mean(),
            "overall_pred_arb": sub["pred_arb"].mean(),
            "n_deals_total": len(sub),
        })
    firm_anom_df = pd.DataFrame(by_firm_anom)
    firm_mm_df  = pd.DataFrame(firm_rows)
    combined = firm_anom_df.merge(firm_mm_df, on="firm")
    p("Per-firm: mismatch rate vs. missing-arb rate among high-prediction deals")
    p(f"  {'Firm':<55}{'mismatch':>10}{'missing(n_hp)':>15}{'missing %':>11}")
    p("-" * 91)
    for _, r in combined.iterrows():
        nm = str(r["firm"])[:53]
        mm_pct = r["mismatch_rate"] * 100
        mp_pct = r["missing_arb_rate_among_high_pred"] * 100 if r["n_high_pred"] > 0 else float("nan")
        nh = int(r["n_high_pred"])
        if np.isnan(mp_pct):
            mp_str = "—"
        else:
            mp_str = f"{mp_pct:.2f}%"
        p(f"  {nm:<55}{mm_pct:>9.2f}%{nh:>14,}{mp_str:>11}")

    # Compute correlation across firms (weighted by smaller of the two n's? Simple corr first)
    valid = combined.dropna(subset=["mismatch_rate", "missing_arb_rate_among_high_pred"])
    if len(valid) >= 4:
        from scipy import stats
        r_p, p_p = stats.pearsonr(valid["mismatch_rate"],
                                    valid["missing_arb_rate_among_high_pred"])
        r_s, p_s = stats.spearmanr(valid["mismatch_rate"],
                                    valid["missing_arb_rate_among_high_pred"])
        p("")
        p(f"Across-firm correlation (n = {len(valid)} firms):")
        p(f"  Pearson r  = {r_p:+.3f}   p = {p_p:.3f}")
        p(f"  Spearman ρ = {r_s:+.3f}   p = {p_s:.3f}")

    OUT_TXT.write_text("\n".join(lines) + "\n")
    p("")
    p(f"Saved: {OUT_TXT}")
    p(f"Saved: {OUT_CONSISTENCY_CSV}")
    p(f"Saved: {OUT_ANOMALIES_CSV}  (missing-arb deals)")
    p(f"Saved: {DIR / 'nyarko_anomalies_surprise.csv'}  (surprise-arb deals)")
    p(f"Saved: {OUT_MISMATCH_CSV}")


if __name__ == "__main__":
    main()
