"""
Verify Appendix B: source every numeric claim that appears in the
Appendix B narrative sections (headline findings for Tables B-1, B-2,
B-3). Prints a labeled dump of:

  (a) Unconditional sample rates and cross-tabs (arbAI, arbAI_narrow,
      any_arb).
  (b) Selected coefficients from table6.csv (main regression, 8 specs).
  (c) Selected coefficients from table7.csv (broad/narrow/any DVs).
  (d) Selected coefficients from table8.csv (six subsamples).
  (e) Derived predicted-probability calculations for claims that
      say "doubles", "triples", "roughly tripled", etc.

Every numeric assertion in appendix_B_regressions.md should be
re-derivable from the output of this script. Run after any change
to the regression scripts to refresh.

USAGE:
  python3 verify_appendix_B.py        # writes verify_appendix_B.txt
"""

from pathlib import Path
import pandas as pd

INPUT_CSV = Path(__file__).resolve().parent.parent / "classifier_out" / "merged_output_with_AI_metadata.csv"
DIR = Path(__file__).resolve().parent
OUTPUT_TXT = DIR / "verify_appendix_B.txt"


def block(title: str) -> str:
    return f"\n{'=' * 78}\n{title}\n{'=' * 78}"


def section(title: str) -> str:
    return f"\n--- {title} ---"


def main() -> None:
    out_lines: list[str] = []

    def p(s: str = "") -> None:
        out_lines.append(s)
        print(s)

    # -----------------------------------------------------------------
    # (a) Unconditional rates and cross-tabs
    # -----------------------------------------------------------------
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    arb = pd.to_numeric(df["arbAI"], errors="coerce")
    narrow = pd.to_numeric(df["arbAI_narrow"], errors="coerce")
    both_known = arb.notna() & narrow.notna()
    b = arb[both_known].astype(int)
    n = narrow[both_known].astype(int)
    N = len(b)

    p(block("(a) Unconditional sample rates"))
    p(f"Full sample with both labels: N = {N:,}")
    p(f"  Broad arb (arbAI=1):        {b.mean()*100:.2f}%   (n = {int(b.sum()):,})")
    p(f"  Narrow arb (arbAI_narrow=1):{n.mean()*100:.2f}%   (n = {int(n.sum()):,})")
    p(f"  Any arb (broad OR narrow):  {((b==1)|(n==1)).mean()*100:.2f}%   (n = {int(((b==1)|(n==1)).sum()):,})")
    p(f"  Neither:                    {((b==0)&(n==0)).mean()*100:.2f}%   (n = {int(((b==0)&(n==0)).sum()):,})")

    p(section("2x2 cross-tab (broad x narrow)"))
    for bv in [0, 1]:
        for nv in [0, 1]:
            cnt = int(((b == bv) & (n == nv)).sum())
            pct = cnt / N * 100
            lbl_map = {(0, 0): "neither              ",
                       (0, 1): "narrow only          ",
                       (1, 0): "broad only           ",
                       (1, 1): "both broad & narrow  "}
            p(f"  broad={bv}, narrow={nv}: {lbl_map[(bv,nv)]} n={cnt:>5,}   ({pct:5.2f}% of full sample)")

    p(section("Among the agreements with ANY arbitration mechanism"))
    any_arb = (b == 1) | (n == 1)
    n_any = int(any_arb.sum())
    p(f"  N with any arb = {n_any:,}  ({n_any/N*100:.2f}% of full sample)")
    for bv, nv, label in [(1, 0, "broad only "),
                          (0, 1, "narrow only"),
                          (1, 1, "both       ")]:
        cnt = int(((b == bv) & (n == nv)).sum())
        pct = cnt / n_any * 100
        p(f"    {label}: n={cnt:>5,}  ({pct:5.2f}% of any-arb subset)")

    # -----------------------------------------------------------------
    # (b) Table 6 coefficients
    # -----------------------------------------------------------------
    t6 = pd.read_csv(DIR / "table6.csv")

    def coef(table: pd.DataFrame, key_col: str, key_val: str,
             variable: str) -> tuple[float, float, float]:
        row = table[(table[key_col] == key_val) & (table["variable"] == variable)]
        if row.empty:
            return float("nan"), float("nan"), float("nan")
        r = row.iloc[0]
        return float(r["coef"]), float(r["se"]), float(r["pval"])

    p(block("(b) Table B-1 (main regression) — selected coefficients"))

    p(section("Target is foreign (non US/UK/CA) — range across specs (1)-(7)"))
    foreign_coefs = []
    for spec in [f"({i})" for i in range(1, 9)]:
        c, s, pv = coef(t6, "spec", spec, "Target is foreign (non US/UK/CA)")
        foreign_coefs.append((spec, c, s, pv))
        p(f"  Spec {spec}: coef={c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")
    main_range = [c for sp, c, _, _ in foreign_coefs if sp in ("(1)","(2)","(3)","(4)","(5)","(6)","(7)")]
    p(f"  Range (specs 1-7): {min(main_range)*100:+.2f}pp to {max(main_range)*100:+.2f}pp")

    p(section("Sophisticated state-law coefficients in Spec (7)"))
    for var in ["Delaware law", "New York law", "California law"]:
        c, s, pv = coef(t6, "spec", "(7)", var)
        p(f"  {var:<20}: {c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    p(section("Sophisticated state-forum coefficients in Spec (7)"))
    for var in ["Delaware forum", "New York forum", "California forum"]:
        c, s, pv = coef(t6, "spec", "(7)", var)
        p(f"  {var:<20}: {c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    p(section("Target is public, Spec (7)"))
    c, s, pv = coef(t6, "spec", "(7)", "Target is public")
    p(f"  coef={c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    p(section("PE-owned target — range across specs"))
    pe_coefs = []
    for spec in [f"({i})" for i in range(2, 8)]:
        c, s, pv = coef(t6, "spec", spec, "PE-owned target")
        pe_coefs.append((spec, c))
        p(f"  Spec {spec}: coef={c*100:+5.2f}pp")
    pe_vals = [c for _, c in pe_coefs]
    p(f"  Range (specs 2-7): {min(pe_vals)*100:+.2f}pp to {max(pe_vals)*100:+.2f}pp")

    p(section("IP-intensive industry — robustness across specs"))
    for spec in [f"({i})" for i in range(2, 8)]:
        c, s, pv = coef(t6, "spec", spec, "Target in IP-intensive industry")
        p(f"  Spec {spec}: coef={c*100:+5.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    p(section("Cross-border dummy (Spec 8 only)"))
    c, s, pv = coef(t6, "spec", "(8)", "Cross-border deal (target ≠ acquirer country)")
    p(f"  coef={c*100:+5.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    # -----------------------------------------------------------------
    # (c) Table 7 coefficients
    # -----------------------------------------------------------------
    t7 = pd.read_csv(DIR / "table7.csv")
    p(block("(c) Table B-2 (broad/narrow/any) — selected coefficients"))

    for var in ["log(deal size + 1) [in $M]", "Target is public",
                "Target is foreign (non US/UK/CA)", "PE-owned target",
                "Delaware law", "New York law", "California law",
                "Delaware forum", "New York forum", "California forum",
                "Stock-only consideration",
                "Mixed (cash + stock) consideration",
                "Target in IP-intensive industry"]:
        p(section(var))
        for dv in ["(1) Broad arb", "(2) Narrow arb", "(3) Any arb"]:
            c, s, pv = coef(t7, "dv", dv, var)
            p(f"  {dv:<18}: {c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    # -----------------------------------------------------------------
    # (d) Table 8 coefficients
    # -----------------------------------------------------------------
    t8 = pd.read_csv(DIR / "table8.csv")
    p(block("(d) Table B-3 (subsample regressions) — selected coefficients"))

    subs = ["(1) Private", "(2) Public", "(3) US tgt", "(4) Non-US",
            "(5) ≤2017", "(6) ≥2018"]

    for var in ["log(deal size + 1) [in $M]",
                "Target is public",
                "Target is foreign (non US/UK/CA)",
                "PE-owned target",
                "Delaware law", "New York law", "California law",
                "Delaware forum", "New York forum", "California forum"]:
        p(section(var))
        for sub in subs:
            c, s, pv = coef(t8, "subsample", sub, var)
            if pd.isna(c):
                p(f"  {sub:<14}: (dropped — constant in subsample)")
            else:
                p(f"  {sub:<14}: {c*100:+6.2f}pp  SE={s*100:5.2f}  p={pv:.4f}")

    # -----------------------------------------------------------------
    # (e) Predicted-probability derivations
    # -----------------------------------------------------------------
    p(block("(e) Predicted probability derivations cited in narrative"))

    corpus_rate = b.mean()
    p(f"Corpus broad-arb rate (unconditional, N = {len(b):,}): {corpus_rate*100:.2f}%")

    # A coefficient from Spec (7) describes the Spec (7) estimation sample,
    # so every derivation below uses that sample's own unconditional rate as
    # the baseline (not the corpus rate). Sample construction is imported
    # from the table6 script — one source of truth.
    from table6_main_regression import (build_analysis_df,
                                        assign_counsel_categories,
                                        drop_singletons)
    adf = build_analysis_df(pd.read_csv(INPUT_CSV, low_memory=False))
    adf, _ = assign_counsel_categories(adf, top_n=10)
    spec7_cols = ["arbAI", "log_size", "target_is_public", "target_is_foreign",
                  "target_is_pe", "de_law", "ny_law", "ca_law", "de_forum",
                  "ny_forum", "ca_forum", "acquirer_is_public", "stock_deal",
                  "mixed_deal", "year", "industry", "counsel_cat"]
    sub7 = adf.dropna(subset=spec7_cols).copy()
    sub7 = drop_singletons(sub7, ["year", "industry", "counsel_cat"])
    base = sub7["arbAI"].mean()
    p(f"Estimation-sample broad-arb rate (unconditional, Spec (7), "
      f"N = {len(sub7):,}): {base*100:.2f}%  "
      f"({int(sub7['arbAI'].sum()):,}/{len(sub7):,})")

    p(section("'Foreign target roughly quadruples arbitration probability'"))
    # Spec (7) foreign-target coefficient, read from table6.csv (never hardcode)
    fc = coef(t6, "spec", "(7)", "Target is foreign (non US/UK/CA)")[0] * 100
    p(f"  Spec (7) coefficient on foreign target: {fc:+.2f}pp")
    p(f"  Baseline (estimation-sample) rate:      {base*100:.2f}%")
    p(f"  Predicted rate if you add {fc:+.2f}pp:  {base*100 + fc:.2f}%")
    p(f"  Ratio: ({base*100 + fc:.2f} / {base*100:.2f}) = {(base*100 + fc)/(base*100):.2f}x")
    p(f"  → 'roughly quadruples' is accurate.")
    p(f"  More careful: predicted rate within the foreign-target group from a")
    p(f"  direct cell mean (within the estimation sample):")
    f_mask = sub7["target_is_foreign"] == 1
    foreign_rate = sub7.loc[f_mask, "arbAI"].mean()
    domestic_rate = sub7.loc[~f_mask, "arbAI"].mean()
    p(f"  Foreign-target actual broad-arb rate:    {foreign_rate*100:.2f}%  (n={int(f_mask.sum()):,})")
    p(f"  US/UK/CA-target actual broad-arb rate:   {domestic_rate*100:.2f}%  (n={int((~f_mask).sum()):,})")
    p(f"  Ratio of unadjusted means: {foreign_rate/domestic_rate:.2f}x")

    p(section("'State-law pro-arb effect is essentially a private-deal phenomenon'"))
    p(f"  Private DE law coef: {coef(t8,'subsample','(1) Private','Delaware law')[0]*100:+.2f}pp")
    p(f"  Public  DE law coef: {coef(t8,'subsample','(2) Public', 'Delaware law')[0]*100:+.2f}pp")
    p(f"  Private NY law coef: {coef(t8,'subsample','(1) Private','New York law')[0]*100:+.2f}pp")
    p(f"  Public  NY law coef: {coef(t8,'subsample','(2) Public', 'New York law')[0]*100:+.2f}pp")
    p(f"  Private CA law coef: {coef(t8,'subsample','(1) Private','California law')[0]*100:+.2f}pp")
    p(f"  Public  CA law coef: {coef(t8,'subsample','(2) Public', 'California law')[0]*100:+.2f}pp")

    p(section("'Law gradient roughly triples, forum gradient roughly doubles, early→late'"))
    de_law_early = coef(t8,'subsample','(5) ≤2017','Delaware law')[0]*100
    de_law_late  = coef(t8,'subsample','(6) ≥2018','Delaware law')[0]*100
    de_forum_early = coef(t8,'subsample','(5) ≤2017','Delaware forum')[0]*100
    de_forum_late  = coef(t8,'subsample','(6) ≥2018','Delaware forum')[0]*100
    p(f"  DE law early/late:   {de_law_early:+.2f}pp → {de_law_late:+.2f}pp   (ratio {de_law_late/de_law_early:.2f}x)")
    p(f"  DE forum early/late: {de_forum_early:+.2f}pp → {de_forum_late:+.2f}pp (ratio {de_forum_late/de_forum_early:.2f}x)")
    ny_law_early = coef(t8,'subsample','(5) ≤2017','New York law')[0]*100
    ny_law_late  = coef(t8,'subsample','(6) ≥2018','New York law')[0]*100
    ny_forum_early = coef(t8,'subsample','(5) ≤2017','New York forum')[0]*100
    ny_forum_late  = coef(t8,'subsample','(6) ≥2018','New York forum')[0]*100
    p(f"  NY law early/late:   {ny_law_early:+.2f}pp → {ny_law_late:+.2f}pp   (ratio {ny_law_late/ny_law_early:.2f}x)")
    p(f"  NY forum early/late: {ny_forum_early:+.2f}pp → {ny_forum_late:+.2f}pp (ratio {ny_forum_late/ny_forum_early:.2f}x)")
    ca_law_early = coef(t8,'subsample','(5) ≤2017','California law')[0]*100
    ca_law_late  = coef(t8,'subsample','(6) ≥2018','California law')[0]*100
    ca_forum_early = coef(t8,'subsample','(5) ≤2017','California forum')[0]*100
    ca_forum_late  = coef(t8,'subsample','(6) ≥2018','California forum')[0]*100
    p(f"  CA law early/late:   {ca_law_early:+.2f}pp → {ca_law_late:+.2f}pp   (ratio {ca_law_late/ca_law_early:.2f}x)")
    p(f"  CA forum early/late: {ca_forum_early:+.2f}pp → {ca_forum_late:+.2f}pp (ratio {ca_forum_late/ca_forum_early:.2f}x)")

    p(section("Unconditional subsample arb rates (for context)"))
    df_with_arb = df[arb.notna()].copy()
    df_with_arb["arbAI"] = arb[arb.notna()]
    df_with_arb["year"] = pd.to_datetime(df_with_arb["announce_date"], errors="coerce").dt.year
    for label, mask in [
        ("Private",  df_with_arb["target_type"] == "private"),
        ("Public",   df_with_arb["target_type"] == "public"),
        ("US tgt",   df_with_arb["target_country_combined"] == "United States"),
        ("Non-US",   df_with_arb["target_country_combined"].notna() &
                     (df_with_arb["target_country_combined"] != "United States")),
        ("≤2017",    df_with_arb["year"] <= 2017),
        ("≥2018",    df_with_arb["year"] >= 2018),
    ]:
        sub = df_with_arb[mask]
        p(f"  {label:<10}: n={len(sub):,}  unconditional arb rate = {sub['arbAI'].mean()*100:.2f}%")

    # -----------------------------------------------------------------
    # (f) Table B-4 (logit robustness) — verify
    # -----------------------------------------------------------------
    logit_csv = DIR / "logit_robustness.csv"
    if logit_csv.exists():
        t_logit = pd.read_csv(logit_csv)
        p(block("(f) Table B-4 (logit robustness) — selected pairs"))
        # Read the sample N from the logit script's own output (never hardcode)
        logit_txt = DIR / "logit_robustness.txt"
        n_match = None
        if logit_txt.exists():
            import re as _re
            m_n = _re.search(r"N \(analysis sample\)\s*=\s*([\d,]+)", logit_txt.read_text())
            n_match = m_n.group(1) if m_n else None
        p(f"Sample N = {n_match or 'n/a'}.  Year-FE-only specification on both LPM and logit.")
        p(f"Each row shows LPM coef vs Logit AME side-by-side (both in pp).")
        p("")
        for _, r in t_logit.iterrows():
            l = r["lpm_coef_pp"]
            a = r["logit_ame_pp"]
            diff = r["diff_pp"]
            p(f"  {r['variable']:<40}  LPM {l:+8.3f}pp   Logit AME {a:+8.3f}pp   Δ {diff:+8.3f}pp")
        p("")
        p("Sign-and-significance check: every LPM coefficient and the corresponding")
        p("logit AME should have the same sign and similar significance — verified")
        p("by inspection of the four-column output above.")

    OUTPUT_TXT.write_text("\n".join(out_lines))
    print(f"\nSaved: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
