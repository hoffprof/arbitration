# Replication Package — Arbitration in M&A Agreements

This folder contains the scripts that produce every table and figure in
the descriptive section of the paper, plus the appendix regressions and
robustness diagnostics. Each script is self-contained: reads from one
master CSV, writes its outputs (CSV + formatted text or PDF/PNG). The
canonical data appendixes (variable definitions and Appendix B
regression output) live here too, as `data_appendixes.md` /
`data_appendixes.docx`.

## Replicate in two steps

```bash
# 1. Create the pinned environment (from this folder).
#    With uv (reads .python-version automatically):
uv venv && uv pip install -r requirements.txt
#    ...or with stock Python (3.10–3.12 required — see Requirements):
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2. Run everything:
.venv/bin/python replicate.py
```

`replicate.py` runs every analysis script, saves all outputs — formatted
text tables, the CSVs behind them, and the figures — into `results/`,
and verifies each output file against the archived known-good copies in
`tests/goldens/`. It ends `PASS` (byte-for-byte reproduction) or `FAIL`
with a per-file diff report.

## The master file

The master CSV ships with this repository, at the repo root. Verify you
have the right vintage:

- `merged_output_with_AI_metadata.csv` — 13,962 rows × 97 columns,
  47,552,879 bytes, MD5 `16483be407e3f7696ad1fe977faf506e`.

If you keep a copy elsewhere instead, the scripts also accept a
`classifier_out/` directory inside this folder or next to it (the test
harness searches parent directories), or an explicit
`REPLICATION_MASTER=/path/to/merged_output_with_AI_metadata.csv`.

## Requirements

- **Python 3.10–3.12** (3.12 recommended; `.python-version` pins it for
  uv). 3.9 fails — two scripts use `X | None` type annotations. 3.13+
  fails — the pinned numpy has no wheels there.
- **Packages**: exact versions pinned in `requirements.txt`. The pins
  are load-bearing, not cosmetic: the golden tests compare outputs
  byte-for-byte, and pandas changes tie-ordering behavior across major
  versions (pandas 3.x reorders tied counts relative to the archived
  outputs). Do not upgrade packages without regenerating
  `tests/goldens/`.

## Testing directly

`replicate.py` is a wrapper around `test.py`, the golden-master test:
it runs every analysis script in a work directory against the master
CSV and compares every output file against `tests/goldens/` (numeric
comparisons use a small tolerance; figures are not compared — their
underlying data CSVs are).

```bash
python test.py                     # run + verify everything, discard outputs
python test.py --only 'table*'     # quick subset
python test.py --dir /tmp/run1     # persistent workdir (incremental)
```

If you change a script intentionally: re-run `test.py`, confirm only
the intended outputs moved, and copy the new outputs into
`tests/goldens/` in the same commit as the code change.

No internet connection or API keys are required to reproduce the tables
and figures — all AI-generated labels live in the master data file.

## Cross-platform note

The archived outputs in `tests/goldens/` were generated on Apple
Silicon. The suite reproduces them exactly on that architecture. On
other CPUs (e.g., x86-64 Linux), up to seven output files differ **only
in the ordering of rows with tied counts** — every value is identical
(numpy's unstable sort resolves ties differently across SIMD kernels):
`arb_by_industry.csv`, `figure4_firm_data.csv`,
`foreign_target_trend.txt`, `nyarko_drilldown.txt`,
`nyarko_phase1.txt`, `table5.csv`, `table5_full_firm_list.csv`. If those are the only
diffs reported, the replication is successful; `replicate.py` prints a
reminder to this effect on non-Apple-Silicon machines.

## Data inputs

The master file is the output of the AI extraction pipeline (see "AI
label provenance" below) and contains:

| Source | Columns (illustrative) |
|---|---|
| Raw EDGAR + pandects + FactSet | `url`, `target`, `acquirer`, `target_industry`, `transaction_price_total`, `announce_date`, `target_country`, `target_counsel`, `acquirer_counsel`, `target_type`, `target_pe`, `public_deal`, etc. |
| Original hand-coded labels (FactSet subset only) | `arb`, `col_cat`, `cof_cat`, `arb_text`, `col_text`, `cof_text` |
| New AI-generated labels (this paper) | `arbAI`, `arbAI_narrow`, `arbAI_text`, `colAI`, `colAI_jurisdiction`, `cofAI`, `cofAI_jurisdiction`, `cofAI_exclusive`, `target_country_AI`, `target_state_of_inc_AI`, `acquirer_country_AI`, `acquirer_state_of_inc_AI`, `target_counsel_AI`, `acquirer_counsel_AI`, `arb_institution_AI`, `arb_num_arbitrators_AI`, `arb_seat_AI` |
| Convenience combined columns | `target_country_combined`, `acquirer_country_combined`, `target_counsel_combined`, `acquirer_counsel_combined` (prefer human-coded value, fall back to AI) |

Coverage on the 13,962-row master dataset (illustrative; see
`data_appendixes.md` for the authoritative variable-by-variable
figures):

| Variable | Coverage |
|---|---|
| `arbAI` | ~100% |
| `colAI` | 99.3% |
| `cofAI` | 88.3% |
| `target_country_combined` | 96.6% |
| `target_counsel_combined` | 76.5% |
| `transaction_price_total` | 86.9% |

## File-by-file

| File | Produces |
|---|---|
| `replicate.py` | One-command replication: runs everything into `results/` and verifies against `tests/goldens/`. |
| `test.py` | Golden-master test harness (used by `replicate.py`). |
| `data_appendixes.md` / `.docx` | Canonical data appendixes: variable construction (Appendix A) and regression output (Appendix B). |
| `table1_descriptives.py` | Sample descriptives across all 13,962 rows: counts, deal size mean+median, arb / col / cof prevalence, target geography, public/PE status. |
| `table2_arb_by_type_and_size.py` | Arb rate within target-type partitions (public/private) and deal-size buckets (<$100M, $100M-$1B, >$1B). |
| `table3_target_identity.py` | Pairwise arb rate comparisons by target identity: US vs non-US, common law vs non-common law, US/UK/Canada vs rest. |
| `table4_legal_forum_choice.py` | Pairwise arb rate comparisons by legal/forum choice: DE/NY/CA law and forum vs all others. |
| `table5_counsel_patterns.py` | Per-firm arb rates and deal counts; produces both Table 5 and Figure 4 (firm scatter). |
| `table6_main_regression.py` | Table 6 / Appendix B-1: main LPM, specs (1)–(8). |
| `table7_broad_vs_narrow.py` | Table 7 / Appendix B-2: broad vs narrow vs any arbitration DVs. |
| `table8_subsamples.py` | Table 8 / Appendix B-3: subsample regressions. |
| `logit_robustness.py` | Appendix B-4: logit AME robustness check on Spec (7). |
| `verify_appendix_B.py` | Re-derives every numeric assertion cited in Appendix B narrative. |
| `verify_de_subset.py` | Verifies the "domestic / DE law / DE forum" subset arb rate referenced in the paper text. |
| `figure1_arb_over_time.py` | Arb incidence by year of announcement with 95% Wilson CIs. |
| `figure2_arb_by_size_and_status.py` | Two-panel arb rate over time, stratified by deal size and by public/private target. |
| `figure3_composition_story.py` | Two-panel decomposition: sample composition shift over time (Panel A) + within-stratum arb rates with overall (Panel B). |

The remaining scripts (`selection_*`, `de_*`, `strine_shock`,
`boilermakers_rwi_shocks`, `foreign_target_trend`, `nyarko_*`,
`counsel_decomposition`, `appendix_arb_by_industry`) are the
robustness/diagnostic analyses cited in the paper's footnotes; they run
the same way. `counsel_canonical.py` + `counsel_canonical_map.csv` are
the hand-curated law-firm name canonicalization used by the counsel
analyses.

## AI label provenance

The `arbAI`, `colAI`, `cofAI`, and metadata columns in the master file
were produced by an LLM-based extraction pipeline (Anthropic's Claude
Haiku 4.5 model) applied to the merger-agreement texts retrieved from
SEC EDGAR. The pipeline is **not distributed with this package** (it
requires an `ANTHROPIC_API_KEY` and SEC EDGAR fetches, and is not
needed to reproduce any table or figure here); it is documented for
transparency and available from the authors:

| Stage | Script | Output |
|---|---|---|
| Validation against hand-coded labels | `arb_classifier.py` | metrics: ~97% precision / ~80% recall on the strict-rule arb classification |
| Full prediction on uncoded rows | `arb_classifier.py --predict` | `predictions_uncoded.csv` |
| Full prediction on hand-coded rows | `predict_coded_set.py` | `predictions_coded.csv` |
| Merge into master | `merge_all_predictions.py` | `merged_output_with_AI.csv` |
| Cleanup of arbitration-mislabeled cof clauses | `cleanup_predictions.py` | overwrites cof fields in master |
| Country / counsel / arb-institution extraction | `extract_metadata.py` | `predictions_metadata.csv` |
| Merge metadata into master | `merge_metadata_into_master.py` | `merged_output_with_AI_metadata.csv` (this folder's input) |
| Country-name normalization | `normalize_countries.py` | overwrites country fields in master |

## Variable definitions used across tables

The authoritative, audited variable definitions are in
`data_appendixes.md` (Appendix A). Quick reference:

**Arbitration variables**

- `arbAI` (0/1): the agreement contains a clause binding the parties
  to arbitrate disputes arising under the agreement generally
  (broad-scope arbitration). Excludes narrow-scope mechanisms
  (purchase-price adjustment, indemnification, title-defect, etc.) per
  the strict definition in the paper.
- `arbAI_narrow` (0/1): the agreement contains at least one
  narrow-scope binding arbitration or expert-determination mechanism
  (regardless of broad-scope status). Independent of `arbAI`.

**Choice of law / forum (numeric codes)**

- `colAI`: 0 = Other, 1 = Delaware, 2 = New York, 3 = California, NaN = no clause
- `cofAI`: 0 = Other, 1 = Delaware exclusive, 2 = New York, 3 = Delaware non-exclusive,
  4 = California, NaN = no clause

**Country / legal-origin classifications**

- **Common-law countries** (per the paper footnote): United States,
  United Kingdom, Canada, Australia, New Zealand, Ireland, Hong Kong,
  Singapore, Israel.
- **Civil-law countries** (LLSV-style legal origins, used in Table 1 /
  Table 3): all named civil-law jurisdictions in Western Europe, Latin
  America, East Asia (excluding Hong Kong / Singapore), and the
  Middle East. The exact list is in `table3_target_identity.py`.

**Deal characteristics**

- `target_type`: "public" or "private" (from FactSet / pandects). Used
  in place of `public_deal` because (a) coverage is ~100% across the
  full dataset, and (b) it cleanly measures whether the TARGET is
  publicly traded, vs `public_deal` which conflated target and
  acquirer public status.
- Deal size: `transaction_price_total` (in raw USD, divided by 1,000,000
  for $M reporting). 87% coverage; the remaining 13% are predominantly
  stock-based or mixed-consideration deals where pandects couldn't
  compute a single dollar total.
