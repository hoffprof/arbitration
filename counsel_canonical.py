"""Canonical law-firm name map for the M&A replication package.

The map itself is DATA, not code: it lives in counsel_canonical_map.csv
next to this file (columns: variant,canonical). Hand-curated during the
July 2026 audit; every lineage call was individually reviewed and signed
off (see the audit memo, counsel consolidation section). To change or add
a rule, edit the CSV — provenance of edits rides on version control.

Strings not present in the CSV map to themselves. Multi-firm strings are
semicolon-separated; the helpers below split and canonicalize.
"""
import csv
from pathlib import Path

_CSV = Path(__file__).resolve().parent / "counsel_canonical_map.csv"

CANONICAL = {}
with open(_CSV, newline="", encoding="utf-8") as _f:
    for _row in csv.DictReader(_f):
        CANONICAL[_row["variant"]] = _row["canonical"]


def canonical_name(s):
    """Canonicalize one firm string (no splitting)."""
    if not isinstance(s, str):
        return s
    return CANONICAL.get(s.strip(), s.strip())


def all_firms(s):
    """Split a (possibly multi-firm, semicolon-separated) counsel string
    into a list of canonical firm names."""
    if not isinstance(s, str):
        return []
    return [canonical_name(p) for p in s.split(";") if p.strip()]


def lead_firm(s):
    """First-listed (lead) canonical firm; None for missing."""
    firms = all_firms(s)
    return firms[0] if firms else None
