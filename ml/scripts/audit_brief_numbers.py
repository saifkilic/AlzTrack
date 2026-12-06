"""Audit which numbers in the defence brief can be traced to a saved table.

Extracts every numeric token from the brief with surrounding context, then checks it against the
values stored in ml/reports/*.csv, ml/models/*_schema.json and the saved provenance JSONs. Values
appear in several conventions (fractions vs percentages, rounded to 1 or 2 dp), so each stored value
is registered under all of them before matching.

Output is a TSV of numbers with no match, filed under the brief section they appear in, for manual
review — a miss means "not found automatically", not necessarily "wrong": counts from the raw cohort
(subjects, scans, pairs) come from notebooks and will legitimately show up here, and a sentence that
quotes a superseded table on purpose ("the earlier table recorded ...") will show up too.

    ml/.venv311/Scripts/python.exe ml/scripts/audit_brief_numbers.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEF = ROOT / "reports" / "defence_brief.html"
OUT = ROOT / "reports" / "brief_number_audit.tsv"
HEADING = re.compile(r"<h[1-4][^>]*>(.*?)</h[1-4]>", re.S | re.I)


def clean_text(html: str) -> str:
    """Strip scripts/styles/tags and normalise spacing, keeping thousands separators out of tokens."""
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)      # 2,257 -> 2257 so the token parses whole


def sections(html: str) -> list[tuple[str, str]]:
    """Split the brief on its headings. A number with no source is only actionable if the reviewer can
    find it, so every row is filed under the heading above it."""
    marks = [(m.start(), m.end(), clean_text(m.group(1)).strip()) for m in HEADING.finditer(html)]
    out, prev_end, prev_title = [], 0, "(preamble)"
    for start, end, title in marks:
        out.append((prev_title, html[prev_end:start]))
        prev_end, prev_title = end, title
    out.append((prev_title, html[prev_end:]))
    return out


def stored_values() -> tuple[set[str], dict[str, str]]:
    """Every numeric value in saved tables/artifacts, keyed by formatting variants."""
    variants: set[str] = set()
    origin: dict[str, str] = {}

    def register(value: float, source: str) -> None:
        if not math.isfinite(value):
            return
        for scaled in (value, value * 100):
            for dp in (0, 1, 2, 3, 4, 5, 6):
                text = f"{scaled:.{dp}f}"
                variants.add(text)
                variants.add(text.rstrip("0").rstrip(".") if "." in text else text)
                origin.setdefault(text, source)
            variants.add(repr(float(scaled)))

    for path in sorted((ROOT / "reports").glob("*.csv")):
        with path.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                for cell in row:
                    cell = cell.strip().replace("%", "")
                    try:
                        register(float(cell), path.name)
                    except ValueError:
                        continue
    for path in sorted(list((ROOT / "models").glob("*.json")) + list(ROOT.glob("*.json"))):
        try:
            blob = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        def walk(node) -> None:
            if isinstance(node, dict):
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                register(float(node), path.name)

        walk(blob)

    # Cohort counts live in the interim/processed tables rather than in reports/*.csv, so register the
    # row and subject counts the brief quotes from them.
    frames = {
        "data/interim/adni_pairs.csv": ["RID"],
        "data/interim/adni_clean.csv": ["RID"],
        "data/processed/adni_features.csv": [],
        "data/processed/adni_cross_sectional_features.csv": [],
        "data/processed/adni_cross_sectional_train_val.csv": [],
        "data/processed/adni_cross_sectional_test.csv": [],
        "data/processed/adni_train_val.csv": [],
        "data/processed/adni_test.csv": [],
    }
    import pandas as pd

    for rel, id_cols in frames.items():
        path = ROOT / rel
        if not path.exists():
            continue
        frame = pd.read_csv(path, low_memory=False, usecols=lambda c: c in (["RID"] + id_cols) or c == id_cols[0]) if id_cols else pd.read_csv(path, low_memory=False)
        register(float(len(frame)), path.name)
        for id_col in id_cols:
            if id_col in frame.columns:
                register(float(frame[id_col].nunique()), path.name)

    risk = ROOT / "reports" / "survival_table.csv"
    if risk.exists():
        frame = pd.read_csv(risk)
        register(float(len(frame)), risk.name)
        register(float(frame["RID"].nunique()), risk.name)
        register(float((frame["split"] == "test").sum()), risk.name)

    return variants, origin


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    variants, _origin = stored_values()
    pattern = re.compile(r"(?<![\w.])([-\u2212]?\d+(?:[.,]\d+)?)\s*(%|pp|points|s\b|)?")
    rows, matched = [], 0
    for section, body in sections(BRIEF.read_text(encoding="utf-8")):
        text = clean_text(body)
        for m in pattern.finditer(text):
            raw = m.group(1).replace(",", "").replace("\u2212", "-")
            try:
                value = float(raw)
            except ValueError:
                continue
            if " " in raw or raw.endswith("."):
                continue
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            key = f"{value:.{decimals}f}"
            if key in variants or raw in variants:
                matched += 1
                continue
            context = text[max(0, m.start() - 90):m.end() + 60].strip()
            rows.append({"value": raw, "unit": (m.group(2) or "").strip(),
                         "section": section, "context": context})

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["value", "unit", "section", "context"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(f"stored value variants: {len(variants)}")
    print(f"numeric tokens: {matched + len(rows)} ({matched} matched, {len(rows)} unmatched) -> {OUT}")
    for r in rows[:40]:
        print(f"  {r['value']:>10} {r['unit']:<3} | {r['section'][:40]:<40} | {r['context'][:90]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
