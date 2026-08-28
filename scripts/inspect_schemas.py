"""Phase 0 — schema inspection of the real QuickEats CSVs in data/raw/.

CLAUDE.md section 4 requires this to be the first real coding action: the column names in
docs/DATA_DICTIONARY.md were transcribed from screenshots, so every name, dtype and
category value must be confirmed against the files on disk before anything downstream
is built.

Everything is read as *strings* first, deliberately. Reading raw text rather than letting
pandas infer types is what makes the intentional data-quality defects visible: a numeric
column with a junk value, a date column with two different formats, a category column
with inconsistent casing. Type inference would hide all three.

Writes a machine-readable report to docs/schema_inspection.json and prints a terse
human summary to stdout.

Run:  py -3 scripts/inspect_schemas.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
REPORT_PATH = REPO_ROOT / "docs" / "schema_inspection.json"

# Cardinality below which we list every distinct value; above it we sample instead.
CATEGORY_MAX_CARDINALITY = 40

# Candidate date formats to test. The dictionary claims DD-MM-YYYY throughout, but the
# dataset author states date/format inconsistencies were injected on purpose.
DATE_FORMATS = [
    "%d-%m-%Y",
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y %H:%M",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%d-%m-%Y %H:%M:%S",
]

# A column is probed as a date if its name contains any of these.
DATE_NAME_HINTS = ("date", "datetime", "_at", "time")

# A column is probed as numeric if its name contains any of these. Names come from the
# real header row, so this list is checked against the actual columns at runtime.
NUMERIC_NAME_HINTS = (
    "value",
    "price",
    "amount",
    "fee",
    "spend",
    "quantity",
    "minutes",
    "rating",
    "week",
    "count",
    "qty",
    "discount",
    "score",
)


def profile_column(series: pd.Series, name: str) -> dict:
    """Profile one raw string column: nulls, whitespace, casing, type-coercion failures."""
    total = len(series)
    non_null = series.dropna()
    prof: dict = {
        "null_count": int(total - len(non_null)),
        "null_pct": round(100.0 * (total - len(non_null)) / total, 3) if total else 0.0,
        "distinct_count": int(non_null.nunique()),
    }

    # Leading/trailing whitespace — one of the stated injected defects.
    stripped = non_null.str.strip()
    prof["whitespace_padded_count"] = int((stripped != non_null).sum())

    # Casing inconsistency: values that collide only after casefolding (e.g. Card / CARD).
    if prof["distinct_count"] <= 5000:
        folded_distinct = int(stripped.str.lower().nunique())
        prof["distinct_count_casefolded"] = folded_distinct
        prof["casing_inconsistent"] = folded_distinct < int(stripped.nunique())
        if prof["casing_inconsistent"]:
            counts = stripped.value_counts()
            groups: dict[str, list] = {}
            for value, count in counts.items():
                groups.setdefault(value.lower(), []).append([value, int(count)])
            prof["casing_variants"] = {
                key: variants for key, variants in groups.items() if len(variants) > 1
            }

    # Distinct values, or a sample if the column is high-cardinality.
    if prof["distinct_count"] <= CATEGORY_MAX_CARDINALITY:
        prof["value_counts"] = {
            str(k): int(v) for k, v in non_null.value_counts().items()
        }
    else:
        prof["sample_values"] = non_null.head(5).tolist()

    lowered = name.lower()

    # Numeric probe: which values refuse to become numbers?
    if any(hint in lowered for hint in NUMERIC_NAME_HINTS):
        coerced = pd.to_numeric(non_null, errors="coerce")
        bad_mask = coerced.isna()
        prof["numeric_probe"] = {
            "parse_failures": int(bad_mask.sum()),
            "failure_examples": non_null[bad_mask].unique()[:8].tolist(),
        }
        ok = coerced.dropna()
        if not ok.empty:
            prof["numeric_probe"].update(
                min=float(ok.min()),
                max=float(ok.max()),
                mean=round(float(ok.mean()), 4),
                negative_count=int((ok < 0).sum()),
                zero_count=int((ok == 0).sum()),
            )

    # Date probe: which of the candidate formats actually parse, and how completely?
    if any(hint in lowered for hint in DATE_NAME_HINTS):
        probe: dict = {"format_match_counts": {}}
        for fmt in DATE_FORMATS:
            parsed = pd.to_datetime(stripped, format=fmt, errors="coerce")
            matched = int(parsed.notna().sum())
            if matched:
                probe["format_match_counts"][fmt] = matched
        # Best single format, plus examples of what it cannot handle.
        if probe["format_match_counts"]:
            best_fmt = max(probe["format_match_counts"], key=probe["format_match_counts"].get)
            parsed = pd.to_datetime(stripped, format=best_fmt, errors="coerce")
            unparsed = stripped[parsed.isna()]
            probe["dominant_format"] = best_fmt
            probe["unparsed_by_dominant_format"] = int(len(unparsed))
            probe["unparsed_examples"] = unparsed.unique()[:8].tolist()
            good = parsed.dropna()
            if not good.empty:
                probe["min"] = str(good.min())
                probe["max"] = str(good.max())
        prof["date_probe"] = probe

    return prof


def inspect_file(path: Path) -> dict:
    # dtype=str keeps the raw text intact; empty strings still become NaN so null counts
    # stay meaningful. utf-8-sig strips a BOM if one is present.
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=True)
    df.columns = [c for c in df.columns]  # preserve exactly as written in the header

    report: dict = {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "head": df.head(3).to_dict(orient="records"),
        "column_profiles": {},
    }

    # Header hygiene: stray whitespace or casing in the header row itself.
    odd_headers = [c for c in df.columns if c != c.strip() or c != c.strip().lower()]
    if odd_headers:
        report["headers_needing_normalization"] = odd_headers

    for col in df.columns:
        report["column_profiles"][col] = profile_column(df[col], col)

    # Candidate primary keys: unique + non-null across every row.
    report["candidate_primary_keys"] = [
        col
        for col, prof in report["column_profiles"].items()
        if prof["null_count"] == 0 and prof["distinct_count"] == report["row_count"]
    ]
    return report


def print_summary(report: dict) -> None:
    print(f"\n{'=' * 78}")
    print(f"{report['file']}  —  {report['row_count']:,} rows x {report['column_count']} cols"
          f"  ({report['size_bytes']:,} bytes)")
    print(f"{'=' * 78}")
    print(f"columns: {report['columns']}")
    if report["duplicate_full_rows"]:
        print(f"!! duplicate full rows: {report['duplicate_full_rows']:,}")
    if report.get("headers_needing_normalization"):
        print(f"!! headers needing normalization: {report['headers_needing_normalization']}")
    print(f"candidate PK(s): {report['candidate_primary_keys'] or 'none'}")

    for col, prof in report["column_profiles"].items():
        bits = [f"nulls={prof['null_count']:,}", f"distinct={prof['distinct_count']:,}"]
        if prof.get("whitespace_padded_count"):
            bits.append(f"!!whitespace={prof['whitespace_padded_count']:,}")
        if prof.get("casing_inconsistent"):
            bits.append("!!casing")
        np_ = prof.get("numeric_probe")
        if np_:
            if np_["parse_failures"]:
                bits.append(f"!!non_numeric={np_['parse_failures']:,}{np_['failure_examples'][:3]}")
            if "min" in np_:
                bits.append(f"range=[{np_['min']:g}, {np_['max']:g}]")
            if np_.get("negative_count"):
                bits.append(f"!!negatives={np_['negative_count']:,}")
        dp = prof.get("date_probe")
        if dp and dp.get("dominant_format"):
            bits.append(f"date_fmt={dp['dominant_format']}({dp['min'][:10]}..{dp['max'][:10]})")
            if dp["unparsed_by_dominant_format"]:
                bits.append(
                    f"!!unparsed={dp['unparsed_by_dominant_format']:,}{dp['unparsed_examples'][:2]}"
                )
        print(f"  {col:32s} {'  '.join(bits)}")
        if "value_counts" in prof:
            print(f"      values: {prof['value_counts']}")
        if prof.get("casing_variants"):
            print(f"      casing variants: {prof['casing_variants']}")


def main() -> None:
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSVs found in {RAW_DIR}")

    reports = {}
    for path in files:
        report = inspect_file(path)
        reports[path.name] = report
        print_summary(report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    print(f"\nFull report written to {REPORT_PATH.relative_to(REPO_ROOT)}")
    print(f"Files inspected: {len(reports)}")


if __name__ == "__main__":
    main()
