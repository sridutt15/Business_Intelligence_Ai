"""Stage 1a — Bronze layer: load the raw CSVs as-is and attach source metadata.

Bronze is deliberately dumb. It is one-to-one with `data/raw/` — same row count, same
values, nothing deduplicated, nothing normalized, nothing typed. Every column is read as
text so the raw bytes survive intact: that is what lets the Silver layer *find* the
injected defects (mixed casing, a junk numeric, a stray date format) instead of letting
pandas' type inference quietly paper over them.

The only thing Bronze adds is provenance: which file a row came from, when it was loaded,
and its original row number, so any figure in a finished insight can be traced back to a
specific line of a specific CSV.

Run:  py -3 -m src.ingestion.load_raw
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingestion.schemas import (
    LOAD_TIMESTAMP_COL,
    SOURCE_FILE_COL,
    SOURCE_ROW_COL,
    SOURCE_SCHEMAS,
    business_columns,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
BRONZE_DIR = REPO_ROOT / "data" / "bronze"
MANIFEST_PATH = BRONZE_DIR / "_manifest.json"


def raw_path(source_id: str) -> Path:
    return RAW_DIR / f"{source_id}.csv"


def bronze_path(source_id: str) -> Path:
    return BRONZE_DIR / f"{source_id}.parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw(source_id: str) -> pd.DataFrame:
    """Read one raw CSV verbatim as text, with provenance columns appended."""
    path = raw_path(source_id)
    if not path.exists():
        raise FileNotFoundError(f"missing raw file for {source_id!r}: {path}")

    # dtype=str: no inference. utf-8-sig: tolerate a BOM. keep_default_na=True so an empty
    # field becomes NaN and null counts stay honest, but no other string is treated as null.
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=True)

    expected = business_columns(source_id)
    actual = list(frame.columns)
    missing = [column for column in expected if column not in actual]
    if missing:
        raise ValueError(
            f"{path.name}: declared columns absent from the file: {missing}\n"
            f"  file has: {actual}\n"
            f"  Update src/ingestion/schemas.py after re-running scripts/inspect_schemas.py."
        )

    frame[SOURCE_FILE_COL] = path.name
    frame[LOAD_TIMESTAMP_COL] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # 2-based: row 1 is the header, so this is the line number in the file.
    frame[SOURCE_ROW_COL] = range(2, len(frame) + 2)
    return frame


def build_bronze(source_ids: list[str] | None = None) -> dict[str, dict]:
    """Load every raw file into `data/bronze/` and write a lineage manifest."""
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    targets = source_ids or list(SOURCE_SCHEMAS)
    manifest: dict[str, dict] = {}

    for source_id in targets:
        frame = load_raw(source_id)
        destination = bronze_path(source_id)
        frame.to_parquet(destination, index=False)

        source = raw_path(source_id)
        expected = business_columns(source_id)
        actual = [column for column in frame.columns if not column.startswith("_")]
        manifest[source_id] = {
            "raw_file": source.name,
            "raw_bytes": source.stat().st_size,
            "raw_sha256": _sha256(source),
            "raw_modified": datetime.fromtimestamp(
                source.stat().st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds"),
            "bronze_file": destination.name,
            "bronze_bytes": destination.stat().st_size,
            "rows": int(len(frame)),
            "business_columns": actual,
            "undeclared_columns": [c for c in actual if c not in expected],
            "load_timestamp": frame[LOAD_TIMESTAMP_COL].iloc[0] if len(frame) else None,
        }
        print(
            f"  {source_id:20s} {len(frame):>7,d} rows  "
            f"{len(actual):>2d} cols  -> {destination.name} "
            f"({destination.stat().st_size:,} bytes)"
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_bronze(source_id: str) -> pd.DataFrame:
    path = bronze_path(source_id)
    if not path.exists():
        raise FileNotFoundError(
            f"bronze layer missing for {source_id!r}: {path}\n"
            f"  Run: py -3 -m src.ingestion.load_raw"
        )
    return pd.read_parquet(path)


def main() -> int:
    print(f"Bronze layer: {RAW_DIR.relative_to(REPO_ROOT)} -> {BRONZE_DIR.relative_to(REPO_ROOT)}\n")
    manifest = build_bronze()

    total_rows = sum(entry["rows"] for entry in manifest.values())
    raw_bytes = sum(entry["raw_bytes"] for entry in manifest.values())
    bronze_bytes = sum(entry["bronze_bytes"] for entry in manifest.values())
    undeclared = {
        source_id: entry["undeclared_columns"]
        for source_id, entry in manifest.items()
        if entry["undeclared_columns"]
    }

    print(f"\n  {len(manifest)} files, {total_rows:,} rows")
    print(f"  raw {raw_bytes:,} bytes -> bronze {bronze_bytes:,} bytes "
          f"({bronze_bytes / raw_bytes:.0%})")
    print(f"  manifest: {MANIFEST_PATH.relative_to(REPO_ROOT)}")

    if undeclared:
        print("\nWARN  columns present in the file but not declared in schemas.py:")
        for source_id, columns in undeclared.items():
            print(f"      {source_id}: {columns}")
        return 1

    print("\nPASS  every raw file loaded; all columns accounted for.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
