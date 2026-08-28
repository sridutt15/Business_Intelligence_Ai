"""Build the Gold KPI marts, then cross-check them against the raw CSVs.

The build is in `src/ingestion/build_gold.py`; this script runs it and then verifies it the
way Phase 2's acceptance criterion asks: a `SELECT` against the gold parquet must reproduce
GOV / Orders / AOV / Unique Customers / Cancellation Rate figures computed independently by
a pandas groupby straight off `data/raw/orders.csv`.

The cross-check deliberately re-derives the numbers from the *raw* file with its own minimal
cleaning, rather than from the silver layer. Comparing gold against silver would only prove
the aggregation step; comparing against raw proves the whole chain, cleaning included.

It also demonstrates the non-additivity trap: the same script shows what you would get by
naively SUMming `unique_customers` up from the fine-grained mart, and how far off it is.

Run:  py -3 scripts/build_gold_marts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.contracts import load_contract  # noqa: E402
from src.ingestion.build_gold import (  # noqa: E402
    KPI_DAILY_PATH,
    KPI_MARKETING_PATH,
    KPI_MONITOR_PATH,
    MANIFEST_PATH,
    build_gold,
)

RAW_ORDERS = REPO_ROOT / "data" / "raw" / "orders.csv"
RAW_RESTAURANTS = REPO_ROOT / "data" / "raw" / "restaurants.csv"
RAW_CUSTOMERS = REPO_ROOT / "data" / "raw" / "customers.csv"

# Sample dates for the cross-check: one ordinary day, one festival day, one near the EVT
# documents that anchor the demo scenarios.
SAMPLE_DATES = ["2026-08-15", "2026-10-17", "2025-03-02"]
TOLERANCE = 0.01


def raw_orders_with_dimensions() -> pd.DataFrame:
    """Independent re-implementation of the pipeline, straight off the raw CSVs."""
    orders = pd.read_csv(RAW_ORDERS).drop_duplicates()
    restaurants = pd.read_csv(RAW_RESTAURANTS)[["restaurant_id", "restaurant_segment"]]
    customers = pd.read_csv(RAW_CUSTOMERS)[["customer_id", "customer_type"]]

    for frame, columns in (
        (orders, ["region", "channel", "order_status"]),
        (restaurants, ["restaurant_segment"]),
        (customers, ["customer_type"]),
    ):
        for column in columns:
            frame[column] = frame[column].astype(str).str.strip().str.title()

    merged = (
        orders.merge(restaurants, on="restaurant_id", how="left")
        .merge(customers, on="customer_id", how="left")
    )
    merged["restaurant_segment"] = merged.restaurant_segment.fillna("Unknown")
    merged["customer_type"] = merged.customer_type.fillna("Unknown")
    merged["date"] = pd.to_datetime(merged.order_datetime).dt.normalize()
    return merged


def raw_kpis(orders: pd.DataFrame) -> dict[str, float]:
    live = orders[orders.order_status != "Cancelled"]
    total_orders = orders.order_id.nunique()
    cancelled = orders.loc[orders.order_status == "Cancelled", "order_id"].nunique()
    gov = float(live.order_value.sum())
    count = int(live.order_id.nunique())
    return {
        "gov": gov,
        "orders_count": count,
        "unique_customers": int(live.customer_id.nunique()),
        "aov": gov / count if count else float("nan"),
        "cancellation_rate": cancelled / total_orders if total_orders else float("nan"),
    }


def gold_kpis_via_sql(connection: duckdb.DuckDBPyConnection, where: str) -> dict[str, float]:
    """Read the KPIs back out of the gold parquet with SQL.

    AOV and cancellation rate are recomputed from their components rather than averaged —
    averaging a ratio across cells is the classic aggregation bug the semantic contract
    exists to prevent.
    """
    row = connection.execute(f"""
        SELECT
            SUM(gov)                                   AS gov,
            SUM(orders_count)                          AS orders_count,
            SUM(gov) / NULLIF(SUM(orders_count), 0)    AS aov,
            SUM(cancelled_orders) / NULLIF(SUM(total_orders), 0) AS cancellation_rate
        FROM read_parquet('{KPI_DAILY_PATH.as_posix()}')
        WHERE {where}
    """).fetchone()
    return {
        "gov": float(row[0] or 0.0),
        "orders_count": int(row[1] or 0),
        "aov": float(row[2]) if row[2] is not None else float("nan"),
        "cancellation_rate": float(row[3]) if row[3] is not None else float("nan"),
    }


def compare(label: str, expected: dict, actual: dict, keys: list[str]) -> list[str]:
    failures = []
    print(f"\n  {label}")
    print(f"    {'measure':22s} {'from raw CSV':>18s} {'from gold parquet':>18s}  status")
    for key in keys:
        want, got = expected[key], actual[key]
        if pd.isna(want) and pd.isna(got):
            ok = True
        else:
            ok = abs(want - got) <= max(TOLERANCE, abs(want) * 1e-9)
        status = "OK" if ok else "MISMATCH"
        if not ok:
            failures.append(f"{label}: {key} raw={want} gold={got}")
        fmt = ",.4f" if key in ("aov", "cancellation_rate") else ",.2f"
        print(f"    {key:22s} {want:>18{fmt}} {got:>18{fmt}}  {status}")
    return failures


def main() -> int:
    print("Building Gold KPI marts from the silver layer ...\n")
    manifest = build_gold()

    for name, entry in manifest["marts"].items():
        print(f"  {name:16s} {entry['rows']:>7,d} rows  grain={entry['grain']}")
    coverage = manifest["coverage"]
    print(f"\n  full-grain coverage: {coverage['populated_cell_days']:,} of "
          f"{coverage['possible_cell_days']:,} possible (cell, day) slots "
          f"= {coverage['density_pct']}%")
    print(f"  manifest: {MANIFEST_PATH.relative_to(REPO_ROOT)}")

    # ---------------------------------------------------------------- cross-check
    print(f"\n{'=' * 78}\nCROSS-CHECK — gold parquet (SQL) vs raw CSV (pandas)\n{'=' * 78}")
    orders = raw_orders_with_dimensions()
    connection = duckdb.connect()
    failures: list[str] = []

    expected_all = raw_kpis(orders)
    actual_all = gold_kpis_via_sql(connection, "1 = 1")
    failures += compare("whole dataset (730 days)", expected_all, actual_all,
                        ["gov", "orders_count", "aov", "cancellation_rate"])

    for date in SAMPLE_DATES:
        day = orders[orders.date == pd.Timestamp(date)]
        failures += compare(
            f"{date} — all dimensions ({len(day):,} raw orders)",
            raw_kpis(day),
            gold_kpis_via_sql(connection, f"date = DATE '{date}'"),
            ["gov", "orders_count", "aov", "cancellation_rate"],
        )

    # A single dimension cell, to prove the grain itself is right and not just the total.
    date, region, channel = "2026-08-15", "North", "Mobile App"
    cell = orders[
        (orders.date == pd.Timestamp(date))
        & (orders.region == region)
        & (orders.channel == channel)
    ]
    failures += compare(
        f"{date} / {region} / {channel} ({len(cell):,} raw orders)",
        raw_kpis(cell),
        gold_kpis_via_sql(
            connection,
            f"date = DATE '{date}' AND region = '{region}' AND channel = '{channel}'",
        ),
        ["gov", "orders_count", "aov", "cancellation_rate"],
    )

    # ------------------------------------------- non-additive measures via kpi_monitor
    print(f"\n{'=' * 78}\nNON-ADDITIVE CHECK — unique_customers must come from kpi_monitor\n{'=' * 78}")
    contract = load_contract()
    date = "2026-08-15"
    for region in contract.canonical_values("region"):
        raw_unique = int(
            orders[
                (orders.date == pd.Timestamp(date))
                & (orders.region == region)
                & (orders.order_status != "Cancelled")
            ].customer_id.nunique()
        )
        monitor_unique = connection.execute(f"""
            SELECT unique_customers FROM read_parquet('{KPI_MONITOR_PATH.as_posix()}')
            WHERE grain = 'region' AND date = DATE '{date}' AND region = '{region}'
        """).fetchone()
        rolled_up = connection.execute(f"""
            SELECT SUM(unique_customers) FROM read_parquet('{KPI_DAILY_PATH.as_posix()}')
            WHERE date = DATE '{date}' AND region = '{region}'
        """).fetchone()

        got = int(monitor_unique[0]) if monitor_unique else -1
        naive = int(rolled_up[0] or 0)
        ok = got == raw_unique
        if not ok:
            failures.append(f"unique_customers {region}: raw={raw_unique} monitor={got}")
        print(f"  {date} {region:6s}  raw={raw_unique:>4d}  kpi_monitor={got:>4d}  "
              f"{'OK' if ok else 'MISMATCH'}   "
              f"(naive SUM of kpi_daily would say {naive:>4d}, "
              f"+{naive - raw_unique} too many)")

    # The error compounds badly over a window, which is the grain Stage 3 actually analyses.
    window_start, window_end = "2026-08-09", "2026-08-15"
    raw_window = int(
        orders[
            orders.date.between(pd.Timestamp(window_start), pd.Timestamp(window_end))
            & (orders.order_status != "Cancelled")
        ].customer_id.nunique()
    )
    naive_window = int(connection.execute(f"""
        SELECT SUM(unique_customers) FROM read_parquet('{KPI_DAILY_PATH.as_posix()}')
        WHERE date BETWEEN DATE '{window_start}' AND DATE '{window_end}'
    """).fetchone()[0] or 0)
    print(f"\n  Over the 7-day window {window_start}..{window_end}, company-wide:")
    print(f"    true unique customers            {raw_window:>7,d}")
    print(f"    naive SUM of kpi_daily           {naive_window:>7,d}   "
          f"(+{naive_window - raw_window:,} = "
          f"{(naive_window - raw_window) / raw_window:.1%} overstated)")
    print("    -> Stage 2/3 must aggregate distinct counts from the order rows, never sum "
          "them.")

    # ------------------------------------------------------- marketing grain integrity
    print(f"\n{'=' * 78}\nMARKETING GRAIN — spend must not be duplicated across customer_type\n{'=' * 78}")
    raw_spend = float(
        pd.read_csv(REPO_ROOT / "data" / "raw" / "marketing_daily.csv").campaign_spend.sum()
    )
    mart_spend = connection.execute(f"""
        SELECT SUM(campaign_spend) FROM read_parquet('{KPI_MARKETING_PATH.as_posix()}')
    """).fetchone()[0]
    quarantined = pd.read_parquet(
        REPO_ROOT / "data" / "silver" / "_rejected" / "marketing_daily.parquet"
    )
    invalidated = pd.read_csv(REPO_ROOT / "data" / "raw" / "marketing_daily.csv")
    invalidated = invalidated.loc[invalidated.campaign_spend < 0, "campaign_spend"].sum()
    expected_spend = raw_spend - float(quarantined.campaign_spend.sum()) - float(invalidated)
    delta = abs(float(mart_spend) - expected_spend)
    print(f"  raw total spend                     {raw_spend:>14,.2f}")
    print(f"  less 24 quarantined rows            {-float(quarantined.campaign_spend.sum()):>14,.2f}")
    print(f"  less 15 invalidated negative rows   {-float(invalidated):>14,.2f}")
    print(f"  = expected in kpi_marketing         {expected_spend:>14,.2f}")
    print(f"  actual in kpi_marketing             {float(mart_spend):>14,.2f}   "
          f"{'OK' if delta <= TOLERANCE else 'MISMATCH'}")
    if delta > TOLERANCE:
        failures.append(f"marketing spend: expected {expected_spend} got {mart_spend}")

    print(f"\n{'=' * 78}")
    if failures:
        print(f"FAIL  {len(failures)} cross-check mismatch(es):")
        for failure in failures:
            print(f"      - {failure}")
        return 1
    print("PASS  every gold figure reproduces an independent calculation from the raw CSVs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
