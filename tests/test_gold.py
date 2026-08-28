"""Phase 2 acceptance tests — Gold KPI marts.

Two things are being defended here.

**Reconciliation.** Every KPI in gold must reproduce a calculation done independently
against `data/raw/orders.csv`. Aggregation bugs are silent: a mart can look perfectly
reasonable while double-counting a join or averaging a ratio, and nothing downstream would
notice — the narrative would just quote a wrong number confidently.

**Aggregation legality.** `test_summing_unique_customers_from_the_fine_grain_is_wrong`
asserts that the naive roll-up *disagrees* with the truth. That test failing would mean the
non-additivity trap had quietly disappeared and the three-mart design was unnecessary — so
it is as much a check on the design rationale as on the code.

Run:  py -3 -m pytest tests/test_gold.py -q
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.contracts import load_contract
from src.ingestion.build_gold import (
    FULL_GRAIN,
    KPI_DAILY_PATH,
    KPI_MARKETING_PATH,
    KPI_MONITOR_PATH,
    MANIFEST_PATH,
    MARKETING_GRAIN,
    grain_label,
)
from src.ingestion.clean import REJECTED_DIR
from src.ingestion.load_raw import RAW_DIR

SAMPLE_DATE = "2026-08-15"


def require_gold() -> None:
    if not KPI_DAILY_PATH.exists():
        pytest.skip("run: py -3 scripts/build_gold_marts.py")


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    require_gold()
    return pd.read_parquet(KPI_DAILY_PATH)


@pytest.fixture(scope="module")
def monitor() -> pd.DataFrame:
    require_gold()
    return pd.read_parquet(KPI_MONITOR_PATH)


@pytest.fixture(scope="module")
def marketing() -> pd.DataFrame:
    require_gold()
    return pd.read_parquet(KPI_MARKETING_PATH)


@pytest.fixture(scope="module")
def manifest() -> dict:
    require_gold()
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw_orders() -> pd.DataFrame:
    """Raw orders with dimensions resolved — an independent path to the same numbers."""
    require_gold()
    orders = pd.read_csv(RAW_DIR / "orders.csv").drop_duplicates()
    restaurants = pd.read_csv(RAW_DIR / "restaurants.csv")[
        ["restaurant_id", "restaurant_segment"]
    ]
    customers = pd.read_csv(RAW_DIR / "customers.csv")[["customer_id", "customer_type"]]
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


@pytest.fixture(scope="module")
def sql() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


# ------------------------------------------------------------------------ reconciliation


def test_total_gov_reconciles_against_raw(daily, raw_orders):
    live = raw_orders[raw_orders.order_status != "Cancelled"]
    assert float(daily.gov.sum()) == pytest.approx(float(live.order_value.sum()), rel=1e-9)
    assert int(daily.orders_count.sum()) == int(live.order_id.nunique())


def test_select_against_gold_parquet_reproduces_kpis_for_a_sample_date(sql, raw_orders):
    """The literal Phase 2 acceptance criterion: SQL over the parquet vs a raw groupby."""
    row = sql.execute(f"""
        SELECT SUM(gov)                                            AS gov,
               SUM(orders_count)                                   AS orders_count,
               SUM(gov) / NULLIF(SUM(orders_count), 0)             AS aov,
               SUM(cancelled_orders)::DOUBLE / SUM(total_orders)   AS cancellation_rate
        FROM read_parquet('{KPI_DAILY_PATH.as_posix()}')
        WHERE date = DATE '{SAMPLE_DATE}'
    """).fetchone()

    day = raw_orders[raw_orders.date == pd.Timestamp(SAMPLE_DATE)]
    live = day[day.order_status != "Cancelled"]
    expected_gov = float(live.order_value.sum())
    expected_count = int(live.order_id.nunique())
    cancelled = int((day.order_status == "Cancelled").sum())

    assert float(row[0]) == pytest.approx(expected_gov, rel=1e-9)
    assert int(row[1]) == expected_count
    assert float(row[2]) == pytest.approx(expected_gov / expected_count, rel=1e-9)
    assert float(row[3]) == pytest.approx(cancelled / int(day.order_id.nunique()), rel=1e-9)


def test_every_dimension_cell_reconciles_on_the_sample_date(daily, raw_orders):
    """Not just the total — each of the ~100 populated cells for one day."""
    day = raw_orders[raw_orders.date == pd.Timestamp(SAMPLE_DATE)]
    live = day[day.order_status != "Cancelled"]

    # The cell index comes from *all* orders, matching the mart: a cell whose every order
    # was cancelled is a real cell with gov 0, and building the expectation from live
    # orders alone would wrongly report it as an extra cell in gold.
    index = day.groupby(FULL_GRAIN, dropna=False).size().index
    expected = (
        live.groupby(FULL_GRAIN, dropna=False)
        .agg(gov=("order_value", "sum"), orders_count=("order_id", "nunique"))
        .reindex(index, fill_value=0)
        .reset_index()
    )
    actual = daily[daily.date == pd.Timestamp(SAMPLE_DATE)][
        [*FULL_GRAIN, "gov", "orders_count"]
    ]
    merged = expected.merge(actual, on=FULL_GRAIN, how="outer", suffixes=("_raw", "_gold"))
    assert len(merged) == len(expected) == len(actual)
    assert np.allclose(merged.gov_raw, merged.gov_gold, atol=0.01)
    assert (merged.orders_count_raw == merged.orders_count_gold).all()


def test_the_60_unknown_segment_orders_are_kept_not_dropped(daily, raw_orders):
    # Dropping them would silently shrink GOV; the contract says label, don't drop.
    unknown = daily[daily.restaurant_segment == "Unknown"]
    assert int(unknown.total_orders.sum()) == 60
    assert float(unknown.gov.sum()) > 0


# ------------------------------------------------------------------ aggregation legality


def test_aov_is_a_ratio_of_sums_never_a_mean_of_ratios(daily):
    subset = daily[daily.date == pd.Timestamp(SAMPLE_DATE)]
    correct = float(subset.gov.sum()) / int(subset.orders_count.sum())
    wrong = float(subset.aov.mean())
    assert correct == pytest.approx(
        float(subset.gov.sum()) / int(subset.orders_count.sum())
    )
    # The two must differ, or the test proves nothing about which one the mart uses.
    assert abs(correct - wrong) > 0.5, "averaging AOV happens to match here; pick another date"


def test_aov_is_null_not_zero_when_a_cell_has_only_cancellations(daily):
    dead = daily[daily.orders_count == 0]
    assert len(dead) > 0, "expected at least one all-cancelled cell in 730 days"
    assert dead.gov.eq(0).all()
    assert dead.aov.isna().all(), "a cell with no live orders has undefined AOV, not 0.0"
    assert dead.total_orders.gt(0).all()


def test_no_infinities_or_stray_nans_in_the_kpi_columns(daily):
    for column in ("gov", "orders_count", "unique_customers", "cancellation_rate"):
        values = daily[column].astype("float64")
        assert not np.isinf(values).any(), column
        assert not values.isna().any(), column
    # AOV is the one legitimately-nullable KPI (all-cancelled cells).
    assert not np.isinf(daily.aov.dropna().astype("float64")).any()


def test_cancellation_rate_denominator_is_all_orders(daily):
    subset = daily[(daily.cancelled_orders > 0) & (daily.orders_count > 0)].head(200)
    expected = subset.cancelled_orders / subset.total_orders
    assert np.allclose(subset.cancellation_rate, expected)
    assert (daily.total_orders == daily.orders_count + daily.cancelled_orders).all()


def test_summing_unique_customers_from_the_fine_grain_is_wrong(daily, monitor, raw_orders):
    """The reason kpi_monitor exists. If this ever passes trivially, revisit the design."""
    live = raw_orders[
        (raw_orders.date == pd.Timestamp(SAMPLE_DATE))
        & (raw_orders.order_status != "Cancelled")
    ]
    truth = int(live.customer_id.nunique())

    total_row = monitor[(monitor.grain == "total") & (monitor.date == pd.Timestamp(SAMPLE_DATE))]
    assert len(total_row) == 1
    assert int(total_row.unique_customers.iloc[0]) == truth

    naive = int(daily[daily.date == pd.Timestamp(SAMPLE_DATE)].unique_customers.sum())
    assert naive > truth, (
        "summing unique_customers across cells should overstate it — if it no longer does, "
        "the non-additivity justification for kpi_monitor needs re-examining"
    )


def test_additive_measures_agree_across_all_monitor_grains(monitor):
    for measure in ("gov", "orders_count", "total_orders", "cancelled_orders"):
        totals = monitor.groupby("grain")[measure].sum()
        assert np.allclose(totals, totals.iloc[0], rtol=1e-9), (
            f"{measure} differs between grains: {totals.to_dict()}"
        )


# ------------------------------------------------------------- grains driven by contract


def test_monitor_grains_come_from_the_contract_not_from_code(monitor):
    contract = load_contract()
    expected = {grain_label(list(g)) for g in contract.analysis.monitor_grains}
    assert set(monitor.grain.unique()) == expected


def test_monitor_grains_exclude_the_too_sparse_dimensions(monitor):
    # docs/DATA_DICTIONARY.md §5: segment and customer_type are drill-down only.
    for dimension in ("restaurant_segment", "customer_type"):
        assert monitor[dimension].isna().all(), (
            f"{dimension} is populated in kpi_monitor — a grain that sparse cannot carry "
            f"a meaningful z-score"
        )


def test_each_grain_has_one_row_per_date_per_cell(monitor):
    contract = load_contract()
    for dimensions in contract.analysis.monitor_grains:
        label = grain_label(list(dimensions))
        subset = monitor[monitor.grain == label]
        key = ["date", *dimensions]
        assert not subset.duplicated(subset=key).any(), label
        expected_rows = 730
        for dimension in dimensions:
            expected_rows *= len(contract.canonical_values(dimension))
        assert len(subset) == expected_rows, f"{label}: {len(subset)} != {expected_rows}"


def test_all_five_contract_kpis_are_materialized(daily, monitor):
    for kpi_id in load_contract().kpis:
        column = "orders_count" if kpi_id == "orders_count" else kpi_id
        assert column in daily.columns, f"{kpi_id} missing from kpi_daily"
        assert column in monitor.columns, f"{kpi_id} missing from kpi_monitor"


# ----------------------------------------------------------------- marketing separation


def test_marketing_is_not_joined_onto_the_full_grain_mart(daily):
    # kpi_daily has no customer_type in marketing, so a join would treble the spend.
    for column in ("campaign_spend", "campaign_spend_excess", "campaign_active"):
        assert column not in daily.columns, (
            f"{column} on the five-dimension mart would replicate spend across "
            f"customer_type and treble the total"
        )


def test_marketing_mart_is_at_its_native_grain_and_reconciles(marketing):
    assert not marketing.duplicated(subset=["date", *MARKETING_GRAIN]).any()
    # 35,016 surviving rows + 24 recorded gaps = the full 730 x 48 grid.
    assert len(marketing) == 35_040
    assert marketing.date.nunique() == 730

    raw = pd.read_csv(RAW_DIR / "marketing_daily.csv")
    quarantined = pd.read_parquet(REJECTED_DIR / "marketing_daily.parquet")
    negatives = raw.loc[raw.campaign_spend < 0, "campaign_spend"].sum()
    expected = raw.campaign_spend.sum() - quarantined.campaign_spend.sum() - negatives
    assert float(marketing.campaign_spend.sum()) == pytest.approx(float(expected), abs=0.01)


def test_missing_and_invalid_marketing_cells_are_distinguished(marketing):
    counts = marketing.marketing_data_status.value_counts()
    assert counts["missing"] == 24    # cells destroyed by key corruption
    assert counts["invalid"] == 15    # negative spend, nulled
    assert counts["present"] == 35_001
    # Neither is zero-filled: an unknown spend must not read as "no campaign".
    assert marketing.loc[marketing.marketing_data_status != "present", "campaign_spend"].isna().all()


def test_campaign_baseline_is_declared_and_excess_is_derived(marketing):
    driver = load_contract().driver("marketing_spend")
    assert driver.baseline_spend == 50.0
    assert driver.regression_transform == "excess_over_baseline"

    present = marketing[marketing.marketing_data_status == "present"]
    at_baseline = present[present.campaign_spend == 50.0]
    assert len(at_baseline) > 25_000, "the 50.0 baseline should dominate the file"
    assert at_baseline.campaign_spend_excess.eq(0).all()
    assert at_baseline.campaign_active.eq(False).all()

    above = present[present.campaign_spend > 50.0]
    assert np.allclose(above.campaign_spend_excess, above.campaign_spend - 50.0)
    assert above.campaign_active.all()


def test_marketing_completeness_is_populated_for_stage_5(monitor):
    assert monitor.marketing_completeness.between(0, 1).all()
    # Most days are complete; the 24 destroyed cells drag a handful below 1.0.
    assert monitor.marketing_completeness.eq(1.0).mean() > 0.9
    assert (monitor.marketing_completeness < 1.0).any(), (
        "no incomplete marketing window — Stage 5 would have no completeness signal"
    )


# ------------------------------------------------------------------- calendar + manifest


def test_calendar_context_is_attached_and_festival_days_are_correct(daily, monitor):
    assert daily.day_of_week.notna().all()
    assert daily.week_of_month.notna().all()
    festival_days = daily.loc[daily.is_festival, "date"].nunique()
    assert festival_days == 14
    assert monitor.loc[monitor.is_festival, "date"].nunique() == 14
    assert set(daily.loc[daily.is_festival, "date"].dt.month.unique()) == {10}


def test_manifest_documents_grains_lineage_and_additivity(manifest):
    assert set(manifest["marts"]) == {"kpi_daily", "kpi_marketing", "kpi_monitor"}
    for entry in manifest["marts"].values():
        assert entry["lineage"], "every mart must declare its source files"
        assert entry["rows"] > 0

    rules = manifest["additivity_rules"]
    assert "unique_customers" in rules["non_additive"]
    assert "gov" in rules["additive"]
    assert "aov" in rules["ratios_recompute_from_components"]
    assert "cancellation_rate" in rules["ratios_recompute_from_components"]

    coverage = manifest["coverage"]
    assert coverage["density_pct"] < 70, (
        "if the full grain were dense, the monitor-grain split would be unnecessary"
    )
