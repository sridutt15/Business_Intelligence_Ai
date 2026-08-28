"""Phase 1 acceptance tests — Bronze/Silver ingestion.

The load-bearing test here is `test_gov_reconciles_from_raw_to_silver`. Cleaning touched
2,500+ values, and the one thing that must *not* have changed is the money: GOV computed
from the silver layer has to equal GOV computed straight from the raw CSV after removing
the known duplicate rows. Everything else could pass while cleaning quietly ate revenue.

The rest assert the two halves of the governing rule: defects are gone (canonical values,
unique keys, resolvable FKs, consistent item arithmetic) and nothing was invented (null
counts preserved, no interpolation, quarantine instead of a guessed key).

Run:  py -3 -m pytest tests/test_ingestion.py -q
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.contracts import load_contract
from src.ingestion.clean import (
    DQ_LOG_PATH,
    MARKETING_GAPS_PATH,
    REJECTED_DIR,
    read_silver,
    silver_path,
)
from src.ingestion.load_raw import RAW_DIR, bronze_path, read_bronze
from src.ingestion.schemas import FLAGS_COL, SOURCE_SCHEMAS, schema
from src.ingestion.validate import validate_layer

RAW_ROW_COUNTS = {
    "orders": 180_120,
    "order_items": 327_811,
    "customers": 40_000,
    "restaurants": 1_500,
    "delivery_partners": 4_500,
    "marketing_daily": 35_040,
    "calendar": 730,
    "business_documents": 30,
}

# Rows removed on the way to silver: exact duplicates, plus quarantined key collisions.
EXPECTED_SILVER_ROW_COUNTS = {
    "orders": 180_000,          # -120 exact duplicates
    "order_items": 327_771,     # -40 exact duplicates
    "customers": 40_000,
    "restaurants": 1_500,
    "delivery_partners": 4_500,
    "marketing_daily": 35_016,  # -24 quarantined key collisions
    "calendar": 730,
    "business_documents": 30,
}


def require_layers() -> None:
    if not bronze_path("orders").exists() or not silver_path("orders").exists():
        pytest.skip("run: py -3 -m src.ingestion.load_raw && py -3 -m src.ingestion.clean")


@pytest.fixture(scope="module")
def silver() -> dict[str, pd.DataFrame]:
    require_layers()
    return {source_id: read_silver(source_id) for source_id in SOURCE_SCHEMAS}


@pytest.fixture(scope="module")
def dq_log() -> dict:
    require_layers()
    return json.loads(DQ_LOG_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------ bronze


def test_bronze_is_one_to_one_with_raw():
    require_layers()
    for source_id, expected in RAW_ROW_COUNTS.items():
        assert len(read_bronze(source_id)) == expected, source_id


def test_bronze_preserves_raw_text_verbatim():
    # Bronze must not normalize: the padded and mis-cased values have to survive, or the
    # Silver layer has nothing to detect and the defect census is a fiction.
    require_layers()
    orders = read_bronze("orders")
    assert (orders.region != orders.region.str.strip()).sum() == 60
    assert orders.order_status.isin(["delivered", "cancelled"]).sum() == 55
    assert read_bronze("marketing_daily").channel.eq("mobile app").sum() == 20


def test_bronze_carries_provenance():
    require_layers()
    orders = read_bronze("orders")
    assert orders._source_file.unique().tolist() == ["orders.csv"]
    assert orders._source_row.min() == 2  # row 1 is the header
    assert orders._source_row.is_unique


# ------------------------------------------------------------------ silver: money first


def test_gov_reconciles_from_raw_to_silver(silver):
    """The whole point of the cleaning stage: no money changed hands.

    GOV from silver must equal GOV computed directly from the raw CSV, after dropping the
    120 exact duplicate rows and excluding cancellations, per the contract formula.
    """
    raw = pd.read_csv(RAW_DIR / "orders.csv").drop_duplicates()
    raw_status = raw.order_status.str.strip().str.title()
    raw_gov = raw.loc[raw_status != "Cancelled", "order_value"].sum()
    raw_orders = raw.loc[raw_status != "Cancelled", "order_id"].nunique()

    frame = silver["orders"]
    live = frame[frame.order_status != "Cancelled"]
    silver_gov = float(live.order_value.sum())

    assert silver_gov == pytest.approx(raw_gov, rel=1e-9), (
        f"GOV drifted during cleaning: raw {raw_gov:,.2f} vs silver {silver_gov:,.2f}"
    )
    assert live.order_id.nunique() == raw_orders


def test_item_value_reconciles_and_all_operands_are_now_consistent(silver):
    items = silver["order_items"]
    recomputed = items.quantity.astype("float64") * items.item_price.astype("float64")
    delta = (recomputed - items.item_value.astype("float64")).abs()
    # Tolerance of 0.02: recovering a quantity requires rounding to a whole number, so
    # quantity x price can land a cent or two from the stored item_value.
    assert (delta > 0.02).sum() == 0, (
        f"{(delta > 0.02).sum()} rows still fail item_value == quantity x item_price"
    )
    assert (items.item_price < 0).sum() == 0
    assert (items.quantity < 1).sum() == 0


# --------------------------------------------------------- silver: defects are resolved


def test_silver_row_counts_are_exactly_as_accounted_for(silver):
    for source_id, expected in EXPECTED_SILVER_ROW_COUNTS.items():
        assert len(silver[source_id]) == expected, source_id


def test_silver_validation_reports_zero_errors(silver):
    report = validate_layer(silver, "silver", strict=True)
    assert report.errors == [], [f.line() for f in report.errors]


def test_no_non_canonical_dimension_values_remain(silver):
    contract = load_contract()
    for source_id, frame in silver.items():
        for column, spec in schema(source_id).columns.items():
            if spec.dimension:
                allowed = set(contract.canonical_values(spec.dimension))
            elif spec.categories:
                allowed = set(spec.categories)
            else:
                continue
            values = set(frame[column].dropna().unique())
            assert values <= allowed, f"{source_id}.{column} has {values - allowed}"


def test_no_whitespace_padding_remains(silver):
    for source_id, frame in silver.items():
        for column, spec in schema(source_id).columns.items():
            if spec.dtype != "string":
                continue
            text = frame[column].dropna().astype(str)
            assert (text != text.str.strip()).sum() == 0, f"{source_id}.{column}"


def test_primary_keys_are_unique_in_silver(silver):
    for source_id, frame in silver.items():
        key = list(schema(source_id).primary_key)
        assert not frame.duplicated(subset=key).any(), f"{source_id} key {key}"
        assert not frame[key].isna().any().any(), f"{source_id} key {key} has nulls"


def test_dates_are_typed_not_strings(silver):
    for source_id, frame in silver.items():
        for column, spec in schema(source_id).columns.items():
            if spec.dtype in ("date", "datetime"):
                assert pd.api.types.is_datetime64_any_dtype(frame[column]), (
                    f"{source_id}.{column} is {frame[column].dtype}, not datetime"
                )


def test_date_coverage_is_the_full_730_days(silver):
    orders_days = silver["orders"].order_datetime.dt.normalize().nunique()
    assert orders_days == 730
    assert len(silver["calendar"]) == 730
    assert silver["marketing_daily"].date.nunique() == 730


# ------------------------------------------------------- silver: nothing was fabricated


def test_nulls_are_never_imputed(silver):
    # These counts must be identical to the raw file: cleaning may not fill a gap.
    assert silver["orders"].actual_delivery_minutes.isna().sum() == 30
    assert silver["orders"].restaurant_id.isna().sum() == 60
    assert silver["orders"].delivery_partner_id.isna().sum() == 80
    assert silver["orders"].payment_method.isna().sum() == 80
    assert silver["customers"].registration_date.isna().sum() == 20
    assert silver["business_documents"].document_text.isna().sum() == 2


def test_invalid_values_are_nulled_not_clipped(silver):
    # rating: 10 out-of-range values became null rather than being clamped to 1.0/5.0.
    ratings = silver["restaurants"].rating
    assert ratings.isna().sum() == 10
    assert ratings.min() >= 1.0 and ratings.max() <= 5.0
    assert (ratings == 5.0).sum() == 24, "a clipped 9.9 would have inflated the 5.0 bucket"

    # campaign_spend: 15 negatives became null rather than zero.
    spend = silver["marketing_daily"].campaign_spend
    assert spend.isna().sum() == 15
    assert (spend < 0).sum() == 0


def test_non_festival_days_are_not_treated_as_missing_data(silver):
    calendar = silver["calendar"]
    assert calendar.festival.isna().sum() == 716
    # A null festival means "not a festival day". Flagging it would depress Stage 5's
    # data_completeness on 98% of days.
    assert calendar[FLAGS_COL].eq("").all()
    assert calendar.festival.dropna().unique().tolist() == ["QuickEats Food Festival"]


def test_empty_documents_are_excluded_from_the_index_but_retained(silver):
    docs = silver["business_documents"]
    assert len(docs) == 30
    assert docs._index_eligible.sum() == 28
    assert set(docs.loc[~docs._index_eligible, "document_id"]) == {"DOC014", "DOC026"}


# ------------------------------------------------------------------ quarantine handling


def test_colliding_marketing_rows_are_quarantined_not_merged(silver):
    rejected_path = REJECTED_DIR / "marketing_daily.parquet"
    assert rejected_path.exists(), "quarantine file was not written"
    rejected = pd.read_parquet(rejected_path)
    assert len(rejected) == 24

    # Every quarantined row had a key field corrupted in the raw data.
    contract = load_contract()
    regions = set(contract.canonical_values("region"))
    channels = set(contract.canonical_values("channel"))
    raw = pd.read_csv(RAW_DIR / "marketing_daily.csv", dtype=str)
    corrupted = raw[~raw.region.isin(regions) | ~raw.channel.isin(channels)]
    assert len(corrupted) == 35, "expected 35 corrupted rows, 24 of which collide"

    # And the surviving marketing rows are unique per cell, so a join cannot double-count.
    key = ["date", "region", "restaurant_segment", "channel"]
    assert not silver["marketing_daily"].duplicated(subset=key).any()


def test_missing_marketing_cells_are_recorded_never_zero_filled():
    require_layers()
    gaps = pd.read_parquet(MARKETING_GAPS_PATH)
    assert len(gaps) == 24
    assert set(gaps.columns) == {
        "date", "region", "restaurant_segment", "channel", "marketing_data_status",
    }
    assert gaps.marketing_data_status.eq("missing").all()
    # The gaps must genuinely be absent from silver, not present with a zero.
    silver_marketing = read_silver("marketing_daily")
    key = ["date", "region", "restaurant_segment", "channel"]
    merged = gaps.assign(date=pd.to_datetime(gaps.date)).merge(
        silver_marketing[key], on=key, how="inner"
    )
    assert len(merged) == 0


# ---------------------------------------------------------------- the data-quality log


def test_dq_log_records_every_defect_class_with_a_handling_rule(dq_log):
    assert set(dq_log) >= {
        "generated_at", "contract_version", "governing_rule",
        "summary", "files", "cross_source", "bronze_validation", "silver_validation",
    }
    assert set(dq_log["files"]) == set(SOURCE_SCHEMAS)

    summary = dq_log["summary"]
    assert summary["rows_in"] == 589_731
    assert summary["rows_out"] == 589_547
    assert summary["duplicate_rows_dropped"] == 160
    assert summary["rows_quarantined"] == 24
    assert summary["values_repaired"] == 40
    assert summary["whitespace_stripped"] == 149
    assert summary["values_recased"] == 226
    assert summary["values_nulled_out_of_range"] == 25   # 10 rating + 15 campaign_spend
    assert summary["marketing_cells_missing"] == 24
    assert summary["silver_errors"] == 0


def test_dq_log_documents_raw_to_cleaned_examples(dq_log):
    # The brief asks for a visible raw-vs-cleaned distinction, so the log must carry actual
    # before/after values, not just counts.
    region = dq_log["files"]["orders"]["columns"]["region"]
    assert region["whitespace_stripped"] == 60
    assert any(e["raw"] != e["clean"] for e in region["whitespace_examples"])

    status = dq_log["files"]["orders"]["columns"]["order_status"]
    assert status["values_recased"] == 60
    assert {e["clean"] for e in status["recase_examples"]} <= {
        "Delivered", "Cancelled", "Picked Up", "Accepted",
    }

    repairs = dq_log["files"]["order_items"]["repairs"]
    assert {r["rule"] for r in repairs} == {
        "recover_item_price_from_value", "recover_quantity_from_value",
    }
    assert sum(r["rows_repaired"] for r in repairs) == 40
    for repair in repairs:
        assert repair["rationale"], "a repair must state why the value is recoverable"
        assert repair["examples"]


def test_dq_log_reports_referential_integrity_and_the_region_conflict(dq_log):
    integrity = dq_log["cross_source"]["referential_integrity"]
    assert len(integrity) == 5
    assert all(entry["orphans"] == 0 for entry in integrity), (
        "the defects are FK nulls, not dangling references"
    )

    authority = dq_log["cross_source"]["region_authority"]
    assert authority["conflicting_rows_raw"] == 1_658
    assert authority["conflicting_rows_after_dedupe"] == 1_657
    assert "orders.region" in authority["rule"]
