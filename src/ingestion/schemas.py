"""Physical source schemas — the expected shape of each raw CSV.

`contracts/kpi_contracts.yaml` owns *semantics* (what a KPI means, who may see it, which
drivers exist). This module owns *physics*: which columns each file has, their types, which
are nullable, which foreign keys must resolve, and which numeric ranges are plausible.
Splitting them keeps the judge-facing contract readable while still giving ingestion a
single, typed source of truth — no column name is ever spelled out twice in the pipeline.

Every value here was confirmed against the real files by `scripts/inspect_schemas.py`; see
`docs/DATA_DICTIONARY.md` for the evidence. Columns whose canonical value set is a contract
dimension carry `dimension=...` and are normalized against the contract at clean time;
columns whose value set is local to one file (e.g. `partner_type`) carry `categories=...`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Dtype = Literal["string", "int", "float", "date", "datetime"]
OutOfRangeAction = Literal["null_and_flag", "flag_only"]

ISO_DATE = "%Y-%m-%d"
ISO_DATETIME = "%Y-%m-%d %H:%M:%S"

# Bronze-layer provenance columns, prefixed to keep them clearly non-business.
SOURCE_FILE_COL = "_source_file"
LOAD_TIMESTAMP_COL = "_load_timestamp"
SOURCE_ROW_COL = "_source_row"
FLAGS_COL = "_dq_flags"

PROVENANCE_COLUMNS = (SOURCE_FILE_COL, LOAD_TIMESTAMP_COL, SOURCE_ROW_COL)


@dataclass(frozen=True)
class ColumnSpec:
    dtype: Dtype
    nullable: bool = False
    dimension: str | None = None
    categories: tuple[str, ...] | None = None
    date_format: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    on_out_of_range: OutOfRangeAction = "flag_only"
    # True when a null means "does not apply" rather than "we failed to capture it". A
    # non-festival day is not missing data, and flagging it as such would understate
    # data_completeness in Stage 5 on 716 of 730 days.
    null_means_not_applicable: bool = False
    note: str | None = None

    def __post_init__(self) -> None:
        if self.dimension and self.categories:
            raise ValueError("a column takes either a contract dimension or local categories")
        if self.dtype in ("date", "datetime") and not self.date_format:
            raise ValueError(f"{self.dtype} column needs an explicit date_format")
        if self.null_means_not_applicable and not self.nullable:
            raise ValueError("null_means_not_applicable requires nullable=True")


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_source: str
    ref_column: str


@dataclass(frozen=True)
class SourceSchema:
    columns: dict[str, ColumnSpec]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()
    dedupe_exact_rows: bool = True
    repairs: tuple[str, ...] = ()
    exclude_from_index_when_null: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------------------
# The eight sources
# ---------------------------------------------------------------------------------------

SOURCE_SCHEMAS: dict[str, SourceSchema] = {
    "orders": SourceSchema(
        columns={
            "order_id": ColumnSpec("string"),
            "order_datetime": ColumnSpec("datetime", date_format=ISO_DATETIME),
            "customer_id": ColumnSpec("string"),
            "restaurant_id": ColumnSpec("string", nullable=True),
            "delivery_partner_id": ColumnSpec("string", nullable=True),
            "region": ColumnSpec("string", dimension="region"),
            "channel": ColumnSpec("string", dimension="channel"),
            "order_status": ColumnSpec("string", dimension="order_status"),
            "order_value": ColumnSpec("float", min_value=0),
            "discount_amount": ColumnSpec("float", min_value=0),
            "delivery_fee": ColumnSpec("float", min_value=0),
            "platform_fee": ColumnSpec("float", min_value=0),
            "payment_method": ColumnSpec("string", nullable=True, dimension="payment_method"),
            "estimated_delivery_minutes": ColumnSpec("int", min_value=1, max_value=300),
            "actual_delivery_minutes": ColumnSpec(
                "float", nullable=True, min_value=1, max_value=300,
                note="30 nulls; never imputed — a missing delivery time stays missing",
            ),
        },
        primary_key=("order_id",),
        foreign_keys=(
            ForeignKey("customer_id", "customers", "customer_id"),
            ForeignKey("restaurant_id", "restaurants", "restaurant_id"),
            ForeignKey("delivery_partner_id", "delivery_partners", "delivery_partner_id"),
        ),
        repairs=(),
    ),
    "order_items": SourceSchema(
        columns={
            "order_id": ColumnSpec("string"),
            "item_id": ColumnSpec("string"),
            "order_item_id": ColumnSpec("string"),
            "restaurant_id": ColumnSpec("string"),
            "item_name": ColumnSpec("string"),
            "food_category": ColumnSpec("string", dimension="food_category"),
            "quantity": ColumnSpec("int", min_value=1, max_value=100),
            "item_price": ColumnSpec("float", min_value=0),
            "item_value": ColumnSpec("float", min_value=0),
        },
        primary_key=("order_item_id",),
        foreign_keys=(
            ForeignKey("order_id", "orders", "order_id"),
            ForeignKey("restaurant_id", "restaurants", "restaurant_id"),
        ),
        # item_value is the trustworthy column (see DATA_DICTIONARY.md section 7): it holds
        # the correct figure even on the 40 rows where an operand was corrupted.
        repairs=("recover_item_price_from_value", "recover_quantity_from_value"),
    ),
    "customers": SourceSchema(
        columns={
            "customer_id": ColumnSpec("string"),
            "customer_type": ColumnSpec("string", dimension="customer_type"),
            "registration_date": ColumnSpec("date", nullable=True, date_format=ISO_DATE),
            "home_region": ColumnSpec("string", dimension="region"),
        },
        primary_key=("customer_id",),
    ),
    "restaurants": SourceSchema(
        columns={
            "restaurant_id": ColumnSpec("string"),
            "restaurant_name": ColumnSpec("string"),
            "restaurant_segment": ColumnSpec("string", dimension="restaurant_segment"),
            "region": ColumnSpec("string", dimension="region"),
            "onboarding_date": ColumnSpec("date", date_format=ISO_DATE),
            "rating": ColumnSpec(
                "float", nullable=True, min_value=1.0, max_value=5.0,
                on_out_of_range="null_and_flag",
                note="10 rows outside 1-5 (9.9 x5, -1.0 x5): nulled and flagged, never clipped",
            ),
        },
        primary_key=("restaurant_id",),
    ),
    "delivery_partners": SourceSchema(
        columns={
            "delivery_partner_id": ColumnSpec("string"),
            "region": ColumnSpec("string", dimension="region"),
            "join_date": ColumnSpec("date", date_format=ISO_DATE),
            "partner_type": ColumnSpec(
                "string", categories=("Full-time", "Part-time", "Fleet Partner")
            ),
        },
        primary_key=("delivery_partner_id",),
    ),
    "marketing_daily": SourceSchema(
        columns={
            "date": ColumnSpec("date", date_format=ISO_DATE),
            "region": ColumnSpec("string", dimension="region"),
            "restaurant_segment": ColumnSpec("string", dimension="restaurant_segment"),
            "channel": ColumnSpec("string", dimension="channel"),
            "campaign_spend": ColumnSpec(
                "float", nullable=True, min_value=0,
                on_out_of_range="null_and_flag",
                note="15 negative rows: nulled and flagged, never zeroed — a negative spend "
                     "is unknown spend, and zeroing it would fabricate a data point",
            ),
        },
        # A composite key: this file is natively pre-aggregated, one row per cell per day.
        primary_key=("date", "region", "restaurant_segment", "channel"),
    ),
    "calendar": SourceSchema(
        columns={
            "date": ColumnSpec("date", date_format=ISO_DATE),
            "day_of_week": ColumnSpec(
                "string",
                categories=("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                            "Saturday", "Sunday"),
            ),
            "week_of_month": ColumnSpec("int", min_value=1, max_value=5),
            "festival": ColumnSpec(
                "string", nullable=True, null_means_not_applicable=True,
                note="716 nulls; one festival name only — QuickEats Food Festival, on 14 "
                     "days (Oct 15-21 in both 2025 and 2026). A null means 'not a festival "
                     "day', not 'unknown', so it is never counted as missing data",
            ),
        },
        primary_key=("date",),
    ),
    "business_documents": SourceSchema(
        columns={
            "document_id": ColumnSpec("string"),
            "document_date": ColumnSpec("date", date_format=ISO_DATE),
            "event_type": ColumnSpec("string"),
            "region": ColumnSpec("string", dimension="region"),
            "document_text": ColumnSpec(
                "string", nullable=True,
                note="DOC014 and DOC026 are empty; excluded from the Stage 4 vector index "
                     "but retained in silver and logged",
            ),
        },
        primary_key=("document_id",),
        # Nothing is dropped — but rows with no text must not reach the embedding index.
        exclude_from_index_when_null=("document_text",),
    ),
}


def schema(source_id: str) -> SourceSchema:
    try:
        return SOURCE_SCHEMAS[source_id]
    except KeyError:
        raise KeyError(
            f"unknown source {source_id!r}; known: {sorted(SOURCE_SCHEMAS)}"
        ) from None


def business_columns(source_id: str) -> list[str]:
    """Declared columns, in file order, excluding bronze provenance columns."""
    return list(schema(source_id).columns)
