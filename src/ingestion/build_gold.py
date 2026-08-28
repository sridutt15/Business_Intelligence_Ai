"""Stage 1d — Gold layer: KPI marts at the grains where each measure is actually valid.

Three marts, not one, because "just aggregate everything to the finest grain and roll up"
is wrong twice over in this dataset:

1. **`unique_customers` is non-additive.** One customer ordering from two channels is two
   rows in the fine-grained mart but one unique customer at region level. Summing the fine
   grain overstates it. So `kpi_monitor` recomputes distinct counts *directly from silver*
   at each monitoring grain rather than rolling up `kpi_daily`.
2. **`marketing_daily` has no `customer_type`.** Joining it onto the five-dimension grain
   would replicate each spend row across all three customer types and treble the total. So
   marketing stays in its own mart at its own native grain.

| Mart | Grain | Holds |
|---|---|---|
| `kpi_daily` | date x region x segment x channel x customer_type | order-derived measures + calendar context |
| `kpi_marketing` | date x region x segment x channel | campaign spend (its native grain) |
| `kpi_monitor` | date x each contract `monitor_grain` | the same 5 KPIs, distinct counts recomputed exactly |

Every KPI in all three marts is produced by one function, `aggregate_kpis`, so the formulas
cannot drift between the mart the UI drills into and the mart the anomaly detector reads.

Run:  py -3 scripts/build_gold_marts.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.contracts import KpiContract, load_contract
from src.ingestion.clean import read_silver

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLD_DIR = REPO_ROOT / "data" / "gold"
MANIFEST_PATH = GOLD_DIR / "_manifest.json"

KPI_DAILY_PATH = GOLD_DIR / "kpi_daily.parquet"
KPI_MARKETING_PATH = GOLD_DIR / "kpi_marketing.parquet"
KPI_MONITOR_PATH = GOLD_DIR / "kpi_monitor.parquet"

FULL_GRAIN = ["region", "restaurant_segment", "channel", "customer_type"]
MARKETING_GRAIN = ["region", "restaurant_segment", "channel"]

# Label for the total grain in kpi_monitor, and the separator for composite grain labels.
TOTAL_GRAIN_LABEL = "total"
GRAIN_SEPARATOR = "|"

# The five monitored KPIs, plus the two count columns their formulas need.
KPI_COLUMNS = ["gov", "orders_count", "unique_customers", "aov", "cancellation_rate"]


def grain_label(dimensions: list[str]) -> str:
    return GRAIN_SEPARATOR.join(dimensions) if dimensions else TOTAL_GRAIN_LABEL


# ---------------------------------------------------------------------------------------
# The single source of KPI arithmetic
# ---------------------------------------------------------------------------------------


def aggregate_kpis(orders: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Compute all five KPIs plus supporting measures, grouped by `keys`.

    Used for every grain in every mart, so a formula change lands everywhere at once.
    Formulas come from `contracts/kpi_contracts.yaml`:

        gov               = SUM(order_value)      WHERE status != 'Cancelled'
        orders_count      = COUNT(DISTINCT order_id)  WHERE status != 'Cancelled'
        unique_customers  = COUNT(DISTINCT customer_id) WHERE status != 'Cancelled'
        aov               = gov / orders_count
        cancellation_rate = COUNT(order_id WHERE status == 'Cancelled') / COUNT(order_id)

    Note the cancellation-rate denominator is *all* orders, while the other three exclude
    cancellations — so the mart has to carry both counts.
    """
    frame = orders
    group_keys = keys
    if not group_keys:
        # A single total row: group on a constant so the same code path serves every grain.
        frame = frame.assign(_total=TOTAL_GRAIN_LABEL)
        group_keys = ["_total"]

    is_cancelled = frame.order_status == "Cancelled"
    live = frame[~is_cancelled]
    cancelled = frame[is_cancelled]

    # The row index comes from *all* orders: a cell whose every order was cancelled is a
    # real cell with gov = 0, not an absent one.
    base = frame.groupby(group_keys, observed=True, dropna=False).agg(
        total_orders=("order_id", "nunique"),
        total_order_value=("order_value", "sum"),
    )

    live_agg = live.groupby(group_keys, observed=True, dropna=False).agg(
        gov=("order_value", "sum"),
        orders_count=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        discount_amount=("discount_amount", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        platform_fee=("platform_fee", "sum"),
        distinct_restaurants=("restaurant_id", "nunique"),
        distinct_delivery_partners=("delivery_partner_id", "nunique"),
        avg_actual_delivery_minutes=("actual_delivery_minutes", "mean"),
        avg_estimated_delivery_minutes=("estimated_delivery_minutes", "mean"),
        orders_missing_delivery_time=("actual_delivery_minutes", lambda s: int(s.isna().sum())),
        orders_missing_partner=("delivery_partner_id", lambda s: int(s.isna().sum())),
        orders_missing_payment=("payment_method", lambda s: int(s.isna().sum())),
        orders_unknown_segment=(
            "restaurant_segment", lambda s: int((s == "Unknown").sum())
        ),
    )

    cancelled_agg = cancelled.groupby(group_keys, observed=True, dropna=False).agg(
        cancelled_orders=("order_id", "nunique"),
        cancelled_order_value=("order_value", "sum"),
    )

    mart = base.join(live_agg, how="left").join(cancelled_agg, how="left")

    # A cell with no live orders has gov 0 and no customers — not a null.
    for column in ("gov", "orders_count", "unique_customers", "discount_amount",
                   "delivery_fee", "platform_fee", "distinct_restaurants",
                   "distinct_delivery_partners", "orders_missing_delivery_time",
                   "orders_missing_partner", "orders_missing_payment",
                   "orders_unknown_segment", "cancelled_orders", "cancelled_order_value"):
        mart[column] = mart[column].fillna(0)

    # Ratios. AOV is undefined (not zero) when a cell has no live orders — leaving it null
    # keeps a meaningless 0.0 out of the anomaly baselines.
    mart["aov"] = (mart.gov / mart.orders_count).where(mart.orders_count > 0)
    mart["cancellation_rate"] = (
        mart.cancelled_orders / mart.total_orders
    ).where(mart.total_orders > 0)
    mart["delivery_overrun_minutes"] = (
        mart.avg_actual_delivery_minutes - mart.avg_estimated_delivery_minutes
    )

    mart = mart.reset_index()
    if "_total" in mart.columns:
        mart = mart.drop(columns=["_total"])

    counts = ["total_orders", "orders_count", "unique_customers", "cancelled_orders",
              "distinct_restaurants", "distinct_delivery_partners",
              "orders_missing_delivery_time", "orders_missing_partner",
              "orders_missing_payment", "orders_unknown_segment"]
    for column in counts:
        mart[column] = mart[column].astype("int64")
    for column in mart.columns:
        if column not in counts and pd.api.types.is_numeric_dtype(mart[column]):
            mart[column] = mart[column].astype("float64")
    return mart


# ---------------------------------------------------------------------------------------
# Dimension resolution
# ---------------------------------------------------------------------------------------


def resolve_dimensions(contract: KpiContract) -> pd.DataFrame:
    """Silver orders, widened with the two dimensions that live in other tables.

    `region` and `channel` are native to orders. `restaurant_segment` and `customer_type`
    require a join, and the 60 orders with a null `restaurant_id` get the contract's
    `Unknown` label rather than being dropped — dropping them would break the GOV
    reconciliation against the raw file.
    """
    orders = read_silver("orders")
    restaurants = read_silver("restaurants")[["restaurant_id", "restaurant_segment"]]
    customers = read_silver("customers")[["customer_id", "customer_type"]]

    # orders.region is authoritative per the contract; restaurants.region is deliberately
    # not joined, so the 1,657 conflicting rows keep their fulfilment region.
    widened = (
        orders.drop(columns=["restaurant_segment"], errors="ignore")
        .merge(restaurants, on="restaurant_id", how="left")
        .merge(customers, on="customer_id", how="left")
    )

    segment_unknown = contract.dimensions["restaurant_segment"].unknown_label or "Unknown"
    type_unknown = contract.dimensions["customer_type"].unknown_label or "Unknown"
    widened["restaurant_segment"] = (
        widened.restaurant_segment.astype("string").fillna(segment_unknown)
    )
    widened["customer_type"] = widened.customer_type.astype("string").fillna(type_unknown)
    widened["date"] = widened.order_datetime.dt.normalize()

    if len(widened) != len(orders):
        raise ValueError(
            f"dimension join changed the row count ({len(orders):,} -> {len(widened):,}); "
            f"a reference table has duplicate keys"
        )
    return widened


def attach_calendar(mart: pd.DataFrame) -> pd.DataFrame:
    """Join daily calendar context. `is_festival` is derived, `festival` stays nullable."""
    calendar = read_silver("calendar")[["date", "day_of_week", "week_of_month", "festival"]]
    merged = mart.merge(calendar, on="date", how="left")
    if merged.day_of_week.isna().any():
        missing = merged.loc[merged.day_of_week.isna(), "date"].nunique()
        raise ValueError(f"{missing} mart dates have no calendar row")
    merged["is_festival"] = merged.festival.notna()
    return merged


# ---------------------------------------------------------------------------------------
# The three marts
# ---------------------------------------------------------------------------------------


def build_kpi_daily(orders: pd.DataFrame) -> pd.DataFrame:
    """Full-grain mart: the drill-down surface for Stage 3."""
    mart = aggregate_kpis(orders, ["date", *FULL_GRAIN])
    return attach_calendar(mart).sort_values(["date", *FULL_GRAIN]).reset_index(drop=True)


def build_kpi_marketing(contract: KpiContract) -> pd.DataFrame:
    """Marketing at its own native grain, with the 24 destroyed cells recorded as missing.

    `campaign_spend` sits at exactly 50.0 on 72.6% of rows — that is a "no active campaign"
    baseline, not a measurement. Stage 3 must regress on the excess over it, so the excess
    and an activity flag are materialized here rather than recomputed ad hoc.
    """
    marketing = read_silver("marketing_daily")[
        ["date", *MARKETING_GRAIN, "campaign_spend"]
    ].copy()

    driver = contract.driver("marketing_spend")
    baseline = driver.baseline_spend or 0.0
    marketing["campaign_spend_baseline"] = baseline
    marketing["campaign_spend_excess"] = (
        (marketing.campaign_spend - baseline).clip(lower=0)
    )
    marketing["campaign_active"] = marketing.campaign_spend > baseline
    # A null spend (the 15 invalidated negatives) is unknown, not inactive.
    marketing.loc[marketing.campaign_spend.isna(), "campaign_active"] = pd.NA
    marketing["marketing_data_status"] = (
        marketing.campaign_spend.isna().map({True: "invalid", False: "present"})
    )

    gaps_path = REPO_ROOT / "data" / "silver" / "marketing_missing_cells.parquet"
    if gaps_path.exists():
        gaps = pd.read_parquet(gaps_path)
        gaps["date"] = pd.to_datetime(gaps.date)
        # Align to the marketing schema before concatenating, so the all-null measure
        # columns get real dtypes instead of object.
        gaps = gaps.reindex(columns=marketing.columns)
        gaps["marketing_data_status"] = "missing"
        gaps["campaign_spend_baseline"] = baseline
        marketing = pd.concat(
            [_typed_marketing(marketing), _typed_marketing(gaps)], ignore_index=True
        )
    else:
        marketing = _typed_marketing(marketing)

    return marketing.sort_values(["date", *MARKETING_GRAIN]).reset_index(drop=True)


def _typed_marketing(frame: pd.DataFrame) -> pd.DataFrame:
    """Pin the marketing measure dtypes. A missing spend must stay missing, not become 0."""
    typed = frame.copy()
    for column in ("campaign_spend", "campaign_spend_excess", "campaign_spend_baseline"):
        typed[column] = pd.to_numeric(typed[column], errors="coerce").astype("float64")
    typed["campaign_active"] = typed.campaign_active.astype("boolean")
    typed["marketing_data_status"] = typed.marketing_data_status.astype("string")
    return typed


def build_kpi_monitor(orders: pd.DataFrame, contract: KpiContract) -> pd.DataFrame:
    """One row per (grain, date, dimension values), for every contract monitor grain.

    Recomputed from the order rows rather than rolled up from `kpi_daily`, because
    `unique_customers` is non-additive. Marketing spend *is* additive across the dimensions
    a grain omits, so it is summed in from `kpi_marketing`.
    """
    marketing = build_kpi_marketing(contract)
    frames: list[pd.DataFrame] = []

    for dimensions in contract.analysis.monitor_grains:
        mart = aggregate_kpis(orders, ["date", *dimensions])
        mart.insert(0, "grain", grain_label(list(dimensions)))
        # Dimension columns not in this grain are null, so all grains share one schema.
        for dimension in FULL_GRAIN:
            if dimension not in dimensions:
                mart[dimension] = pd.NA

        spend_keys = ["date", *[d for d in dimensions if d in MARKETING_GRAIN]]
        spend = marketing.groupby(spend_keys, observed=True, dropna=False).agg(
            campaign_spend=("campaign_spend", "sum"),
            campaign_spend_excess=("campaign_spend_excess", "sum"),
            marketing_cells_total=("campaign_spend", "size"),
            # Two distinct facts, kept apart: a cell destroyed by key corruption has no row
            # at all, whereas an invalidated negative spend has a row with an unusable value.
            marketing_cells_missing=(
                "marketing_data_status", lambda s: int((s == "missing").sum())
            ),
            marketing_cells_invalid=(
                "marketing_data_status", lambda s: int((s == "invalid").sum())
            ),
        ).reset_index()
        mart = mart.merge(spend, on=spend_keys, how="left")
        # Stage 5's data_completeness term reads this directly. Both missing and invalid
        # cells count against completeness — neither yields a usable spend figure.
        mart["marketing_completeness"] = 1.0 - (
            (mart.marketing_cells_missing + mart.marketing_cells_invalid)
            / mart.marketing_cells_total
        )
        frames.append(mart)

    monitor = pd.concat(frames, ignore_index=True)
    monitor = attach_calendar(monitor)
    for column in ("marketing_cells_total", "marketing_cells_missing",
                   "marketing_cells_invalid"):
        monitor[column] = monitor[column].fillna(0).astype("int64")
    for dimension in FULL_GRAIN:
        monitor[dimension] = monitor[dimension].astype("string")
    return monitor.sort_values(["grain", "date", *FULL_GRAIN]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------
# Coverage — what Stage 5 needs to know about absent cells
# ---------------------------------------------------------------------------------------


def cell_coverage(mart: pd.DataFrame, contract: KpiContract) -> dict:
    """Density of the full-grain mart against the complete dimensional grid.

    A cell absent from the mart means "no orders that day", which is information Stage 5
    needs; it is deliberately not materialized as a zero row, because a zero-GOV row and a
    no-activity cell are different facts.
    """
    values = [contract.canonical_values(dimension) for dimension in FULL_GRAIN]
    # The Unknown segment label is a real mart value but not a canonical dimension value.
    segment_index = FULL_GRAIN.index("restaurant_segment")
    values[segment_index] = [*values[segment_index]]

    cells_per_day = 1
    for level in values:
        cells_per_day *= len(level)
    days = int(mart.date.nunique())
    populated = int(len(mart[mart.restaurant_segment != "Unknown"]))
    return {
        "dimensions": FULL_GRAIN,
        "cells_per_day": cells_per_day,
        "days": days,
        "possible_cell_days": cells_per_day * days,
        "populated_cell_days": populated,
        "density_pct": round(100.0 * populated / (cells_per_day * days), 2),
        "note": "Absent (cell, day) combinations mean no orders occurred and are NOT "
                "materialized as zero rows. This density is why anomaly detection runs "
                "only at the contract's monitor_grains — see docs/DATA_DICTIONARY.md §5.",
    }


# ---------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------


def build_gold() -> dict:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    contract = load_contract()

    orders = resolve_dimensions(contract)
    kpi_daily = build_kpi_daily(orders)
    kpi_marketing = build_kpi_marketing(contract)
    kpi_monitor = build_kpi_monitor(orders, contract)

    kpi_daily.to_parquet(KPI_DAILY_PATH, index=False)
    kpi_marketing.to_parquet(KPI_MARKETING_PATH, index=False)
    kpi_monitor.to_parquet(KPI_MONITOR_PATH, index=False)

    total_gov = float(kpi_daily.gov.sum())
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "contract_version": contract.version,
        "marts": {
            "kpi_daily": {
                "file": KPI_DAILY_PATH.name,
                "grain": ["date", *FULL_GRAIN],
                "rows": int(len(kpi_daily)),
                "purpose": "drill-down surface for Stage 3",
                "lineage": ["orders.csv", "restaurants.csv", "customers.csv", "calendar.csv"],
                "kpis": KPI_COLUMNS,
                "total_gov": round(total_gov, 2),
            },
            "kpi_marketing": {
                "file": KPI_MARKETING_PATH.name,
                "grain": ["date", *MARKETING_GRAIN],
                "rows": int(len(kpi_marketing)),
                "purpose": "marketing at its native grain — deliberately NOT joined onto "
                           "kpi_daily, which has no customer_type in marketing and would "
                           "treble the spend",
                "lineage": ["marketing_daily.csv"],
                "cells_missing": int(
                    (kpi_marketing.marketing_data_status == "missing").sum()
                ),
                "cells_invalid": int(
                    (kpi_marketing.marketing_data_status == "invalid").sum()
                ),
                "baseline_spend": contract.driver("marketing_spend").baseline_spend,
                "rows_at_baseline": int((kpi_marketing.campaign_spend == 50.0).sum()),
            },
            "kpi_monitor": {
                "file": KPI_MONITOR_PATH.name,
                "grain": ["grain", "date", "<the grain's dimensions>"],
                "rows": int(len(kpi_monitor)),
                "grains": [grain_label(list(g)) for g in contract.analysis.monitor_grains],
                "purpose": "anomaly-detection surface for Stage 2; distinct counts "
                           "recomputed per grain because unique_customers is non-additive",
                "lineage": ["orders.csv", "restaurants.csv", "customers.csv",
                            "marketing_daily.csv", "calendar.csv"],
                "rows_per_grain": {
                    str(label): int(count)
                    for label, count in kpi_monitor.grain.value_counts().items()
                },
            },
        },
        "additivity_rules": {
            "additive": ["gov", "orders_count", "total_orders", "cancelled_orders",
                         "discount_amount", "delivery_fee", "platform_fee",
                         "campaign_spend", "campaign_spend_excess"],
            "non_additive": ["unique_customers", "distinct_restaurants",
                             "distinct_delivery_partners"],
            "ratios_recompute_from_components": ["aov", "cancellation_rate",
                                                 "delivery_overrun_minutes"],
            "note": "Never SUM a non_additive measure across cells, and never AVERAGE a "
                    "ratio: recompute it from its numerator and denominator.",
        },
        "coverage": cell_coverage(kpi_daily, contract),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def read_gold(name: str = "kpi_daily") -> pd.DataFrame:
    path = GOLD_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"gold mart {name!r} missing: {path}\n  Run: py -3 scripts/build_gold_marts.py"
        )
    return pd.read_parquet(path)
