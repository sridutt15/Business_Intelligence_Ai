"""Phase 0 acceptance check — verify the data-quality defect register against the raw files.

`docs/DATA_DICTIONARY.md` section 13 lists every defect in the raw CSVs with an exact
count and the handling rule Phase 1 must apply. This script re-derives each count from
`data/raw/` and fails if any has drifted.

It serves two purposes:

- Phase 0: proves the corrected data dictionary states real numbers, not remembered ones.
- Phase 1: acts as the expected-output oracle for `data_quality_log.json` — the cleaning
  stage must find and log exactly these counts, no more and no fewer.

Run:  py -3 scripts/verify_defect_register.py
Exit: 0 if every count matches, 1 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"

# Canonical value sets, mirroring contracts/kpi_contracts.yaml `dimensions`.
CANONICAL = {
    "order_status": {"Delivered", "Cancelled", "Picked Up", "Accepted", "Preparing", "Placed"},
    "payment_method": {"UPI", "Card", "Wallet", "Cash on Delivery"},
    "region": {"North", "South", "East", "West"},
    "restaurant_segment": {"Quick Service", "Casual Dining", "Premium Dining", "Cloud Kitchen"},
    "channel": {"Mobile App", "Website", "Partner Platform"},
    "food_category": {
        "Pizza", "Beverages", "Biryani", "South Indian", "North Indian",
        "Snacks", "Desserts", "Healthy", "Chinese", "Burger",
    },
}

# (label, file, expected_count) for the three generic defect shapes.
EXPECTED_DUPLICATES = [
    ("orders.csv duplicate rows", "orders.csv", 120),
    ("order_items.csv duplicate rows", "order_items.csv", 40),
]

EXPECTED_WHITESPACE = [
    ("orders.region whitespace", "orders.csv", "region", 60),
    ("customers.customer_type whitespace", "customers.csv", "customer_type", 40),
    ("restaurants.region whitespace", "restaurants.csv", "region", 20),
    ("restaurants.restaurant_name whitespace", "restaurants.csv", "restaurant_name", 10),
    ("marketing_daily.region whitespace", "marketing_daily.csv", "region", 15),
    ("business_documents.region whitespace", "business_documents.csv", "region", 4),
]

EXPECTED_NULLS = [
    ("orders.restaurant_id nulls", "orders.csv", "restaurant_id", 60),
    ("orders.delivery_partner_id nulls", "orders.csv", "delivery_partner_id", 80),
    ("orders.payment_method nulls", "orders.csv", "payment_method", 80),
    ("orders.actual_delivery_minutes nulls", "orders.csv", "actual_delivery_minutes", 30),
    ("customers.registration_date nulls", "customers.csv", "registration_date", 20),
    ("business_documents.document_text nulls", "business_documents.csv", "document_text", 2),
]

# (label, file, column, canonical-set key, expected_count)
EXPECTED_NON_CANONICAL = [
    ("orders.order_status non-canonical", "orders.csv", "order_status", "order_status", 60),
    ("orders.payment_method non-canonical", "orders.csv", "payment_method", "payment_method", 26),
    ("customers.home_region non-canonical", "customers.csv", "home_region", "region", 40),
    ("restaurants.restaurant_segment non-canonical", "restaurants.csv",
     "restaurant_segment", "restaurant_segment", 20),
    ("restaurants.region non-canonical", "restaurants.csv", "region", "region", 20),
    ("marketing_daily.channel non-canonical", "marketing_daily.csv", "channel", "channel", 20),
    ("order_items.food_category non-canonical", "order_items.csv",
     "food_category", "food_category", 40),
]


def read(filename: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(RAW / filename, usecols=columns, encoding="utf-8-sig")


def main() -> int:
    results: list[tuple[str, int, int]] = []

    for label, filename, expected in EXPECTED_DUPLICATES:
        results.append((label, int(read(filename).duplicated().sum()), expected))

    for label, filename, column, expected in EXPECTED_WHITESPACE:
        series = read(filename, [column])[column].dropna().astype(str)
        results.append((label, int((series != series.str.strip()).sum()), expected))

    for label, filename, column, expected in EXPECTED_NULLS:
        results.append((label, int(read(filename, [column])[column].isna().sum()), expected))

    for label, filename, column, canon_key, expected in EXPECTED_NON_CANONICAL:
        series = read(filename, [column])[column].dropna().astype(str).str.strip()
        results.append((label, int((~series.isin(CANONICAL[canon_key])).sum()), expected))

    items = read("order_items.csv", ["quantity", "item_price", "item_value"])
    results.append(("order_items.item_price negative", int((items.item_price < 0).sum()), 20))
    results.append(("order_items.quantity zero", int((items.quantity == 0).sum()), 20))
    # item_value is the trustworthy column: it equals quantity x item_price everywhere
    # except the 40 rows where one of those two operands was corrupted.
    recomputed = (items.quantity * items.item_price).round(2)
    mismatches = int((~pd.Series.abs(recomputed - items.item_value).le(0.011)).sum())
    results.append(("order_items.item_value != quantity x price", mismatches, 40))

    ratings = read("restaurants.csv", ["rating"]).rating
    results.append(("restaurants.rating out of 1-5 range",
                    int(((ratings < 1) | (ratings > 5)).sum()), 10))

    spend = read("marketing_daily.csv", ["campaign_spend"]).campaign_spend
    results.append(("marketing_daily.campaign_spend negative", int((spend < 0).sum()), 15))
    # 50.0 is a baseline floor, not a measurement: nothing falls between 0 and 50.
    results.append(("marketing_daily.campaign_spend at 50.0 baseline",
                    int((spend == 50.0).sum()), 25451))
    results.append(("marketing_daily.campaign_spend between 0 and 50",
                    int(((spend > 0) & (spend < 50)).sum()), 0))

    # Key corruption: 35 rows carry a corrupted region/channel. Normalizing them naively
    # collides 24 of them onto keys a legitimate row already holds, which would double-count
    # marketing spend. The paired 24 cells are missing from the file entirely.
    marketing = read("marketing_daily.csv")
    corrupted = ~marketing.region.isin(CANONICAL["region"]) | ~marketing.channel.isin(
        CANONICAL["channel"]
    )
    results.append(("marketing_daily corrupted key rows", int(corrupted.sum()), 35))

    normalized = marketing.assign(
        region=marketing.region.str.strip(),
        channel=marketing.channel.str.strip().str.title(),
    )
    key = ["date", "region", "restaurant_segment", "channel"]
    group_sizes = normalized.groupby(key).size()
    results.append(("marketing_daily duplicate keys after normalization",
                    int((group_sizes > 1).sum()), 24))

    complete_grid = pd.MultiIndex.from_product(
        [
            sorted(normalized.date.unique()),
            sorted(CANONICAL["region"]),
            sorted(normalized.restaurant_segment.unique()),
            sorted(CANONICAL["channel"]),
        ],
        names=key,
    )
    present = pd.MultiIndex.from_frame(normalized[key].drop_duplicates())
    results.append(("marketing_daily missing grid cells",
                    int(len(complete_grid.difference(present))), 24))

    orders = read("orders.csv", ["restaurant_id", "region"])
    restaurants = read("restaurants.csv", ["restaurant_id", "region"])
    joined = orders.merge(restaurants, on="restaurant_id", suffixes=("_order", "_rest"))
    joined = joined.dropna(subset=["region_rest"])
    conflicts = int(
        (
            joined.region_order.str.strip().str.title()
            != joined.region_rest.str.strip().str.title()
        ).sum()
    )
    results.append(("orders.region vs restaurants.region conflict", conflicts, 1658))

    # Referential integrity: the defects are FK nulls, not dangling references.
    for label, left_file, left_col, right_file, right_col in [
        ("orders.customer_id orphans", "orders.csv", "customer_id", "customers.csv", "customer_id"),
        ("orders.restaurant_id orphans", "orders.csv", "restaurant_id",
         "restaurants.csv", "restaurant_id"),
        ("orders.delivery_partner_id orphans", "orders.csv", "delivery_partner_id",
         "delivery_partners.csv", "delivery_partner_id"),
        ("order_items.order_id orphans", "order_items.csv", "order_id", "orders.csv", "order_id"),
        ("order_items.restaurant_id orphans", "order_items.csv", "restaurant_id",
         "restaurants.csv", "restaurant_id"),
    ]:
        left = read(left_file, [left_col])[left_col].dropna()
        right = set(read(right_file, [right_col])[right_col])
        results.append((label, int((~left.isin(right)).sum()), 0))

    print(f"{'defect class':46s} {'actual':>8s} {'expected':>9s}  status")
    print("-" * 76)
    failures = 0
    for label, actual, expected in results:
        status = "OK" if actual == expected else "MISMATCH"
        failures += status == "MISMATCH"
        print(f"{label:46s} {actual:>8,d} {expected:>9,d}  {status}")

    # The 50.0 baseline is a characteristic of the source, not a defect, so it is verified
    # but excluded from the defect count.
    informational = {"marketing_daily.campaign_spend at 50.0 baseline"}
    instances = sum(
        actual for label, actual, _ in results if label not in informational
    )
    print("-" * 76)
    print(f"{len(results)} checks, {failures} mismatch(es), {instances:,} defect instances "
          f"(excluding the 50.0 baseline, which is a source characteristic)")
    if failures:
        print("\nFAIL — docs/DATA_DICTIONARY.md section 13 is out of date with data/raw/")
        return 1
    print("\nPASS — every count matches docs/DATA_DICTIONARY.md section 13")
    return 0


if __name__ == "__main__":
    sys.exit(main())
