# QuickEats Data Dictionary

> **Status: VERIFIED against the real files in `data/raw/` on 2026-08-26 (Phase 0).**
> Every column name, dtype, category value, row count and range below was read
> programmatically by `scripts/inspect_schemas.py`, not transcribed from a screenshot.
> The full machine-readable profile is committed at `docs/schema_inspection.json`.
> Re-run `py -3 scripts/inspect_schemas.py` to regenerate it.
>
> §12 at the end of this file lists every place the original screenshot-derived draft
> was **wrong**, because several of those errors would have silently broken downstream
> code (most importantly: the date format is ISO `YYYY-MM-DD`, not `DD-MM-YYYY`).

## 1. Files present — all 8 confirmed

| File | Rows | Cols | Bytes | Role |
|---|---:|---:|---:|---|
| `orders.csv` | 180,120 | 15 | 20,645,766 | primary fact table |
| `order_items.csv` | 327,811 | 9 | 25,615,744 | item-level detail |
| `customers.csv` | 40,000 | 4 | 1,233,945 | customer master |
| `restaurants.csv` | 1,500 | 6 | 95,781 | restaurant master |
| `delivery_partners.csv` | 4,500 | 4 | 159,519 | partner master |
| `marketing_daily.csv` | 35,040 | 5 | 1,684,111 | daily marketing spend |
| `calendar.csv` | 730 | 4 | 16,529 | date context |
| `business_documents.csv` | 30 | 5 | 2,933 | RAG corpus |

**Date coverage: 2025-01-01 → 2026-12-31 (730 days, exactly 2 years).** Every dated
table spans the same window. Today is 2026-08-26, i.e. day 603 of 730 — roughly 20
months of history behind "now" and 4 months ahead of it, so `as_of_date` can be varied
freely during a demo without falling off either end of the data.

## 2. Relationships — referential integrity is clean

```
customers.csv (customer_id, PK, 40,000 unique)
      ▲ customer_id
orders.csv (order_id — 180,000 unique across 180,120 rows: 120 exact dupes)
      │── customer_id           → customers.customer_id        0 orphans,  0 nulls
      │── restaurant_id         → restaurants.restaurant_id     0 orphans, 60 nulls
      │── delivery_partner_id   → delivery_partners.…_id        0 orphans, 80 nulls
      ▼ order_id
order_items.csv (order_item_id — 327,771 unique across 327,811 rows: 40 exact dupes)
      │── order_id      → orders.order_id            0 orphans, 0 nulls
      └── restaurant_id → restaurants.restaurant_id  0 orphans, 0 nulls

calendar.csv (date, PK, 730 unique)             joins on date
marketing_daily.csv (date+region+segment+channel) complete 730 × 48 grid, no PK column
business_documents.csv (document_id, PK, 30)    RAG corpus, joined loosely by date+region
```

**Every foreign key resolves — there are zero orphaned rows.** The injected join
defects are *nulls in the FK columns*, not dangling references (60 `restaurant_id`,
80 `delivery_partner_id`). Phase 1's referential-integrity report should say this
plainly rather than implying orphans exist.

### The one genuine cross-source conflict

`orders.region` and `restaurants.region` **disagree on 1,658 of 180,060 joinable rows
(0.92%)**, even after whitespace and casing normalization. This is the dataset's real
"inconsistent hierarchy" defect and it needs a documented resolution rule, not a
silent pick.

**Rule adopted (recorded in `contracts/kpi_contracts.yaml`): `orders.region` is
authoritative** for all KPI aggregation — it is the region the order was *fulfilled
in*, which is what a regional manager is accountable for. `restaurants.region` is
treated as descriptive master data. The disagreeing rows are counted and logged in
Phase 1's data-quality log as `region_conflict_rows`.

### Dimensions live in three different tables

`orders.csv` carries only **two** of the four analytical dimensions natively:

| Dimension | Source |
|---|---|
| `region` | `orders.region` (authoritative, see above) |
| `channel` | `orders.channel` |
| `restaurant_segment` | **join** `orders.restaurant_id` → `restaurants.restaurant_segment` |
| `customer_type` | **join** `orders.customer_id` → `customers.customer_type` |

So building the Gold mart requires two joins, and the 60 null `restaurant_id` rows
produce an unknown `restaurant_segment`. Those rows are labelled `Unknown` rather than
dropped, so KPI totals still reconcile to the raw `SUM(order_value)`.

## 3. Primary analytical dimensions

Unchanged and confirmed: **region → restaurant_segment → channel → customer_type**,
in that drill-down order (§11).

| Dimension | Distinct (clean) | Values |
|---|---:|---|
| `region` | 4 | North, South, East, West |
| `restaurant_segment` | 4 | Quick Service, Casual Dining, Premium Dining, Cloud Kitchen |
| `channel` | 3 | Mobile App, Website, Partner Platform |
| `customer_type` | 3 | Regular, Plus, Premium |

Full cross product = 4 × 4 × 3 × 3 = **144 cells**.

## 4. Primary KPIs

| KPI | Formula | Confirmed |
|---|---|---|
| GOV | `SUM(order_value)` where status ≠ Cancelled | ✅ `order_value` exists |
| Orders | `COUNT(DISTINCT order_id)` where status ≠ Cancelled | ✅ |
| Unique Customers | `COUNT(DISTINCT customer_id)` where status ≠ Cancelled | ✅ |
| AOV | `GOV / Orders` | ✅ derived |
| Cancellation Rate | `COUNT(status == Cancelled) / COUNT(order_id)` | ✅ |

## 5. ⚠ The monitoring grain must be coarser than the drill-down grain

This is the single most consequential finding of Phase 0 and it changes how Stage 2 is
built. Measured signal-to-noise of the daily GOV series at each candidate grain:

| Grain | Cells | Median orders / cell / day | GOV coeff. of variation | (cell, day) slots populated |
|---|---:|---:|---:|---:|
| total | 1 | 223 | 0.138 | 100.0% |
| **region** | 4 | 60 | **0.195** | **100.0%** |
| region × channel | 12 | 16 | 0.305 | 100.0% |
| region × segment | 20 | 13 | 0.341 | 80.3% |
| region × segment × channel | 59 | 4 | 0.483 | 76.8% |
| region × segment × channel × customer_type | 166 | 2 | 0.547 | 53.6% |

At the full four-dimension grain a typical cell holds **2 orders per day** and nearly
half the (cell, day) slots are empty. A z-score computed on a 28-day baseline of a
2-orders-per-day series measures Poisson noise, not business signal — it would fire
constantly and mean nothing.

**Therefore:**

- **Anomaly detection (Stage 2) runs at `total` and `daily × region` only** — 60+
  orders per cell per day, CV under 0.20, no empty slots.
- **`region × channel` is permitted as a secondary monitoring grain** (still 100%
  dense, CV 0.305).
- **`restaurant_segment` and `customer_type` are drill-down-only dimensions.** They are
  never independently monitored; they are used by Stage 3 contribution analysis on an
  *aggregated 7-day window* (~7× the daily volume), where the sample is adequate.

`contracts/kpi_contracts.yaml` encodes this as two separate fields per KPI —
`monitor_grain` and `drilldown_dimensions` — so the rule is enforced by the contract
rather than by a comment in a Python file.

## 6. `orders.csv` — primary fact table (180,120 rows, 15 columns)

All 15 column names from the screenshot draft were **correct**. Types and value sets:

| Column | Type | Nulls | Verified detail |
|---|---|---:|---|
| `order_id` | string | 0 | `O` + 6 digits (`O000184`). 180,000 distinct / 180,120 rows → **120 exact duplicate rows** |
| `order_datetime` | datetime | 0 | **`YYYY-MM-DD HH:MM:SS`** — 2025-01-01 → 2026-12-31 |
| `customer_id` | string | 0 | `C` + 5 digits (`C00001`), 39,545 distinct |
| `restaurant_id` | string | **60** | `R` + 4 digits (`R0001`), 1,500 distinct |
| `delivery_partner_id` | string | **80** | `DP` + 5 digits (`DP00001`), 4,500 distinct |
| `region` | category | 0 | 4 real values; **60 rows whitespace-padded** (`' South '`) |
| `channel` | category | 0 | Mobile App 99,348 / Website 45,041 / Partner Platform 35,731 — clean |
| `order_status` | category | 0 | **6 statuses, not 3** — see below |
| `order_value` | float | 0 | range [100, 2202.50] |
| `discount_amount` | float | 0 | range [0.05, 469.77] — **financial, RBAC-restricted** |
| `delivery_fee` | float | 0 | range [15, 90] |
| `platform_fee` | float | 0 | range [10, 164.25] — **financial, RBAC-restricted** |
| `payment_method` | category | **80** | 4 real values; **26 rows upper-cased** (`CARD`, `WALLET`, `CASH ON DELIVERY`) |
| `estimated_delivery_minutes` | int | 0 | range [15, 65] |
| `actual_delivery_minutes` | float | **30** | range [12, 89] |

**`order_status` has six values, not three.** The draft listed only
Delivered/Accepted/Cancelled:

| Status | Count | Terminal? |
|---|---:|---|
| Delivered | 157,888 (+50 lower-case) | yes, successful |
| Cancelled | 10,908 (+5 lower-case) | yes, failed |
| Picked Up | 5,148 (+3 lower-case) | in flight |
| Accepted | 2,631 (+2 lower-case) | in flight |
| Preparing | 1,758 | in flight |
| Placed | 1,727 | in flight |

This matters for every KPI formula. `status != 'Cancelled'` (the contract's rule) keeps
all 11,264 in-flight orders in GOV, which is the right reading of "gross order value" —
but it must be a stated decision, not an accident, and cancellation rate uses the
complement. No `Pending` or `Rejected` status exists.

## 7. `order_items.csv` (327,811 rows, 9 columns)

| Column | Type | Nulls | Verified detail |
|---|---|---:|---|
| `order_id` | string | 0 | FK, 180,000 distinct |
| `item_id` | string | 0 | 7,000 distinct |
| `order_item_id` | string | 0 | `ITM0000001`; 327,771 distinct → **40 exact duplicate rows** |
| `restaurant_id` | string | 0 | FK, 1,500 distinct |
| `item_name` | string | 0 | 7,000 distinct, `Pizza Special 0519` style; 1:1 with `item_id` |
| `food_category` | category | 0 | **10 categories, not 8** — see below |
| `quantity` | int | 0 | values {1: 245,919, 2: 65,553, 3: 16,319, **0: 20**} |
| `item_price` | float | 0 | range [**−5**, 2543.72] — **20 rows are exactly −5** |
| `item_value` | float | 0 | range [50, 2543.72] |

**`food_category` has 10 values**, not the 8 in the draft — it adds **`Chinese`**
(34,462) and **`Burger`** (32,197) alongside Beverages, North Indian, Pizza, Biryani,
South Indian, Snacks, Desserts, Healthy. 40 further rows are lower-cased duplicates of
these.

**`item_value = quantity × item_price` holds for 327,771 of 327,811 rows.** The 40
exceptions are exactly the 20 `item_price = −5` rows and the 20 `quantity = 0` rows —
and in both cases **`item_value` still carries the correct original figure.** So
`item_value` is the trustworthy column and the defect is confined to its two operands.
Phase 1 repair rule:

- `item_price < 0` and `quantity > 0` → `item_price = item_value / quantity`
- `quantity == 0` and `item_price > 0` → `quantity = round(item_value / item_price)`

Both repairs are logged in the data-quality log; neither row is dropped.

## 8. `restaurants.csv` (1,500 rows, 6 columns) — previously unverified, now confirmed

The draft's guesses were close but **two column names were wrong**.

| Column | Type | Nulls | Verified detail |
|---|---|---:|---|
| `restaurant_id` | string | 0 | PK, 1,500 unique. Format `R` + 4 digits (`R0001`) |
| `restaurant_name` | string | 0 | 1,500 unique (`QuickEats Kitchen 0001`); **10 rows whitespace-padded** |
| `restaurant_segment` | category | 0 | **not `segment`** — Quick Service 497, Casual Dining 441, Cloud Kitchen 307, Premium Dining 235, + 20 rows `'quick service'` |
| `region` | category | 0 | North 477, South 433, West 340, East 230, + **20 rows `' west '`** (padded *and* lower-cased) |
| `onboarding_date` | date | 0 | `YYYY-MM-DD`, 2025-01-01 → **2026-12-01**, 626 distinct |
| `rating` | float | 0 | **contains 5 rows of `9.9` and 5 rows of `-1.0`** — both outside the plausible 1–5 scale |

`onboarding_date` extending to 2026-12-01 is what makes the **sparse-history demo
scenario (requirement 6)** possible from real data: restaurants onboarded within 30
days of a chosen `as_of_date` genuinely have almost no history.

`rating` has 10 invalid values (`9.9` × 5, `-1.0` × 5). Phase 1 flags these as
`rating_out_of_range` and nulls them rather than clipping, so no fabricated value
enters the mart.

## 9. `customers.csv` (40,000 rows, 4 columns)

| Column | Type | Nulls | Verified detail |
|---|---|---:|---|
| `customer_id` | string | 0 | PK, 40,000 unique, `C00001` style |
| `customer_type` | category | 0 | Regular 26,009 / Plus 9,994 / Premium 3,957; **40 rows whitespace-padded** |
| `registration_date` | date | **20** | ⚠ **column is `registration_date`, NOT `customer_registration_date`** — `YYYY-MM-DD`, 2025-01-01 → 2026-12-31 |
| `home_region` | category | 0 | North/South/West/East; **40 rows fully lower-cased** (`south` ×16, `north` ×12, `west` ×8, `east` ×4) |

Only 39,545 of the 40,000 customers ever place an order.

## 10. `delivery_partners.csv` (4,500 rows) · `marketing_daily.csv` (35,040) · `calendar.csv` (730)

**`delivery_partners.csv` — the one completely clean file.** No nulls, no whitespace,
no casing defects.

| Column | Type | Verified |
|---|---|---|
| `delivery_partner_id` | string | PK, 4,500 unique, `DP0001` style |
| `region` | category | South 1,379 / North 1,370 / West 1,079 / East 672 |
| `join_date` | date | `YYYY-MM-DD`, 2025-01-01 → 2026-12-31 |
| `partner_type` | category | Full-time 2,008 / Part-time 1,562 / Fleet Partner 930 |

**`marketing_daily.csv` — a grid with 24 cells destroyed.** 35,040 rows = 730 × 4 × 4 × 3,
so the file *looks* like a complete grid on a row count alone. It is not: there are only
**35,016 distinct (date, region, segment, channel) keys**, because 24 keys are duplicated
and **24 cells are missing**. See "the key-corruption defect" below — this was corrected
in Phase 1 after the Phase 0 draft wrongly called the grid complete.

| Column | Type | Verified |
|---|---|---|
| `date` | date | `YYYY-MM-DD`, all 730 days |
| `region` | category | 4 values; **15 rows `' North '`** |
| `restaurant_segment` | category | 4 values, exactly 8,760 rows each — clean |
| `channel` | category | 3 values; **20 rows `'mobile app'`** |
| `campaign_spend` | float | range [**−133.14**, 377.41]; **15 negative rows**; **72.6% are exactly `50.0`** — **financial, RBAC-restricted** |

### `campaign_spend` has a hard floor of 50, not a continuous distribution

**25,451 of 35,040 rows (72.6%) carry `campaign_spend` of exactly `50.0`**, and there are
**no values at all between 0 and 50**. So 50 is not a data point — it is the "no active
campaign" baseline, and only the 9,574 rows above it represent real spend. The original
screenshot draft flagged the flat `50` and asked whether it was a placeholder; Phase 0
wrongly dismissed it after looking only at the distinct-value count. **The draft was
right.**

This changes how the `marketing_spend` driver must be modelled in Stage 3. Regressing a KPI
on raw `campaign_spend` wastes 73% of the sample on a constant. Use **excess spend over the
50 baseline** (`max(campaign_spend − 50, 0)`) or a binary `campaign_active` flag instead.

Variable spend is also very unevenly distributed, which is what makes it a usable driver
at all — share of rows above the baseline:

| By channel | | By segment | | By region | |
|---|---:|---|---:|---|---:|
| Mobile App | **66.3%** | Quick Service | **45.3%** | North | 36.7% |
| Website | 12.2% | Casual Dining | 34.6% | South | 36.2% |
| Partner Platform | 3.5% | Cloud Kitchen | 21.1% | West | 26.4% |
| | | Premium Dining | 8.5% | East | 10.2% |

Two consequences: **South × Quick Service × Mobile App is the highest-variance marketing
cell in the dataset**, and it is exactly the cell `DOC002` describes ("the South Quick
Service Mobile App campaign is generating stronger-than-usual order activity") — a document
and the structured data independently pointing at the same place, which is the natural
high-confidence demo scenario. And **October 2026 has the highest monthly spend of the year**
(103,726 vs a ~85,000 monthly norm), coinciding with the Oct 15–21 festival window — a
genuine two-factor (marketing + seasonality) movement rather than a contrived one.

### The key-corruption defect — 24 destroyed cells

**35 rows have a corrupted key component**: 15 with region `' North '` (padded) and 20 with
channel `'mobile app'` (lower-cased), with no overlap. Normalizing them naively is a trap:

- **11 of the 35** normalize to a key no other row occupies. Safe — just normalize.
- **24 of the 35** normalize onto a key that a legitimate row already holds. Normalizing
  them produces **24 duplicate keys**, and any join to the orders mart would then
  **double-count marketing spend** for those North / Mobile App cells.

Meanwhile 24 cells are absent from the file entirely, and the two sets pair up exactly: for
every one of the 24 colliding rows there is **precisely one** missing cell matching on the
uncorrupted key components (verified — 24 unique matches, 0 ambiguous). The overwhelmingly
likely history is that a corruption step overwrote one key field on 35 rows, and 23 of the
35 carry the flat `50.0` baseline value.

**Handling rule adopted:** the 24 colliding rows are **flagged `key_collision_unresolved`,
excluded from the marketing mart, and written to `data/silver/_rejected/`**; their 24 cells
are recorded as `marketing_data_status = "missing"`. The true region/channel was destroyed
and *inferring* it from the missing-cell pattern would assume the grid was originally
complete — a well-supported assumption, but still an assumption, and
`docs/ARCHITECTURE_SPEC.md` §3 is explicit that missing data is flagged, never interpolated.
Excluding them is also required for correctness, not just principle: keeping them
double-counts North and Mobile App spend.

**This is where Stage 5's low-`data_completeness` signal comes from** — 24 genuinely absent
marketing cells, plus the orders-side sparsity described in §5. Phase 0 wrongly concluded
that marketing had no gaps and that completeness would have to be derived from orders-cell
density alone.

The 15 negative-spend rows are a **separate, non-overlapping** defect (0 rows are both
negative and key-corrupted); they are nulled and flagged, never zeroed.

**`calendar.csv`**

| Column | Type | Verified |
|---|---|---|
| `date` | date | PK, 730 unique, `YYYY-MM-DD` |
| `day_of_week` | category | 7 values, full names (`Wednesday`) |
| `week_of_month` | int | 1–5 |
| `festival` | string | **716 nulls; exactly one festival name** — `QuickEats Food Festival`, on 14 days |

The 14 festival days are **Oct 15–21 in both 2025 and 2026** — two identical 7-day
windows a year apart. That is a clean, genuinely seasonal signal: the 2025 window gives
a prior-year baseline for the 2026 window, which makes `festival_calendar` a
defensible driver rather than a one-off spike.

## 11. `business_documents.csv` (30 rows) — the RAG corpus

| Column | Type | Nulls | Verified |
|---|---|---:|---|
| `document_id` | string | 0 | PK, `DOC001`…`DOC030` |
| `document_date` | date | 0 | `YYYY-MM-DD`, 2025-02-05 → 2026-12-17, all distinct |
| `event_type` | string | 0 | `EVT001`–`EVT007` (**7 rows**) and `INFO008`–`INFO030` (**23 rows**) |
| `region` | category | 0 | 4 values; **4 rows whitespace-padded** |
| `document_text` | string | **2** | only **11 distinct texts** across 28 non-null rows |

The corpus is far smaller and more lopsided than the draft implied, and this shapes
Stages 4–6. **All 7 substantive `EVT` rows, in full:**

| ID | Date | Region | Text |
|---|---|---|---|
| DOC001 | 2026-08-15 | North | Regional performance note indicates stable demand despite recent operational concern. |
| DOC002 | 2026-09-04 | South | Campaign review: the South Quick Service Mobile App campaign is generating stronger-than-usual order activity. |
| DOC003 | 2026-11-06 | West | Premium Dining promotion launched with heavier discounting and a focus on volume. |
| DOC004 | 2026-07-08 | West | Operations memo notes longer handoff and travel times affecting deliveries in West. |
| DOC005 | 2026-09-23 | North | Regional planning update discusses balancing demand across North and South. |
| DOC006 | 2026-12-13 | South | Restaurant mix review highlights stronger Quick Service demand. |
| DOC007 | 2026-12-03 | East | New restaurant onboarding note for the final month of the year. |

The 23 `INFO` rows share just 4 texts plus 2 nulls — "Routine regional business review
with no material issue identified." (×7), "Partner operations update covering normal
delivery performance." (×6), "Restaurant account review with routine performance
observations." (×6), "Marketing planning note for upcoming calendar activity." (×2).

Three consequences for later phases:

1. **All 7 EVT rows fall between 2026-07-08 and 2026-12-13.** Any `as_of_date` before
   July 2026 can retrieve *nothing but* INFO boilerplate. This is a genuine, not
   contrived, source of low `retrieval_relevance` → it makes the required
   **abstention scenario** reachable from real data.
2. **DOC002 names a specific cell** (South / Quick Service / Mobile App) and DOC003
   names another (West / Premium Dining, discounting). These are the natural anchors
   for the high-confidence and multi-factor demo scenarios — Stage 3's drill-down can
   be checked against a document that independently describes the same cell.
3. With only 11 distinct texts, embedding similarity scores will cluster tightly.
   `retrieval_relevance` thresholds must be calibrated against observed scores in
   Phase 5 rather than assumed.

Rows **`DOC014` and `DOC026`** have an empty `document_text` → excluded from the vector
index, logged, not fabricated.

## 12. Corrections applied to this document in Phase 0

Every item below was wrong in the screenshot-derived draft. Listed because several
would have caused silent, wrong results rather than a crash.

| # | Draft claimed | Reality | Impact if not caught |
|---|---|---|---|
| 1 | all dates are `DD-MM-YYYY` | all dates are ISO **`YYYY-MM-DD`**; `order_datetime` is `YYYY-MM-DD HH:MM:SS` | **silent** — `pd.to_datetime(dayfirst=True)` mangles every date ≤ 12th of a month; entire time series corrupted |
| 2 | data starts 01-01-2025 (implied 1 year) | **730 days, 2025-01-01 → 2026-12-31** | baseline/window logic sized wrong |
| 3 | `customers.customer_registration_date` | **`registration_date`** | KeyError |
| 4 | `restaurants.segment` | **`restaurant_segment`** | KeyError |
| 5 | `restaurants` schema unverified | confirmed 6 cols; `rating` present and has 10 out-of-range values | — |
| 6 | `order_status` ∈ {Delivered, Accepted, Cancelled} | **6 values** — adds Picked Up, Preparing, Placed (11,264 in-flight orders) | **silent** — 6% of GOV mis-bucketed |
| 7 | `food_category` has 8 values | **10** — adds `Chinese`, `Burger` (66,659 rows, 20% of items) | **silent** — largest category missing from item-mix analysis |
| 8 | `marketing_daily.campaign_spend` has flat `50` placeholder rows | **the draft was right** — `50.0` is a hard baseline floor on **72.6% of rows** (25,451), with nothing between 0 and 50; plus **15 negative** values | **silent** — regressing on raw spend wastes 73% of the sample on a constant. *Phase 0 dismissed this in error; corrected in Phase 1* |
| 9 | marketing data may be missing for some cells | **24 cells destroyed** by key corruption (35 rows carry a corrupted region/channel; 24 collide onto an occupied key, 24 cells absent) | **silent** — naive normalization double-counts North / Mobile App spend. *Phase 0 wrongly called the grid complete; corrected in Phase 1* |
| 10 | `festival` = several festival names | **one name**, 14 days (Oct 15–21, 2025 **and** 2026) | seasonality feature far weaker than assumed |
| 11 | `business_documents` = mixed EVT/INFO corpus | **30 rows: 7 EVT, 23 INFO, 11 distinct texts, all EVT in H2-2026** | retrieval quality expectations, and where the abstention scenario comes from |
| 12 | orphaned FK rows expected | **zero orphans**; defects are FK **nulls** (60 + 80) | Phase 1 would report a non-existent problem |
| 13 | (not mentioned) | **`orders.region` vs `restaurants.region` conflict on 1,658 rows** | the actual reconciliation defect, previously unknown |
| 14 | (not mentioned) | **120 duplicate rows in `orders`, 40 in `order_items`** | double-counted GOV |
| 15 | (not mentioned) | 4-dimension grain is **too sparse to monitor** (2 orders/cell/day) | §5 — would have produced meaningless z-scores throughout Stage 2 |

## 13. Consolidated data-quality defect register (input to Phase 1)

Every defect found, with the handling rule Phase 1 must implement and log. Nothing here
is silently dropped or silently fixed.

| Defect | Where | Count | Rule |
|---|---|---:|---|
| Exact duplicate rows | `orders` | 120 | drop, log count |
| Exact duplicate rows | `order_items` | 40 | drop, log count |
| Whitespace padding | `orders.region` | 60 | `.str.strip()` |
| Whitespace padding | `customers.customer_type` | 40 | `.str.strip()` |
| Whitespace padding | `restaurants.region` | 20 | `.str.strip()` |
| Whitespace padding | `restaurants.restaurant_name` | 10 | `.str.strip()` |
| Whitespace padding | `marketing_daily.region` | 15 | `.str.strip()` |
| Whitespace padding | `business_documents.region` | 4 | `.str.strip()` |
| Casing inconsistency | `orders.order_status` | 60 | title-case to canonical set |
| Casing inconsistency | `orders.payment_method` | 26 | map to canonical {UPI, Card, Wallet, Cash on Delivery} |
| Casing inconsistency | `customers.home_region` | 40 | title-case |
| Casing inconsistency | `restaurants.restaurant_segment` | 20 | title-case |
| Casing inconsistency | `restaurants.region` | 20 | title-case |
| Casing inconsistency | `marketing_daily.channel` | 20 | map to canonical {Mobile App, Website, Partner Platform} |
| Casing inconsistency | `order_items.food_category` | 40 | title-case to canonical 10 |
| Null FK | `orders.restaurant_id` | 60 | keep row, `restaurant_segment = 'Unknown'` |
| Null FK | `orders.delivery_partner_id` | 80 | keep row, flag |
| Null | `orders.payment_method` | 80 | keep row, `'Unknown'` |
| Null | `orders.actual_delivery_minutes` | 30 | keep row, leave null (never impute) |
| Null | `customers.registration_date` | 20 | keep row, leave null |
| Null | `business_documents.document_text` | 2 | exclude from vector index, log |
| Invalid negative | `order_items.item_price` (= −5) | 20 | recompute from `item_value / quantity`, log |
| Invalid zero | `order_items.quantity` (= 0) | 20 | recompute from `item_value / item_price`, log |
| Invalid negative | `marketing_daily.campaign_spend` | 15 | flag `spend_invalid`, set null (do not zero) |
| Key corruption | `marketing_daily.region` / `.channel` | 35 | 11 normalize cleanly; 24 collide — see next row |
| Unresolvable key collision | `marketing_daily` | 24 | flag `key_collision_unresolved`, exclude from mart, write to `_rejected/` |
| Missing grid cells | `marketing_daily` | 24 | record `marketing_data_status = "missing"`; never interpolate |
| Out-of-range | `restaurants.rating` (9.9, −1.0) | 10 | flag `rating_out_of_range`, set null |
| Cross-source conflict | `orders.region` ≠ `restaurants.region` | 1,658 | `orders.region` wins; log count |

The 26 classes above total **2,530 defect instances**. (Instances, not distinct values —
20 `restaurants.region` rows carry two defects each, being both padded *and* lower-cased.)
Phase 1 added three further classes for the `marketing_daily` key corruption discovered
during ingestion, bringing the register to **29 classes**.

`scripts/verify_defect_register.py` re-derives every count from `data/raw/`, plus five
referential-integrity assertions (all must be 0 orphans) and the
`item_value == quantity × item_price` cross-check. Phase 1's `data_quality_log.json` must
reproduce these exact counts; the script is its oracle.

## 14. Investigation logic (given, unchanged)

When a KPI moves materially, drill down in this fixed order and stop once the movement
is sufficiently explained (≥60% attributed) rather than exhaustively testing every
combination:

```
KPI movement
   → Region
      → Restaurant Segment
         → Channel
            → Customer Type
               → identify strongest contributor
                  → pull in order_items / marketing_daily / entity-level data /
                    business_documents only as needed to support the explanation
```

Implemented as the dimensional drill-down in `docs/ARCHITECTURE_SPEC.md` §5a. Per §5
above, this drill-down runs on **aggregated multi-day windows**, because the daily
four-dimension cell is too thin to support it.
