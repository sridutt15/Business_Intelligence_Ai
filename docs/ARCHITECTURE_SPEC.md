# RootLens AI — Architecture Specification

This is the detailed design. `docs/BUILD_PLAN.md` turns this into ordered, checkable
build phases. Read `CLAUDE.md` first for the ground rules.

## 0. Design philosophy — three layers

```
Layer 1 — TRUTH           SQL / statistics / ML           →  verified facts
Layer 2 — EVIDENCE        RAG over business_documents      →  supporting context
Layer 3 — COMMUNICATION   one LLM call, persona prompt     →  human-readable story + action
```

Traditional analytics does the thinking about numbers. Retrieval supplies context. The
LLM only does the thinking about language. This is what makes the system auditable,
cheap, and fast compared to a multi-agent design — one deterministic pipeline run
touches the LLM exactly once.

## 1. Tech stack (budget- and scale-conscious defaults)

| Concern | Choice | Why |
|---|---|---|
| Data processing | pandas + DuckDB | Zero infra, SQL when convenient, fast on files this size |
| Semantic layer | YAML contracts + pydantic loader | Human-readable, versionable, no database needed for a prototype |
| Orchestration | Plain Python functions/classes in `src/pipeline.py` | Deterministic, debuggable, cheap — no agent framework needed |
| Anomaly detection | pandas / scipy / `statsmodels.tsa.seasonal.STL` | Standard, well-understood, free |
| Driver analysis | Custom PVM decomposition (numpy), `statsmodels`/`scikit-learn` OLS regression, dimensional drill-down (pandas groupby) | Deterministic, explainable |
| Driver analysis (stretch) | LightGBM + SHAP, Granger causality (`statsmodels`) | Optional — only if Phases 0–9 are done with budget to spare |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Runs locally, no API cost, fast enough for ~dozens of documents |
| Vector store | ChromaDB, persisted to `data/gold/vector_store/` | Local, free, simple metadata filtering |
| Confidence/Security | Plain Python rule engine | Must be deterministic and auditable — never delegate to the LLM |
| LLM (narrative) | Anthropic API, one call per insight, structured JSON output | See §6 for model choice |
| Feedback store | SQLite (`data/feedback.db`) | Simple, file-based, sufficient for a prototype |
| Telemetry | `time.perf_counter()` + a JSONL/SQLite log | Matches what the brief explicitly asks to demonstrate |
| Backend API | FastAPI | Clean separation between pipeline and UI, easy to later expose as a real service |
| UI | Streamlit | Fastest path to a judge-facing, interactive demo within a tight budget |

## 2. Stage 0 — KPI Semantic Contract

Built first, in `contracts/kpi_contracts.yaml`. This is the single rulebook every other
stage reads from — definitions, thresholds, drivers, lineage, and access control never
get hardcoded anywhere else in the codebase.

Five KPIs satisfy the "3–5 connected KPIs across two or three sources with different
grains" requirement while staying analytically coherent (GOV is the headline KPI; the
other four are its natural decomposition/support metrics):

```yaml
kpis:
  gov:
    name: "Gross Order Value (GOV)"
    grain: daily
    dimensions: [region, restaurant_segment, channel, customer_type]
    source_tables: [orders]                 # transaction-level, rolled up to daily
    formula: "SUM(order_value) WHERE order_status != 'Cancelled'"
    refresh_cadence: daily
    materiality:
      statistical: "abs(z_score) > 2.5 on a 28-day rolling baseline"
      business: "abs(pct_change_wow) > 0.05"
    known_drivers: [price_aov, volume_orders, mix_region, mix_segment, mix_channel,
                     marketing_spend, festival_calendar, competitor_activity,
                     delivery_performance]
    lineage: [orders.csv]
    access_control:
      frontline: {region_scope: own_city_or_segment, visible: false}   # ops KPI only, see below
      regional_manager: {region_scope: own_region, visible: true}
      executive: {region_scope: all_regions, visible: true}

  orders_count:
    name: "Orders"
    grain: daily
    dimensions: [region, restaurant_segment, channel, customer_type]
    source_tables: [orders]
    formula: "COUNT(DISTINCT order_id) WHERE order_status != 'Cancelled'"
    refresh_cadence: daily
    materiality:
      statistical: "abs(z_score) > 2.5 on a 28-day rolling baseline"
      business: "abs(pct_change_wow) > 0.05"
    known_drivers: [marketing_spend, festival_calendar, delivery_performance,
                     cancellation_rate, competitor_activity]
    lineage: [orders.csv]
    access_control:
      frontline: {region_scope: own_city_or_segment, visible: true}
      regional_manager: {region_scope: own_region, visible: true}
      executive: {region_scope: all_regions, visible: true}

  aov:
    name: "Average Order Value (AOV)"
    grain: daily
    dimensions: [region, restaurant_segment, channel, customer_type]
    source_tables: [orders, order_items]
    formula: "gov / orders_count"
    refresh_cadence: daily
    materiality:
      statistical: "abs(z_score) > 2.0 on a 28-day rolling baseline"
      business: "abs(pct_change_wow) > 0.05"
    known_drivers: [mix_segment, item_mix, discounting, customer_type_mix]
    lineage: [orders.csv, order_items.csv]
    access_control:
      frontline: {region_scope: own_city_or_segment, visible: false}
      regional_manager: {region_scope: own_region, visible: true}
      executive: {region_scope: all_regions, visible: true}

  cancellation_rate:
    name: "Cancellation Rate"
    grain: daily
    dimensions: [region, restaurant_segment, channel, customer_type]
    source_tables: [orders]
    formula: "COUNT(order_status == 'Cancelled') / COUNT(order_id)"
    refresh_cadence: daily
    materiality:
      statistical: "abs(z_score) > 2.5 on a 28-day rolling baseline"
      business: "abs(pct_point_change_wow) > 0.03"     # 3 percentage points
    known_drivers: [delivery_performance, restaurant_capacity, payment_issues,
                     delivery_partner_availability]
    lineage: [orders.csv]
    access_control:
      frontline: {region_scope: own_city_or_segment, visible: true}
      regional_manager: {region_scope: own_region, visible: true}
      executive: {region_scope: all_regions, visible: true}

  unique_customers:
    name: "Unique Customers"
    grain: daily
    dimensions: [region, restaurant_segment, channel, customer_type]
    source_tables: [orders]
    formula: "COUNT(DISTINCT customer_id) WHERE order_status != 'Cancelled'"
    refresh_cadence: daily
    materiality:
      statistical: "abs(z_score) > 2.5 on a 28-day rolling baseline"
      business: "abs(pct_change_wow) > 0.05"
    known_drivers: [customer_churn, new_customer_acquisition, marketing_spend,
                     festival_calendar, competitor_activity, customer_type_mix]
    lineage: [orders.csv]
    access_control:
      frontline: {region_scope: own_city_or_segment, visible: true}
      regional_manager: {region_scope: own_region, visible: true}
      executive: {region_scope: all_regions, visible: true}
```

These five match the dataset's own two-tier framing exactly: **GOV, Orders, Unique
Customers, AOV are the four "Primary KPIs"** named in the QuickEats data
instructions, each independently monitored with its own materiality contract.
**Cancellation Rate is the one "supporting metric"** promoted to a fifth monitored
KPI (also explicitly named in the source instructions), which keeps the total inside
the brief's required "3 to 5" range. The remaining supporting metrics named in the
data instructions — delivery time, prep time, discounts, fees — are **not**
independently monitored KPIs; they remain available as candidate driver features in
Stage 3 (e.g., `actual_delivery_minutes` can surface as a contributor when explaining
a Cancellation Rate or Orders movement) and as operational figures shown in the UI,
without their own top-level anomaly/materiality detection. This keeps the KPI count
inside budget while still using every signal the dataset offers.

The `financial` columns (`discount_amount`, `platform_fee`, `campaign_spend`) are
**never** exposed to `frontline` or `regional_manager` personas — see §7 (Security).

## 3. Stage 1 — Ingestion & Reconciliation (Bronze → Silver → Gold)

```
data/raw/*.csv
   ↓  load as-is + attach source metadata (file, load_timestamp)
data/bronze/*.parquet
   ↓  schema/type validation, dedupe, normalize categories & dates, referential
      integrity checks, flag (not silently fix) missing/invalid values
data/silver/*.parquet   +  data_quality_log.json
   ↓  aggregate to the analysis grain (daily × region × restaurant_segment ×
      channel × customer_type) and join across sources
data/gold/*.parquet     ← what Stages 2–6 actually query
```

Key rules:

- **Common grain.** `orders.csv` is transaction-level → roll up to daily ×
  dimension-combo. `marketing_daily.csv` is already at daily × region × segment ×
  channel — join directly. `business_documents.csv` is irregular/event-level — do not
  force it into the tabular grain; keep it as a separate indexed corpus for Stage 4.
  `calendar.csv` joins on `date` to supply `day_of_week`, `week_of_month`, `festival`.
- **Missing/late data is flagged, never silently interpolated.** If a
  (date, region, segment, channel) combination has no `marketing_daily` row, record
  `marketing_data_status = "missing"` for that cell rather than assuming zero spend or
  estimating a value — this directly feeds the `data_completeness` confidence
  component in Stage 5.
- **Referential integrity checks:** every `orders.customer_id` should exist in
  `customers.csv`, every `orders.restaurant_id` in `restaurants.csv`, every
  `orders.delivery_partner_id` in `delivery_partners.csv`, every
  `order_items.order_id` in `orders.csv`. Log orphaned rows rather than silently
  dropping them; decide a documented handling rule (e.g., exclude from KPI mart but
  keep in a `data/silver/_rejected/` file for audit).
- **Text chunking for RAG.** `business_documents.csv` rows are already short
  (one to two sentences), so each row becomes one chunk — no further splitting
  needed. Attach metadata: `document_id`, `document_date`, `region`, `event_type`.
  Rows with empty `document_text` are excluded from the vector index but still logged.
- **Document raw → cleaned transformations** in the data-quality log: this is a
  judge-facing artifact, not an implementation detail to hide.

## 4. Stage 2 — Anomaly / Materiality Detection

For each KPI × dimension-combo × day, compare the KPI value against a rolling
baseline:

```
rolling_mean = mean(kpi_value over trailing 28 days, excluding current day)
rolling_std  = std(kpi_value over trailing 28 days, excluding current day)
z_score      = (kpi_value - rolling_mean) / rolling_std
pct_change   = (kpi_value - value_7_days_ago) / value_7_days_ago     # week-over-week
```

For KPIs/dimension-combos with at least ~60–90 days of history, additionally run
`statsmodels.tsa.seasonal.STL` to separate trend/seasonality/residual, so a
seasonal dip (e.g., a predictable weekday pattern) is not mistaken for a genuine
anomaly — flag as material only if the **residual** component, not the raw value, is
statistically unusual.

**Materiality score** (0–1, combining statistical and business significance, per the
brief's explicit requirement):

```
stat_component  = min(abs(z_score) / 4.0, 1.0)
biz_component   = min(abs(pct_change) / business_threshold_from_contract, 1.0)
materiality     = 0.5 * stat_component + 0.5 * biz_component
```

Rank all KPI × dimension-combo movements for a given day by `materiality` descending;
this ranking is what a monitoring feed/alert list would show first.

## 5. Stage 3 — Driver / Root-Cause Analysis

Three complementary, fully deterministic methods, run together — never just one:

### 5a. Dimensional drill-down (the given investigation logic — always run first)

```
def drill_down(kpi, date_window, baseline_window):
    for dimension in ["region", "restaurant_segment", "channel", "customer_type"]:
        contribution = contribution_to_change(kpi, dimension, date_window, baseline_window)
        # contribution_to_change: for each level of `dimension`, how much of the
        # total KPI change is attributable to that level's own change in value
        # weighted by its share of the base-period total (a standard "waterfall"
        # / contribution-to-variance calculation)
        rank levels by |contribution| descending
        if top_1_or_top_2_levels explain >= 60% of total movement:
            return dimension, top_levels   # stop — sufficiently explained
    return "no_single_dimension_dominant", None   # movement is broad-based
```

This directly implements the given drill-down order (Region → Restaurant Segment →
Channel → Customer Type) and the "stop once sufficiently supported" instruction —
do not exhaustively test every combination.

### 5b. Price-Volume-Mix (PVM) decomposition — for GOV specifically

```
Total GOV change = Price effect + Volume effect + Mix effect

Price effect  = (AOV_current − AOV_base) × Orders_base
Volume effect = (Orders_current − Orders_base) × AOV_base
Mix effect    = Total change − Price effect − Volume effect
```

This gives quantitative, non-LLM evidence for exactly how much of a GOV movement is
price-driven vs. volume-driven vs. a mix-shift (e.g., more orders coming from a
lower-AOV segment/channel).

### 5c. Regression / correlation across candidate external drivers

Build a small daily feature table per region (or per region × segment) joining:
`marketing_spend` (from `marketing_daily`), `festival` flag (from `calendar`),
`cancellation_rate`, `avg_delivery_minutes`, and lagged KPI values. Fit an OLS
regression (or simply report Pearson correlations if the sample is too small for a
robust regression) to estimate the direction/magnitude of association between each
candidate driver and the KPI movement. Report coefficients — do not claim causation
in the output; call it "associated with," and reserve stronger language for cases
where multiple methods agree (see driver_agreement in Stage 5).

### 5d. Optional stretch (only if ahead of budget/schedule)

- LightGBM/XGBoost trained on the same feature table, explained with SHAP values, as
  a cross-check against the linear regression.
- Granger causality test (`statsmodels`) between marketing spend and GOV/Orders, as a
  lightweight "moved together" vs. "plausibly leads" signal — explicitly caveated in
  any narrative as not proof of causation.

### 5e. Required output — a structured driver record (no LLM involved)

```json
{
  "kpi": "gov",
  "movement_pct": -12.4,
  "materiality": 0.82,
  "top_drivers": [
    {"driver": "volume_orders", "contribution_pct": -5.1, "method": "PVM decomposition"},
    {"driver": "mix_channel",   "contribution_pct": -3.2, "method": "dimensional drill-down", "detail": "Partner Platform share fell in North"},
    {"driver": "marketing_spend", "contribution_pct": -2.0, "method": "regression", "coefficient": 0.38, "note": "association, not proven causal"}
  ],
  "driver_agreement": 0.67
}
```

`driver_agreement` = fraction of the methods run (drill-down, PVM/regression, and
SHAP/Granger if run) whose top-ranked driver category matches the overall top driver —
feeds directly into Stage 5 confidence.

## 6. Stage 4 — Retrieval-Augmented Generation (evidence retrieval)

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, run locally, free.
- **Index:** ChromaDB collection `business_documents`, one entry per non-empty
  `document_text` row, metadata = `{document_id, document_date, region, event_type}`.
- **Retrieval is hybrid and single-shot (non-agentic):**
  1. Metadata pre-filter: `region == target_region` (or "all" for executive persona)
     AND `document_date` within a configurable window around the KPI movement window
     (e.g., ±14 days).
  2. Within that filtered set, rank by embedding similarity to a query string built
     from the KPI name + top drivers (e.g., `"GOV decline North region marketing
     spend delivery"`).
  3. Return top-k = 5, each with `similarity_score` and `freshness_days =
     abs(document_date − kpi_period_end_date)`.
- **One retrieval call. No agent deciding to search again.** If the top result's
  similarity is low, that lowers `retrieval_relevance` in Stage 5 rather than
  triggering another search.
- Because `business_documents.csv` deliberately mixes substantive `EVT###` rows with
  low-information `INFO###` rows, a good implementation should show that genuinely
  irrelevant/low-information documents don't get treated as strong evidence just
  because they were the closest match available — the confidence formula, not the
  retrieval step, is what should reflect that weakness.

## 7. Stage 5 — Confidence Scoring & Abstention

```
confidence = 0.30 * statistical_significance
           + 0.25 * data_completeness
           + 0.25 * driver_agreement
           + 0.20 * retrieval_relevance
```

| Component | How to compute (0–1) |
|---|---|
| `statistical_significance` | `min(abs(z_score) / 4.0, 1.0)` from Stage 2 |
| `data_completeness` | fraction of required (date × region × segment × channel) cells with no `missing` flag across `orders`, `marketing_daily`, and `calendar` for the analysis window |
| `driver_agreement` | from Stage 3 (§5e) |
| `retrieval_relevance` | top retrieved document's similarity score from Stage 4 (0 if no documents matched the metadata filter) |

Thresholds:

| Confidence | Behavior |
|---|---|
| ≥ 0.70 | Generate a confident narrative |
| 0.40 – 0.70 | Generate a narrative but the prompt must explicitly require caveats naming the weak component(s) |
| < 0.40 | **Abstain.** Return a templated response — no LLM call needed: *"Insufficient or contradictory evidence to determine the primary driver of this movement. [Named weak component(s), e.g. marketing data missing for N of M days in this window]."* |

If structured evidence and a retrieved `business_documents` row **contradict** each
other (e.g., analytics shows marketing spend flat but a document claims a big
campaign), explicitly flag the contradiction in the output and cap confidence at the
medium band regardless of the formula's raw score — never silently pick one source
over the other.

## 8. Stage 6 — Persona-Specific Narrative Generation (the one LLM call)

### Personas (three, satisfying "at least two" with room to spare)

| Persona | Needs | Region scope | Sees financial columns? |
|---|---|---|---|
| **Frontline / City Ops Analyst** | What happened today, in my area, what do I do right now | Own city/segment slice | No |
| **Regional Manager** | What happened this week in my region, what's controllable | Own `home_region` only | No |
| **Executive / HQ** | Company-wide trend, cross-region comparison, strategic risk | All regions | Yes |

### System prompt pattern (one model, three prompts — never three agents)

```python
SYSTEM_PROMPTS = {
    "frontline": (
        "You write short, practical updates for a city-level operations analyst at "
        "a food-delivery company. Focus on what changed today in their area and one "
        "concrete next step. Keep it under 60 words. "
        "Use only the numbers provided below. Do not calculate, estimate, or invent "
        "any figures. If evidence is marked low-confidence, say so plainly."
    ),
    "regional_manager": (
        "You write a concise weekly briefing for a regional manager at a "
        "food-delivery company. Explain what moved, the strongest controllable "
        "driver, and one recommended action they can actually influence this week. "
        "Use only the numbers provided below. Do not calculate, estimate, or invent "
        "any figures. If evidence is marked low-confidence, say so plainly."
    ),
    "executive": (
        "You write a brief for a company executive at a food-delivery company. "
        "Emphasize company-wide trend, cross-region comparison, and strategic risk "
        "or opportunity. Use only the numbers provided below. Do not calculate, "
        "estimate, or invent any figures. If evidence is marked low-confidence, say "
        "so plainly."
    ),
}
```

### Required JSON output schema (use the Anthropic API's structured/tool-forced
output so the response is guaranteed parseable — never regex-parse free text)

```json
{
  "persona": "regional_manager",
  "kpi": "gov",
  "region": "North",
  "period": "2026-08-01..2026-08-07",
  "movement_pct": -12.4,
  "materiality": "HIGH",
  "confidence": 0.84,
  "confidence_band": "HIGH",
  "abstained": false,
  "narrative": "…",
  "top_drivers": [
    {"driver": "volume_orders", "contribution_pct": -5.1, "method": "PVM decomposition"}
  ],
  "evidence": [
    {"source": "business_documents:DOC004", "date": "2026-07-28",
     "similarity": 0.81, "freshness_days": 4, "summary": "…"}
  ],
  "recommended_action": {
    "driver": "volume_orders",
    "controllable_lever": "delivery partner allocation / regional campaign budget",
    "action": "…",
    "expected_impact": "…",
    "owner": "Regional Operations Manager",
    "confidence": 0.84,
    "monitoring_plan": "Track GOV and order volume daily for the next 7 days"
  },
  "lineage": ["orders.csv", "marketing_daily.csv"]
}
```

This is the exact `driver → controllable lever → action → expected impact → owner →
confidence → monitoring plan` structure the brief asks for, plus the evidence
metadata (freshness, method, contribution, confidence, lineage) it also asks for.

### Model choice

Use a small, fast, inexpensive model for this single call —
**`claude-haiku-4-5-20251001`** is a reasonable default given the team already has
Anthropic API access through Claude Code. Confirm current pricing at
`https://docs.claude.com` before finalizing (pricing can change). A full demo
generating a dozen insights should cost a very small fraction of a dollar at this
call volume — this is exactly the "LLM economics" point the brief wants demonstrated,
so record actual token counts and cost per insight in Stage 9 telemetry rather than
just asserting it's cheap.

## 9. Stage 7 — Security & Entitlements

Applied **before** Stage 4 (retrieval) and Stage 6 (LLM) — not as a post-filter on the
finished narrative. In code, this means `pipeline.py` calls `rbac.filter(df, persona,
user_region)` immediately after loading the gold-layer data, and the RAG query itself
is constructed with the persona's allowed region scope.

| Field / capability | Frontline | Regional Manager | Executive |
|---|---|---|---|
| Region scope | own city/segment | own `home_region` | all regions |
| `gov`, `aov` KPIs | hidden | visible | visible |
| `orders`, `unique_customers`, `cancellation_rate` | visible | visible | visible |
| `discount_amount`, `platform_fee`, `campaign_spend` | hidden | hidden | visible |
| Business documents | own-region only | own-region only | all regions |
| Cross-region comparison | no | no | yes |

Implement as deterministic row/column filtering (pandas boolean masks / column
drops), driven by the `access_control` block already defined per-KPI in
`contracts/kpi_contracts.yaml` — never as an LLM decision.

## 10. Stage 8 — Feedback Loop

SQLite table `feedback`:

```
insight_id, kpi, persona, region, top_driver, verdict ("useful"|"incorrect"),
correction_text (nullable), user_role, created_at
```

- On 👍/👎, write a row. If 👎 with free-text correction, also embed the correction
  and store it in a separate Chroma collection `corrections`, with metadata `{kpi,
  driver_named_wrong, region, date}`.
- **Retrieval-based learning (not retraining):** when generating a future insight for
  a similar (kpi, region, driver-candidate) combination, retrieve similar past
  corrections from the `corrections` collection and include them as extra context in
  the Stage 6 prompt (e.g., "Note: users have previously corrected explanations that
  attributed movements in this region to X when the actual cause was Y — weigh this
  if relevant.").
- **Automatic driver down-weighting (fully deterministic, no LLM):** maintain a
  `driver_prior_weights.json` file, one weight per driver category, initialized to
  1.0. Each time a driver is named as "incorrect" in feedback, decay its weight for
  that KPI (e.g., `weight = max(weight - 0.05, 0.1)`), then renormalize. Stage 3's
  ranking multiplies each candidate driver's contribution score by its current prior
  weight before ranking — so repeatedly-wrong drivers get demoted over time.

## 11. Stage 9 — Telemetry & Cost Tracking

- Wrap each pipeline stage with a timing context manager
  (`with telemetry.timed("driver_analysis"): ...`) writing `{stage, duration_ms,
  insight_id, timestamp}` to `data/telemetry.jsonl` (or a small SQLite table).
- For the Stage 6 LLM call, capture `input_tokens`, `output_tokens` (from the API
  response's usage field) and compute estimated cost using current published pricing
  (don't hardcode a stale number — pull it from a small config file you can update).
- Surface a telemetry panel in the Streamlit app: latency breakdown by stage (bar
  chart), cumulative LLM calls, cumulative tokens, cumulative estimated cost, and
  cost-per-insight — this is a direct, explicit requirement of the brief ("runtime
  telemetry covering latency, model calls, token usage and estimated cost").

## 12. The deterministic pipeline controller

```python
def run_insight(kpi_id: str, persona: str, user_region: str | None,
                 as_of_date: date) -> InsightResult:
    with telemetry.timed("load_gold"):
        df = load_gold_mart(kpi_id)
    with telemetry.timed("security_filter"):
        df = rbac.filter(df, persona, user_region)          # Stage 7, applied early
    with telemetry.timed("anomaly_detection"):
        movement = detect_material_movement(df, kpi_id, as_of_date)   # Stage 2
    if movement is None:
        return InsightResult.no_material_movement()
    with telemetry.timed("driver_analysis"):
        drivers = analyze_drivers(df, kpi_id, movement)      # Stage 3
    with telemetry.timed("retrieval"):
        evidence = retrieve_evidence(kpi_id, movement, drivers,
                                      region_scope=rbac.region_scope(persona, user_region))  # Stage 4
    with telemetry.timed("confidence"):
        confidence = score_confidence(movement, drivers, evidence)    # Stage 5
    if confidence.band == "LOW":
        return InsightResult.abstain(movement, confidence)   # no LLM call
    with telemetry.timed("narrative"):
        result = generate_narrative(kpi_id, movement, drivers, evidence,
                                     confidence, persona)     # Stage 6 — the one LLM call
    telemetry.log_llm_usage(result.usage)
    return result
```

This is a plain function, not an agent — no step decides to loop back or call itself
again. That predictability is itself part of the pitch to judges.

## 13. Locating the five required demo scenarios (do this programmatically, not by hand)

Implement `scripts/find_demo_scenarios.py` to scan the real, cleaned data and select:

1. **Normal insight** — any material movement with confidence ≥ 0.70.
2. **Multi-factor movement** — a movement where Stage 3 finds ≥ 2 drivers each
   individually contributing at least ~20% of the total movement (i.e., no single
   dominant driver, similar to price + volume + marketing all mattering).
3. **Low-confidence / abstention** — scan for a (kpi, region, date-window) cell where
   `data_completeness` is low (missing marketing data) or where structured and
   document evidence conflict; confirm it lands below 0.40 confidence.
4. **Sparse-history** — find a `restaurant_id` (or region × segment combination) whose
   earliest observed activity is within 30 days of `as_of_date`; run the pipeline for
   it and confirm the output explicitly flags limited history and widens uncertainty.
5. **Role-based security** — take any single KPI/region and run the pipeline twice,
   once as `regional_manager` (scoped) and once as `executive` (unscoped, with
   financial columns) — show the two outputs side by side.

Selecting these from real data (rather than hand-picking or fabricating numbers) means
the demo survives a judge asking to see a different date or region live.

## 14. Judge-facing pitch paragraph (adapt in your own words for the final README/demo)

The core argument to make to judges: rather than a chain of AI agents each making a
judgment call, RootLens computes every number deterministically — SQL, statistics, and
ML — retrieves supporting context with a single retrieval step, scores its own
confidence with a fixed formula, and only then makes one LLM call whose entire job is
to phrase already-verified facts for the right audience. That's what makes the system
auditable (every number traces back to a source table), cheap (one LLM call per
insight instead of a chain of agent calls), fast, and safe to hand real financial
numbers to.

## 15. Scaling this to a real company pipeline (address explicitly in the README)

| Prototype choice | Production equivalent |
|---|---|
| DuckDB / local parquet | Snowflake / Databricks / BigQuery, with the same bronze/silver/gold layering |
| YAML KPI contracts | A governed metrics layer (dbt metrics, Cube, or a proper semantic-layer product) with the same fields |
| ChromaDB local | Managed vector store (pgvector, Pinecone, Weaviate) |
| SQLite feedback/telemetry | Postgres, with proper write concurrency |
| Manual script execution | Orchestrated with Airflow/Dagster on the source refresh cadences |
| Single-process pipeline | Containerized service (Docker), horizontally scaled, with a queue for insight requests |
| Ad hoc RBAC filtering | Real SSO/OAuth + row/column-level security enforced at the warehouse layer, not just in app code |
| Custom telemetry log | Structured logging + OpenTelemetry, feeding real cost/latency dashboards |
| One-off LLM calls | Prompt caching and/or the Anthropic batch API for scheduled bulk insight generation, to control cost at scale |
