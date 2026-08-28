# RootLens AI — Build Plan

Work through these phases **in order**. After each phase, follow the mandatory
checkpoint protocol in `CLAUDE.md` §6 (acceptance checks, `/cost`, append a row to
`docs/BUILD_LOG.md`, `git commit`, then stop and wait for explicit approval before
starting the next phase). Prefer a fresh Claude Code session (or `/clear`) at each
phase boundary — see `CLAUDE.md` §5 for why.

## Phase table

| # | Phase | Key deliverables | Acceptance criteria | Suggested model | Rough budget |
|---|---|---|---|---|---|
| 0 | Setup + Semantic Contract | Repo skeleton, `requirements.txt`, `contracts/kpi_contracts.yaml`, schema-inspection script run against real `data/raw/*.csv`, `docs/DATA_DICTIONARY.md` corrected against real columns | Contract file validates against a pydantic model; corrected data dictionary committed | Opus (design) | $5–10 |
| 1 | Ingestion: Bronze → Silver | `src/ingestion/load_raw.py`, `validate.py`, `clean.py`; `data/bronze/`, `data/silver/`; `data_quality_log.json` | Every raw file loads without error; referential-integrity check report produced; at least one real data-quality issue (nulls/dupes/casing) is found and logged, not silently dropped | Sonnet (mechanical) | $10–15 |
| 2 | Gold KPI marts | `src/ingestion/build_gold_marts.py` producing all 5 KPIs at daily × region × segment × channel × customer_type grain | `SELECT` against gold parquet reproduces GOV/Orders/AOV manually cross-checked against a raw pandas groupby on a sample date | Sonnet | $8–12 |
| 3 | Anomaly & materiality | `src/analytics/anomaly.py`, `materiality.py` | Running against real gold data returns a ranked list of material movements for a chosen date with z-score, pct_change, and materiality score populated (no NaNs silently ignored) | Sonnet | $10–15 |
| 4 | Driver analysis | `src/analytics/drivers_pvm.py`, `drivers_dimensional.py`, `drivers_regression.py` | For a real material GOV movement, PVM components sum back to the total change (± rounding); dimensional drill-down stops per the "≥60% explained" rule; structured driver JSON (§5e of ARCHITECTURE_SPEC.md) is produced | **Opus** (this is the analytically trickiest phase) | $15–25 |
| 5 | RAG | `src/rag/chunker.py`, `embed_index.py`, `retrieve.py`; persisted Chroma store | Querying with a real KPI/region returns top-5 evidence with similarity + freshness populated; confirm an `INFO###` low-signal row does *not* outrank a relevant `EVT###` row for a query clearly matching the event | Sonnet | $10–15 |
| 6 | Confidence & abstention | `src/confidence/scoring.py`, `abstain.py` | Feeding the Phase 3–5 outputs through the formula reproduces the weighted score by hand-check on one example; a deliberately incomplete-data case returns `< 0.40` and triggers the templated abstention path with zero LLM calls | Sonnet | $8–12 |
| 7 | Security / RBAC | `src/security/rbac.py` driven by `contracts/kpi_contracts.yaml` | Running the same KPI/date as `regional_manager` (North) vs `executive` returns visibly different scoped data and column sets; frontline persona never sees `gov`/`aov`/financial columns | Sonnet | $8–12 |
| 8 | Narrative generation | `src/narrative/prompts/*.txt`, `generate.py`, `schema.py`; real Anthropic API call | For one real insight, all 3 persona prompts produce valid JSON matching the schema in ARCHITECTURE_SPEC.md §8; manually verify the narrative doesn't state a number that isn't in the input payload | **Opus** for prompt design/debugging, then Sonnet for wiring | $15–25 |
| 9 | Feedback loop | `src/feedback/store.py`, `reweight.py`; SQLite `feedback.db` | Submitting a 👎 with a correction writes a row and is retrievable from the `corrections` Chroma collection on a similar future query; driver prior weight for the corrected driver measurably decreases | Sonnet | $10–15 |
| 10 | Telemetry | `src/telemetry/tracker.py`, `cost.py` | A run of `run_insight()` end-to-end produces a telemetry log with per-stage latency and a token/cost entry for the one LLM call | Sonnet | $8–12 |
| 11 | Pipeline controller + FastAPI | `src/pipeline.py`, `src/api/main.py` | `POST /insight {kpi, persona, region, date}` returns the full JSON payload for a real request against real data, end-to-end, in one call | Sonnet | $10–15 |
| 12 | Streamlit UI | `app/streamlit_app.py` matching the panel layout below | App runs locally, lets a user pick KPI + persona + date, shows KPI header, driver breakdown chart, evidence list, recommended action, 👍/👎 buttons, and a telemetry expander | Sonnet, Opus for layout polish if time allows | $10–15 |
| 13 | Demo scenarios + validation | `scripts/find_demo_scenarios.py`, `scripts/validate_minimum_requirements.py`, `README.md` | `validate_minimum_requirements.py` passes all 8 checks in the checklist below against real data | Opus (final review pass) | $10–15 |

**Total: roughly $130–190**, so track actual spend against this table as you go and
use §4 below ("if you're over budget") to cut scope rather than blowing through the
$170 ceiling mid-build.

## UI panel layout (Phase 12 target)

```
┌──────────────────────────────────────────────┐
│ RootLens AI                                   │
├──────────────────────────────────────────────┤
│ KPI: [dropdown]   Persona: [dropdown]         │
│ Region: [dropdown, disabled/forced for        │
│          non-executive personas]              │
│                                                │
│ Current: <value>   Change: <pct>              │
│ Materiality: <HIGH/MED/LOW>  Confidence: <%>  │
│                                                │
│ WHY DID IT CHANGE?                            │
│  1. <driver>  <contribution bar>              │
│  2. <driver>  <contribution bar>              │
│                                                │
│ SUPPORTING EVIDENCE                           │
│  • <doc summary, date, similarity>            │
│                                                │
│ RECOMMENDED ACTION                            │
│  <action text>                                │
│  Owner: <owner>   Monitor: <monitoring plan>  │
│                                                │
│  [ 👍 Useful ]  [ 👎 Incorrect ]               │
│                                                │
│ ▸ Telemetry (latency, tokens, est. cost)       │
└──────────────────────────────────────────────┘
```

## Minimum Prototype Expectations — final checklist

Map each of Accenture's 8 requirements to where it's proven in the repo. Run
`scripts/validate_minimum_requirements.py` to check all of these automatically before
the demo.

1. **3–5 connected KPIs across 2–3 sources with different grains/cadences** →
   `contracts/kpi_contracts.yaml` (5 KPIs); sources = `orders.csv` (transaction →
   daily rollup), `marketing_daily.csv` (native daily by dimension), `calendar.csv`
   (daily context) — three genuinely different grains/cadences.
2. **Lightweight KPI/semantic contract** → `contracts/kpi_contracts.yaml`
   (definitions, formulas, thresholds, drivers, lineage, access control all present).
3. **≥2 personas with different narratives/actions** → three personas (§8 of
   ARCHITECTURE_SPEC.md); demo shows the *same* underlying insight rendered two ways.
4. **One multi-factor KPI movement** → located via
   `scripts/find_demo_scenarios.py` scenario 2.
5. **One low-confidence scenario (abstains/asks for clarification)** → located via
   scenario 3; confirm the templated abstention text appears with zero LLM calls
   logged in telemetry for that run.
6. **One sparse-history / newly launched scenario** → located via scenario 4;
   confirm the output explicitly names the limited history and widens uncertainty.
7. **One role-based security/entitlement scenario** → located via scenario 5;
   confirm region scoping and financial-column hiding both visibly differ between
   personas on the same underlying data.
8. **Evidence with freshness, method, contribution, confidence, lineage; clear
   LLM-vs-non-LLM breakdown; runtime telemetry (latency, model calls, tokens, cost)**
   → the JSON schema in ARCHITECTURE_SPEC.md §8 carries all of this; the README's
   "LLM vs non-LLM" table (mirror `CLAUDE.md` §2) states the split explicitly; the
   Streamlit telemetry panel shows the runtime numbers live.

## Demo script for judges (aim for 5–7 minutes)

1. Open the app on the KPI dashboard — show the ranked list of material movements for
   a real recent date (Stage 2 output), not a fixed screenshot.
2. Click into the top movement (GOV, some region) → show the driver breakdown
   (PVM + dimensional drill-down bars) and say explicitly: *"none of these numbers
   came from the LLM — they're computed by statistics and finance formulas before the
   model ever sees them."*
3. Show the supporting evidence panel citing a real `business_documents.csv` row with
   its similarity score and freshness.
4. Switch persona from Regional Manager to Executive on the *same* KPI/date — show
   the narrative and visible fields both change (region scope, financial columns).
5. Navigate to the pre-identified low-confidence scenario — show the system
   abstaining rather than guessing, and name which evidence was weak.
6. Navigate to the sparse-history scenario — show the explicit "limited history"
   caveat.
7. Submit a 👎 with a correction on any insight, then show the driver prior weight
   file (or a small "before/after" view) to prove the feedback loop actually changes
   future ranking, not just logs a click.
8. Open the telemetry panel — show per-stage latency and the actual token
   count/estimated cost of the one LLM call just made.
9. Close with the one-paragraph architecture pitch (ARCHITECTURE_SPEC.md §14, in your
   own words) — this is the single strongest differentiator versus a "many agents"
   competitor, so end on it deliberately.

## If you're over budget — cut here, in this order

1. Drop the LightGBM/SHAP and Granger-causality stretch modules (§5d of
   ARCHITECTURE_SPEC.md) — the required PVM + regression + drill-down trio is enough.
2. Simplify the feedback loop to just logging + a visible prior-weight file, without
   building the `corrections` retrieval-context feature.
3. Skip the optional free-text intent-parsing LLM call entirely — a dropdown-driven
   UI (KPI/persona/date/region selectors) fully satisfies the brief without needing
   a chat interface.
4. Keep the UI to Streamlit only — do not attempt a custom React frontend.
5. Reduce to exactly 3 KPIs (GOV, Orders, Cancellation Rate) instead of 5 if Phase 2–4
   are taking too long — 3 is still within the required "3–5" range.

Do **not** cut: the semantic contract, the deterministic anomaly/driver stages, the
abstention path, the RBAC scenario, or telemetry — these map directly to explicit
grading requirements and to the document's core "LLM is not the source of truth"
thesis.
