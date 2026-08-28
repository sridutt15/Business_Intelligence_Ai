# RootLens AI — Build Instructions (read this file first, every session)

You are building **RootLens AI**, a working prototype for Accenture Hackathon Round 2,
Track 3: *BusinessIntelligence.ai — a KPI intelligence-to-action engine*, using the
real QuickEats food-delivery dataset. This file is your control tower. Companion
files under `docs/` hold the details:

- `docs/DATA_DICTIONARY.md` — exact tables, columns, relationships, known data-quality issues
- `docs/ARCHITECTURE_SPEC.md` — the full technical design: every stage, every formula, every schema, every prompt
- `docs/BUILD_PLAN.md` — the phase-by-phase task list, acceptance criteria, budget guide, and demo script
- `docs/BUILD_LOG.md` — the running ledger you append to at the end of every phase (see §6)

**Do not write code before reading all four docs once.** Then work through
`docs/BUILD_PLAN.md` phase by phase, in order, checking each phase's acceptance
criteria before moving to the next one, and never skipping the checkpoint in §6.

---

## 1. The one-paragraph brief

Companies track KPIs across fragmented systems with different refresh cadences. When a
KPI moves, a normal dashboard just shows the number. RootLens instead: detects which
movements actually matter, explains *why* using real analytics (not guesses), pulls in
supporting business context, scores how confident it is, and — only at the very last
step — uses **one** LLM call to turn already-verified facts into a persona-specific,
plain-language explanation with a recommended action. It is a deterministic analytics
pipeline with a thin LLM layer on top, not a chain of AI agents.

## 2. The single non-negotiable rule

> **The LLM is never the source of quantitative truth.**

Every number that appears in a final insight (percentages, contributions, confidence,
dates, counts) must have been computed by SQL/pandas/statistics/ML **before** the LLM is
called. The LLM's only job is to write the sentence describing numbers that already
exist. Concretely:

| Task | Correct technology | Never use |
|---|---|---|
| Detect a material KPI movement | statistics (z-score, STL, rolling baselines) | LLM judgment |
| Decompose *why* a KPI moved | PVM decomposition, regression, dimensional drill-down | LLM guessing |
| Join/reshape data across sources | SQL / pandas / DuckDB | LLM |
| Find supporting business context | embeddings + vector search (RAG), single retrieval | agentic multi-step search |
| Decide if evidence is strong enough | a confidence formula + fixed thresholds | LLM opinion |
| Enforce who sees what | row/column access rules, applied before retrieval | LLM judgment |
| Write the human-readable explanation | **one** LLM call, persona-specific system prompt | multiple chained LLM agents |
| Understand a free-text question (optional stretch) | a small router / one extra LLM call | an autonomous agent loop |

If you ever find yourself about to write a prompt that asks the LLM to "look at these
numbers and decide whether this is an anomaly" or "calculate the contribution of X" —
stop. That logic belongs in Python, not in a prompt.

**Target: exactly one LLM call per insight** (a second, optional call is allowed only
for parsing a free-text question into a structured intent — never for arithmetic).

## 3. Repo layout to build

```
rootlens-ai/
├── CLAUDE.md                     ← this file
├── README.md                     ← judge-facing quickstart (write last)
├── requirements.txt
├── .env.example                  ← ANTHROPIC_API_KEY etc., never commit real keys
├── data/
│   ├── raw/                      ← the 8 QuickEats CSVs go here, untouched
│   ├── bronze/                   ← raw ingested + source metadata, one-to-one with raw
│   ├── silver/                   ← validated, cleaned, conformed, referential integrity OK
│   └── gold/                     ← KPI marts, pre-aggregated at the analysis grain
├── contracts/
│   └── kpi_contracts.yaml        ← Stage 0 — the semantic layer (see ARCHITECTURE_SPEC.md)
├── src/
│   ├── ingestion/                ← Stage 1: load_raw.py, validate.py, clean.py, build_gold.py
│   ├── analytics/                ← Stage 2+3: anomaly.py, materiality.py, drivers_pvm.py,
│   │                                 drivers_regression.py, drivers_dimensional.py, drivers_shap.py (stretch)
│   ├── rag/                      ← Stage 4: chunker.py, embed_index.py, retrieve.py
│   ├── confidence/               ← Stage 5: scoring.py, abstain.py
│   ├── security/                 ← Stage 7: rbac.py (yes, applied before Stage 4/6 in code order)
│   ├── narrative/                ← Stage 6: prompts/*.txt, generate.py, schema.py
│   ├── feedback/                 ← Stage 8: store.py, reweight.py
│   ├── telemetry/                ← Stage 9: tracker.py, cost.py
│   ├── pipeline.py               ← the deterministic orchestrator (NOT an agent loop)
│   └── api/main.py               ← FastAPI endpoints
├── app/
│   └── streamlit_app.py          ← the demo UI
├── scripts/
│   ├── build_gold_marts.py
│   ├── find_demo_scenarios.py    ← programmatically locates the 5 required demo scenarios
│   └── validate_minimum_requirements.py
├── tests/
└── docs/
    ├── DATA_DICTIONARY.md
    ├── ARCHITECTURE_SPEC.md
    └── BUILD_PLAN.md
```

## 4. About the data — verify before you trust

The exact column names in `docs/DATA_DICTIONARY.md` were transcribed from screenshots
of the raw files, not from the files themselves, so a few column names (especially in
`orders.csv` and `restaurants.csv`) are best-effort and flagged `VERIFY`. **The first
real coding action in Phase 1 must be a schema-inspection script** (`df.columns`,
`df.dtypes`, `df.head()`, null counts, distinct value counts on categorical columns) run
against the actual files in `data/raw/`, with the output used to correct
`docs/DATA_DICTIONARY.md` before anything downstream is built. Never guess a column
name — inspect it.

## 5. Budget discipline — you have roughly $170 of API credit for this entire build

This budget pays for *you* (the coding agent) to build the project, and separately for
the tiny number of narrative-generation calls the finished app itself makes during
demos. Treat both carefully:

- **Work one phase at a time** (see `docs/BUILD_PLAN.md`). Finish a phase, run its
  acceptance checks against the real data, `git commit` with a message naming the
  phase, and only then move on. Prefer starting a **fresh session per phase** (or
  `/clear` between phases) over one continuously growing conversation — cost scales
  with cumulative context, and a fresh session that re-reads `CLAUDE.md` +
  `git log --oneline` + the relevant `docs/*.md` section is far cheaper than a
  10,000-line-deep single conversation.
- **Switch models by task.** Use a stronger/Opus-tier model for the phases that need
  real design judgment (driver-analysis methodology, prompt engineering, debugging a
  subtle bug). Use a cheaper/faster model for repetitive, well-specified coding
  (boilerplate CRUD, CSS, test scaffolding). Check `/model` in Claude Code to see
  what's currently available and switch deliberately rather than defaulting to the
  most expensive model for every step.
- **Never paste full CSVs into the conversation.** `order_items.csv` and `orders.csv`
  are several MB each. Always write and *run* a Python/pandas script against the file
  on disk and only look at `.head()`, `.describe()`, `.sample()`, or aggregated
  results — never `cat` a multi-megabyte CSV into context.
- **Iterate on samples, validate on the full dataset once.** When developing pipeline
  logic, work against a `df.sample(2000, random_state=0)` slice for fast iteration,
  then run the finished script against the full file once to confirm it holds up.
- **Compute embeddings once and cache them.** Don't recompute the vector index every
  run — persist Chroma to disk in `data/gold/vector_store/` and only re-embed rows
  that changed.
- **Keep your own narration short.** Long agent commentary between tool calls costs
  output tokens; prefer terse status updates and let code and test output speak.
- **Runtime LLM calls for the finished app** should use a small/cheap model (see
  `docs/ARCHITECTURE_SPEC.md` §6 for the specific model recommendation) — a full demo
  with a dozen insights generated should cost cents, not dollars. Confirm current
  pricing at `https://docs.claude.com` before finalizing which model you use.

## 6. Checkpoint & approval protocol — mandatory, every phase

At the end of **every** phase in `docs/BUILD_PLAN.md`, before doing anything else:

1. Run that phase's acceptance checks against the real data in `data/raw/` and show
   the output.
2. Run `/cost` and read off its "Total cost" figure for this session.
3. Append one row to `docs/BUILD_LOG.md` (create it from the template already there
   if this is the first phase): phase number, one-line summary of what was built,
   acceptance checks passed (yes/no), this session's cost, running cumulative cost
   (previous cumulative + this session's cost), git commit hash, date.
4. `git commit` with a message naming the phase.
5. **Stop.** Post a short summary — what was built, what passed, the cost row you
   just added, cumulative spend so far out of the ~$170 budget — and explicitly ask
   for approval to start the next phase.

**Do not start the next phase's work until the human replies with approval.** Never
chain multiple phases together in one uninterrupted run, even if every acceptance
check passes — the approval gate exists so the human can redirect, re-scope, or halt
before more budget is spent. If `/cost` is unavailable in the current session type,
say so explicitly in the checkpoint summary rather than guessing a number.

## 7. Definition of done

The project is done when `scripts/validate_minimum_requirements.py` passes all checks
mapped to Accenture's 8 minimum-prototype requirements (full checklist in
`docs/BUILD_PLAN.md` §5), the Streamlit app runs end-to-end against the real QuickEats
CSVs (no hardcoded demo answers), and `README.md` documents how to run it and what the
LLM-vs-non-LLM split is.

## 8. Hard "don'ts"

- Don't build a multi-agent / autonomous tool-calling-loop architecture. A plain
  Python function pipeline (`src/pipeline.py`) is the whole "orchestration layer."
  LangGraph or similar is optional and, if used at all, only as a fixed-sequence
  workflow diagram — never as a decision-making agent.
- Don't let the LLM see raw tables and "figure out" numbers. It only ever receives
  a small, already-computed JSON payload.
- Don't apply security filtering *after* generating the narrative. Filter the data
  before it reaches retrieval and the LLM (Stage 7 runs early in code order, even
  though it's numbered late in the conceptual pipeline).
- Don't skip the abstention path — a low-confidence scenario with a templated
  "insufficient evidence" response is a **required** demo scenario, not an edge case
  to hide.
- Don't fabricate or hardcode the demo scenarios' numbers. Use
  `scripts/find_demo_scenarios.py` to *discover* a real multi-factor movement, a real
  low-confidence case, and a real sparse-history restaurant from the actual data, so
  the demo survives a judge asking "show me a different date."
