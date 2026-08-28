"""Stage 0 — the semantic-contract loader.

`contracts/kpi_contracts.yaml` is the single rulebook for the whole pipeline. This module
is the only way the rest of the codebase is allowed to read it: every downstream stage
calls `load_contract()` and reads formulas, thresholds, personas, weights and prices from
the returned object rather than hardcoding them.

Two things make this more than a YAML parser:

1. `extra="forbid"` on every model. A misspelt key in the contract is a hard error, not a
   silently ignored line. A typo in `statistical_z_threshold` would otherwise leave a KPI
   using a default threshold nobody chose.
2. Cross-reference validation. Every KPI's `known_drivers` must exist in the driver
   catalog, every persona referenced in an `access_control` block must exist, weights must
   sum to 1.0, and monitor grains may only use declared dimensions. These are the mistakes
   that turn into wrong numbers rather than crashes.

Validate the contract:   py -3 -m src.contracts
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "kpi_contracts.yaml"

WEIGHT_SUM_TOLERANCE = 1e-6


class Base(BaseModel):
    """Strict base: unknown keys in the contract are errors, not noise."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- metadata


class DataWindow(Base):
    start: str
    end: str
    days: int = Field(gt=0)


class Metadata(Base):
    name: str
    dataset: str
    owner: str
    data_window: DataWindow
    verified_against_raw_files: str
    notes: str | None = None


# ---------------------------------------------------------------------------- sources


class Source(Base):
    file: str
    grain: str
    refresh_cadence: Literal["continuous", "daily", "static", "ad_hoc"]
    rollup_to: str | None = None
    row_count: int = Field(ge=0)
    date_column: str | None = None
    date_format: str | None = None
    freshness_sla_hours: int = Field(gt=0)
    role: str
    known_defects: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _date_format_requires_column(self) -> Source:
        if self.date_format and not self.date_column:
            raise ValueError("date_format set but date_column is null")
        return self


# ------------------------------------------------------------------------- dimensions


class Dimension(Base):
    canonical_values: list[str] = Field(min_length=1)
    source_column: str
    normalization: list[str] = Field(default_factory=list)
    unknown_label: str | None = None
    authority_note: str | None = None
    note: str | None = None


# ---------------------------------------------------------------------------- analysis


class RegressionConfig(Base):
    """Stage 3c settings. Fitted per request on a trailing window — never once globally."""

    training_days: int = Field(gt=0)
    min_observations: int = Field(gt=0)
    min_feature_variation: float = Field(gt=0)
    max_p_value_to_report: float = Field(gt=0, le=1)
    collinearity_warn_correlation: float = Field(gt=0, le=1)
    standardize: bool
    include_lagged_kpi: bool
    lag_days: int = Field(gt=0)

    @model_validator(mode="after")
    def _training_window_can_hold_the_minimum(self) -> RegressionConfig:
        if self.min_observations > self.training_days:
            raise ValueError(
                f"regression.min_observations ({self.min_observations}) exceeds "
                f"training_days ({self.training_days}) — the regression could never run"
            )
        return self


class AnalysisConfig(Base):
    baseline_days: int = Field(gt=0)
    comparison_lag_days: int = Field(gt=0)
    window_days: int = Field(gt=0)
    min_baseline_observations: int = Field(gt=0)
    sparse_history_days: int = Field(gt=0)
    stl_min_history_days: int = Field(gt=0)
    stl_period_days: int = Field(gt=0)
    monitor_grains: list[list[str]]
    drilldown_order: list[str] = Field(min_length=1)
    drilldown_explained_threshold: float = Field(gt=0, le=1)
    drilldown_min_cell_orders: int = Field(ge=0)
    drilldown_min_coherence: float = Field(gt=0, le=1)
    drilldown_driver_map: dict[str, str] = Field(min_length=1)
    regression: RegressionConfig

    @model_validator(mode="after")
    def _baseline_must_exceed_minimum(self) -> AnalysisConfig:
        if self.min_baseline_observations > self.baseline_days:
            raise ValueError(
                f"min_baseline_observations ({self.min_baseline_observations}) exceeds "
                f"baseline_days ({self.baseline_days}) — no window could ever qualify"
            )
        return self


# -------------------------------------------------------------------------------- kpis


class KpiMateriality(Base):
    statistical_z_threshold: float = Field(gt=0)
    business_threshold: float = Field(gt=0)
    business_metric: Literal[
        # Point-in-time: the value today vs the value `comparison_lag_days` ago. Retained
        # for reporting, but too noisy to threshold on — at region grain the median
        # absolute daily GOV change is 14.6%.
        "pct_change_wow",
        "pct_point_change_wow",
        # Window basis: trailing `window_days` mean vs the prior `window_days` mean. About
        # half the noise, and the same window Stage 3 decomposes.
        "pct_change_window",
        "pct_point_change_window",
    ]
    # Absolute-impact floor. A movement must be both proportionally large and commercially
    # sizeable, or a +536% swing in a cell turning over 5,000/day outranks a real one.
    material_impact_floor: float | None = Field(default=None, gt=0)
    impact_unit: str | None = None
    # How absolute impact is measured. `absolute_change` is the change in the KPI's own
    # unit. `rate_times_volume` multiplies a rate change by the window's order volume, which
    # turns "cancellation rate rose 2pp" into "about 3 more cancellations a day" — the figure
    # an operations manager actually acts on.
    impact_basis: Literal["absolute_change", "rate_times_volume"] | None = None

    @model_validator(mode="after")
    def _impact_floor_carries_a_unit_and_basis(self) -> KpiMateriality:
        declared = [
            self.material_impact_floor is not None,
            self.impact_unit is not None,
            self.impact_basis is not None,
        ]
        if any(declared) and not all(declared):
            raise ValueError(
                "material_impact_floor, impact_unit and impact_basis must be declared "
                "together — an unlabelled or unbased floor cannot be interpreted"
            )
        return self

    @model_validator(mode="after")
    def _rate_kpis_use_a_volume_basis(self) -> KpiMateriality:
        is_rate = self.business_metric.startswith("pct_point")
        if is_rate and self.impact_basis == "absolute_change":
            raise ValueError(
                "a percentage-point metric must not use impact_basis 'absolute_change': "
                "the impact term would re-square the relative term. Use "
                "'rate_times_volume' so impact is measured in events, not rate points."
            )
        if not is_rate and self.impact_basis == "rate_times_volume":
            raise ValueError(
                "impact_basis 'rate_times_volume' only applies to a percentage-point metric"
            )
        return self


class AccessRule(Base):
    region_scope: Literal["own_region_and_segment", "own_region", "all_regions"]
    visible: bool


class Kpi(Base):
    name: str
    description: str
    unit: Literal["currency", "count", "rate"]
    grain: str
    formula: str
    formula_columns: list[str] = Field(min_length=1)
    higher_is_better: bool
    dimensions: list[str] = Field(min_length=1)
    monitor_grains: list[list[str]]
    source_tables: list[str] = Field(min_length=1)
    refresh_cadence: str
    materiality: KpiMateriality
    known_drivers: list[str] = Field(min_length=1)
    methods: list[str] = Field(min_length=1)
    lineage: list[str] = Field(min_length=1)
    access_control: dict[str, AccessRule]
    derived_from: list[str] | None = None
    additivity: Literal["additive", "non_additive"] | None = None


# ----------------------------------------------------------------------------- drivers


class Driver(Base):
    label: str
    method: Literal[
        "pvm_decomposition", "dimensional_drilldown", "ols_regression", "retrieval_only"
    ]
    measurable_from: list[str] = Field(min_length=1)
    controllable: bool
    controllable_lever: str
    owner: str
    monitoring_plan: str
    prior_weight: float = Field(ge=0, le=1)
    evidence_only: bool = False
    financial: bool = False
    metric_columns: list[str] | None = None
    # A driver whose raw column carries a placeholder floor (campaign_spend sits at exactly
    # 50.0 on 72.6% of rows) must declare it, so Stage 3 regresses on the signal rather
    # than on a constant.
    baseline_spend: float | None = None
    regression_transform: Literal["raw", "excess_over_baseline"] | None = None
    # Vocabulary that marks a retrieved document as being *about* this driver. Stage 5's
    # contradiction check is a substring test of these against the document text, so the
    # whole matching vocabulary lives in the contract and none of it in Python.
    evidence_terms: list[str] = Field(default_factory=list)
    note: str | None = None

    @property
    def is_structural(self) -> bool:
        """True when this driver explains *where* a movement sits, not *why it happened*.

        PVM decomposition and dimensional drill-down are arithmetic attributions: they
        partition a movement across price/volume or across dimension cells. They are the
        quantitative backbone of Stage 3 and they are also unwritable-about — no memo says
        "regional mix shift". Regression and retrieval-only drivers are exogenous business
        causes (a campaign, a festival, a delivery problem), and those are what documents
        describe. Stage 4 uses this to decide which driver labels belong in a retrieval
        query; Stage 3 ignores it, because for attribution the distinction is irrelevant.
        """
        return self.method in ("pvm_decomposition", "dimensional_drilldown")

    @model_validator(mode="after")
    def _evidence_only_is_retrieval_only(self) -> Driver:
        # The integrity guard: a driver we cannot measure must not be routed through a
        # method that produces a numeric contribution.
        if self.evidence_only and self.method != "retrieval_only":
            raise ValueError(
                f"evidence_only driver must use method 'retrieval_only', got {self.method!r}"
            )
        return self

    @model_validator(mode="after")
    def _baseline_requires_a_transform(self) -> Driver:
        if (self.baseline_spend is None) != (self.regression_transform is None):
            raise ValueError(
                "baseline_spend and regression_transform must be declared together — a "
                "baseline with no transform would silently be ignored by Stage 3"
            )
        return self

    @model_validator(mode="after")
    def _measurable_drivers_can_be_contradicted(self) -> Driver:
        # A measurable driver with no evidence_terms is invisible to Stage 5's contradiction
        # check: a document could claim a campaign while the regression says spend was flat
        # and nothing would flag it. An evidence_only driver has no measurement to contradict.
        if not self.evidence_only and not self.evidence_terms:
            raise ValueError(
                "a measurable driver must declare evidence_terms, or Stage 5 can never "
                "detect a document that contradicts its measurement"
            )
        if any(not term.strip() for term in self.evidence_terms):
            raise ValueError("evidence_terms must not contain blank terms")
        return self


# ---------------------------------------------------------------------------- personas


class NarrativeStyle(Base):
    max_words: int = Field(gt=0)
    horizon: str
    focus: str


class Persona(Base):
    label: str
    region_scope: Literal["own_region_and_segment", "own_region", "all_regions"]
    requires_region: bool
    requires_segment: bool
    visible_kpis: list[str]
    hidden_kpis: list[str] = Field(default_factory=list)
    hidden_columns: list[str] = Field(default_factory=list)
    document_scope: Literal["own_region", "all_regions"]
    cross_region_comparison: bool
    narrative_style: NarrativeStyle
    default_owner: str
    scope_note: str | None = None

    @model_validator(mode="after")
    def _visible_and_hidden_are_disjoint(self) -> Persona:
        overlap = set(self.visible_kpis) & set(self.hidden_kpis)
        if overlap:
            raise ValueError(f"KPIs both visible and hidden: {sorted(overlap)}")
        return self


class ColumnDerivation(Base):
    """One measured identity: `target` is reconstructible from `inputs`.

    Stage 7 uses this in one direction only — to widen a deny-set. It never computes the
    identity, so `basis` is documentation for a reviewer rather than a dispatch key, and
    `verified` records how the identity was checked against the real marts.

    `min_exact_fraction` exists because a reconstruction does not have to be exact to be a
    breach. Recovering a hidden figure on 99% of rows is a leak; forcing every declared path
    to claim exactness would have meant dropping the partial ones, which is the opposite of
    safe. `scripts/audit_access.py` holds each identity to the fraction it claims.

    `cut` names the minimal set of inputs to remove. Breaking a reconstruction only requires
    removing one input, and which one is a judgement about collateral damage — cutting
    `marketing_cells_total` would break Stage 5's completeness measurement, cutting
    `campaign_spend_excess` breaks nothing else. That judgement belongs in the contract where
    it can be reviewed. When `cut` is omitted, every input the persona is not independently
    entitled to is removed, which is the conservative default.
    """

    target: str
    inputs: list[str] = Field(min_length=1)
    basis: Literal["difference", "ratio", "sum", "baseline_offset_sum"]
    verified: str
    min_exact_fraction: float = Field(default=1.0, gt=0, le=1)
    cut: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _target_is_not_its_own_input(self) -> ColumnDerivation:
        if self.target in self.inputs:
            raise ValueError(f"derivation of {self.target!r} lists itself as an input")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError(f"derivation of {self.target!r} repeats an input")
        stray = set(self.cut) - set(self.inputs)
        if stray:
            raise ValueError(
                f"derivation of {self.target!r} declares cut columns that are not inputs: "
                f"{sorted(stray)}"
            )
        return self


class AccessPolicy(Base):
    """How Stage 7 enforces the persona rules against a dataframe."""

    derivation_closure: bool
    unresolvable: Literal["error"]
    row_filter_basis: Literal["dimension_equality"]
    missing_dimension: Literal["error"]
    column_derivations: list[ColumnDerivation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_duplicate_paths_and_no_cycles(self) -> AccessPolicy:
        # More than one identity per target is expected, not an error: a real mart offers
        # several routes to the same figure and every one of them has to be shut. The closure
        # is a fixed point over all of them, so it does not depend on their order. What is an
        # error is the same route declared twice, which just doubles a reason string.
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for derivation in self.column_derivations:
            key = (derivation.target, tuple(sorted(derivation.inputs)))
            if key in seen:
                raise ValueError(
                    f"column_derivations declares the same route to {derivation.target!r} "
                    f"twice ({', '.join(sorted(derivation.inputs))})"
                )
            seen.add(key)
        # The closure walks target -> inputs to a fixed point, so a cycle would be an
        # infinite regress in the contract rather than a bug in the walk.
        edges: dict[str, set[str]] = {}
        for derivation in self.column_derivations:
            edges.setdefault(derivation.target, set()).update(derivation.inputs)
        for start in edges:
            seen_nodes, stack = set(), [start]
            while stack:
                for nxt in edges.get(stack.pop(), ()):
                    if nxt == start:
                        raise ValueError(
                            f"column_derivations has a cycle through {start!r}"
                        )
                    if nxt not in seen_nodes:
                        seen_nodes.add(nxt)
                        stack.append(nxt)
        if self.column_derivations and not self.derivation_closure:
            raise ValueError(
                "column_derivations are declared but derivation_closure is false, so every "
                "listed reconstruction path would be left open"
            )
        return self

    def derivations_for(self, target: str) -> list[ColumnDerivation]:
        """Every declared route to `target`. All of them must be broken to close it."""
        return [d for d in self.column_derivations if d.target == target]


# ------------------------------------------------------- materiality / confidence etc.


class Bands(Base):
    high: float = Field(gt=0, le=1)
    medium: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> Bands:
        if self.medium >= self.high:
            raise ValueError(f"medium band ({self.medium}) must be below high ({self.high})")
        return self


class MaterialityWeights(Base):
    statistical: float = Field(ge=0, le=1)
    business: float = Field(ge=0, le=1)


class MaterialityConfig(Base):
    weights: MaterialityWeights
    z_normalizer: float = Field(gt=0)
    bands: Bands
    min_materiality_to_report: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> MaterialityConfig:
        total = self.weights.statistical + self.weights.business
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"materiality weights sum to {total}, expected 1.0")
        return self


class ConfidenceWeights(Base):
    statistical_significance: float = Field(ge=0, le=1)
    data_completeness: float = Field(ge=0, le=1)
    driver_agreement: float = Field(ge=0, le=1)
    retrieval_relevance: float = Field(ge=0, le=1)

    def total(self) -> float:
        return (
            self.statistical_significance
            + self.data_completeness
            + self.driver_agreement
            + self.retrieval_relevance
        )


class ConfidenceThresholds(Base):
    high: float = Field(gt=0, le=1)
    low: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> ConfidenceThresholds:
        if self.low >= self.high:
            raise ValueError(f"low threshold ({self.low}) must be below high ({self.high})")
        return self


class CapPolicy(Base):
    action: Literal["cap_confidence"]
    cap_at: float = Field(ge=0, le=1)
    widen_uncertainty: bool = False


class ContradictionPolicy(CapPolicy):
    """How Stage 5 decides that retrieved text and computed analytics disagree.

    Kept separate from the plain `CapPolicy` so the sparse-history block cannot silently
    accept a matching rule that only means something for contradictions.
    """

    match_basis: Literal["driver_evidence_terms"]
    require_citable: bool = True
    require_substantive: bool = True
    # A quantified driver at or below this |contribution| counts as "analytics says flat":
    # a share of the prior window for a level KPI, percentage points for a rate.
    flat_contribution_pct: float = Field(ge=0)


class CompletenessTerm(Base):
    """One source's contribution to `data_completeness`, over the analysis window.

    `basis` names which of the four measurements applies, in the same way
    `KpiMateriality.impact_basis` names how a rate becomes a business impact: the contract
    chooses the form, the code implements the named forms and nothing else.
    """

    name: str
    source: str
    basis: Literal["cell_day_coverage", "defect_share", "reported_cell_ratio", "date_coverage"]
    weight: float = Field(ge=0, le=1)
    volume_column: str | None = None
    cells_total_column: str | None = None
    defect_columns: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _basis_has_the_columns_it_needs(self) -> CompletenessTerm:
        needed = {
            "cell_day_coverage": (),
            "defect_share": ("volume_column", "defect_columns"),
            "reported_cell_ratio": ("cells_total_column", "defect_columns"),
            "date_coverage": ("required_columns",),
        }[self.basis]
        missing = [field for field in needed if not getattr(self, field)]
        if missing:
            raise ValueError(
                f"completeness term {self.name!r} with basis {self.basis!r} requires "
                f"{missing}"
            )
        # An unused column list is a sign the basis was changed and the columns were not.
        unused = [
            field
            for field in ("volume_column", "cells_total_column", "defect_columns",
                          "required_columns")
            if getattr(self, field) and field not in needed
        ]
        if unused:
            raise ValueError(
                f"completeness term {self.name!r} with basis {self.basis!r} declares "
                f"{unused}, which that basis never reads"
            )
        return self


class CompletenessConfig(Base):
    mart: str
    window: Literal["current", "prior"]
    terms: list[CompletenessTerm] = Field(min_length=1)

    @model_validator(mode="after")
    def _weights_sum_to_one_and_names_are_unique(self) -> CompletenessConfig:
        total = sum(term.weight for term in self.terms)
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"completeness term weights sum to {total}, expected 1.0")
        names = [term.name for term in self.terms]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate completeness term name(s) in {names}")
        return self


class ConfidenceConfig(Base):
    weights: ConfidenceWeights
    z_normalizer: float = Field(gt=0)
    thresholds: ConfidenceThresholds
    weak_component_threshold: float = Field(gt=0, le=1)
    completeness: CompletenessConfig
    contradiction_policy: ContradictionPolicy
    sparse_history_policy: CapPolicy
    abstention_template: str

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> ConfidenceConfig:
        total = self.weights.total()
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"confidence weights sum to {total}, expected 1.0")
        return self

    @model_validator(mode="after")
    def _weak_threshold_below_the_confident_ceiling(self) -> ConfidenceConfig:
        # A threshold at or above the HIGH boundary would name every component of a
        # confident insight as weak, which makes the caveat list meaningless.
        if self.weak_component_threshold >= self.thresholds.high:
            raise ValueError(
                f"weak_component_threshold ({self.weak_component_threshold}) must be below "
                f"thresholds.high ({self.thresholds.high}) or every component reads as weak"
            )
        return self

    @model_validator(mode="after")
    def _caps_land_in_medium_band(self) -> ConfidenceConfig:
        # A cap is meant to force the medium band, so it must sit strictly between the
        # abstention floor and the confident ceiling — otherwise capping either triggers
        # abstention or does nothing at all.
        for label, policy in (
            ("contradiction_policy", self.contradiction_policy),
            ("sparse_history_policy", self.sparse_history_policy),
        ):
            if not self.thresholds.low <= policy.cap_at < self.thresholds.high:
                raise ValueError(
                    f"{label}.cap_at ({policy.cap_at}) must be in "
                    f"[{self.thresholds.low}, {self.thresholds.high}) to land in the medium band"
                )
        return self

    @model_validator(mode="after")
    def _abstention_template_has_placeholder(self) -> ConfidenceConfig:
        if "{weak_components}" not in self.abstention_template:
            raise ValueError("abstention_template must contain the {weak_components} placeholder")
        return self


class RetrievalConfig(Base):
    collection: str
    corrections_collection: str
    embedding_model: str
    persist_directory: str
    top_k: int = Field(gt=0)
    date_window_days: int = Field(gt=0)
    min_similarity_to_cite: float = Field(ge=0, le=1)
    low_signal_event_prefix: str
    low_signal_similarity_penalty: float = Field(ge=0, le=1)
    region_dimension: str = "region"
    max_chunk_chars: int = Field(default=900, gt=0)
    chunk_overlap_chars: int = Field(default=120, ge=0)
    collapse_duplicate_texts: bool = True
    corpus_note: str | None = None

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> RetrievalConfig:
        # Equal or larger overlap makes the splitter loop forever rather than advance.
        if self.chunk_overlap_chars >= self.max_chunk_chars:
            raise ValueError(
                f"retrieval.chunk_overlap_chars ({self.chunk_overlap_chars}) must be smaller "
                f"than max_chunk_chars ({self.max_chunk_chars})"
            )
        return self


class Pricing(Base):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0)
    verified_on: str


class AltPricing(Base):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class LlmConfig(Base):
    provider: str
    model: str
    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=1)
    structured_output: str
    max_calls_per_insight: int = Field(ge=1)
    pricing: Pricing
    alternatives: dict[str, AltPricing] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _model_id_has_no_date_suffix(self) -> LlmConfig:
        # Current Anthropic model IDs are unsuffixed; a trailing -YYYYMMDD is rejected by
        # the API. ARCHITECTURE_SPEC.md section 8 still shows the old suffixed form.
        tail = self.model.rsplit("-", 1)[-1]
        if len(tail) == 8 and tail.isdigit():
            raise ValueError(
                f"model {self.model!r} carries a date suffix; current API expects the "
                f"unsuffixed id (e.g. 'claude-haiku-4-5')"
            )
        return self

    @model_validator(mode="after")
    def _one_call_per_insight(self) -> LlmConfig:
        # CLAUDE.md section 2: exactly one LLM call per insight. Enforced in the contract
        # so a later refactor cannot quietly turn this into an agent loop.
        if self.max_calls_per_insight != 1:
            raise ValueError(
                "max_calls_per_insight must be 1 — the architecture allows exactly one "
                "narrative LLM call per insight"
            )
        return self


class LatencyBudget(Base):
    total: int = Field(gt=0)
    narrative: int = Field(gt=0)


class TelemetryConfig(Base):
    log_path: str
    stages: list[str] = Field(min_length=1)
    latency_budget_ms: LatencyBudget


class FeedbackConfig(Base):
    db_path: str
    prior_weights_path: str
    decay_per_incorrect: float = Field(gt=0, lt=1)
    min_prior_weight: float = Field(gt=0, le=1)


# ------------------------------------------------------------------------ the contract


class KpiContract(Base):
    version: str
    metadata: Metadata
    sources: dict[str, Source]
    dimensions: dict[str, Dimension]
    analysis: AnalysisConfig
    kpis: dict[str, Kpi]
    drivers: dict[str, Driver]
    personas: dict[str, Persona]
    financial_columns: list[str]
    access_policy: AccessPolicy
    materiality: MaterialityConfig
    confidence: ConfidenceConfig
    retrieval: RetrievalConfig
    llm: LlmConfig
    telemetry: TelemetryConfig
    feedback: FeedbackConfig

    # ------------------------------------------------------------- cross-reference checks

    @model_validator(mode="after")
    def _kpi_count_in_required_range(self) -> KpiContract:
        # Requirement 1 of the brief: three to five connected KPIs.
        if not 3 <= len(self.kpis) <= 5:
            raise ValueError(f"contract declares {len(self.kpis)} KPIs; the brief requires 3-5")
        return self

    @model_validator(mode="after")
    def _kpi_references_resolve(self) -> KpiContract:
        problems: list[str] = []
        for kpi_id, kpi in self.kpis.items():
            for driver in kpi.known_drivers:
                if driver not in self.drivers:
                    problems.append(f"kpis.{kpi_id}.known_drivers: unknown driver {driver!r}")
            for dim in kpi.dimensions:
                if dim not in self.dimensions:
                    problems.append(f"kpis.{kpi_id}.dimensions: unknown dimension {dim!r}")
            for table in kpi.source_tables:
                if table not in self.sources:
                    problems.append(f"kpis.{kpi_id}.source_tables: unknown source {table!r}")
            for grain in kpi.monitor_grains:
                for dim in grain:
                    if dim not in self.dimensions:
                        problems.append(
                            f"kpis.{kpi_id}.monitor_grains: unknown dimension {dim!r}"
                        )
            for persona_id in kpi.access_control:
                if persona_id not in self.personas:
                    problems.append(
                        f"kpis.{kpi_id}.access_control: unknown persona {persona_id!r}"
                    )
            for persona_id in self.personas:
                if persona_id not in kpi.access_control:
                    problems.append(
                        f"kpis.{kpi_id}.access_control: missing rule for persona {persona_id!r}"
                    )
            for parent in kpi.derived_from or []:
                if parent not in self.kpis:
                    problems.append(f"kpis.{kpi_id}.derived_from: unknown KPI {parent!r}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @model_validator(mode="after")
    def _persona_references_resolve(self) -> KpiContract:
        problems: list[str] = []
        for persona_id, persona in self.personas.items():
            for kpi_id in [*persona.visible_kpis, *persona.hidden_kpis]:
                if kpi_id not in self.kpis:
                    problems.append(f"personas.{persona_id}: unknown KPI {kpi_id!r}")
            covered = set(persona.visible_kpis) | set(persona.hidden_kpis)
            missing = set(self.kpis) - covered
            if missing:
                problems.append(
                    f"personas.{persona_id}: KPIs neither visible nor hidden: {sorted(missing)}"
                )
            # A persona's KPI visibility must match the per-KPI access_control block, or
            # Stage 7 has two sources of truth that can drift apart.
            for kpi_id, kpi in self.kpis.items():
                rule = kpi.access_control.get(persona_id)
                if rule is None:
                    continue
                if rule.visible != (kpi_id in persona.visible_kpis):
                    problems.append(
                        f"visibility conflict: kpis.{kpi_id}.access_control.{persona_id}."
                        f"visible={rule.visible} but personas.{persona_id} lists it as "
                        f"{'visible' if kpi_id in persona.visible_kpis else 'hidden'}"
                    )
                if rule.region_scope != persona.region_scope:
                    problems.append(
                        f"region_scope conflict on kpis.{kpi_id} for persona {persona_id!r}: "
                        f"{rule.region_scope!r} vs {persona.region_scope!r}"
                    )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @model_validator(mode="after")
    def _driver_sources_resolve(self) -> KpiContract:
        problems = [
            f"drivers.{driver_id}.measurable_from: unknown source {src!r}"
            for driver_id, driver in self.drivers.items()
            for src in driver.measurable_from
            if src not in self.sources
        ]
        # Every catalogued driver should be reachable from at least one KPI, else it is
        # dead configuration.
        referenced = {d for kpi in self.kpis.values() for d in kpi.known_drivers}
        orphans = set(self.drivers) - referenced
        if orphans:
            problems.append(f"drivers not referenced by any KPI: {sorted(orphans)}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @model_validator(mode="after")
    def _analysis_and_financials_resolve(self) -> KpiContract:
        problems: list[str] = []
        for dim in self.analysis.drilldown_order:
            if dim not in self.dimensions:
                problems.append(f"analysis.drilldown_order: unknown dimension {dim!r}")
        for grain in self.analysis.monitor_grains:
            for dim in grain:
                if dim not in self.dimensions:
                    problems.append(f"analysis.monitor_grains: unknown dimension {dim!r}")
        # Stage 3's drill-down maps a dimension hit onto a registry driver. Both sides must
        # resolve, or the driver record would name a driver that has no owner or lever.
        for dim, driver_id in self.analysis.drilldown_driver_map.items():
            if dim not in self.dimensions:
                problems.append(f"analysis.drilldown_driver_map: unknown dimension {dim!r}")
            if driver_id not in self.drivers:
                problems.append(
                    f"analysis.drilldown_driver_map[{dim!r}]: unknown driver {driver_id!r}"
                )
            elif self.drivers[driver_id].evidence_only:
                problems.append(
                    f"analysis.drilldown_driver_map[{dim!r}]: {driver_id!r} is evidence_only "
                    f"and must never carry a numeric contribution"
                )
        for dim in self.analysis.drilldown_order:
            if dim not in self.analysis.drilldown_driver_map:
                problems.append(
                    f"analysis.drilldown_driver_map has no entry for drilldown_order "
                    f"dimension {dim!r}"
                )
        # Every financial column must actually be hidden from the non-executive personas,
        # or the classification is decorative.
        for persona_id, persona in self.personas.items():
            if persona.region_scope == "all_regions":
                continue
            for col in self.financial_columns:
                if col not in persona.hidden_columns:
                    problems.append(
                        f"personas.{persona_id}.hidden_columns is missing financial "
                        f"column {col!r}"
                    )
        # A derivation whose target is neither a KPI nor a column any persona hides can
        # never widen a deny-set, so it is dead weight in a security block.
        hidden_anywhere = {
            col for persona in self.personas.values() for col in persona.hidden_columns
        } | {kpi for persona in self.personas.values() for kpi in persona.hidden_kpis}
        for derivation in self.access_policy.column_derivations:
            reachable = derivation.target in hidden_anywhere or any(
                other.target in hidden_anywhere and derivation.target in other.inputs
                for other in self.access_policy.column_derivations
            )
            if not reachable:
                problems.append(
                    f"access_policy.column_derivations: {derivation.target!r} is never "
                    f"denied to any persona, directly or through another derivation, so "
                    f"this identity can never close a leak"
                )
        # Stage 4 filters documents on this dimension to honour personas.*.document_scope.
        # If it does not resolve, a region-scoped persona would silently retrieve everything.
        if self.retrieval.region_dimension not in self.dimensions:
            problems.append(
                f"retrieval.region_dimension: unknown dimension "
                f"{self.retrieval.region_dimension!r}"
            )
        if self.retrieval.collection not in self.sources:
            problems.append(
                f"retrieval.collection: {self.retrieval.collection!r} is not a declared source"
            )
        # Stage 5's data_completeness claims to measure named sources. If one does not
        # resolve, the term still produces a number and nobody can say what it measured.
        for term in self.confidence.completeness.terms:
            if term.source not in self.sources:
                problems.append(
                    f"confidence.completeness.terms[{term.name!r}].source: unknown source "
                    f"{term.source!r}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    # --------------------------------------------------------------------- accessors

    def kpi(self, kpi_id: str) -> Kpi:
        try:
            return self.kpis[kpi_id]
        except KeyError:
            raise KeyError(f"unknown KPI {kpi_id!r}; known: {sorted(self.kpis)}") from None

    def persona(self, persona_id: str) -> Persona:
        try:
            return self.personas[persona_id]
        except KeyError:
            raise KeyError(
                f"unknown persona {persona_id!r}; known: {sorted(self.personas)}"
            ) from None

    def driver(self, driver_id: str) -> Driver:
        try:
            return self.drivers[driver_id]
        except KeyError:
            raise KeyError(
                f"unknown driver {driver_id!r}; known: {sorted(self.drivers)}"
            ) from None

    def source(self, source_id: str) -> Source:
        try:
            return self.sources[source_id]
        except KeyError:
            raise KeyError(
                f"unknown source {source_id!r}; known: {sorted(self.sources)}"
            ) from None

    def visible_kpis_for(self, persona_id: str) -> list[str]:
        return list(self.persona(persona_id).visible_kpis)

    def canonical_values(self, dimension: str) -> list[str]:
        try:
            return list(self.dimensions[dimension].canonical_values)
        except KeyError:
            raise KeyError(
                f"unknown dimension {dimension!r}; known: {sorted(self.dimensions)}"
            ) from None


# ------------------------------------------------------------------------------ loading


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"contract not found at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return data


@lru_cache(maxsize=1)
def load_contract(path: Path | str = CONTRACT_PATH) -> KpiContract:
    """Load, validate and cache the semantic contract."""
    return KpiContract.model_validate(_read_yaml(Path(path)))


def validate_against_filesystem(contract: KpiContract) -> list[str]:
    """Confirm every file the contract claims as a source actually exists on disk."""
    problems = []
    for source_id, source in contract.sources.items():
        if not (REPO_ROOT / source.file).exists():
            problems.append(f"sources.{source_id}.file missing on disk: {source.file}")
    declared_files = {Path(s.file).name for s in contract.sources.values()}
    for kpi_id, kpi in contract.kpis.items():
        for filename in kpi.lineage:
            if filename not in declared_files:
                problems.append(
                    f"kpis.{kpi_id}.lineage references {filename!r}, "
                    f"which is not a declared source file"
                )
    return problems


# --------------------------------------------------------------------------------- cli


def main() -> int:
    print(f"Validating {CONTRACT_PATH.relative_to(REPO_ROOT)} ...\n")
    try:
        contract = load_contract()
    except Exception as exc:  # noqa: BLE001 — the CLI's job is to report any failure
        print(f"FAIL  contract did not validate:\n\n{exc}")
        return 1

    fs_problems = validate_against_filesystem(contract)

    print(f"PASS  pydantic validation (KpiContract v{contract.version})")
    print(f"      sources    : {len(contract.sources)}  ({', '.join(sorted(contract.sources))})")
    print(f"      dimensions : {len(contract.dimensions)}  ({', '.join(sorted(contract.dimensions))})")
    print(f"      KPIs       : {len(contract.kpis)}  ({', '.join(sorted(contract.kpis))})")
    print(f"      drivers    : {len(contract.drivers)}")
    print(f"      personas   : {len(contract.personas)}  ({', '.join(sorted(contract.personas))})")
    print(f"      LLM        : {contract.llm.model} @ ${contract.llm.pricing.input_per_mtok}"
          f"/${contract.llm.pricing.output_per_mtok} per MTok, "
          f"max {contract.llm.max_calls_per_insight} call/insight")

    print("\n      cross-reference checks: all KPI drivers/dimensions/sources/personas resolve")
    print(f"      confidence weights sum : {contract.confidence.weights.total():.2f}")
    print(f"      materiality weights sum: "
          f"{contract.materiality.weights.statistical + contract.materiality.weights.business:.2f}")

    evidence_only = [d for d, drv in contract.drivers.items() if drv.evidence_only]
    print(f"      evidence-only drivers  : {evidence_only or 'none'} "
          f"(may never receive a numeric contribution)")

    if fs_problems:
        print("\nFAIL  filesystem checks:")
        for problem in fs_problems:
            print(f"      - {problem}")
        return 1
    print(f"PASS  filesystem checks — all {len(contract.sources)} source files present in data/raw/")

    print("\nContract is valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
