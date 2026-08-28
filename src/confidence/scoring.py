"""Stage 5 — confidence scoring: how much of this insight is actually evidenced?

`ARCHITECTURE_SPEC.md` §7 fixes the formula:

    confidence = 0.30 * statistical_significance
               + 0.25 * data_completeness
               + 0.25 * driver_agreement
               + 0.20 * retrieval_relevance

Every weight, normalizer, threshold and policy in this module is read from
`contracts/kpi_contracts.yaml`. Not one of them is written here, so re-tuning how cautious
the system is means editing YAML, and a judge can read the tuning without reading Python.

**Nothing here re-derives a number another stage already computed.** That is the whole point
of putting confidence last. `statistical_significance` normalises Stage 2's `z_score`,
`driver_agreement` is Stage 3's own agreement fraction, `retrieval_relevance` is Stage 4's
`retrieval_relevance` — the value the retriever already discounted for boilerplate. Only
`data_completeness` is measured here, because it is the one term no earlier stage produces:
Stage 2 snapshots the completeness columns for the single `as_of` date, and §7 asks for the
fraction across the whole analysis *window*.

**An unmeasurable component scores zero and says so.** When the baseline is too short for a
z-score there is no significance to claim, so the term contributes nothing — but it is
marked `available=False` and named, so "we could not measure this" never reads as "we
measured this and it was fine". That distinction is what makes the abstention path honest,
and it is why a sparse-history cell drifts toward abstention on its own arithmetic rather
than needing a special case.

**Two policies can only ever lower the score.** A contradiction between retrieved text and
computed analytics, and a cell with too little history, each cap the result in the medium
band per the contract. A cap is applied with `min`, so it can never rescue a low score into
a confident one; a movement that scores 0.31 with a contradiction still abstains.

**The contradiction check is a candidate detector, deliberately.** It knows from
`drivers.<id>.evidence_terms` that a document is *about* a driver, and from Stage 3 that the
driver was measured flat. It does not and cannot know whether the document asserts a change
— that would need language understanding, and §7's rule is that neither source silently
wins. So it flags and caps, and the narrative layer is required to name the conflict.

Run:  py -3 -m src.confidence.scoring 2025-10-20 gov
      py -3 -m src.confidence.scoring 2026-09-10 gov --region South --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from src.analytics.anomaly import Movement
from src.analytics.drivers import DriverRecord
from src.analytics.materiality import find_movement
from src.analytics.windows import RATIO_KPIS, WindowPair, window_pair
from src.contracts import CompletenessTerm, KpiContract, load_contract
from src.ingestion.build_gold import read_gold

# The four §7 components, in the order they appear in the specification's formula.
COMPONENT_ORDER = (
    "statistical_significance",
    "data_completeness",
    "driver_agreement",
    "retrieval_relevance",
)

Band = str  # "HIGH" | "MEDIUM" | "LOW" — same vocabulary as materiality bands


# ---------------------------------------------------------------------------------------
# Component records
# ---------------------------------------------------------------------------------------


@dataclass
class Component:
    """One term of the confidence formula, with the inputs that produced it."""

    name: str
    value: float
    weight: float
    available: bool
    basis: str
    source_stage: str
    detail: dict = field(default_factory=dict)

    @property
    def weighted(self) -> float:
        return self.weight * self.value

    @property
    def headroom(self) -> float:
        """Confidence this component gave up — what a caveat is really about."""
        return self.weight * (1.0 - self.value)

    def as_dict(self) -> dict:
        return {
            "component": self.name,
            "value": round(self.value, 6),
            "weight": self.weight,
            "weighted": round(self.weighted, 6),
            "available": self.available,
            "basis": self.basis,
            "source_stage": self.source_stage,
            "detail": dict(self.detail),
        }


@dataclass
class Contradiction:
    """A retrieved document about a driver the analytics measured as flat."""

    driver: str
    driver_label: str
    document_id: str
    document_date: str
    event_type: str
    similarity: float
    matched_terms: list[str]
    measurement: str
    kind: str

    def as_dict(self) -> dict:
        return {
            "driver": self.driver,
            "driver_label": self.driver_label,
            "document_id": self.document_id,
            "document_date": self.document_date,
            "event_type": self.event_type,
            "similarity": round(self.similarity, 4),
            "matched_terms": list(self.matched_terms),
            "measurement": self.measurement,
            "kind": self.kind,
        }

    def describe(self) -> str:
        return (
            f"{self.document_id} ({self.event_type}, {self.document_date}) reads as evidence "
            f"about {self.driver_label} (matched {', '.join(self.matched_terms)}), but the "
            f"analytics {self.measurement}"
        )


@dataclass
class HistoryCheck:
    """How much history the cell has, and whether that makes it a sparse-history case."""

    observed_days: int
    required_days: int
    sparse: bool
    reason: str

    def as_dict(self) -> dict:
        return {
            "observed_days": self.observed_days,
            "required_days": self.required_days,
            "sparse": self.sparse,
            "reason": self.reason,
        }


@dataclass
class ConfidenceAssessment:
    """The Stage 5 output. `abstain.decide` turns this into a behaviour."""

    kpi: str
    dimensions: dict[str, str]
    as_of_date: str
    persona: str
    components: list[Component] = field(default_factory=list)
    raw_score: float = 0.0
    score: float = 0.0
    band: Band = "LOW"
    caps_applied: list[dict] = field(default_factory=list)
    contradictions: list[Contradiction] = field(default_factory=list)
    history: HistoryCheck | None = None
    flags: list[str] = field(default_factory=list)
    window: dict = field(default_factory=dict)

    def component(self, name: str) -> Component:
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(f"no component {name!r}; have {[c.name for c in self.components]}")

    @property
    def unavailable(self) -> list[Component]:
        return [c for c in self.components if not c.available]

    def weak(self, contract: KpiContract) -> list[Component]:
        """Components at or below the contract's weakness threshold, worst first.

        An unavailable component is always weak regardless of the threshold — its value is
        zero because nothing was measured, which is the strongest reason to name it.
        """
        floor = contract.confidence.weak_component_threshold
        weak = [c for c in self.components if not c.available or c.value <= floor]
        return sorted(weak, key=lambda c: (c.value, -c.weight))

    @property
    def capped(self) -> bool:
        return bool(self.caps_applied)

    def formula(self) -> str:
        """The formula with this assessment's numbers in it, for a hand-check."""
        terms = " + ".join(
            f"{c.weight:g}x{c.value:.4f}" for c in self.components
        )
        return f"{terms} = {self.raw_score:.4f}"

    def as_dict(self) -> dict:
        return {
            "kpi": self.kpi,
            "dimensions": dict(self.dimensions),
            "as_of_date": self.as_of_date,
            "persona": self.persona,
            "window": dict(self.window),
            "components": [c.as_dict() for c in self.components],
            "raw_score": round(self.raw_score, 6),
            "confidence": round(self.score, 6),
            "confidence_band": self.band,
            "formula": self.formula(),
            "caps_applied": [dict(cap) for cap in self.caps_applied],
            "contradictions": [c.as_dict() for c in self.contradictions],
            "history": None if self.history is None else self.history.as_dict(),
            "unavailable_components": [c.name for c in self.unavailable],
            "flags": list(self.flags),
        }


# ---------------------------------------------------------------------------------------
# Mart access — the cell's own rows, over the window the contract names
# ---------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_mart(name: str) -> pd.DataFrame:
    return read_gold(name)


def cell_rows(
    mart_name: str, grain: str, dimensions: dict[str, str], upto: pd.Timestamp | None = None
) -> pd.DataFrame:
    """The monitor mart restricted to one cell — the same cell Stage 2 measured.

    Filtering on `grain` as well as the dimension values matters: the mart stacks all three
    monitor grains into one table with the omitted dimensions null, so `region == 'North'`
    alone would pull both the region row and every region-channel row underneath it.
    """
    frame = _load_mart(mart_name)
    frame = frame[frame.grain == grain]
    for dimension, level in (dimensions or {}).items():
        if dimension not in frame.columns:
            raise KeyError(f"{dimension!r} is not a dimension of {mart_name}")
        frame = frame[frame[dimension].astype(str) == str(level)]
    if upto is not None:
        frame = frame[frame.date <= upto]
    return frame.sort_values("date")


def _window_slice(rows: pd.DataFrame, pair: WindowPair, which: str) -> pd.DataFrame:
    start, end = (
        (pair.current_start, pair.current_end)
        if which == "current"
        else (pair.prior_start, pair.prior_end)
    )
    return rows[(rows.date >= start) & (rows.date <= end)]


# ---------------------------------------------------------------------------------------
# The four components
# ---------------------------------------------------------------------------------------


def statistical_significance(movement: Movement, contract: KpiContract) -> Component:
    """`min(|z| / z_normalizer, 1.0)` over Stage 2's z-score. Nothing is recomputed here."""
    weight = contract.confidence.weights.statistical_significance
    normalizer = contract.confidence.z_normalizer

    if movement is None or movement.z_score is None:
        status = "stage 2 was not run" if movement is None else movement.status
        reason = ""
        if movement is not None and movement.quality_flags:
            reason = f": {movement.quality_flags[0]}"
        return Component(
            name="statistical_significance",
            value=0.0,
            weight=weight,
            available=False,
            basis=f"{status}{reason}",
            source_stage="stage 2 anomaly detection",
            detail={"status": status, "z_score": None},
        )

    value = min(abs(movement.z_score) / normalizer, 1.0)
    # Stage 2 computed the same quantity for materiality using its own normalizer. When the
    # two normalizers agree the two numbers must agree exactly, or one insight is carrying
    # two different z-scores.
    if (
        movement.stat_component is not None
        and contract.materiality.z_normalizer == normalizer
        and abs(movement.stat_component - value) > 1e-12
    ):
        raise AssertionError(
            f"stage 2 scored significance {movement.stat_component} and stage 5 scored "
            f"{value} from the same z-score {movement.z_score}"
        )
    return Component(
        name="statistical_significance",
        value=value,
        weight=weight,
        available=True,
        basis=(
            f"min(|z {movement.z_score:+.4f}| / {normalizer:g}, 1) on the "
            f"{movement.z_score_basis} basis"
        ),
        source_stage="stage 2 anomaly detection",
        detail={
            "z_score": movement.z_score,
            "z_score_basis": movement.z_score_basis,
            "z_normalizer": normalizer,
            "baseline_observations": movement.baseline_observations,
        },
    )


def _term_value(term: CompletenessTerm, rows: pd.DataFrame, pair: WindowPair) -> tuple[
    float | None, dict
]:
    """One completeness term over the window's rows. `None` means it could not be measured."""
    if term.basis == "cell_day_coverage":
        observed = int(rows.date.nunique())
        expected = int(pair.window_days)
        return min(observed / expected, 1.0), {"observed_days": observed, "expected_days": expected}

    if term.basis == "defect_share":
        volume = float(rows[term.volume_column].sum()) if not rows.empty else 0.0
        cells = volume * len(term.defect_columns)
        defects = float(sum(rows[column].sum() for column in term.defect_columns))
        detail = {
            "rows": volume,
            "required_fields": len(term.defect_columns),
            "cells": cells,
            "defective_cells": defects,
        }
        if cells <= 0:
            return None, detail
        return max(0.0, 1.0 - defects / cells), detail

    if term.basis == "reported_cell_ratio":
        total = float(rows[term.cells_total_column].sum()) if not rows.empty else 0.0
        defects = float(sum(rows[column].sum() for column in term.defect_columns))
        detail = {"cells": total, "defective_cells": defects}
        if total <= 0:
            return None, detail
        return max(0.0, 1.0 - defects / total), detail

    # date_coverage — a date absent from the mart has no calendar attributes either, so the
    # denominator is the window's full length rather than the rows that happen to be present.
    expected = int(pair.window_days) * len(term.required_columns)
    populated = int(sum(rows[column].notna().sum() for column in term.required_columns))
    detail = {
        "required_columns": list(term.required_columns),
        "expected_cells": expected,
        "populated_cells": populated,
    }
    if expected <= 0:
        return None, detail
    return min(populated / expected, 1.0), detail


def data_completeness(
    movement: Movement, pair: WindowPair, contract: KpiContract
) -> Component:
    """The §7 completeness fraction: required cells with no missing flag, over the window.

    One ratio per declared source, combined by the contract's weights. When a term cannot be
    measured its weight is redistributed across the rest and the omission is reported —
    dropping it silently would quietly raise the score of exactly the cells with least data.
    """
    settings = contract.confidence.completeness
    weight = contract.confidence.weights.data_completeness

    if movement is None:
        return Component(
            name="data_completeness",
            value=0.0,
            weight=weight,
            available=False,
            basis="stage 2 was not run, so there is no cell to measure",
            source_stage="stage 5 (gold marts)",
        )

    rows = cell_rows(settings.mart, movement.grain, movement.dimensions)
    window = _window_slice(rows, pair, settings.window)
    missing_columns = [
        column
        for term in settings.terms
        for column in (
            [term.volume_column, term.cells_total_column]
            + list(term.defect_columns)
            + list(term.required_columns)
        )
        if column and column not in rows.columns
    ]
    if missing_columns:
        raise KeyError(
            f"confidence.completeness declares column(s) {sorted(set(missing_columns))} that "
            f"{settings.mart} does not have"
        )

    measured: list[tuple[CompletenessTerm, float, dict]] = []
    unmeasured: list[str] = []
    for term in settings.terms:
        value, detail = _term_value(term, window, pair)
        if value is None:
            unmeasured.append(term.name)
            detail = {**detail, "measured": False}
        measured.append((term, value, detail))

    usable = [(term, value) for term, value, _ in measured if value is not None]
    total_weight = sum(term.weight for term, _ in usable)
    observed = window.date
    detail = {
        "mart": settings.mart,
        "window": settings.window,
        "window_dates": [
            None if observed.empty else observed.min().date().isoformat(),
            None if observed.empty else observed.max().date().isoformat(),
        ],
        "terms": [
            {
                "name": term.name,
                "source": term.source,
                "basis": term.basis,
                "weight": term.weight,
                "value": None if value is None else round(value, 6),
                **detail_i,
            }
            for term, value, detail_i in measured
        ],
        "unmeasured_terms": unmeasured,
    }

    if total_weight <= 0:
        return Component(
            name="data_completeness",
            value=0.0,
            weight=weight,
            available=False,
            basis="no completeness term could be measured for this cell and window",
            source_stage="stage 5 (gold marts)",
            detail=detail,
        )

    value = sum(term.weight * term_value for term, term_value in usable) / total_weight
    basis = " + ".join(
        f"{term.weight:g}x{term_value:.4f}[{term.name}]" for term, term_value in usable
    )
    if unmeasured:
        basis += f" (renormalised over {total_weight:g}; unmeasured: {', '.join(unmeasured)})"
    return Component(
        name="data_completeness",
        value=value,
        weight=weight,
        available=True,
        basis=basis,
        source_stage="stage 5 (gold marts)",
        detail=detail,
    )


def driver_agreement(record: DriverRecord | None, contract: KpiContract) -> Component:
    """Stage 3's own agreement fraction, passed through unchanged."""
    weight = contract.confidence.weights.driver_agreement

    if record is None or record.driver_agreement is None:
        status = "stage 3 was not run" if record is None else record.status
        # Prefer Stage 3's own sentence over its status token when it wrote one.
        if record is not None and record.flags:
            status = f"{record.status}: {record.flags[0]}"
        return Component(
            name="driver_agreement",
            value=0.0,
            weight=weight,
            available=False,
            basis=status,
            source_stage="stage 3 driver analysis",
            detail={"status": None if record is None else record.status},
        )

    value = min(max(record.driver_agreement, 0.0), 1.0)
    methods_run = list(record.methods_run)
    component = Component(
        name="driver_agreement",
        value=value,
        weight=weight,
        available=True,
        basis=(
            f"{len(record.agreeing_methods)} of {len(methods_run)} method(s) that ran "
            f"rank {record.top_drivers[0].driver if record.top_drivers else 'n/a'} first"
        ),
        source_stage="stage 3 driver analysis",
        detail={
            "driver_agreement": record.driver_agreement,
            "methods_declared": list(record.methods_declared),
            "methods_run": methods_run,
            "methods_skipped": dict(record.methods_skipped),
            "agreeing_methods": list(record.agreeing_methods),
            "top_driver": record.top_drivers[0].driver if record.top_drivers else None,
        },
    )
    if len(methods_run) == 1:
        component.detail["single_method"] = True
    return component


def retrieval_relevance(result, contract: KpiContract) -> Component:
    """Stage 4's `retrieval_relevance` — already discounted for boilerplate, not re-scored."""
    weight = contract.confidence.weights.retrieval_relevance

    if result is None:
        return Component(
            name="retrieval_relevance",
            value=0.0,
            weight=weight,
            available=False,
            basis="stage 4 was not run",
            source_stage="stage 4 retrieval",
        )

    value = min(max(float(result.retrieval_relevance), 0.0), 1.0)
    return Component(
        name="retrieval_relevance",
        value=value,
        weight=weight,
        available=True,
        basis=result.relevance_basis or "no basis reported by stage 4",
        source_stage="stage 4 retrieval",
        detail={
            "retrieval_relevance": result.retrieval_relevance,
            "matched_filter": result.matched_filter,
            "documents_returned": len(result.documents),
            "citable_documents": len(result.citable),
            "top_document": None if result.top is None else result.top.document_id,
            "min_similarity_to_cite": contract.retrieval.min_similarity_to_cite,
        },
    )


# ---------------------------------------------------------------------------------------
# The two capping policies
# ---------------------------------------------------------------------------------------


def detect_contradictions(
    record: DriverRecord | None, result, contract: KpiContract
) -> list[Contradiction]:
    """Documents that read as evidence about a driver the analytics measured as flat.

    Three gates, all from the contract: the document must clear `min_similarity_to_cite`
    (below it, Stage 4 already says it must not be quoted, so it cannot contradict anything),
    it must not be low-signal boilerplate (too vague to conflict with a measurement), and the
    driver must have been *measured* — a driver no method reached is a gap in coverage, not a
    disagreement between sources.

    The fourth gate is the arithmetic/exogenous split the driver registry already encodes in
    `Driver.is_structural`. "The regression ran and marketing spend was not significant" is a
    claim that spend did not move, so a memo describing a campaign contradicts it. "The
    drill-down picked segment rather than channel" is not a claim that channel mix was flat —
    the drill-down names at most one dimension by construction — so a structural driver only
    counts as contradicted when it was quantified and came out below the flat floor.
    """
    policy = contract.confidence.contradiction_policy
    if record is None or result is None:
        return []
    if policy.match_basis != "driver_evidence_terms":  # pragma: no cover - Literal-guarded
        raise ValueError(f"unsupported contradiction match_basis {policy.match_basis!r}")

    kpi = contract.kpi(record.kpi)
    quantified = {claim.driver: claim for claim in record.top_drivers}
    unit = "pp" if record.kpi in RATIO_KPIS else "%"
    found: list[Contradiction] = []

    for document in result.documents:
        if policy.require_citable and not document.citable:
            continue
        if policy.require_substantive and document.is_low_signal:
            continue
        text = document.text.lower()
        for driver_id in kpi.known_drivers:
            driver = contract.driver(driver_id)
            if driver.evidence_only:
                # It has no measurement, so there is nothing for a document to contradict.
                continue
            matched = [term for term in driver.evidence_terms if term.lower() in text]
            if not matched:
                continue

            claim = quantified.get(driver_id)
            if claim is not None:
                magnitude = abs(claim.contribution_pct or 0.0)
                if magnitude > policy.flat_contribution_pct:
                    continue  # both sources say this driver moved — no conflict
                measurement = (
                    f"measured it at {claim.contribution_pct:+.2f}{unit}, at or below the "
                    f"{policy.flat_contribution_pct:g}{unit} flat floor"
                )
                kind = "quantified_flat"
            elif not driver.is_structural and driver.method in record.methods_run:
                measurement = (
                    f"ran {driver.method} over this window and it did not name the driver"
                )
                kind = "measured_but_unnamed"
            else:
                continue

            found.append(
                Contradiction(
                    driver=driver_id,
                    driver_label=driver.label,
                    document_id=document.document_id,
                    document_date=document.document_date,
                    event_type=document.event_type,
                    similarity=document.similarity,
                    matched_terms=matched,
                    measurement=measurement,
                    kind=kind,
                )
            )
    return found


def check_history(movement: Movement, contract: KpiContract) -> HistoryCheck:
    """Whether this cell is a sparse-history case, per `analysis.sparse_history_days`.

    Two independent triggers. The cell may be genuinely new — fewer observed days than the
    contract's sparse threshold — or Stage 2 may have found the trailing baseline too short
    to score, which is the same problem seen from the other end.
    """
    required = contract.analysis.sparse_history_days
    settings = contract.confidence.completeness
    as_of = pd.Timestamp(movement.as_of_date)
    rows = cell_rows(settings.mart, movement.grain, movement.dimensions, upto=as_of)
    observed = 0 if rows.empty else int(rows.loc[rows[movement.kpi].notna(), "date"].nunique())

    reasons: list[str] = []
    if observed < required:
        reasons.append(
            f"this cell has {observed} day(s) of history up to {as_of.date()}, below the "
            f"contract's sparse_history_days of {required}"
        )
    if movement.status == "insufficient_history":
        reasons.append(
            f"stage 2 could not score it: {movement.quality_flags[0]}"
            if movement.quality_flags
            else "stage 2 reported insufficient_history"
        )
    return HistoryCheck(
        observed_days=observed,
        required_days=required,
        sparse=bool(reasons),
        reason="; ".join(reasons) or f"{observed} days of history, at or above {required}",
    )


def confidence_band(score: float, contract: KpiContract) -> Band:
    thresholds = contract.confidence.thresholds
    if score >= thresholds.high:
        return "HIGH"
    if score >= thresholds.low:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------


def score(
    movement: Movement | None,
    driver_record: DriverRecord | None = None,
    retrieval=None,
    persona: str = "executive",
    contract: KpiContract | None = None,
    pair: WindowPair | None = None,
) -> ConfidenceAssessment:
    """Combine the four components, apply the contract's caps, and band the result."""
    contract = contract or load_contract()
    if movement is None and driver_record is None:
        raise ValueError("confidence needs at least a stage 2 movement or a stage 3 record")

    kpi_id = movement.kpi if movement is not None else driver_record.kpi
    dimensions = dict(
        movement.dimensions if movement is not None else driver_record.dimensions
    )
    as_of = (
        pd.Timestamp(movement.as_of_date) if movement is not None else driver_record.pair.as_of
    )
    pair = pair or window_pair(as_of, contract=contract)

    assessment = ConfidenceAssessment(
        kpi=kpi_id,
        dimensions=dimensions,
        as_of_date=as_of.date().isoformat(),
        persona=persona,
        window=pair.as_dict(),
        components=[
            statistical_significance(movement, contract),
            data_completeness(movement, pair, contract),
            driver_agreement(driver_record, contract),
            retrieval_relevance(retrieval, contract),
        ],
    )
    assert [c.name for c in assessment.components] == list(COMPONENT_ORDER)

    assessment.raw_score = sum(component.weighted for component in assessment.components)
    assessment.score = assessment.raw_score

    # --- policy caps: min() only, so a cap can never raise a score ---------------------
    assessment.contradictions = detect_contradictions(driver_record, retrieval, contract)
    if assessment.contradictions:
        policy = contract.confidence.contradiction_policy
        before = assessment.score
        assessment.score = min(assessment.score, policy.cap_at)
        assessment.caps_applied.append(
            {
                "policy": "contradiction_policy",
                "action": policy.action,
                "cap_at": policy.cap_at,
                "score_before": round(before, 6),
                "score_after": round(assessment.score, 6),
                "binding": assessment.score < before,
                "reason": "; ".join(c.describe() for c in assessment.contradictions),
            }
        )

    if movement is not None:
        assessment.history = check_history(movement, contract)
        if assessment.history.sparse:
            policy = contract.confidence.sparse_history_policy
            before = assessment.score
            assessment.score = min(assessment.score, policy.cap_at)
            assessment.caps_applied.append(
                {
                    "policy": "sparse_history_policy",
                    "action": policy.action,
                    "cap_at": policy.cap_at,
                    "score_before": round(before, 6),
                    "score_after": round(assessment.score, 6),
                    "binding": assessment.score < before,
                    "widen_uncertainty": policy.widen_uncertainty,
                    "reason": assessment.history.reason,
                }
            )

    assessment.band = confidence_band(assessment.score, contract)

    for component in assessment.unavailable:
        assessment.flags.append(
            f"{component.name} could not be measured and contributes 0 of its "
            f"{component.weight:g} weight: {component.basis}"
        )
    if driver_record is not None and driver_record.reconciliation.get("gap") not in (None, 0.0):
        gap = driver_record.reconciliation["gap"]
        if abs(gap) > 1e-9:
            assessment.flags.append(
                f"stage 2 and stage 3 disagree on the window change by {gap:+.6f} "
                f"({driver_record.reconciliation.get('basis', 'basis not reported')})"
            )
    return assessment


def assess(
    as_of_date,
    kpi_id: str,
    dimensions: dict[str, str] | None = None,
    persona: str = "executive",
    contract: KpiContract | None = None,
    movement: Movement | None = None,
    driver_record: DriverRecord | None = None,
    retrieval=None,
    with_retrieval: bool = True,
) -> ConfidenceAssessment:
    """Stage 2 → 3 → 4 → 5 for one movement, reusing each stage's own producer.

    Every stage's output can be passed in instead of recomputed, which is how
    `src/pipeline.py` will call this: the pipeline already holds them.
    """
    contract = contract or load_contract()
    dimensions = dict(dimensions or {})
    pair = window_pair(as_of_date, contract=contract)

    if movement is None:
        movement = find_movement(as_of_date, kpi_id, dimensions, contract=contract)
    if driver_record is None:
        from src.analytics.drivers import analyse

        driver_record = analyse(
            as_of_date, kpi_id, dimensions, movement=movement, contract=contract
        )
    if retrieval is None and with_retrieval:
        # Imported here rather than at module scope: the retriever pulls in chromadb and a
        # sentence-transformer, and scoring pre-computed inputs must not require either.
        from src.rag.retrieve import retrieve as run_retrieval

        retrieval = run_retrieval(
            as_of_date,
            kpi_id,
            persona=persona,
            dimensions=dimensions,
            driver_record=driver_record,
            contract=contract,
        )

    return score(
        movement,
        driver_record=driver_record,
        retrieval=retrieval,
        persona=persona,
        contract=contract,
        pair=pair,
    )


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def print_assessment(assessment: ConfidenceAssessment, contract: KpiContract) -> None:
    weights = contract.confidence.weights
    thresholds = contract.confidence.thresholds
    cell = ", ".join(f"{k}={v}" for k, v in assessment.dimensions.items()) or "total"

    print(f"\n{assessment.kpi} @ {cell}   as_of {assessment.as_of_date}   "
          f"persona {assessment.persona}")
    print(f"  window {assessment.window['current_window'][0]}.."
          f"{assessment.window['current_window'][1]} vs "
          f"{assessment.window['prior_window'][0]}..{assessment.window['prior_window'][1]}")
    print(f"\n  confidence = {weights.statistical_significance:g}*stat + "
          f"{weights.data_completeness:g}*completeness + "
          f"{weights.driver_agreement:g}*agreement + "
          f"{weights.retrieval_relevance:g}*retrieval        (contract weights)")

    print(f"\n  {'component':26s}{'value':>8s}{'weight':>8s}{'weighted':>10s}  basis")
    for component in assessment.components:
        mark = " " if component.available else "!"
        print(f" {mark}{component.name:26s}{component.value:>8.4f}{component.weight:>8.2f}"
              f"{component.weighted:>10.4f}  {component.basis[:78]}")
    print(f"  {'':26s}{'':>8s}{'':>8s}{assessment.raw_score:>10.4f}  raw weighted sum")

    print(f"\n  hand-check: {assessment.formula()}")
    for cap in assessment.caps_applied:
        verb = "capped" if cap["binding"] else "considered (not binding)"
        print(f"  {cap['policy']}: {verb} at {cap['cap_at']} "
              f"({cap['score_before']:.4f} -> {cap['score_after']:.4f})")
        print(f"    reason: {cap['reason'][:150]}")
    print(f"\n  confidence {assessment.score:.4f}  band {assessment.band}   "
          f"(HIGH >= {thresholds.high}, abstain < {thresholds.low})")

    weak = assessment.weak(contract)
    if weak:
        print(f"  weak components (<= {contract.confidence.weak_component_threshold}): "
              f"{', '.join(f'{c.name} {c.value:.2f}' for c in weak)}")
    if assessment.history is not None:
        print(f"  history: {assessment.history.reason}")
    for flag in assessment.flags:
        print(f"  ! {flag}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5 confidence for one movement")
    parser.add_argument("as_of_date")
    parser.add_argument("kpi")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--persona", default="executive")
    parser.add_argument("--no-retrieval", action="store_true",
                        help="score without stage 4, e.g. before the index is built")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    contract = load_contract()
    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    assessment = assess(
        args.as_of_date,
        args.kpi,
        dimensions,
        persona=args.persona,
        contract=contract,
        with_retrieval=not args.no_retrieval,
    )

    from src.confidence.abstain import decide, print_decision

    decision = decide(assessment, contract)
    if args.json:
        print(json.dumps(
            {"confidence": assessment.as_dict(), "decision": decision.as_dict()},
            indent=2,
            allow_nan=False,
        ))
        return 0

    print_assessment(assessment, contract)
    print_decision(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
