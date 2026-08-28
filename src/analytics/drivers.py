"""Stage 3 — the driver record: three deterministic methods, combined without an LLM.

`ARCHITECTURE_SPEC.md` §5e specifies the output of this stage and §5 specifies that the
methods run "together — never just one". This module runs whichever methods the KPI's own
contract entry declares, puts their claims into one comparable unit, and reports how much
they agree. Nothing here is a judgment call the model gets to make: the ranking is
arithmetic, the agreement is a fraction, and the caveats are attached by rule.

**Everything is converted to a share of the prior-window level.** PVM speaks in currency per
day, the drill-down in whatever unit the KPI has, and the regression in KPI units per driver
unit. None of those are comparable until they are expressed against the same base, so every
claim becomes `contribution_pct` — the driver's effect as a percentage of where the KPI
started. Rates are the one exception and are reported in percentage *points*, because a
"percent change in a percentage" is the kind of number that ends up wrong in a board deck.

**Agreement is measured, not asserted.** `driver_agreement` is the fraction of the methods
that actually ran whose own top-ranked driver equals the overall top driver. Two methods
pointing at order volume from different directions is a much stronger claim than one method
pointing at it alone, and Stage 5 consumes this number directly.

**A driver's prior weight breaks ties.** Each registry driver carries a `prior_weight`, which
Phase 9's feedback loop is designed to move. Ranking on `|contribution_pct| x prior_weight`
means a driver the business has repeatedly rejected sinks without any of the arithmetic being
falsified — the contribution stays exactly what it was measured to be.

**Unquantified drivers stay unquantified.** `competitor_activity` is declared `evidence_only`
in the contract because this dataset contains no competitor data at all. It can appear only
in `unquantified_drivers`, never with a `contribution_pct`, and `_assert_no_numeric_evidence`
enforces that rather than trusting the call sites.

Run:  py -3 -m src.analytics.drivers 2025-10-20 gov
      py -3 -m src.analytics.drivers 2026-09-28 gov --region West --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

from src.analytics import drivers_dimensional, drivers_pvm, drivers_regression
from src.analytics.anomaly import Movement
from src.analytics.materiality import find_movement
from src.analytics.windows import (
    RATIO_KPIS,
    WindowPair,
    load_cell_frame,
    window_pair,
    window_totals,
)
from src.contracts import KpiContract, load_contract

METHOD_LABELS = {
    "dimensional_drilldown": "dimensional drill-down",
    "pvm_decomposition": "PVM decomposition",
    "ols_regression": "regression",
}


@dataclass
class DriverClaim:
    """One method's quantified claim about one driver, in a comparable unit."""

    driver: str
    label: str
    method: str
    contribution: float
    contribution_pct: float | None
    unit: str
    detail: str = ""
    prior_weight: float = 1.0
    rank_score: float = 0.0
    controllable: bool = True
    owner: str = ""
    lever: str = ""
    monitoring_plan: str = ""
    registry_status: str = "listed"
    significant: bool | None = None
    coefficient: float | None = None
    p_value: float | None = None
    note: str = ""
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        record = {
            "driver": self.driver,
            "label": self.label,
            "contribution_pct": self.contribution_pct,
            "contribution": self.contribution,
            "unit": self.unit,
            "method": METHOD_LABELS.get(self.method, self.method),
            "method_id": self.method,
            "detail": self.detail,
            "controllable": self.controllable,
            "owner": self.owner,
            "lever": self.lever,
            "monitoring_plan": self.monitoring_plan,
            "prior_weight": self.prior_weight,
            "rank_score": self.rank_score,
            "registry_status": self.registry_status,
        }
        if self.coefficient is not None:
            record["coefficient"] = self.coefficient
        if self.p_value is not None:
            record["p_value"] = self.p_value
            record["significant"] = self.significant
        if self.note:
            record["note"] = self.note
        if self.flags:
            record["flags"] = list(self.flags)
        return record


@dataclass
class DriverRecord:
    """The Stage 3 output. Consumed by Stage 5 (confidence) and Stage 6 (the one LLM call)."""

    kpi: str
    pair: WindowPair
    dimensions: dict[str, str]
    movement_pct: float | None
    movement_unit: str
    materiality: float | None
    materiality_band: str | None
    base_value: float | None
    total_change: float | None
    methods_declared: list[str] = field(default_factory=list)
    methods_run: list[str] = field(default_factory=list)
    methods_skipped: dict[str, str] = field(default_factory=dict)
    top_drivers: list[DriverClaim] = field(default_factory=list)
    driver_agreement: float | None = None
    agreeing_methods: list[str] = field(default_factory=list)
    unquantified_drivers: list[dict] = field(default_factory=list)
    drivers_not_evaluated: dict[str, str] = field(default_factory=dict)
    reconciliation: dict = field(default_factory=dict)
    methods: dict = field(default_factory=dict)
    status: str = "ok"
    flags: list[str] = field(default_factory=list)

    @property
    def top_driver(self) -> DriverClaim | None:
        return self.top_drivers[0] if self.top_drivers else None

    def as_dict(self, include_method_detail: bool = True) -> dict:
        record = {
            "kpi": self.kpi,
            "window": self.pair.as_dict(),
            "dimensions": dict(self.dimensions),
            "movement_pct": self.movement_pct,
            "movement_unit": self.movement_unit,
            "materiality": self.materiality,
            "materiality_band": self.materiality_band,
            "base_value": self.base_value,
            "total_change": self.total_change,
            "methods_declared": list(self.methods_declared),
            "methods_run": list(self.methods_run),
            "methods_skipped": dict(self.methods_skipped),
            "top_drivers": [claim.as_dict() for claim in self.top_drivers],
            "driver_agreement": self.driver_agreement,
            "agreeing_methods": list(self.agreeing_methods),
            "unquantified_drivers": list(self.unquantified_drivers),
            "drivers_not_evaluated": dict(self.drivers_not_evaluated),
            "reconciliation": dict(self.reconciliation),
            "status": self.status,
            "flags": list(self.flags),
        }
        if include_method_detail:
            record["methods"] = dict(self.methods)
        return record


def _pct(value: float | None, base: float | None, kpi_id: str) -> float | None:
    """A contribution as a share of where the KPI started — points for a rate."""
    if value is None:
        return None
    if kpi_id in RATIO_KPIS:
        return value * 100.0  # percentage points, not a percent of a percent
    if base in (None, 0):
        return None
    return value / base * 100.0


def _unit_for(kpi_id: str, contract: KpiContract) -> str:
    if kpi_id in RATIO_KPIS:
        return "percentage_points"
    return "pct_of_prior_window"


def _claim_from_driver(
    driver_id: str,
    method: str,
    contribution: float,
    base: float | None,
    kpi_id: str,
    contract: KpiContract,
    detail: str = "",
) -> DriverClaim:
    driver = contract.driver(driver_id)
    kpi = contract.kpi(kpi_id)
    claim = DriverClaim(
        driver=driver_id,
        label=driver.label,
        method=method,
        contribution=contribution,
        contribution_pct=_pct(contribution, base, kpi_id),
        unit=_unit_for(kpi_id, contract),
        detail=detail,
        prior_weight=driver.prior_weight,
        controllable=driver.controllable,
        owner=driver.owner,
        lever=driver.controllable_lever,
        monitoring_plan=driver.monitoring_plan,
        registry_status=(
            "listed" if driver_id in kpi.known_drivers else "unlisted_for_kpi"
        ),
    )
    if claim.registry_status == "unlisted_for_kpi":
        claim.flags.append(
            f"{driver_id} is not in this KPI's known_drivers; it comes from the global "
            f"drill-down order, which applies to every KPI"
        )
    return claim


def _assert_no_numeric_evidence(claims: list[DriverClaim], contract: KpiContract) -> None:
    """The contract's hard rule, enforced here rather than assumed at each call site."""
    for claim in claims:
        if contract.driver(claim.driver).evidence_only:
            raise AssertionError(
                f"{claim.driver} is declared evidence_only in the contract and must never "
                f"carry a numeric contribution (got {claim.contribution})"
            )


def analyse(
    as_of_date,
    kpi_id: str,
    dimensions: dict[str, str] | None = None,
    movement: Movement | None = None,
    contract: KpiContract | None = None,
    mix_dimension: str | None = None,
) -> DriverRecord:
    """Run every method the KPI's contract declares and combine their claims."""
    contract = contract or load_contract()
    dimensions = dict(dimensions or {})
    pair = window_pair(as_of_date, contract=contract)
    kpi = contract.kpi(kpi_id)

    if movement is None:
        movement = find_movement(as_of_date, kpi_id, dimensions, contract=contract)

    frame = load_cell_frame(dimensions)
    totals = window_totals(
        kpi_id,
        frame,
        pair,
        stage2_change=None if movement is None else movement.window_absolute_change,
    )

    record = DriverRecord(
        kpi=kpi_id,
        pair=pair,
        dimensions=dimensions,
        movement_pct=None,
        movement_unit="percentage_points" if kpi_id in RATIO_KPIS else "pct",
        materiality=None if movement is None else movement.materiality_score,
        materiality_band=None if movement is None else movement.materiality_band,
        base_value=totals.prior,
        total_change=totals.change,
        methods_declared=list(kpi.methods),
    )
    if movement is not None:
        raw = (
            movement.pct_point_change_window
            if kpi_id in RATIO_KPIS
            else movement.pct_change_window
        )
        record.movement_pct = None if raw is None else raw * 100.0
    record.reconciliation = {
        "stage2_window_change": None if movement is None else movement.window_absolute_change,
        "stage3_window_change": totals.change,
        "gap": totals.reconciliation_gap,
        "basis": totals.reconciliation_basis,
        "flags": list(totals.flags),
    }
    if totals.change is None:
        record.status = "undefined_kpi"
        record.flags.append(
            f"{kpi_id} is undefined in one of the comparison windows, so no driver can be "
            f"attributed"
        )
        return record

    claims: list[DriverClaim] = []
    method_tops: dict[str, str] = {}
    drilldown: drivers_dimensional.DrilldownResult | None = None

    # ---------------------------------------------------------------- 3a drill-down
    if "dimensional_drilldown" in kpi.methods:
        drilldown = drivers_dimensional.drill_down(
            as_of_date, kpi_id, dimensions, contract=contract, frame=frame, pair=pair
        )
        record.methods["dimensional_drilldown"] = drilldown.as_dict()
        if drilldown.chosen is not None:
            split = drilldown.chosen
            driver_id = contract.analysis.drilldown_driver_map[split.dimension]
            contribution = sum(
                level.contribution
                for level in split.levels
                if level.level in split.explaining_levels
            )
            claim = _claim_from_driver(
                driver_id,
                "dimensional_drilldown",
                contribution,
                totals.prior,
                kpi_id,
                contract,
                detail=drilldown.detail(),
            )
            if split.near_uniform:
                claim.flags.append(
                    "the movement is near-uniform across this dimension, so these levels are "
                    "where it is largest rather than where it is concentrated"
                )
            if any(level.low_support for level in split.top_levels(2)):
                claim.flags.append(
                    "at least one explaining level sits below the order-support floor"
                )
            claims.append(claim)
            method_tops["dimensional_drilldown"] = driver_id
            record.methods_run.append("dimensional_drilldown")
        else:
            record.methods_skipped["dimensional_drilldown"] = (
                drilldown.status
                if drilldown.status != "ok"
                else "ran, but no dimension's top 1-2 levels reached the explained threshold"
            )
            if drilldown.status == "ok":
                record.methods_run.append("dimensional_drilldown")
                record.flags.append(
                    "drill-down ran and found the movement broad-based — that is a finding, "
                    "not a failure"
                )

    # --------------------------------------------------------------------- 3b PVM
    if "pvm_decomposition" in kpi.methods:
        chosen_mix = mix_dimension
        if chosen_mix is None:
            drilldown_result = record.methods.get("dimensional_drilldown") or {}
            candidate = drilldown_result.get("verdict")
            if candidate in contract.analysis.drilldown_driver_map and candidate not in dimensions:
                chosen_mix = candidate
        pvm = (
            drivers_pvm.decompose_with_mix(
                as_of_date,
                chosen_mix,
                dimensions,
                contract=contract,
                frame=frame,
                pair=pair,
            )
            if chosen_mix
            else drivers_pvm.decompose(
                as_of_date, dimensions, contract=contract, frame=frame, pair=pair
            )
        )
        record.methods["pvm_decomposition"] = pvm.as_dict()
        if pvm.status == "ok" and pvm.ranked():
            for component in pvm.ranked():
                claims.append(
                    _claim_from_driver(
                        component.driver,
                        "pvm_decomposition",
                        component.value,
                        totals.prior,
                        kpi_id,
                        contract,
                        detail=component.label,
                    )
                )
            method_tops["pvm_decomposition"] = pvm.ranked()[0].driver
            record.methods_run.append("pvm_decomposition")
            if not pvm.reconciles():
                record.flags.append(
                    f"PVM components do not sum to the total change (residual "
                    f"{pvm.residual:+.6f}) — the decomposition is not trustworthy"
                )
        else:
            record.methods_skipped["pvm_decomposition"] = pvm.status

    # -------------------------------------------------------------- 3c regression
    if "ols_regression" in kpi.methods:
        regression = drivers_regression.fit(
            as_of_date, kpi_id, dimensions, contract=contract, pair=pair
        )
        record.methods["ols_regression"] = regression.as_dict()
        record.drivers_not_evaluated.update(regression.not_evaluated)
        quantified = [a for a in regression.ranked() if a.contribution is not None]
        if regression.status == "ok" and quantified:
            for association in quantified:
                claim = _claim_from_driver(
                    association.driver,
                    "ols_regression",
                    association.contribution,
                    totals.prior,
                    kpi_id,
                    contract,
                    detail=association.label,
                )
                claim.coefficient = association.coefficient
                claim.p_value = association.p_value
                claim.significant = association.significant
                claim.note = association.note
                claim.flags.extend(association.flags)
                claims.append(claim)
            method_tops["ols_regression"] = quantified[0].driver
            record.methods_run.append("ols_regression")
        else:
            record.methods_skipped["ols_regression"] = regression.status

    # ------------------------------------------------------- combine, rank, agree
    _assert_no_numeric_evidence(claims, contract)

    # One claim per driver: keep the strongest, and remember which methods found it.
    strongest: dict[str, DriverClaim] = {}
    supporting: dict[str, set[str]] = {}
    for claim in claims:
        supporting.setdefault(claim.driver, set()).add(claim.method)
        held = strongest.get(claim.driver)
        if held is None or abs(claim.contribution) > abs(held.contribution):
            strongest[claim.driver] = claim
    for driver_id, claim in strongest.items():
        methods = supporting[driver_id]
        if len(methods) > 1:
            claim.flags.append(
                "found independently by "
                + ", ".join(sorted(METHOD_LABELS.get(m, m) for m in methods))
            )
        claim.rank_score = abs(claim.contribution_pct or 0.0) * claim.prior_weight

    record.top_drivers = sorted(
        strongest.values(), key=lambda c: c.rank_score, reverse=True
    )

    if record.top_drivers and method_tops:
        overall = record.top_drivers[0].driver
        record.agreeing_methods = sorted(
            method for method, top in method_tops.items() if top == overall
        )
        record.driver_agreement = len(record.agreeing_methods) / len(method_tops)
    elif not record.top_drivers:
        record.status = "no_driver_quantified"
        record.driver_agreement = 0.0
        record.flags.append(
            "every declared method ran but none produced a quantified driver — Stage 5 should "
            "treat this as weak evidence"
        )

    # Evidence-only drivers this KPI declares: named, never numbered.
    for driver_id in kpi.known_drivers:
        driver = contract.driver(driver_id)
        if not driver.evidence_only:
            continue
        record.unquantified_drivers.append(
            {
                "driver": driver_id,
                "label": driver.label,
                "reason": driver.note or "declared evidence_only in the contract",
                "handled_by": "stage 4 retrieval - qualitative evidence only",
            }
        )

    # Any declared driver that no method could reach, with the reason. A drill-down driver
    # was almost always *evaluated* and simply beaten, so quote that outcome rather than
    # implying the method never looked.
    drilldown_by_dimension = (
        {split.dimension: split for split in drilldown.tried} if drilldown else {}
    )
    dimension_of = {
        driver_id: dimension
        for dimension, driver_id in contract.analysis.drilldown_driver_map.items()
    }
    for driver_id in kpi.known_drivers:
        driver = contract.driver(driver_id)
        if driver.evidence_only or driver_id in strongest or driver_id in record.drivers_not_evaluated:
            continue
        if driver.method == "dimensional_drilldown":
            record.drivers_not_evaluated.setdefault(
                driver_id, _drilldown_reason(driver_id, dimension_of, drilldown_by_dimension, dimensions)
            )
        else:
            record.drivers_not_evaluated.setdefault(
                driver_id,
                f"{driver.method} was skipped ({record.methods_skipped[driver.method]})"
                if driver.method in record.methods_skipped
                else f"{driver.method} ran but did not name it",
            )
    return record


def _drilldown_reason(
    driver_id: str,
    dimension_of: dict[str, str],
    tried: dict[str, drivers_dimensional.DimensionSplit],
    fixed_dimensions: dict[str, str],
) -> str:
    """Why a dimensional driver carries no contribution, in the drill-down's own terms."""
    dimension = dimension_of.get(driver_id)
    if dimension is None:
        return (
            "its method is the dimensional drill-down, but no dimension on the drill-down "
            "surface (analysis.drilldown_order) maps to it; quantifying it would mean adding "
            "that split to the kpi_daily grain"
        )
    if dimension in fixed_dimensions:
        return (
            f"{dimension} is held at {fixed_dimensions[dimension]!r} by this movement's own "
            f"cell, so it cannot be a driver of it"
        )
    split = tried.get(dimension)
    if split is None:
        return f"the drill-down stopped before reaching {dimension}"
    if split.offsetting:
        return (
            f"{dimension} levels move in opposing directions (coherence "
            f"{split.coherence:.0%}), so no level share is interpretable"
        )
    share = "n/a" if split.explained_share is None else f"{split.explained_share:.0%}"
    return (
        f"evaluated: the top levels of {dimension} explain {share} of the change, below the "
        f"threshold"
    )


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def _print(record: DriverRecord) -> None:
    cell = ", ".join(f"{k}={v}" for k, v in record.dimensions.items()) or "total"
    unit = "pp" if record.movement_unit == "percentage_points" else "%"
    movement = "n/a" if record.movement_pct is None else f"{record.movement_pct:+.2f}{unit}"
    materiality = "n/a" if record.materiality is None else f"{record.materiality:.3f}"
    print(f"\n{record.kpi} @ {cell}  {record.pair.label()}")
    print(
        f"  movement {movement}   materiality {materiality} "
        f"({record.materiality_band or 'n/a'})   base {record.base_value:,.4f}"
    )
    print(
        f"  methods declared {record.methods_declared} -> ran {record.methods_run}"
        + (f"  skipped {record.methods_skipped}" if record.methods_skipped else "")
    )

    print(f"\n  {'driver':<30}{'contrib':>12}  {'method':<22}detail")
    for claim in record.top_drivers:
        pct = "n/a" if claim.contribution_pct is None else f"{claim.contribution_pct:+9.2f}{unit}"
        print(
            f"  {claim.driver:<30}{pct:>12}  "
            f"{METHOD_LABELS.get(claim.method, claim.method):<22}{claim.detail[:44]}"
        )
        for flag in claim.flags:
            print(f"      ! {flag}")

    agreement = "n/a" if record.driver_agreement is None else f"{record.driver_agreement:.2f}"
    print(f"\n  driver_agreement {agreement}  (agreeing: {record.agreeing_methods or 'none'})")
    gap = record.reconciliation.get("gap")
    if gap is not None:
        print(f"  stage 2 / stage 3 reconciliation gap {gap:+.9f}")
        print(f"    basis: {record.reconciliation['basis']}")
    for driver_id, reason in record.drivers_not_evaluated.items():
        print(f"  - {driver_id}: {reason}")
    for entry in record.unquantified_drivers:
        print(f"  ~ {entry['driver']}: unquantified, {entry['handled_by']}")
    for flag in record.flags:
        print(f"  ! {flag}")
    if record.status != "ok":
        print(f"  status: {record.status}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 driver record for one movement")
    parser.add_argument("as_of_date")
    parser.add_argument("kpi")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--mix-dimension")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    record = analyse(
        args.as_of_date, args.kpi, dimensions, mix_dimension=args.mix_dimension
    )
    if args.json:
        print(json.dumps(record.as_dict(), indent=2, default=str))
    else:
        _print(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
