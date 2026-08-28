"""Stage 3a — dimensional drill-down, the investigation logic that always runs first.

`ARCHITECTURE_SPEC.md` §5a specifies the walk: try Region, then Restaurant Segment, then
Channel, then Customer Type, and **stop as soon as the top one or two levels explain at
least 60% of the movement**. Not exhaustive search — an investigator who checks every
combination has not narrowed anything down.

Three things make this harder than a `groupby` and a sort.

**Contribution means different arithmetic for different KPIs.** The spec defines it as "that
level's own change in value weighted by its share of the base-period total", which is the
right definition — but for an additive KPI the weighting is already implicit in the level's
own value, while for a ratio it has to be applied explicitly:

    additive (GOV, Orders):   contribution_i = dV_i                     sums to dTotal
    ratio (AOV, cancel rate): contribution_i = w_b,i x dr_i             plus a mix term

For a ratio `R = N/D` with level shares `w_i = D_i/D` and level rates `r_i = N_i/D_i`, the
identity `R = sum(w_i x r_i)` gives an exact split into a within-level rate effect, a mix
effect, and their interaction. So a cancellation-rate movement can be told apart into "each
region got worse" and "the mix shifted toward a region that was always worse" — which point
to completely different actions. Collapsing them would be the single most misleading thing
this module could do.

**Unique Customers does not sum, and that must be visible.** A customer ordering in two
regions is counted in both, so level changes cannot sum to the total change. The residual is
reported as `overlap_residual` with a `non_additive` flag rather than being folded into a
mix term where it would masquerade as a finding.

**A "share of the movement" is meaningless when levels offset.** If North is +100 and South
is -99, the net is +1 and North "explains" 10,000% of it. So the stop rule is gated on
`coherence = |net change| / sum of |level changes|` clearing
`analysis.drilldown_min_coherence`; below that the dimension is reported as offsetting and
is never allowed to satisfy the 60% rule. A broad-based or self-cancelling movement then
falls through to `no_single_dimension_dominant`, which is the spec's own outcome for it.

Run:  py -3 -m src.analytics.drivers_dimensional 2025-10-20 gov
      py -3 -m src.analytics.drivers_dimensional 2026-11-01 cancellation_rate --region North
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import pandas as pd

from src.analytics.windows import (
    KPI_COMPONENTS,
    NON_ADDITIVE_KPIS,
    RATIO_KPIS,
    WindowPair,
    load_cell_frame,
    window_pair,
    window_sums,
)
from src.contracts import KpiContract, load_contract

SUM_TOLERANCE = 1e-6

# Below this ratio of achieved share to the share uniformity alone would give, the stop rule
# has been satisfied by a broad-based movement rather than a concentrated one.
NEAR_UNIFORM_LIFT = 1.25

NO_DOMINANT_DIMENSION = "no_single_dimension_dominant"


@dataclass
class LevelContribution:
    """One level of one dimension, and how much of the movement it owns."""

    dimension: str
    level: str
    value_current: float | None
    value_prior: float | None
    change: float | None
    contribution: float
    share_of_change: float | None
    share_of_gross: float
    weight_prior: float
    weight_current: float
    orders_current: float
    orders_prior: float
    low_support: bool = False
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "level": self.level,
            "value_prior": self.value_prior,
            "value_current": self.value_current,
            "change": self.change,
            "contribution": self.contribution,
            "share_of_change": self.share_of_change,
            "share_of_gross": self.share_of_gross,
            "share_of_orders_prior": self.weight_prior,
            "share_of_orders_current": self.weight_current,
            "orders_per_day_prior": self.orders_prior,
            "orders_per_day_current": self.orders_current,
            "low_support": self.low_support,
            "flags": list(self.flags),
        }


@dataclass
class DimensionSplit:
    """The full attempt at one dimension: every level, the residual terms, the verdict."""

    kpi: str
    dimension: str
    total_change: float
    levels: list[LevelContribution] = field(default_factory=list)
    mix_effect: float | None = None
    interaction_effect: float | None = None
    overlap_residual: float | None = None
    residual: float = 0.0
    coherence: float | None = None
    offsetting: bool = False
    explained_share: float | None = None
    explaining_levels: list[str] = field(default_factory=list)
    concentration_lift: float | None = None
    near_uniform: bool = False
    explains: bool = False
    flags: list[str] = field(default_factory=list)

    def reconciles(self, tolerance: float = SUM_TOLERANCE) -> bool:
        return abs(self.residual) <= tolerance

    def top_levels(self, n: int = 2) -> list[LevelContribution]:
        return self.levels[:n]

    def as_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "total_change": self.total_change,
            "levels": [level.as_dict() for level in self.levels],
            "mix_effect": self.mix_effect,
            "interaction_effect": self.interaction_effect,
            "overlap_residual": self.overlap_residual,
            "residual": self.residual,
            "reconciles": self.reconciles(),
            "coherence": self.coherence,
            "offsetting": self.offsetting,
            "explained_share": self.explained_share,
            "explaining_levels": list(self.explaining_levels),
            "concentration_lift": self.concentration_lift,
            "near_uniform": self.near_uniform,
            "explains": self.explains,
            "flags": list(self.flags),
        }


@dataclass
class DrilldownResult:
    """The whole walk — including the dimensions that were tried and rejected."""

    kpi: str
    pair: WindowPair
    dimensions: dict[str, str]
    total_change: float | None
    threshold: float
    tried: list[DimensionSplit] = field(default_factory=list)
    chosen: DimensionSplit | None = None
    verdict: str = NO_DOMINANT_DIMENSION
    status: str = "ok"
    flags: list[str] = field(default_factory=list)

    @property
    def explained(self) -> bool:
        return self.chosen is not None

    def detail(self) -> str:
        """A short human phrase naming where the movement sits — never LLM-generated."""
        if self.chosen is None:
            return "movement is broad-based; no single dimension level dominates"
        parts = []
        for level in self.chosen.levels:
            if level.level in self.chosen.explaining_levels:
                direction = "up" if (level.contribution or 0) > 0 else "down"
                parts.append(f"{level.level} {direction}")
        return f"{self.chosen.dimension}: " + ", ".join(parts)

    def as_dict(self) -> dict:
        return {
            "kpi": self.kpi,
            "method": "dimensional_drilldown",
            "window": self.pair.as_dict(),
            "dimensions": dict(self.dimensions),
            "total_change": self.total_change,
            "explained_threshold": self.threshold,
            "verdict": self.verdict,
            "explained": self.explained,
            "detail": self.detail(),
            "chosen": self.chosen.as_dict() if self.chosen else None,
            "tried": [split.as_dict() for split in self.tried],
            "status": self.status,
            "flags": list(self.flags),
        }


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


def split_by_dimension(
    kpi_id: str,
    dimension: str,
    frame: pd.DataFrame,
    pair: WindowPair,
    contract: KpiContract | None = None,
) -> DimensionSplit:
    """Attribute the KPI's window change across the levels of one dimension, exactly."""
    contract = contract or load_contract()
    _, denominator_column = KPI_COMPONENTS[kpi_id]
    levels = window_sums(frame, pair, by=[dimension])

    totals = window_sums(frame, pair, by=[]).iloc[0]
    total_current = _kpi_from_row(kpi_id, totals, "_current")
    total_prior = _kpi_from_row(kpi_id, totals, "_prior")
    total_change = (
        None if (total_current is None or total_prior is None) else total_current - total_prior
    )

    split = DimensionSplit(
        kpi=kpi_id, dimension=dimension, total_change=total_change or 0.0
    )
    if total_change is None:
        split.flags.append(
            f"{kpi_id} is undefined in one of the windows, so it cannot be attributed"
        )
        return split

    # Denominator weights: order volume for a ratio, so a level's weight is its share of the
    # orders the rate is measured over.
    weight_column = denominator_column or "orders_count"
    weight_total_prior = float(totals[f"{weight_column}_prior"])
    weight_total_current = float(totals[f"{weight_column}_current"])

    contributions: list[LevelContribution] = []
    mix_effect = 0.0
    interaction_effect = 0.0

    for level_key, row in levels.iterrows():
        level = str(level_key)
        value_current = _kpi_from_row(kpi_id, row, "_current")
        value_prior = _kpi_from_row(kpi_id, row, "_prior")
        change = (
            None if (value_current is None or value_prior is None) else value_current - value_prior
        )
        weight_prior = _safe_ratio(float(row[f"{weight_column}_prior"]), weight_total_prior) or 0.0
        weight_current = (
            _safe_ratio(float(row[f"{weight_column}_current"]), weight_total_current) or 0.0
        )

        flags: list[str] = []
        if kpi_id in RATIO_KPIS:
            # R = sum(w_i x r_i): the level's own rate move, weighted by its base share.
            if change is None:
                contribution = 0.0
                flags.append(
                    "level absent from one window, so it has no own-rate change; its whole "
                    "effect is a mix shift"
                )
            else:
                contribution = weight_prior * change
                interaction_effect += (weight_current - weight_prior) * change
            if value_prior is not None:
                mix_effect += (weight_current - weight_prior) * value_prior
        else:
            # Additive and non-additive counts alike: the level's own change is its
            # contribution. Whether those sum to the total is checked below, not assumed.
            contribution = 0.0 if change is None else change

        contributions.append(
            LevelContribution(
                dimension=dimension,
                level=level,
                value_current=value_current,
                value_prior=value_prior,
                change=change,
                contribution=contribution,
                share_of_change=None,
                share_of_gross=0.0,
                weight_prior=weight_prior,
                weight_current=weight_current,
                orders_current=float(row.get("total_orders_current", 0.0)),
                orders_prior=float(row.get("total_orders_prior", 0.0)),
                flags=flags,
            )
        )

    gross = sum(abs(c.contribution) for c in contributions)
    for contribution in contributions:
        contribution.share_of_change = _safe_ratio(contribution.contribution, total_change)
        contribution.share_of_gross = _safe_ratio(abs(contribution.contribution), gross) or 0.0
        contribution.low_support = (
            contribution.orders_current < contract.analysis.drilldown_min_cell_orders
        )
        if contribution.low_support:
            contribution.flags.append(
                f"only {contribution.orders_current:.1f} orders/day in the current window "
                f"(below the {contract.analysis.drilldown_min_cell_orders} support floor)"
            )

    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
    split.levels = contributions

    explained_sum = sum(c.contribution for c in contributions)
    if kpi_id in RATIO_KPIS:
        split.mix_effect = mix_effect
        split.interaction_effect = interaction_effect
        split.residual = total_change - (explained_sum + mix_effect + interaction_effect)
    elif kpi_id in NON_ADDITIVE_KPIS:
        # Levels genuinely need not sum here; name the gap instead of absorbing it.
        split.overlap_residual = total_change - explained_sum
        split.residual = 0.0
        if abs(split.overlap_residual) > SUM_TOLERANCE:
            split.flags.append(
                f"{kpi_id} is non-additive: level changes sum to {explained_sum:+.4f} against "
                f"a total change of {total_change:+.4f}; the {split.overlap_residual:+.4f} gap "
                f"is customers counted in more than one {dimension}"
            )
        else:
            split.flags.append(
                f"{kpi_id} is non-additive in general, but no customer appears in more than "
                f"one {dimension} across these windows, so the levels sum exactly here"
            )
    else:
        split.residual = total_change - explained_sum

    split.coherence = _safe_ratio(abs(total_change), gross)
    split.offsetting = (
        split.coherence is not None
        and split.coherence < contract.analysis.drilldown_min_coherence
    )
    if split.offsetting:
        split.flags.append(
            f"levels offset: net change is only {split.coherence:.0%} of the gross movement, "
            f"so no single level 'explains' it - this is itself a mix finding"
        )

    _apply_stop_rule(split, contract)
    return split


def _kpi_from_row(kpi_id: str, row: pd.Series, suffix: str) -> float | None:
    numerator_column, denominator_column = KPI_COMPONENTS[kpi_id]
    numerator = float(row[f"{numerator_column}{suffix}"])
    if denominator_column is None:
        return numerator
    denominator = float(row[f"{denominator_column}{suffix}"])
    return None if denominator == 0 else numerator / denominator


def _apply_stop_rule(split: DimensionSplit, contract: KpiContract) -> None:
    """The "top 1 or top 2 levels explain >= 60%" test, with its guards.

    One extra diagnostic rides along. With four levels, any two of them cover 50% of a
    perfectly uniform movement for free, so a 60% top-2 share is only 1.2x what uniformity
    alone would produce. `concentration_lift` reports that ratio, and `near_uniform` marks
    the case where the stop rule was satisfied by a movement that is really broad-based —
    the verdict still stands (the rule is the rule) but nothing downstream can then claim
    the dimension singled anything out.
    """
    threshold = contract.analysis.drilldown_explained_threshold
    if not split.levels or split.total_change == 0:
        return

    level_count = len(split.levels)
    for count in (1, 2):
        chosen = split.levels[:count]
        if len(chosen) < count:
            break
        share = sum((c.share_of_change or 0.0) for c in chosen)
        uniform_share = count / level_count
        split.explained_share = share
        split.explaining_levels = [c.level for c in chosen]
        split.concentration_lift = _safe_ratio(share, uniform_share)
        if share < threshold:
            continue
        if split.offsetting:
            # A share above the threshold is arithmetically true but not an explanation.
            split.flags.append(
                f"top {count} level(s) reach {share:.0%} of the net change but the dimension "
                f"is offsetting, so the stop rule is not satisfied"
            )
            continue
        if all(c.low_support for c in chosen):
            split.flags.append(
                f"top {count} level(s) reach {share:.0%} but sit below the order-support "
                f"floor, so the stop rule is not satisfied"
            )
            continue
        split.explains = True
        split.near_uniform = (
            split.concentration_lift is not None and split.concentration_lift < NEAR_UNIFORM_LIFT
        )
        if split.near_uniform:
            split.flags.append(
                f"top {count} of {level_count} level(s) hold {share:.0%} against the "
                f"{uniform_share:.0%} that a perfectly even movement would give - the stop "
                f"rule is met but the movement is near-uniform across {split.dimension}, so "
                f"these levels are where it is largest, not where it is concentrated"
            )
        return


def drill_down(
    as_of_date,
    kpi_id: str,
    dimensions: dict[str, str] | None = None,
    contract: KpiContract | None = None,
    frame: pd.DataFrame | None = None,
    pair: WindowPair | None = None,
) -> DrilldownResult:
    """Walk `analysis.drilldown_order`, stopping at the first dimension that explains."""
    contract = contract or load_contract()
    dimensions = dict(dimensions or {})
    pair = pair or window_pair(as_of_date, contract=contract)
    frame = load_cell_frame(dimensions) if frame is None else frame

    if kpi_id not in KPI_COMPONENTS:
        raise KeyError(f"no component definition for KPI {kpi_id!r}")

    totals = window_sums(frame, pair, by=[]).iloc[0]
    total_current = _kpi_from_row(kpi_id, totals, "_current")
    total_prior = _kpi_from_row(kpi_id, totals, "_prior")
    total_change = (
        None if (total_current is None or total_prior is None) else total_current - total_prior
    )

    result = DrilldownResult(
        kpi=kpi_id,
        pair=pair,
        dimensions=dimensions,
        total_change=total_change,
        threshold=contract.analysis.drilldown_explained_threshold,
    )
    if total_change is None:
        result.status = "undefined_kpi"
        result.flags.append(f"{kpi_id} is undefined in one of the comparison windows")
        return result
    if total_change == 0:
        result.status = "no_change"
        result.flags.append("the KPI did not move on the window basis; nothing to attribute")
        return result

    # A dimension already fixed by the movement's own cell holds one level and cannot vary.
    candidates = [
        dimension
        for dimension in contract.analysis.drilldown_order
        if dimension not in dimensions and dimension in frame.columns
    ]
    if not candidates:
        result.status = "no_dimension_left"
        result.flags.append(
            "every drill-down dimension is already fixed by this movement's cell"
        )
        return result

    for dimension in candidates:
        split = split_by_dimension(kpi_id, dimension, frame, pair, contract)
        result.tried.append(split)
        if split.explains:
            result.chosen = split
            result.verdict = dimension
            break

    if result.chosen is None:
        result.verdict = NO_DOMINANT_DIMENSION
        result.flags.append(
            f"no dimension in {candidates} had its top 1-2 levels reach "
            f"{result.threshold:.0%} of the movement — it is broad-based"
        )
    return result


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dimensional drill-down of a KPI movement")
    parser.add_argument("as_of_date")
    parser.add_argument("kpi")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    result = drill_down(args.as_of_date, args.kpi, dimensions)

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
        return 0

    cell = ", ".join(f"{k}={v}" for k, v in dimensions.items()) or "total"
    print(f"\n{args.kpi} @ {cell}  {result.pair.label()}")
    print(f"  window change {result.total_change:+,.6f}   stop rule >= {result.threshold:.0%}")
    for split in result.tried:
        mark = "STOP" if split.explains else "next"
        print(
            f"\n  [{mark}] {split.dimension}  coherence "
            f"{'n/a' if split.coherence is None else format(split.coherence, '.0%')}"
            f"  top-{len(split.explaining_levels)} share "
            f"{'n/a' if split.explained_share is None else format(split.explained_share, '+.0%')}"
        )
        for level in split.levels:
            share = "n/a" if level.share_of_change is None else f"{level.share_of_change:+7.1%}"
            support = " low-support" if level.low_support else ""
            print(
                f"      {level.level:<18} contrib {level.contribution:>+12,.4f}"
                f"  {share}  ({level.orders_prior:>6.1f} -> {level.orders_current:>6.1f} ord/day)"
                f"{support}"
            )
        if split.mix_effect is not None:
            print(f"      {'mix shift':<18} contrib {split.mix_effect:>+12,.4f}")
            print(f"      {'interaction':<18} contrib {split.interaction_effect:>+12,.4f}")
        if split.overlap_residual is not None:
            print(f"      {'overlap (non-add)':<18} contrib {split.overlap_residual:>+12,.4f}")
        print(f"      residual {split.residual:+.9f}  reconciles={split.reconciles()}")
        for flag in split.flags:
            print(f"      ! {flag}")

    print(f"\n  verdict: {result.verdict}")
    print(f"  detail : {result.detail()}")
    for flag in result.flags:
        print(f"  ! {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
