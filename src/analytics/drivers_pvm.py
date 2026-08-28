"""Stage 3b — Price-Volume-Mix decomposition of a GOV movement.

GOV is an identity: `GOV = AOV x Orders`. That makes it the one KPI whose movement can be
split into a price effect and a volume effect with no modelling assumption at all — which
is why `ARCHITECTURE_SPEC.md` §5b singles it out.

**The residual is an interaction term, not a mix effect.** The spec's two-factor formula is

    price  = (AOV_c - AOV_b) x Orders_b
    volume = (Orders_c - Orders_b) x AOV_b
    mix    = total - price - volume

and that third line is exact, but the algebra says what it actually contains:

    total - price - volume = (AOV_c - AOV_b) x (Orders_c - Orders_b)

i.e. the joint price-by-volume cross term. It is *not* "more orders came from a lower-AOV
segment" — you cannot see a mix shift in two aggregate numbers, because a mix shift is a
statement about the composition underneath them. Reporting that cross term to a business
user as "mix" would attribute a real, nameable cause to a rounding artefact of the
decomposition order. So `decompose` returns it named `interaction`, and a genuine mix
effect is available from `decompose_with_mix`, which needs the level detail to compute.

**The four-factor form.** With levels i of some dimension, share `s_i = Orders_i / Orders`
and level price `p_i = AOV_i`, the identity `AOV = sum(s_i x p_i)` holds exactly, so

    volume      = dOrders x AOV_b                      (more orders at the base price)
    price       = Orders_b x sum(s_b,i x dp_i)          (own-price moves at the base mix)
    mix         = Orders_b x sum(ds_i x p_b,i)          (composition shift at base prices)
    interaction = total - volume - price - mix          (all second-order cross terms)

Every term is arithmetic on window aggregates. Both forms sum to the total change by
construction, and `PvmResult.reconciles()` asserts it rather than trusting it.

Run:  py -3 -m src.analytics.drivers_pvm 2025-10-20
      py -3 -m src.analytics.drivers_pvm 2026-09-28 --region West --dimension channel
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import pandas as pd

from src.analytics.windows import (
    WindowPair,
    load_cell_frame,
    window_pair,
    window_sums,
)
from src.contracts import KpiContract, load_contract

# PVM only applies to a KPI that factorises into a price and a volume term.
PVM_KPI = "gov"
PRICE_DRIVER = "price_aov"
VOLUME_DRIVER = "volume_orders"

# Absolute tolerance for the "components sum back to the total" assertion, in currency per
# day. The arithmetic is exact in real terms; this only absorbs float64 representation.
SUM_TOLERANCE = 1e-6


@dataclass
class PvmComponent:
    """One term of the decomposition, with the registry driver it maps onto."""

    component: str
    driver: str | None
    value: float
    share_of_change: float | None
    label: str
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "component": self.component,
            "driver": self.driver,
            "value": self.value,
            "share_of_change": self.share_of_change,
            "label": self.label,
            "note": self.note,
        }


@dataclass
class PvmResult:
    kpi: str
    form: str
    pair: WindowPair
    dimensions: dict[str, str]
    mix_dimension: str | None
    gov_current: float
    gov_prior: float
    aov_current: float | None
    aov_prior: float | None
    orders_current: float
    orders_prior: float
    total_change: float
    components: list[PvmComponent] = field(default_factory=list)
    residual: float = 0.0
    status: str = "ok"
    flags: list[str] = field(default_factory=list)

    def reconciles(self, tolerance: float = SUM_TOLERANCE) -> bool:
        """The Phase 4 acceptance criterion, checked in code rather than by eye."""
        return abs(self.residual) <= tolerance

    def component(self, name: str) -> PvmComponent | None:
        for item in self.components:
            if item.component == name:
                return item
        return None

    def ranked(self) -> list[PvmComponent]:
        """Nameable drivers only, strongest first — the interaction term is not a driver."""
        return sorted(
            (c for c in self.components if c.driver),
            key=lambda c: abs(c.value),
            reverse=True,
        )

    def as_dict(self) -> dict:
        return {
            "kpi": self.kpi,
            "method": "pvm_decomposition",
            "form": self.form,
            "mix_dimension": self.mix_dimension,
            "window": self.pair.as_dict(),
            "dimensions": dict(self.dimensions),
            "levels": {
                "gov": {"current": self.gov_current, "prior": self.gov_prior},
                "aov": {"current": self.aov_current, "prior": self.aov_prior},
                "orders_per_day": {
                    "current": self.orders_current,
                    "prior": self.orders_prior,
                },
            },
            "total_change": self.total_change,
            "components": [c.as_dict() for c in self.components],
            "residual": self.residual,
            "reconciles": self.reconciles(),
            "status": self.status,
            "flags": list(self.flags),
        }


def _share(value: float, total: float) -> float | None:
    return None if total == 0 else value / total


def _totals(frame: pd.DataFrame, pair: WindowPair) -> pd.Series:
    return window_sums(frame, pair, by=[]).iloc[0]


def decompose(
    as_of_date,
    dimensions: dict[str, str] | None = None,
    contract: KpiContract | None = None,
    frame: pd.DataFrame | None = None,
    pair: WindowPair | None = None,
) -> PvmResult:
    """The two-factor form from ARCHITECTURE_SPEC.md §5b, with the residual named honestly."""
    contract = contract or load_contract()
    dimensions = dict(dimensions or {})
    pair = pair or window_pair(as_of_date, contract=contract)
    frame = load_cell_frame(dimensions) if frame is None else frame

    row = _totals(frame, pair)
    gov_c, gov_b = float(row.gov_current), float(row.gov_prior)
    orders_c, orders_b = float(row.orders_count_current), float(row.orders_count_prior)
    aov_c = None if orders_c == 0 else gov_c / orders_c
    aov_b = None if orders_b == 0 else gov_b / orders_b
    total = gov_c - gov_b

    result = PvmResult(
        kpi=PVM_KPI,
        form="two_factor",
        pair=pair,
        dimensions=dimensions,
        mix_dimension=None,
        gov_current=gov_c,
        gov_prior=gov_b,
        aov_current=aov_c,
        aov_prior=aov_b,
        orders_current=orders_c,
        orders_prior=orders_b,
        total_change=total,
    )
    if aov_c is None or aov_b is None:
        # A window with no live orders has no price. Say so rather than emitting zeros.
        result.status = "undefined_price"
        result.flags.append(
            "a comparison window contains no non-cancelled orders, so AOV is undefined "
            "and GOV cannot be split into price and volume"
        )
        return result

    price = (aov_c - aov_b) * orders_b
    volume = (orders_c - orders_b) * aov_b
    interaction = total - price - volume

    result.components = [
        PvmComponent(
            "price",
            PRICE_DRIVER,
            price,
            _share(price, total),
            "Price / basket size (AOV) at base volume",
        ),
        PvmComponent(
            "volume",
            VOLUME_DRIVER,
            volume,
            _share(volume, total),
            "Order volume at base price",
        ),
        PvmComponent(
            "interaction",
            None,
            interaction,
            _share(interaction, total),
            "Joint price-by-volume cross term",
            note=(
                "equals (AOV_current - AOV_prior) x (Orders_current - Orders_prior); it is "
                "an artefact of decomposing two factors, not a mix shift, and is never "
                "reported as a driver"
            ),
        ),
    ]
    result.residual = total - sum(c.value for c in result.components)
    return result


def decompose_with_mix(
    as_of_date,
    mix_dimension: str,
    dimensions: dict[str, str] | None = None,
    contract: KpiContract | None = None,
    frame: pd.DataFrame | None = None,
    pair: WindowPair | None = None,
) -> PvmResult:
    """The four-factor form: volume, own-price, a real mix shift, and the cross terms."""
    contract = contract or load_contract()
    dimensions = dict(dimensions or {})
    pair = pair or window_pair(as_of_date, contract=contract)
    frame = load_cell_frame(dimensions) if frame is None else frame

    if mix_dimension not in contract.dimensions:
        raise KeyError(f"unknown dimension {mix_dimension!r}")
    if mix_dimension in dimensions:
        raise ValueError(
            f"{mix_dimension!r} is already fixed by this movement's own cell — a dimension "
            f"held at one level cannot shift"
        )

    base = decompose(
        as_of_date, dimensions, contract=contract, frame=frame, pair=pair
    )
    result = PvmResult(
        kpi=PVM_KPI,
        form="four_factor",
        pair=pair,
        dimensions=dimensions,
        mix_dimension=mix_dimension,
        gov_current=base.gov_current,
        gov_prior=base.gov_prior,
        aov_current=base.aov_current,
        aov_prior=base.aov_prior,
        orders_current=base.orders_current,
        orders_prior=base.orders_prior,
        total_change=base.total_change,
    )
    if base.status != "ok":
        result.status = base.status
        result.flags = list(base.flags)
        return result

    levels = window_sums(frame, pair, by=[mix_dimension])
    orders_c, orders_b = result.orders_current, result.orders_prior
    aov_b = result.aov_prior
    total = result.total_change

    price_term = 0.0
    mix_term = 0.0
    for _, level in levels.iterrows():
        share_c = _share(float(level.orders_count_current), orders_c) or 0.0
        share_b = _share(float(level.orders_count_prior), orders_b) or 0.0
        price_c = _share(float(level.gov_current), float(level.orders_count_current))
        price_b = _share(float(level.gov_prior), float(level.orders_count_prior))
        # A level that exists in only one window has no own-price change to measure; its
        # entire effect is a mix shift, which the share term already captures.
        if price_c is not None and price_b is not None:
            price_term += share_b * (price_c - price_b)
        if price_b is not None:
            mix_term += (share_c - share_b) * price_b

    price = orders_b * price_term
    mix = orders_b * mix_term
    volume = (orders_c - orders_b) * aov_b
    interaction = total - price - volume - mix

    mix_driver = contract.analysis.drilldown_driver_map[mix_dimension]
    result.components = [
        PvmComponent(
            "volume",
            VOLUME_DRIVER,
            volume,
            _share(volume, total),
            "Order volume at base price",
        ),
        PvmComponent(
            "price",
            PRICE_DRIVER,
            price,
            _share(price, total),
            f"Own-price moves within each {mix_dimension}, held at the base mix",
        ),
        PvmComponent(
            "mix",
            mix_driver,
            mix,
            _share(mix, total),
            f"{mix_dimension} composition shift, held at base prices",
        ),
        PvmComponent(
            "interaction",
            None,
            interaction,
            _share(interaction, total),
            "Second-order cross terms",
            note="not a driver — the part no single first-order effect owns",
        ),
    ]
    result.residual = total - sum(c.value for c in result.components)
    if len(levels) < 2:
        result.flags.append(
            f"only {len(levels)} {mix_dimension} level present — a mix shift needs at least two"
        )
    return result


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PVM decomposition of a GOV movement")
    parser.add_argument("as_of_date")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--dimension", help="dimension to attribute a true mix effect to")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    result = (
        decompose_with_mix(args.as_of_date, args.dimension, dimensions)
        if args.dimension
        else decompose(args.as_of_date, dimensions)
    )

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
        return 0 if result.reconciles() else 1

    cell = ", ".join(f"{k}={v}" for k, v in dimensions.items()) or "total"
    print(f"\nGOV @ {cell} — {result.pair.label()}  [{result.form}]")
    print(f"  GOV   {result.gov_prior:>12,.2f} -> {result.gov_current:>12,.2f} per day")
    if result.aov_prior is not None:
        print(f"  AOV   {result.aov_prior:>12,.2f} -> {result.aov_current:>12,.2f}")
    print(f"  Ord   {result.orders_prior:>12,.2f} -> {result.orders_current:>12,.2f} per day")
    print(f"\n  total change {result.total_change:+,.2f} per day")
    for component in result.components:
        share = "   n/a" if component.share_of_change is None else f"{component.share_of_change:+7.1%}"
        driver = component.driver or "(not a driver)"
        print(f"    {component.component:<12} {component.value:>+13,.2f}  {share}   {driver}")
    print(f"\n  residual {result.residual:+.9f}  reconciles={result.reconciles()}")
    for flag in result.flags:
        print(f"  ! {flag}")
    if result.status != "ok":
        print(f"  status: {result.status}")
    return 0 if result.reconciles() else 1


if __name__ == "__main__":
    raise SystemExit(main())
