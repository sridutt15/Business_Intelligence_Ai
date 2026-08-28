"""Window arithmetic shared by every Stage 3 driver method.

Stage 2 does not threshold on a single day. `src/analytics/anomaly.py` reports the
**window basis**: the trailing `analysis.window_days` mean ending at `as_of` against the
mean of the `window_days` immediately before it. Everything in Stage 3 must decompose
*that* change, because the acceptance criterion for driver analysis is that the components
sum back to the total change the movement reported. Recomputing the total on a slightly
different window would leave a residual that looks like a mix effect but is really a
bookkeeping error, and no amount of downstream narrative would reveal it.

Two subtleties this module exists to keep in one place.

**Ratios must be rebuilt from their components, never averaged.** A week's AOV is
`sum(gov) / sum(orders)`, not the mean of seven daily AOVs, and a week's cancellation rate
is `sum(cancelled) / sum(all)`. `kpi_value_from_sums` is the only place a KPI is
reconstructed from window aggregates, so the definition cannot drift between the PVM,
drill-down and regression modules.

**The two bases genuinely differ for ratio KPIs.** Stage 2 melts `kpi_monitor` and averages
the daily ratio, because a z-score needs one number per day. Stage 3 needs the
ratio-of-sums, because that is the only form that decomposes exactly. For an additive KPI
the two are identical (the mean of daily sums is the window sum over a constant number of
days), so GOV and Orders reconcile to the last decimal. For AOV and cancellation rate they
differ slightly, and `reconciliation_gap` reports the difference rather than hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.contracts import KpiContract, load_contract
from src.ingestion.build_gold import read_gold

# How each KPI is rebuilt from additive window sums: (numerator, denominator or None).
KPI_COMPONENTS: dict[str, tuple[str, str | None]] = {
    "gov": ("gov", None),
    "orders_count": ("orders_count", None),
    "aov": ("gov", "orders_count"),
    "cancellation_rate": ("cancelled_orders", "total_orders"),
    "unique_customers": ("unique_customers", None),
}

# KPIs whose level values sum exactly to the total. `unique_customers` is deliberately
# absent: a customer who orders in two regions is counted in both, so level sums overstate
# the distinct total. Stage 3 reports that overlap instead of pretending it away.
ADDITIVE_KPIS = frozenset({"gov", "orders_count"})
RATIO_KPIS = frozenset({"aov", "cancellation_rate"})
NON_ADDITIVE_KPIS = frozenset({"unique_customers"})

# Measures pulled from `kpi_daily` for every drill-down. All are additive counts or sums.
WINDOW_MEASURES = [
    "gov",
    "orders_count",
    "unique_customers",
    "total_orders",
    "cancelled_orders",
    "total_order_value",
    "discount_amount",
]


@dataclass(frozen=True)
class WindowPair:
    """The current and prior comparison windows, resolved once and passed everywhere."""

    as_of: pd.Timestamp
    window_days: int
    current_start: pd.Timestamp
    current_end: pd.Timestamp
    prior_start: pd.Timestamp
    prior_end: pd.Timestamp

    def label(self) -> str:
        return (
            f"{self.current_start.date()}..{self.current_end.date()} vs "
            f"{self.prior_start.date()}..{self.prior_end.date()}"
        )

    def as_dict(self) -> dict:
        return {
            "as_of_date": self.as_of.date().isoformat(),
            "window_days": self.window_days,
            "current_window": [
                self.current_start.date().isoformat(),
                self.current_end.date().isoformat(),
            ],
            "prior_window": [
                self.prior_start.date().isoformat(),
                self.prior_end.date().isoformat(),
            ],
        }


def window_pair(
    as_of_date, window_days: int | None = None, contract: KpiContract | None = None
) -> WindowPair:
    """Resolve the same two windows `anomaly._measure_window_change` uses."""
    contract = contract or load_contract()
    window_days = window_days or contract.analysis.window_days
    as_of = pd.Timestamp(as_of_date).normalize()
    current_start = as_of - pd.Timedelta(days=window_days - 1)
    prior_start = current_start - pd.Timedelta(days=window_days)
    return WindowPair(
        as_of=as_of,
        window_days=window_days,
        current_start=current_start,
        current_end=as_of,
        prior_start=prior_start,
        prior_end=current_start - pd.Timedelta(days=1),
    )


def kpi_value_from_sums(kpi_id: str, sums: pd.Series | dict) -> float | None:
    """Rebuild a KPI from additive window sums. The single definition of every ratio."""
    if kpi_id not in KPI_COMPONENTS:
        raise KeyError(f"no component definition for KPI {kpi_id!r}")
    numerator_column, denominator_column = KPI_COMPONENTS[kpi_id]
    numerator = float(sums[numerator_column])
    if denominator_column is None:
        return numerator
    denominator = float(sums[denominator_column])
    if denominator == 0:
        return None
    return numerator / denominator


def load_cell_frame(dimensions: dict[str, str] | None = None) -> pd.DataFrame:
    """`kpi_daily` restricted to the movement's own cell.

    A movement at `region=West` is explained by drilling *within* West, so the frame is
    filtered before any dimension is drilled. Filtering afterwards would let another
    region's swing show up as a driver of West's.
    """
    frame = read_gold("kpi_daily")
    for dimension, level in (dimensions or {}).items():
        if dimension not in frame.columns:
            raise KeyError(f"{dimension!r} is not a dimension of kpi_daily")
        frame = frame[frame[dimension].astype(str) == str(level)]
    return frame


def window_sums(
    frame: pd.DataFrame, pair: WindowPair, by: list[str] | None = None
) -> pd.DataFrame:
    """Per-day means of every additive measure over each window, split by dimension levels.

    Returns one row per level (or exactly one row when `by` is empty) with a `_current` and
    `_prior` column per measure. Absent (cell, day) rows are treated as zero, which is what
    they mean in this mart: no orders were placed, not "unknown".

    Measures are divided by `window_days`, not by the number of days actually observed, for
    two reasons. It puts every level on the same denominator so level values sum to the
    total exactly, and it lands in the units Stage 2 and the contract already use — a daily
    mean, hence `currency_per_day` and `orders_per_day`. Ratios are unaffected by the
    scaling, so AOV and cancellation rate are identical either way.
    """
    by = by or []
    measures = [c for c in WINDOW_MEASURES if c in frame.columns]
    current = frame[(frame.date >= pair.current_start) & (frame.date <= pair.current_end)]
    prior = frame[(frame.date >= pair.prior_start) & (frame.date <= pair.prior_end)]

    def collapse(subset: pd.DataFrame, suffix: str) -> pd.DataFrame:
        if by:
            out = subset.groupby(by, dropna=False, observed=True)[measures].sum()
            days = subset.groupby(by, dropna=False, observed=True).date.nunique()
        else:
            out = subset[measures].sum().to_frame().T
            out.index = pd.Index(["__total__"], name="__total__")
            days = int(subset.date.nunique())
        out = out / float(pair.window_days)
        out.columns = [f"{c}{suffix}" for c in out.columns]
        # Distinct days observed, so an incomplete window is visible rather than inferred.
        out[f"days{suffix}"] = days
        return out

    joined = collapse(current, "_current").join(collapse(prior, "_prior"), how="outer")
    return joined.fillna(0.0)


@dataclass
class WindowTotals:
    """The KPI at the movement's own cell on both windows, plus the change to explain."""

    kpi: str
    pair: WindowPair
    current: float | None
    prior: float | None
    change: float | None
    sums_current: dict[str, float] = field(default_factory=dict)
    sums_prior: dict[str, float] = field(default_factory=dict)
    days_current: int = 0
    days_prior: int = 0
    reconciliation_gap: float | None = None
    reconciliation_basis: str = ""
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "kpi": self.kpi,
            "current": self.current,
            "prior": self.prior,
            "change": self.change,
            "days_current": self.days_current,
            "days_prior": self.days_prior,
            "reconciliation_gap": self.reconciliation_gap,
            "reconciliation_basis": self.reconciliation_basis,
            "flags": list(self.flags),
        }


def window_totals(
    kpi_id: str,
    frame: pd.DataFrame,
    pair: WindowPair,
    stage2_change: float | None = None,
) -> WindowTotals:
    """The total change Stage 3 must decompose, reconciled against Stage 2's own figure."""
    row = window_sums(frame, pair, by=[]).iloc[0]
    current = kpi_value_from_sums(kpi_id, {k[:-8]: v for k, v in row.items() if k.endswith("_current")})
    prior = kpi_value_from_sums(kpi_id, {k[:-6]: v for k, v in row.items() if k.endswith("_prior")})
    change = None if (current is None or prior is None) else current - prior

    totals = WindowTotals(
        kpi=kpi_id,
        pair=pair,
        current=current,
        prior=prior,
        change=change,
        sums_current={k[:-8]: float(v) for k, v in row.items() if k.endswith("_current")},
        sums_prior={k[:-6]: float(v) for k, v in row.items() if k.endswith("_prior")},
        days_current=int(row["days_current"]),
        days_prior=int(row["days_prior"]),
    )
    if totals.days_current < pair.window_days or totals.days_prior < pair.window_days:
        totals.flags.append(
            f"incomplete windows: {totals.days_current}/{pair.window_days} current and "
            f"{totals.days_prior}/{pair.window_days} prior days observed"
        )

    if stage2_change is not None and change is not None:
        # For an additive KPI these must agree exactly — both are a change in daily means.
        # For a ratio they differ, because Stage 2 averages seven daily ratios while Stage 3
        # divides the window sums, and only the latter decomposes.
        if kpi_id in ADDITIVE_KPIS or kpi_id in NON_ADDITIVE_KPIS:
            totals.reconciliation_basis = "identical basis (change in daily means)"
        else:
            totals.reconciliation_basis = (
                "stage 2 averages daily ratios; stage 3 divides window sums - the exact "
                "form required for decomposition"
            )
        totals.reconciliation_gap = change - stage2_change
    return totals


def level_orders(row: pd.Series) -> float:
    """Order volume behind a level in the current window — the low-support test's input."""
    return float(row.get("total_orders_current", 0.0))
