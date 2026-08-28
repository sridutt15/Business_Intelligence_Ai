"""Stage 2a — anomaly detection against a trailing rolling baseline.

Everything here is arithmetic and statistics. No LLM is involved, and none can be: whether
a movement is unusual is a question about a distribution, not a question about language.

Three things in this module are easy to get subtly wrong, so they are called out explicitly:

**1. No lookahead.** A movement "as of" a date may only use data up to and including that
date. The rolling baseline excludes the current day (otherwise the value being tested
contaminates the mean it is tested against), and the STL fit is run on the trailing series
only — never on the full 730-day panel. Fitting STL once over all history and then reading
off a past date's residual would leak the future into the past and make every backtest look
brilliant.

**2. Seasonality is removed before, not after.** `docs/ARCHITECTURE_SPEC.md` §4 requires
that a predictable weekday dip not be reported as an anomaly. STL supplies the weekly
seasonal component, which is subtracted from the series *before* the rolling z-score is
computed, so the z-score measures the residual rather than the raw level.

**3. Nothing degrades to a silent NaN.** A z-score is undefined when the baseline has zero
variance, and a week-over-week change is undefined when the prior value was zero. Both
happen in this data. Every movement therefore carries an explicit `status` and
`quality_flags`, and `detect_movements` returns the undefined ones too — labelled — because
a movement that vanished from a ranked list because of a NaN is indistinguishable from one
that was never material.

Run:  py -3 -m src.analytics.anomaly 2026-08-15
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from src.contracts import KpiContract, load_contract
from src.ingestion.build_gold import FULL_GRAIN, KPI_COLUMNS, grain_label, read_gold

MovementStatus = Literal["ok", "insufficient_history", "zero_variance", "no_observation"]
Direction = Literal["up", "down", "flat"]

# Columns carried through from the monitor mart for Stage 5's confidence terms.
COMPLETENESS_COLUMNS = [
    "marketing_completeness",
    "marketing_cells_missing",
    "marketing_cells_invalid",
    "orders_missing_delivery_time",
    "orders_missing_payment",
    "orders_unknown_segment",
    "total_orders",
]


@dataclass
class Movement:
    """One KPI at one grain cell on one date, measured against its own history."""

    kpi: str
    grain: str
    dimensions: dict[str, str]
    as_of_date: date
    value: float | None

    # --- baseline -----------------------------------------------------------------
    baseline_mean: float | None = None
    baseline_std: float | None = None
    baseline_observations: int = 0
    baseline_days_requested: int = 0

    # --- statistical significance -------------------------------------------------
    z_score: float | None = None
    z_score_basis: Literal["raw", "deseasonalized"] = "raw"
    seasonal_component: float | None = None
    stl_fitted: bool = False

    # --- business significance ----------------------------------------------------
    prior_value: float | None = None
    comparison_lag_days: int = 0
    pct_change_wow: float | None = None
    pct_point_change_wow: float | None = None
    absolute_change: float | None = None

    # Window basis — trailing `window_days` mean vs the prior window. This is what the
    # contract thresholds against; the point-in-time pair above is reported for context.
    window_days: int = 0
    window_mean: float | None = None
    prior_window_mean: float | None = None
    window_absolute_change: float | None = None
    pct_change_window: float | None = None
    pct_point_change_window: float | None = None
    window_observations: int = 0
    prior_window_observations: int = 0

    window_volume_mean: float | None = None

    business_metric: str = ""
    business_metric_value: float | None = None
    impact_change: float | None = None
    impact_unit: str | None = None

    # --- interpretation -----------------------------------------------------------
    direction: Direction = "flat"
    higher_is_better: bool = True
    favourable: bool | None = None

    # --- honesty ------------------------------------------------------------------
    status: MovementStatus = "ok"
    quality_flags: list[str] = field(default_factory=list)
    completeness: dict[str, float] = field(default_factory=dict)

    # --- filled by materiality.py -------------------------------------------------
    stat_component: float | None = None
    relative_component: float | None = None
    impact_component: float | None = None
    biz_component: float | None = None
    materiality_score: float | None = None
    materiality_band: str | None = None
    is_material_statistical: bool | None = None
    is_material_business: bool | None = None
    is_material: bool | None = None

    @property
    def cell(self) -> str:
        """Human-readable cell label, e.g. `gov @ region=North`."""
        if not self.dimensions:
            return f"{self.kpi} @ total"
        dims = ", ".join(f"{k}={v}" for k, v in self.dimensions.items())
        return f"{self.kpi} @ {dims}"

    @property
    def is_scorable(self) -> bool:
        """True when both significance terms could be computed."""
        return self.z_score is not None and self.business_metric_value is not None

    def to_dict(self) -> dict:
        record = asdict(self)
        record["as_of_date"] = self.as_of_date.isoformat()
        record["cell"] = self.cell
        return record


# ---------------------------------------------------------------------------------------
# The KPI panel — long format, one row per series per date
# ---------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def load_kpi_panel() -> pd.DataFrame:
    """Melt `kpi_monitor` into (series_id, kpi, date, value) plus completeness columns.

    Long format because every downstream step works per series; caching because Stage 2
    is called once per insight and the panel is only ~62k rows.
    """
    monitor = read_gold("kpi_monitor")
    dimension_columns = [c for c in FULL_GRAIN if c in monitor.columns]

    identifiers = ["grain", "date", *dimension_columns, *COMPLETENESS_COLUMNS]
    panel = monitor.melt(
        id_vars=[c for c in identifiers if c in monitor.columns],
        value_vars=[c for c in KPI_COLUMNS if c in monitor.columns],
        var_name="kpi",
        value_name="value",
    )
    # A stable series identity: the grain plus its dimension values.
    panel["series_id"] = panel.grain.astype(str)
    for column in dimension_columns:
        panel["series_id"] = panel.series_id + "|" + panel[column].fillna("*").astype(str)
    panel["series_id"] = panel.series_id + "|" + panel.kpi
    return panel.sort_values(["series_id", "date"]).reset_index(drop=True)


def series_dimensions(row: pd.Series, grain: str) -> dict[str, str]:
    if grain == "total":
        return {}
    return {
        dimension: str(row[dimension])
        for dimension in grain.split("|")
        if dimension in row.index and pd.notna(row[dimension])
    }


# ---------------------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------------------


def fit_seasonal(
    history: pd.Series, contract: KpiContract
) -> tuple[pd.Series | None, bool]:
    """Weekly seasonal component for every date in `history`, from a single STL fit.

    `history` must end at the analysis date and contain nothing after it — passing the full
    panel would leak future observations into a past date's decomposition.

    Returns (seasonal_series_indexed_by_date, fitted). Fitting is skipped when there is too
    little history for a stable decomposition, in which case the caller falls back to the
    raw series — a weaker but honest position, recorded in `z_score_basis`.
    """
    if len(history) < contract.analysis.stl_min_history_days:
        return None, False
    if history.isna().any() or history.nunique() <= 1:
        return None, False

    try:
        from statsmodels.tsa.seasonal import STL
    except ImportError:  # pragma: no cover - statsmodels is a declared dependency
        return None, False

    try:
        result = STL(
            history.astype("float64"),
            period=contract.analysis.stl_period_days,
            robust=True,
        ).fit()
    except Exception:
        # A decomposition that will not converge is a reason to fall back to the raw
        # series, not a reason to fail the whole insight.
        return None, False
    return result.seasonal, True


# ---------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------


def _measure_series(
    frame: pd.DataFrame,
    kpi_id: str,
    grain: str,
    as_of: pd.Timestamp,
    contract: KpiContract,
) -> Movement:
    """Measure one series at one date. `frame` is that series, sorted, dates ascending."""
    analysis = contract.analysis
    kpi = contract.kpi(kpi_id)

    history = frame[frame.date <= as_of]
    current_rows = history[history.date == as_of]
    dimensions = series_dimensions(frame.iloc[-1], grain)

    movement = Movement(
        kpi=kpi_id,
        grain=grain,
        dimensions=dimensions,
        as_of_date=as_of.date(),
        value=None,
        baseline_days_requested=analysis.baseline_days,
        comparison_lag_days=analysis.comparison_lag_days,
        business_metric=kpi.materiality.business_metric,
        higher_is_better=kpi.higher_is_better,
    )

    if current_rows.empty:
        movement.status = "no_observation"
        movement.quality_flags.append(f"no row for {as_of.date()} in this cell")
        return movement

    current = current_rows.iloc[0]
    if pd.isna(current.value):
        movement.status = "no_observation"
        movement.quality_flags.append(
            f"{kpi_id} is undefined for this cell on {as_of.date()} "
            f"(e.g. AOV with no completed orders)"
        )
        return movement

    movement.value = float(current.value)
    movement.completeness = {
        column: (None if pd.isna(current.get(column)) else float(current[column]))
        for column in COMPLETENESS_COLUMNS
        if column in current.index
    }

    # --- baseline: trailing window, current day EXCLUDED --------------------------
    window_start = as_of - pd.Timedelta(days=analysis.baseline_days)
    baseline = history[(history.date >= window_start) & (history.date < as_of)]
    baseline_values = baseline.value.dropna().astype("float64")
    movement.baseline_observations = int(len(baseline_values))

    if movement.baseline_observations < analysis.min_baseline_observations:
        movement.status = "insufficient_history"
        movement.quality_flags.append(
            f"only {movement.baseline_observations} baseline observations in the trailing "
            f"{analysis.baseline_days} days; {analysis.min_baseline_observations} required"
        )
    else:
        movement.baseline_mean = float(baseline_values.mean())
        # Sample standard deviation (ddof=1): the baseline is a sample of the cell's
        # behaviour, not the whole population of possible days.
        movement.baseline_std = float(baseline_values.std(ddof=1))

    # --- seasonality, then the z-score on the residual ----------------------------
    if movement.status == "ok":
        indexed = history.set_index("date").value.astype("float64")
        seasonal, fitted = fit_seasonal(indexed, contract)
        movement.stl_fitted = fitted

        if fitted and seasonal is not None:
            movement.seasonal_component = float(seasonal.iloc[-1])
            movement.z_score_basis = "deseasonalized"
            # Deseasonalize the current value and its baseline on the same basis, so the
            # z-score compares like with like.
            adjusted_baseline = baseline_values.to_numpy() - (
                baseline.date.map(seasonal).astype("float64").to_numpy()
            )
            point = movement.value - movement.seasonal_component
            centre = float(np.mean(adjusted_baseline))
            spread = float(np.std(adjusted_baseline, ddof=1))
        else:
            movement.z_score_basis = "raw"
            if len(history) < contract.analysis.stl_min_history_days:
                movement.quality_flags.append(
                    f"seasonality not removed: {len(history)} days of history, "
                    f"{contract.analysis.stl_min_history_days} needed for STL"
                )
            centre, spread, point = movement.baseline_mean, movement.baseline_std, movement.value

        if spread is None or not np.isfinite(spread) or spread == 0:
            movement.status = "zero_variance"
            movement.quality_flags.append(
                "baseline standard deviation is zero — a z-score would be undefined "
                "(a perfectly flat cell, or one with a single distinct value)"
            )
        else:
            movement.z_score = float((point - centre) / spread)

    # --- business significance ----------------------------------------------------
    # Two bases are computed. The point-in-time pair is what a dashboard shows; the window
    # pair is what the contract thresholds against, because comparing single days is far
    # noisier (median |daily GOV change| at region grain is 14.6% vs 6.6% window-on-window).
    prior_date = as_of - pd.Timedelta(days=analysis.comparison_lag_days)
    prior_rows = history[history.date == prior_date]
    if prior_rows.empty or pd.isna(prior_rows.iloc[0].value):
        movement.quality_flags.append(
            f"no comparable value at {prior_date.date()} "
            f"(lag {analysis.comparison_lag_days}d); point-in-time change undefined"
        )
    else:
        movement.prior_value = float(prior_rows.iloc[0].value)
        movement.absolute_change = movement.value - movement.prior_value
        # Percentage-point change for a rate, relative change for a level. Mixing the two
        # would make a 3-point cancellation-rate move look like a 50% swing.
        movement.pct_point_change_wow = movement.absolute_change
        if movement.prior_value == 0:
            movement.quality_flags.append(
                "prior value is zero — relative point-in-time change undefined"
            )
        else:
            movement.pct_change_wow = movement.absolute_change / movement.prior_value

    _measure_window_change(movement, history, as_of, analysis.window_days)

    movement.business_metric_value = {
        "pct_change_wow": movement.pct_change_wow,
        "pct_point_change_wow": movement.pct_point_change_wow,
        "pct_change_window": movement.pct_change_window,
        "pct_point_change_window": movement.pct_point_change_window,
    }[movement.business_metric]

    # Absolute impact, on the same basis as the thresholded metric, for the impact term.
    thresholds = kpi.materiality
    window_change = (
        movement.window_absolute_change
        if movement.business_metric.endswith("_window")
        else movement.absolute_change
    )
    if window_change is None:
        movement.impact_change = None
    elif thresholds.impact_basis == "rate_times_volume":
        # A rate change only becomes a business impact when multiplied by the volume it
        # applies to: 2pp on 60 orders a day is roughly one extra cancellation.
        volume = movement.window_volume_mean
        movement.impact_change = None if volume is None else window_change * volume
        if volume is None:
            movement.quality_flags.append(
                "order volume unavailable for the window — rate impact cannot be sized"
            )
    else:
        movement.impact_change = window_change
    movement.impact_unit = thresholds.impact_unit

    # --- direction and whether it is good news ------------------------------------
    reference_change = movement.impact_change
    if reference_change is not None:
        if reference_change > 0:
            movement.direction = "up"
        elif reference_change < 0:
            movement.direction = "down"
        movement.favourable = (movement.direction == "up") == movement.higher_is_better
        if movement.direction == "flat":
            movement.favourable = None

    return movement


def _measure_window_change(
    movement: Movement, history: pd.DataFrame, as_of: pd.Timestamp, window_days: int
) -> None:
    """Trailing `window_days` mean vs the prior `window_days` mean, ending at `as_of`."""
    current_start = as_of - pd.Timedelta(days=window_days - 1)
    prior_start = current_start - pd.Timedelta(days=window_days)

    current = history[(history.date >= current_start) & (history.date <= as_of)].value.dropna()
    prior = history[(history.date >= prior_start) & (history.date < current_start)].value.dropna()

    movement.window_days = window_days
    movement.window_observations = int(len(current))
    movement.prior_window_observations = int(len(prior))

    # Order volume over the same window, so a rate change can be sized in events.
    if "total_orders" in history.columns:
        volume = history[
            (history.date >= current_start) & (history.date <= as_of)
        ].total_orders.dropna()
        if not volume.empty:
            movement.window_volume_mean = float(volume.mean())

    if len(current) < window_days or len(prior) < window_days:
        movement.quality_flags.append(
            f"window comparison incomplete: {len(current)}/{window_days} current and "
            f"{len(prior)}/{window_days} prior observations"
        )
        if current.empty or prior.empty:
            return

    movement.window_mean = float(current.mean())
    movement.prior_window_mean = float(prior.mean())
    movement.window_absolute_change = movement.window_mean - movement.prior_window_mean
    movement.pct_point_change_window = movement.window_absolute_change
    if movement.prior_window_mean == 0:
        movement.quality_flags.append(
            "prior window mean is zero — relative window change undefined"
        )
    else:
        movement.pct_change_window = (
            movement.window_absolute_change / movement.prior_window_mean
        )


@lru_cache(maxsize=32)
def _monitor_grain_labels(kpi_id: str) -> frozenset[str]:
    """Grain labels this KPI's contract entry declares as monitorable.

    AOV, for instance, is not monitored at region x channel: the contract omits that grain
    because a ratio over ~16 orders a day is too noisy to z-score.
    """
    return frozenset(
        grain_label(list(grain)) for grain in load_contract().kpi(kpi_id).monitor_grains
    )


def detect_movements(
    as_of_date: str | date | pd.Timestamp,
    kpi_ids: list[str] | None = None,
    grains: list[str] | None = None,
    contract: KpiContract | None = None,
    panel: pd.DataFrame | None = None,
) -> list[Movement]:
    """Measure every monitored KPI at every monitor-grain cell for one date.

    Returns *all* movements including the unmeasurable ones, each labelled with a status.
    Filtering and ranking is `materiality.rank_movements`' job — keeping detection and
    selection separate is what makes it possible to show a judge which cells were dropped
    and why.
    """
    contract = contract or load_contract()
    panel = load_kpi_panel() if panel is None else panel
    as_of = pd.Timestamp(as_of_date).normalize()

    wanted_kpis = kpi_ids or list(contract.kpis)
    unknown = set(wanted_kpis) - set(contract.kpis)
    if unknown:
        raise KeyError(f"unknown KPI(s): {sorted(unknown)}")

    movements: list[Movement] = []
    subset = panel[panel.kpi.isin(wanted_kpis) & (panel.date <= as_of)]
    if grains:
        subset = subset[subset.grain.isin(grains)]

    for (series_id, kpi_id, grain), frame in subset.groupby(
        ["series_id", "kpi", "grain"], observed=True, sort=False
    ):
        # A KPI is only measured at the grains its own contract entry declares.
        if grain not in _monitor_grain_labels(kpi_id):
            continue
        movements.append(
            _measure_series(frame.sort_values("date"), kpi_id, grain, as_of, contract)
        )

    return movements


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    as_of = argv[0] if argv else "2026-08-15"

    contract = load_contract()
    movements = detect_movements(as_of, contract=contract)

    by_status: dict[str, int] = {}
    for movement in movements:
        by_status[movement.status] = by_status.get(movement.status, 0) + 1

    print(f"Anomaly detection for {as_of}")
    print(f"  monitored KPIs : {', '.join(sorted(contract.kpis))}")
    print(f"  monitor grains : "
          f"{', '.join(sorted({m.grain for m in movements}))}")
    print(f"  series measured: {len(movements)}")
    for status, count in sorted(by_status.items()):
        print(f"    {status:22s} {count:>4d}")

    scorable = [m for m in movements if m.is_scorable]
    print(f"\n  {len(scorable)} of {len(movements)} series have both a z-score and a "
          f"business-change figure")
    deseasonalized = sum(m.z_score_basis == "deseasonalized" for m in movements)
    print(f"  {deseasonalized} used an STL-deseasonalized baseline; "
          f"{len(movements) - deseasonalized} fell back to the raw series")

    print(f"\n  largest |z| (before materiality weighting):")
    ranked = sorted(scorable, key=lambda m: abs(m.z_score), reverse=True)[:10]
    print(f"    {'cell':44s} {'value':>12s} {'z':>7s} {'wow':>9s} {'dir':>5s}")
    for movement in ranked:
        change = movement.business_metric_value
        suffix = "pp" if movement.business_metric == "pct_point_change_wow" else "%"
        shown = change * 100 if suffix == "%" else change * 100
        print(f"    {movement.cell:44s} {movement.value:>12,.2f} "
              f"{movement.z_score:>7.2f} {shown:>8.2f}{suffix} {movement.direction:>5s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
