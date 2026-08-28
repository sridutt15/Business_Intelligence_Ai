"""Phase 3 acceptance tests — anomaly detection and materiality scoring.

Stage 2 is the stage where a bug is least likely to be noticed and most likely to be
believed. A reconciliation error in Phase 2 makes a number visibly wrong; a lookahead leak
or an unremoved weekday cycle here makes a number *plausibly* wrong, and the narrative layer
will then explain it fluently. So four properties are defended, and each has a test that
fails loudly if the property is lost:

**No lookahead.** `test_appending_a_future_spike_changes_nothing` puts a 10x spike one day
*after* the analysis date and asserts every measured field is bit-for-bit unchanged. This is
the test that catches the classic mistake of fitting STL once over the whole 730-day panel
and reading off a past date's residual — which would make any backtest look brilliant and
any live run look broken.

**Seasonality is removed before the z-score, not after.**
`test_a_purely_seasonal_peak_is_not_reported_as_an_anomaly` builds a series whose only
structure is a weekly cycle, then shows the raw z-score the module itself reports
(`baseline_mean`/`baseline_std`) is large while the z-score it actually *uses* is ~0. The
companion test shocks the same series to prove the deseasonalizing does not also smooth away
a real event.

**Nothing degrades to a silent NaN.** Each of the four `MovementStatus` values is provoked
on a synthetic series, and every one is asserted to arrive in `report.unscorable` carrying a
human-readable reason — not to be missing from the report. A cell that vanished because of a
NaN is indistinguishable from a cell that was fine.

**Arithmetic is the contract's, computed by hand.** The baseline mean, the z-score, the
window change and the final materiality score are each recomputed from literal numbers or
from `contracts/kpi_contracts.yaml` and compared to what the module produced. No number in
Stage 2 is taken on trust, because every number here ends up quoted in a narrative.

Run:  py -3 -m pytest tests/test_analytics.py -q
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analytics.anomaly import (
    COMPLETENESS_COLUMNS,
    Movement,
    detect_movements,
    load_kpi_panel,
    series_dimensions,
)
from src.analytics.materiality import (
    band_for,
    detect_material_movements,
    find_movement,
    rank_movements,
    score_movement,
)
from src.contracts import load_contract
from src.ingestion.build_gold import KPI_MONITOR_PATH, grain_label

SAMPLE_DATE = "2026-08-15"


def require_gold() -> None:
    if not KPI_MONITOR_PATH.exists():
        pytest.skip("run: py -3 scripts/build_gold_marts.py")


@pytest.fixture(scope="module")
def contract():
    return load_contract()


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    require_gold()
    return load_kpi_panel()


@pytest.fixture(scope="module")
def report():
    """The real Stage 2 output for one real date — the literal Phase 3 acceptance target."""
    require_gold()
    return detect_material_movements(SAMPLE_DATE)


@pytest.fixture(scope="module")
def sql() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


# ---------------------------------------------------------------------------------------
# Synthetic series — controlled histories, so the arithmetic can be checked by hand
# ---------------------------------------------------------------------------------------


def make_panel(
    values: list[float],
    kpi: str = "gov",
    grain: str = "total",
    dimensions: dict[str, str] | None = None,
    start: str = "2026-01-05",
    total_orders: float | None = None,
) -> pd.DataFrame:
    """One synthetic series in the long panel shape `detect_movements` consumes.

    Dates are consecutive and ascending, so `values[-1]` is the day under analysis.
    """
    dates = pd.date_range(start, periods=len(values), freq="D")
    frame = pd.DataFrame(
        {
            "grain": grain,
            "date": dates,
            "kpi": kpi,
            "value": np.asarray(values, dtype="float64"),
        }
    )
    for dimension, level in (dimensions or {}).items():
        frame[dimension] = level
    if total_orders is not None:
        frame["total_orders"] = float(total_orders)
    frame["series_id"] = f"{grain}|{'|'.join((dimensions or {}).values())}|{kpi}"
    return frame


def measure(panel: pd.DataFrame, kpi: str = "gov", as_of=None) -> Movement:
    """Measure the single series in a synthetic panel at its last date (or `as_of`)."""
    as_of = panel.date.max() if as_of is None else pd.Timestamp(as_of)
    movements = detect_movements(as_of, kpi_ids=[kpi], panel=panel)
    assert len(movements) == 1, f"expected one series, measured {len(movements)}"
    return movements[0]


def seasonal_series(peak_offset: float = 90.0, days: int = 126) -> tuple[pd.DataFrame, int]:
    """A series whose only real structure is a weekly cycle, peaking on the analysis day.

    The peak is placed on whatever weekday the final date happens to be, so the test does
    not depend on a hand-counted calendar. A small deterministic wiggle (no RNG — these
    tests must be reproducible) keeps the series from being degenerate for STL.
    """
    dates = pd.date_range("2026-01-05", periods=days, freq="D")
    peak_weekday = int(dates[-1].dayofweek)
    offsets = {weekday: 0.0 for weekday in range(7)}
    offsets[peak_weekday] = peak_offset

    values = [
        1000.0 + offsets[int(day.dayofweek)] + 8.0 * (((index * 7919) % 11) - 5) / 5.0
        for index, day in enumerate(dates)
    ]
    frame = make_panel(values, start="2026-01-05")
    return frame, peak_weekday


# ---------------------------------------------------------------------------------------
# No lookahead — the property that makes every other number trustworthy
# ---------------------------------------------------------------------------------------


def test_appending_a_future_spike_changes_nothing(panel):
    """Data after the analysis date must not influence it, including through the STL fit."""
    as_of = pd.Timestamp(SAMPLE_DATE)
    baseline = {m.cell: m.to_dict() for m in detect_movements(as_of, panel=panel)}

    future = panel.copy()
    after = future.date > as_of
    assert after.any(), f"{SAMPLE_DATE} must not be the last date in the panel"
    future.loc[after, "value"] = future.loc[after, "value"] * 10.0

    contaminated = {m.cell: m.to_dict() for m in detect_movements(as_of, panel=future)}
    assert baseline == contaminated, (
        "measurements changed when future values changed — Stage 2 is reading ahead of "
        "as_of_date somewhere (most likely a global STL fit rather than a trailing one)"
    )


def test_truncating_the_panel_at_the_analysis_date_changes_nothing(panel):
    as_of = pd.Timestamp(SAMPLE_DATE)
    full = {m.cell: m.to_dict() for m in detect_movements(as_of, panel=panel)}
    truncated = {
        m.cell: m.to_dict()
        for m in detect_movements(as_of, panel=panel[panel.date <= as_of])
    }
    assert full == truncated


def test_detection_is_deterministic_across_runs(panel):
    first = [m.to_dict() for m in detect_movements(SAMPLE_DATE, panel=panel)]
    second = [m.to_dict() for m in detect_movements(SAMPLE_DATE, panel=panel)]
    assert first == second


# ---------------------------------------------------------------------------------------
# The baseline: trailing, current day excluded, hand-checked
# ---------------------------------------------------------------------------------------


def test_baseline_excludes_the_day_under_analysis(contract):
    """The value being tested must not contaminate the mean it is tested against.

    45 days of history keeps this below `stl_min_history_days`, so the z-score is computed on
    the raw series and can be reproduced from 28 literal numbers.
    """
    analysis = contract.analysis
    values = [90.0 if index % 2 == 0 else 110.0 for index in range(45)]
    values[-1] = 200.0
    movement = measure(make_panel(values))

    # The 28 baseline days are indices 16..43 — 14 nineties and 14 one-hundred-and-tens.
    expected_baseline = values[-1 - analysis.baseline_days : -1]
    assert len(expected_baseline) == 28
    assert sorted(set(expected_baseline)) == [90.0, 110.0]
    assert expected_baseline.count(90.0) == expected_baseline.count(110.0) == 14

    assert movement.status == "ok"
    assert movement.baseline_observations == 28
    assert movement.baseline_mean == pytest.approx(100.0), (
        "baseline mean is not 100 — the current day's 200 is leaking into the baseline"
    )
    assert movement.baseline_std == pytest.approx(float(np.std(expected_baseline, ddof=1)))

    # ddof=1: the baseline is a sample of the cell's behaviour, not the whole population.
    assert movement.baseline_std != pytest.approx(float(np.std(expected_baseline, ddof=0)))

    assert movement.z_score_basis == "raw"
    assert movement.stl_fitted is False
    assert movement.z_score == pytest.approx(
        (200.0 - 100.0) / float(np.std(expected_baseline, ddof=1))
    )
    assert any("seasonality not removed" in flag for flag in movement.quality_flags), (
        "falling back to the raw series is defensible but must be recorded"
    )


def test_window_change_compares_trailing_window_to_the_one_before_it(contract):
    window = contract.analysis.window_days
    values = [90.0 if index % 2 == 0 else 110.0 for index in range(45)]
    values[-1] = 200.0
    movement = measure(make_panel(values))

    current = values[-window:]
    prior = values[-2 * window : -window]
    assert movement.window_days == window
    assert movement.window_observations == movement.prior_window_observations == window
    assert movement.window_mean == pytest.approx(float(np.mean(current)))
    assert movement.prior_window_mean == pytest.approx(float(np.mean(prior)))
    assert movement.pct_change_window == pytest.approx(
        (np.mean(current) - np.mean(prior)) / np.mean(prior)
    )
    # The point-in-time pair is reported too, but is not what the contract thresholds on.
    assert movement.prior_value == pytest.approx(values[-1 - contract.analysis.comparison_lag_days])
    assert movement.pct_change_wow == pytest.approx(
        (200.0 - movement.prior_value) / movement.prior_value
    )


# ---------------------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------------------


def test_a_purely_seasonal_peak_is_not_reported_as_an_anomaly(contract):
    """ARCHITECTURE_SPEC §4: a predictable weekday peak must not read as an anomaly.

    The series contains nothing but a weekly cycle, so the correct residual is ~0. The raw
    z-score is recomputed from the module's own reported baseline to show what would have
    been reported had seasonality not been removed.
    """
    frame, _ = seasonal_series()
    movement = measure(frame)

    assert movement.status == "ok"
    assert movement.stl_fitted is True
    assert movement.z_score_basis == "deseasonalized"
    assert movement.seasonal_component is not None

    raw_z = (movement.value - movement.baseline_mean) / movement.baseline_std
    assert abs(raw_z) > 2.0, (
        "the synthetic seasonal peak is no longer prominent on the raw basis, so this test "
        "no longer demonstrates anything — raise peak_offset"
    )
    assert abs(movement.z_score) < 0.6, (
        f"a purely seasonal peak scored |z|={abs(movement.z_score):.2f} — the weekly "
        f"component is not being removed before the z-score"
    )

    # Stated in the terms that matter downstream: on the raw basis this entirely predictable
    # weekday peak would have supplied most of the reporting threshold by itself, before the
    # business component contributed anything. On the basis actually used it supplies little.
    settings = contract.materiality
    cutoff = settings.min_materiality_to_report
    raw_contribution = settings.weights.statistical * min(abs(raw_z) / settings.z_normalizer, 1.0)
    used_contribution = settings.weights.statistical * min(
        abs(movement.z_score) / settings.z_normalizer, 1.0
    )
    assert raw_contribution > 0.7 * cutoff, (
        "the raw basis no longer pushes this movement towards the reporting threshold, so "
        "the test no longer demonstrates why seasonality must be removed"
    )
    assert used_contribution < 0.2 * cutoff
    assert used_contribution < raw_contribution / 4


def test_deseasonalizing_still_detects_a_real_shock_on_top_of_the_cycle():
    """The mirror of the test above: over-smoothing would be just as wrong as no smoothing."""
    frame, _ = seasonal_series()
    shocked = frame.copy()
    shocked.loc[shocked.index[-1], "value"] = float(shocked.value.iloc[-1]) + 150.0
    movement = measure(shocked)

    assert movement.z_score_basis == "deseasonalized"
    assert abs(movement.z_score) > 5.0, (
        f"a +150 shock on a ~1000-level series scored only |z|={abs(movement.z_score):.2f} — "
        f"STL is absorbing the event into the seasonal component instead of the residual"
    )
    assert movement.direction == "up"


def test_short_history_falls_back_to_the_raw_series_and_says_so(contract):
    values = [100.0 + (index % 5) for index in range(contract.analysis.stl_min_history_days - 5)]
    movement = measure(make_panel(values))
    assert movement.stl_fitted is False
    assert movement.z_score_basis == "raw"
    assert movement.z_score is not None
    assert any("seasonality not removed" in flag for flag in movement.quality_flags)


def test_real_series_with_two_years_of_history_use_the_deseasonalized_basis(panel):
    movements = detect_movements(SAMPLE_DATE, panel=panel)
    assert movements
    assert all(m.z_score_basis == "deseasonalized" for m in movements if m.status == "ok"), (
        "every monitored cell has 700+ days of history, so all of them should have cleared "
        "stl_min_history_days"
    )


# ---------------------------------------------------------------------------------------
# Nothing degrades to a silent NaN — every unmeasurable state is named and returned
# ---------------------------------------------------------------------------------------


def test_a_flat_cell_is_reported_as_zero_variance_not_as_a_z_score():
    movement = measure(make_panel([100.0] * 45))
    assert movement.status == "zero_variance"
    assert movement.z_score is None
    assert movement.value == 100.0
    assert any("standard deviation is zero" in flag for flag in movement.quality_flags)


def test_too_little_history_is_reported_as_insufficient_history(contract):
    values = [100.0 + index for index in range(contract.analysis.min_baseline_observations)]
    movement = measure(make_panel(values))
    assert movement.baseline_observations == contract.analysis.min_baseline_observations - 1
    assert movement.status == "insufficient_history"
    assert movement.z_score is None
    assert movement.baseline_mean is None, "no baseline should be published when it is too thin"
    assert str(contract.analysis.min_baseline_observations) in " ".join(movement.quality_flags)


def test_a_missing_row_is_reported_as_no_observation():
    frame = make_panel([100.0 + index % 7 for index in range(45)])
    as_of = frame.date.max() + pd.Timedelta(days=1)
    movement = measure(frame, as_of=as_of)
    assert movement.status == "no_observation"
    assert movement.value is None
    assert any("no row for" in flag for flag in movement.quality_flags)


def test_an_undefined_value_is_reported_as_no_observation_not_as_zero():
    """AOV on a day whose every order was cancelled is undefined, and must stay undefined."""
    values = [400.0 + index % 9 for index in range(45)]
    values[-1] = float("nan")
    movement = measure(make_panel(values, kpi="aov"), kpi="aov")
    assert movement.status == "no_observation"
    assert movement.value is None
    assert movement.materiality_score is None
    assert any("undefined" in flag for flag in movement.quality_flags)


def test_a_zero_prior_value_is_flagged_rather_than_dividing_by_zero(contract):
    values = [100.0 + index % 6 for index in range(45)]
    values[-1 - contract.analysis.comparison_lag_days] = 0.0
    movement = measure(make_panel(values))
    assert movement.prior_value == 0.0
    assert movement.pct_change_wow is None
    assert any("prior value is zero" in flag for flag in movement.quality_flags)
    # The window basis is unaffected by a single zero day, so the movement stays scorable.
    assert movement.pct_change_window is not None


def test_unscorable_series_are_returned_and_explained_never_dropped():
    """A cell that disappears from a monitoring feed is indistinguishable from a healthy one."""
    healthy = make_panel(
        [100.0 + index % 11 for index in range(45)], grain="region", dimensions={"region": "North"}
    )
    flat = make_panel(
        [100.0] * 45, grain="region", dimensions={"region": "South"}
    )
    combined = pd.concat([healthy, flat], ignore_index=True)

    movements = detect_movements(combined.date.max(), kpi_ids=["gov"], panel=combined)
    assert len(movements) == 2, "the unmeasurable cell was dropped instead of labelled"

    report = rank_movements(movements, combined.date.max().date())
    assert len(report.all_movements) == 2
    statuses = {m.dimensions["region"]: m.status for m in report.all_movements}
    assert statuses == {"North": "ok", "South": "zero_variance"}
    assert [m.dimensions["region"] for m in report.unscorable] == ["South"]
    assert report.summary()["unscorable_reasons"] == {"zero_variance": 1}


def test_every_unscorable_movement_carries_a_reason(report):
    for movement in report.unscorable:
        assert movement.materiality_score is None
        assert movement.quality_flags, (
            f"{movement.cell} is unscorable with no explanation attached — this is exactly "
            f"the silent-NaN failure Phase 3 is supposed to make impossible"
        )


def test_the_three_buckets_partition_every_measured_series(report, panel):
    measured = detect_movements(SAMPLE_DATE, panel=panel)
    assert len(report.all_movements) == len(measured)
    cells = [m.cell for m in report.all_movements]
    assert len(cells) == len(set(cells)), "a series appears in more than one bucket"

    summary = report.summary()
    assert summary["series_measured"] == (
        summary["material"] + summary["below_threshold"] + summary["unscorable"]
    )


# ---------------------------------------------------------------------------------------
# Business significance: rate KPIs and level KPIs are different quantities
# ---------------------------------------------------------------------------------------


def test_each_kpi_thresholds_on_the_metric_its_contract_declares(report, contract):
    for movement in report.all_movements:
        declared = contract.kpi(movement.kpi).materiality.business_metric
        assert movement.business_metric == declared
        if movement.business_metric_value is None:
            continue
        assert movement.business_metric_value == pytest.approx(
            getattr(movement, declared)
        ), f"{movement.cell} reports a business_metric_value that is not {declared}"


def test_a_rate_kpi_uses_percentage_points_and_a_level_kpi_uses_relative_change(contract):
    assert contract.kpi("cancellation_rate").materiality.business_metric.startswith("pct_point")
    assert contract.kpi("gov").materiality.business_metric == "pct_change_window"

    # A 2pp cancellation-rate move on a 6% base is a 33% relative move. Thresholding the
    # relative figure would make every small rate wobble look like a crisis.
    values = [0.06] * 38 + [0.08] * 7
    movement = measure(
        make_panel(values, kpi="cancellation_rate", total_orders=80.0), kpi="cancellation_rate"
    )
    assert movement.business_metric == "pct_point_change_window"
    assert movement.pct_point_change_window == pytest.approx(0.02)
    assert movement.business_metric_value == pytest.approx(0.02)
    assert movement.pct_change_window == pytest.approx(0.02 / 0.06), (
        "the relative figure is still reported for context, just not thresholded"
    )


def test_a_rate_change_is_sized_in_events_not_in_rate_points(contract):
    """impact_basis rate_times_volume: 2pp on 80 orders/day is ~1.6 extra cancellations."""
    thresholds = contract.kpi("cancellation_rate").materiality
    assert thresholds.impact_basis == "rate_times_volume"

    movement = measure(
        make_panel([0.06] * 38 + [0.08] * 7, kpi="cancellation_rate", total_orders=80.0),
        kpi="cancellation_rate",
    )
    assert movement.window_volume_mean == pytest.approx(80.0)
    assert movement.impact_change == pytest.approx(0.02 * 80.0)
    assert movement.impact_unit == "extra_cancelled_orders_per_day"


def test_a_level_kpi_impact_is_the_change_in_its_own_unit(contract):
    assert contract.kpi("gov").materiality.impact_basis == "absolute_change"
    values = [90.0 if index % 2 == 0 else 110.0 for index in range(45)]
    values[-1] = 200.0
    movement = measure(make_panel(values))
    assert movement.impact_change == pytest.approx(movement.window_absolute_change)
    assert movement.impact_unit == "currency_per_day"


def test_direction_and_favourability_follow_higher_is_better(contract):
    assert contract.kpi("gov").higher_is_better is True
    assert contract.kpi("cancellation_rate").higher_is_better is False

    rising_gov = measure(make_panel([100.0 + index % 7 for index in range(38)] + [200.0] * 7))
    assert rising_gov.direction == "up"
    assert rising_gov.favourable is True

    rising_cancellations = measure(
        make_panel([0.05] * 38 + [0.09] * 7, kpi="cancellation_rate", total_orders=80.0),
        kpi="cancellation_rate",
    )
    assert rising_cancellations.direction == "up"
    assert rising_cancellations.favourable is False, (
        "a rising cancellation rate is a rising number and bad news; direction and "
        "favourability are not the same field"
    )


# ---------------------------------------------------------------------------------------
# Materiality: the formula is the contract's, and both tests are needed
# ---------------------------------------------------------------------------------------


def test_materiality_score_reproduces_the_contract_formula_by_hand(report, contract):
    settings = contract.materiality
    assert report.material, f"no material movement on {SAMPLE_DATE} to hand-check"

    for movement in report.material + report.below_threshold:
        thresholds = contract.kpi(movement.kpi).materiality

        expected_stat = min(abs(movement.z_score) / settings.z_normalizer, 1.0)
        expected_relative = min(
            abs(movement.business_metric_value) / thresholds.business_threshold, 1.0
        )
        expected_impact = (
            1.0
            if thresholds.material_impact_floor is None
            else min(abs(movement.impact_change) / thresholds.material_impact_floor, 1.0)
        )
        expected_score = (
            settings.weights.statistical * expected_stat
            + settings.weights.business * (expected_relative * expected_impact)
        )

        assert movement.stat_component == pytest.approx(expected_stat)
        assert movement.relative_component == pytest.approx(expected_relative)
        assert movement.impact_component == pytest.approx(expected_impact)
        assert movement.biz_component == pytest.approx(expected_relative * expected_impact)
        assert movement.materiality_score == pytest.approx(expected_score)


def test_a_proportionally_huge_move_in_a_tiny_cell_does_not_outrank_a_real_one(contract):
    """The reason biz_component multiplies a relative term by an absolute-impact term."""
    floor = contract.kpi("gov").materiality.material_impact_floor
    assert floor is not None

    # +536% on a cell turning over ~100/day: saturates the relative term, trivial impact.
    tiny = measure(make_panel([90.0 if i % 2 == 0 else 110.0 for i in range(38)] + [636.0] * 7))
    # A p90-sized move on a cell turning over ~5x the impact floor a day.
    real_values = [5.0 * floor + (200.0 if i % 2 else -200.0) for i in range(38)]
    real = measure(make_panel(real_values + [5.0 * floor * 1.25] * 7))

    score_movement(tiny, contract)
    score_movement(real, contract)

    assert tiny.relative_component == pytest.approx(1.0)
    assert tiny.impact_component < 0.2, "the tiny cell's impact term should be heavily discounted"
    assert real.impact_component == pytest.approx(1.0)
    assert real.biz_component > tiny.biz_component, (
        "a commercially trivial percentage swing is outscoring a real one on the business "
        "component — the absolute-impact floor is not doing its job"
    )


def test_bands_and_the_reporting_threshold_come_from_the_contract(contract):
    bands = contract.materiality.bands
    assert band_for(bands.high, contract) == "HIGH"
    assert band_for(bands.high - 1e-9, contract) == "MEDIUM"
    assert band_for(bands.medium, contract) == "MEDIUM"
    assert band_for(bands.medium - 1e-9, contract) == "LOW"
    assert band_for(0.0, contract) == "LOW"
    assert band_for(1.0, contract) == "HIGH"


def test_the_reporting_threshold_partitions_material_from_below_threshold(report, contract):
    cutoff = contract.materiality.min_materiality_to_report
    for movement in report.material:
        assert movement.materiality_score >= cutoff
        assert movement.is_material is True
        assert movement.materiality_band in {"HIGH", "MEDIUM", "LOW"}
    for movement in report.below_threshold:
        assert movement.materiality_score is not None
        assert movement.materiality_score < cutoff
        assert movement.is_material is False


def test_material_movements_are_ranked_by_score_descending(report):
    scores = [m.materiality_score for m in report.material]
    assert scores == sorted(scores, reverse=True)
    frame = report.to_frame()
    assert list(frame["rank"]) == list(range(1, len(report.material) + 1))


def test_an_unscorable_movement_gets_no_score_rather_than_a_zero(contract):
    movement = measure(make_panel([100.0] * 45))
    score_movement(movement, contract)
    assert movement.materiality_score is None, (
        "a zero score reads as 'measured and unimportant', which is a different claim from "
        "'could not be measured'"
    )
    assert movement.materiality_band is None
    assert movement.is_material is None


def test_statistical_and_business_materiality_are_tracked_separately(report, contract):
    """A 4-sigma move in a tiny cell and a large move inside normal variance are both real
    findings, and neither test alone would surface both."""
    for movement in report.material + report.below_threshold:
        thresholds = contract.kpi(movement.kpi).materiality
        assert movement.is_material_statistical == (
            abs(movement.z_score) > thresholds.statistical_z_threshold
        )
        expected_business = (
            abs(movement.business_metric_value) > thresholds.business_threshold
            and (movement.impact_component is None or movement.impact_component >= 1.0)
        )
        assert movement.is_material_business == expected_business

    # The weighted score is what admits a movement, so it must be possible to be material
    # without crossing either strict threshold outright — otherwise the score is decoration.
    admitted_by_score = [
        m
        for m in report.material
        if not m.is_material_statistical and not m.is_material_business
    ]
    assert admitted_by_score, (
        "every material movement crossed a strict threshold on this date; the continuous "
        "score is not contributing anything and the calibration should be re-examined"
    )


# ---------------------------------------------------------------------------------------
# Contract-driven scope
# ---------------------------------------------------------------------------------------


def test_every_kpi_is_measured_at_exactly_the_grains_its_contract_declares(report, contract):
    measured: dict[str, set[str]] = {}
    for movement in report.all_movements:
        measured.setdefault(movement.kpi, set()).add(movement.grain)

    assert set(measured) == set(contract.kpis), "a monitored KPI was not measured at all"
    for kpi_id, grains in measured.items():
        expected = {grain_label(list(g)) for g in contract.kpi(kpi_id).monitor_grains}
        assert grains == expected, f"{kpi_id} measured at {grains}, contract declares {expected}"


def test_aov_is_not_monitored_at_the_noisy_region_by_channel_grain(report):
    # A ratio over ~16 orders a day is Poisson noise; the contract omits the grain and the
    # code must honour that rather than measuring it anyway.
    aov_grains = {m.grain for m in report.all_movements if m.kpi == "aov"}
    assert "region|channel" not in aov_grains
    assert {m.grain for m in report.all_movements if m.kpi == "gov"} >= {"region|channel"}


def test_an_unknown_kpi_is_rejected_rather_than_silently_returning_nothing(panel):
    with pytest.raises(KeyError, match="unknown KPI"):
        detect_movements(SAMPLE_DATE, kpi_ids=["profit_margin"], panel=panel)


def test_find_movement_selects_one_specific_cell():
    require_gold()
    movement = find_movement(SAMPLE_DATE, "gov", {"region": "North"})
    assert movement is not None
    assert movement.kpi == "gov"
    assert movement.grain == "region"
    assert movement.dimensions == {"region": "North"}

    total = find_movement(SAMPLE_DATE, "gov", {})
    assert total is not None
    assert total.dimensions == {}
    assert total.grain == "total"
    assert total.value > movement.value, "the company total must exceed one region"


# ---------------------------------------------------------------------------------------
# Reconciliation against the mart, by an independent path
# ---------------------------------------------------------------------------------------


def test_measured_value_and_baseline_reconcile_against_sql_over_the_parquet(sql, contract):
    """The pandas melt path vs a direct SQL read of `kpi_monitor` — two ways to the same
    numbers, so a reshaping bug in `load_kpi_panel` cannot hide."""
    require_gold()
    movement = find_movement(SAMPLE_DATE, "gov", {"region": "North"})
    assert movement is not None and movement.status == "ok"

    parquet = KPI_MONITOR_PATH.as_posix()
    value = sql.execute(
        f"""SELECT gov FROM read_parquet('{parquet}')
            WHERE grain = 'region' AND region = 'North' AND date = DATE '{SAMPLE_DATE}'"""
    ).fetchone()
    assert value is not None
    assert movement.value == pytest.approx(float(value[0]), rel=1e-12)

    days = contract.analysis.baseline_days
    stats = sql.execute(
        f"""SELECT avg(gov), stddev_samp(gov), count(*) FROM read_parquet('{parquet}')
            WHERE grain = 'region' AND region = 'North'
              AND date >= DATE '{SAMPLE_DATE}' - INTERVAL {days} DAY
              AND date <  DATE '{SAMPLE_DATE}'"""
    ).fetchone()
    assert int(stats[2]) == movement.baseline_observations == days
    assert movement.baseline_mean == pytest.approx(float(stats[0]), rel=1e-9)
    assert movement.baseline_std == pytest.approx(float(stats[1]), rel=1e-9)


def test_the_panel_carries_the_completeness_columns_stage_5_needs(panel, report):
    for column in COMPLETENESS_COLUMNS:
        assert column in panel.columns, f"{column} missing — Stage 5 has no completeness signal"

    scored = [m for m in report.all_movements if m.value is not None]
    assert scored
    for movement in scored:
        assert set(movement.completeness) == set(COMPLETENESS_COLUMNS)
    assert any(
        m.completeness.get("marketing_completeness", 1.0) is not None for m in scored
    )


def test_series_identity_is_one_row_per_cell_per_kpi_per_date(panel):
    assert not panel.duplicated(subset=["series_id", "date"]).any()
    counts = panel.groupby("series_id", observed=True).kpi.nunique()
    assert (counts == 1).all(), "a series_id spans more than one KPI"


def test_series_dimensions_reads_the_grain_label():
    row = pd.Series({"region": "North", "channel": "Mobile App", "value": 1.0})
    assert series_dimensions(row, "total") == {}
    assert series_dimensions(row, "region") == {"region": "North"}
    assert series_dimensions(row, "region|channel") == {
        "region": "North",
        "channel": "Mobile App",
    }


# ---------------------------------------------------------------------------------------
# The Phase 3 acceptance criterion, stated literally
# ---------------------------------------------------------------------------------------


def test_ranked_output_for_a_real_date_has_no_silent_nans(report):
    """BUILD_PLAN Phase 3: a ranked list with z-score, change and materiality populated."""
    frame = report.to_frame()
    assert len(frame) > 0, f"no material movement found on {SAMPLE_DATE}"

    required = [
        "value",
        "z_score",
        "business_metric",
        "business_metric_value",
        "stat_component",
        "relative_component",
        "impact_component",
        "biz_component",
        "materiality_score",
        "materiality_band",
        "direction",
    ]
    for column in required:
        assert column in frame.columns
        assert frame[column].notna().all(), f"{column} contains nulls in the ranked output"

    numeric = frame[["value", "z_score", "materiality_score"]].astype("float64")
    assert not np.isinf(numeric.to_numpy()).any()
    assert frame.materiality_score.between(0, 1).all()
    assert frame.stat_component.between(0, 1).all()
    assert frame.biz_component.between(0, 1).all()


def test_stage_2_produces_a_ranked_feed_on_dates_across_the_whole_panel(panel):
    """One date could be a fluke. Nine spread over two years should not all be empty, and
    none of them should raise.

    A 50-date sample at the Phase 3 checkpoint put the flag rate at 14.7% of observations,
    median 6 material movements per date (p90 17), with 4% of dates surfacing nothing —
    confirming the calibration figures recorded in `contracts/kpi_contracts.yaml`.
    """
    dates = [
        "2025-03-15", "2025-06-30", "2025-09-10", "2025-12-25", "2026-02-14",
        "2026-04-01", "2026-06-20", "2026-08-01", SAMPLE_DATE,
    ]
    material_counts, bands, top_scores = [], [], []
    for as_of in dates:
        day = rank_movements(
            detect_movements(as_of, panel=panel), pd.Timestamp(as_of).date()
        )
        assert day.all_movements, f"{as_of} measured nothing at all"
        for movement in day.material:
            assert movement.materiality_score is not None
            assert movement.z_score is not None
        material_counts.append(len(day.material))
        bands += [m.materiality_band for m in day.material]
        if day.top is not None:
            top_scores.append(day.top.materiality_score)

    assert sum(count > 0 for count in material_counts) >= 7, (
        f"only {sum(c > 0 for c in material_counts)} of {len(dates)} dates surfaced anything; "
        f"the reporting threshold looks miscalibrated: {dict(zip(dates, material_counts))}"
    )
    # Both bands must be reachable on real data, or one of them is decoration.
    assert bands.count("MEDIUM") > 0
    assert bands.count("HIGH") > 0, (
        "no movement in two years of real data reached the HIGH band on these dates — the "
        "band boundary in the contract would need re-tuning"
    )
    # And the score must actually discriminate between dates, not sit at a constant.
    assert max(top_scores) - min(top_scores) > 0.2


def test_a_movement_serializes_to_json_for_the_api(report):
    """Stage 2 output crosses a FastAPI boundary in Phase 11; numpy scalars would not."""
    payload = json.dumps([m.to_dict() for m in report.all_movements])
    restored = json.loads(payload)
    assert len(restored) == len(report.all_movements)
    assert restored[0]["as_of_date"] == SAMPLE_DATE
    assert "cell" in restored[0] and "quality_flags" in restored[0]
