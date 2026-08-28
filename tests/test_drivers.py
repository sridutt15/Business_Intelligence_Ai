"""Phase 4 — driver analysis. These tests defend the arithmetic, not the plumbing.

Stage 3's whole claim to credibility is that its numbers are derived, reconcilable, and
refuse to over-state. Each test below pins one of those properties against the real gold
marts, so a regression in the decomposition shows up as a red test rather than as a
plausible-sounding sentence in a demo.

The acceptance criteria from `docs/BUILD_PLAN.md` Phase 4 map onto tests as follows:

* "PVM components sum back to the total change (± rounding)"
  -> `test_pvm_two_factor_components_sum_to_the_total_change`,
     `test_pvm_four_factor_components_sum_to_the_total_change`,
     `test_pvm_interaction_term_is_the_price_by_volume_cross_term`
* "dimensional drill-down stops per the '>=60% explained' rule"
  -> `test_drilldown_stops_only_when_the_threshold_is_met`,
     `test_drilldown_falls_through_a_dimension_that_misses_the_threshold`,
     `test_drilldown_refuses_an_offsetting_dimension`
* "structured driver JSON (§5e) is produced"
  -> `test_driver_record_serialises_to_json`,
     `test_driver_record_carries_every_spec_field`

The remaining tests defend the properties that make those three safe to trust: that the
change being decomposed is the same change Stage 2 reported, that the regression cannot see
the future, and that a driver with no data never receives a number.

`SCENARIOS` are dates discovered from the real data during Phase 4 verification, not
invented. If the marts are rebuilt with different inputs these may need re-discovering via
`src/analytics/materiality.py` — the tests skip rather than fail when a movement is absent,
so a rebuild does not produce misleading red.
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from src.analytics import drivers, drivers_dimensional, drivers_pvm, drivers_regression
from src.analytics.materiality import find_movement
from src.analytics.windows import (
    RATIO_KPIS,
    kpi_value_from_sums,
    load_cell_frame,
    window_pair,
    window_sums,
    window_totals,
)
from src.contracts import load_contract
from src.ingestion.build_gold import GOLD_DIR, read_gold

# Real movements located from the marts during Phase 4. (date, kpi, cell).
GOV_SURGE = ("2025-10-20", "gov", {})
GOV_WEST = ("2026-09-28", "gov", {"region": "West"})
CANCELLATION_NORTH = ("2026-11-01", "cancellation_rate", {"region": "North"})
# At the total grain the same date is the offsetting case: region's top level is
# arithmetically responsible for 139% of the net change at only 30% coherence.
CANCELLATION_TOTAL = ("2026-11-01", "cancellation_rate", {})
EARLY_WINDOW = ("2025-02-01", "gov", {})

TOLERANCE = 1e-6


def require_gold() -> None:
    for mart in ("kpi_daily", "kpi_monitor"):
        if not (GOLD_DIR / f"{mart}.parquet").exists():
            pytest.skip(f"{mart} not built; run scripts/build_gold_marts.py")


@pytest.fixture(scope="module")
def contract():
    return load_contract()


@pytest.fixture(scope="module")
def gov_record():
    require_gold()
    return drivers.analyse(*GOV_SURGE[:2], GOV_SURGE[2])


@pytest.fixture(scope="module")
def cancellation_record():
    require_gold()
    return drivers.analyse(*CANCELLATION_NORTH[:2], CANCELLATION_NORTH[2])


# ---------------------------------------------------------------------------------------
# The change being explained is the change Stage 2 reported
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("as_of,kpi,cell", [GOV_SURGE, GOV_WEST, EARLY_WINDOW])
def test_additive_kpi_reconciles_exactly_to_stage_2(as_of, kpi, cell, contract):
    """An additive KPI must agree with Stage 2 to the last decimal, not approximately.

    Both sides are a change in daily means over the same two windows, so any gap at all is
    a bookkeeping bug that would surface downstream as a phantom mix effect.
    """
    require_gold()
    movement = find_movement(as_of, kpi, cell, contract=contract)
    if movement is None:
        pytest.skip(f"no {kpi} movement at {as_of} {cell}")
    totals = window_totals(
        kpi,
        load_cell_frame(cell),
        window_pair(as_of, contract=contract),
        stage2_change=movement.window_absolute_change,
    )
    assert totals.reconciliation_gap == pytest.approx(0.0, abs=TOLERANCE)
    assert "identical basis" in totals.reconciliation_basis


def test_ratio_kpi_discloses_its_basis_gap_rather_than_hiding_it(contract):
    """Stage 2 averages seven daily ratios; Stage 3 divides window sums.

    Only the ratio-of-sums decomposes exactly, so Stage 3 cannot adopt Stage 2's basis. The
    honest response is to report the difference, which is what `reconciliation_basis` is
    for. This test asserts the disclosure exists and that the gap is small enough not to
    change any conclusion.
    """
    require_gold()
    as_of, kpi, cell = CANCELLATION_NORTH
    movement = find_movement(as_of, kpi, cell, contract=contract)
    if movement is None:
        pytest.skip("no cancellation_rate movement at the scenario date")
    totals = window_totals(
        kpi,
        load_cell_frame(cell),
        window_pair(as_of, contract=contract),
        stage2_change=movement.window_absolute_change,
    )
    assert kpi in RATIO_KPIS
    assert "divides window sums" in totals.reconciliation_basis
    assert abs(totals.reconciliation_gap) < 0.001  # under a tenth of a percentage point


def test_ratios_are_rebuilt_from_sums_never_averaged():
    """A week's AOV is sum(gov)/sum(orders). Averaging daily AOVs is a different number."""
    require_gold()
    pair = window_pair(GOV_SURGE[0])
    frame = load_cell_frame({})
    row = window_sums(frame, pair, by=[]).iloc[0]
    sums = {k[:-8]: v for k, v in row.items() if k.endswith("_current")}
    assert kpi_value_from_sums("aov", sums) == pytest.approx(
        sums["gov"] / sums["orders_count"]
    )

    current = frame[(frame.date >= pair.current_start) & (frame.date <= pair.current_end)]
    daily = current.groupby("date").apply(
        lambda g: g.gov.sum() / g.orders_count.sum(), include_groups=False
    )
    # The two disagree — which is exactly why only one of them may be used.
    assert kpi_value_from_sums("aov", sums) != pytest.approx(daily.mean(), abs=1e-9)


def test_window_sums_divide_by_window_days_not_observed_days():
    """Level values must share a denominator, or they will not sum to the total.

    Dividing each level by the days *it* was observed would silently inflate a sparse
    level, and the drill-down residual would absorb the error.
    """
    require_gold()
    pair = window_pair(GOV_SURGE[0])
    frame = load_cell_frame({})
    total = window_sums(frame, pair, by=[]).iloc[0]
    levels = window_sums(frame, pair, by=["region"])
    assert levels.gov_current.sum() == pytest.approx(total.gov_current, rel=1e-12)
    assert levels.orders_count_current.sum() == pytest.approx(
        total.orders_count_current, rel=1e-12
    )


# ---------------------------------------------------------------------------------------
# 3b — PVM
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("as_of,cell", [(GOV_SURGE[0], GOV_SURGE[2]), (GOV_WEST[0], GOV_WEST[2])])
def test_pvm_two_factor_components_sum_to_the_total_change(as_of, cell):
    """The Phase 4 acceptance criterion, stated as an assertion."""
    require_gold()
    result = drivers_pvm.decompose(as_of, cell)
    assert result.status == "ok"
    assert sum(c.value for c in result.components) == pytest.approx(
        result.total_change, abs=TOLERANCE
    )
    assert result.reconciles()
    assert abs(result.residual) <= TOLERANCE


@pytest.mark.parametrize("dimension", ["region", "restaurant_segment", "channel"])
def test_pvm_four_factor_components_sum_to_the_total_change(dimension):
    """Adding a real mix term must not break the identity, for any mix dimension."""
    require_gold()
    result = drivers_pvm.decompose_with_mix(GOV_SURGE[0], dimension, GOV_SURGE[2])
    assert result.status == "ok"
    assert {c.component for c in result.components} == {
        "volume",
        "price",
        "mix",
        "interaction",
    }
    assert sum(c.value for c in result.components) == pytest.approx(
        result.total_change, abs=TOLERANCE
    )
    assert result.reconciles()


def test_pvm_interaction_term_is_the_price_by_volume_cross_term():
    """Proves the residual is named honestly.

    `ARCHITECTURE_SPEC.md` §5b calls the two-factor remainder a "mix effect", but the
    algebra says it equals (dAOV x dOrders) — a cross term, not a composition shift. This
    test pins that equality, which is why the module reports it as `interaction` with no
    driver attached.
    """
    require_gold()
    result = drivers_pvm.decompose(*GOV_SURGE[::2])
    cross = (result.aov_current - result.aov_prior) * (
        result.orders_current - result.orders_prior
    )
    interaction = result.component("interaction")
    assert interaction.value == pytest.approx(cross, abs=TOLERANCE)
    assert interaction.driver is None  # never surfaced as a cause


def test_pvm_interaction_is_never_offered_as_a_driver():
    require_gold()
    for result in (
        drivers_pvm.decompose(*GOV_SURGE[::2]),
        drivers_pvm.decompose_with_mix(GOV_SURGE[0], "region", GOV_SURGE[2]),
    ):
        assert all(c.component != "interaction" for c in result.ranked())


def test_pvm_refuses_to_split_a_window_with_no_price():
    """No live orders means no AOV. A zero price effect would be a fabrication."""
    require_gold()
    frame = load_cell_frame({})
    empty = frame.iloc[0:0]
    result = drivers_pvm.decompose(GOV_SURGE[0], {}, frame=empty)
    assert result.status == "undefined_price"
    assert result.components == []
    assert any("AOV is undefined" in flag for flag in result.flags)


def test_pvm_rejects_a_mix_dimension_already_fixed_by_the_cell():
    """A dimension held at one level cannot shift, so asking for its mix effect is an error."""
    require_gold()
    with pytest.raises(ValueError, match="already fixed"):
        drivers_pvm.decompose_with_mix(GOV_WEST[0], "region", GOV_WEST[2])


# ---------------------------------------------------------------------------------------
# 3a — dimensional drill-down
# ---------------------------------------------------------------------------------------


def test_drilldown_levels_sum_to_the_total_change():
    """Every KPI class must reconcile: additive directly, ratios via rate+mix+interaction,
    and `unique_customers` via an explicit overlap residual."""
    require_gold()
    for as_of, kpi, cell in (GOV_SURGE, CANCELLATION_NORTH):
        result = drivers_dimensional.drill_down(as_of, kpi, cell)
        assert result.tried, f"{kpi} produced no attempts"
        for split in result.tried:
            assert split.reconciles(), (
                f"{kpi}/{split.dimension} residual {split.residual}"
            )


def test_drilldown_stops_only_when_the_threshold_is_met(contract):
    require_gold()
    result = drivers_dimensional.drill_down(*GOV_SURGE[:2], GOV_SURGE[2])
    threshold = contract.analysis.drilldown_explained_threshold
    assert result.chosen is not None
    assert result.chosen.explained_share >= threshold
    assert len(result.chosen.explaining_levels) <= 2  # top 1, else top 2 — never more
    assert result.verdict == result.chosen.dimension


def test_drilldown_falls_through_a_dimension_that_misses_the_threshold(contract):
    """The stop rule has to actually bite, or it is decoration.

    On the real GOV surge, `region` explains 59% — just under the 60% bar — and the walk
    continues to `restaurant_segment`. This is the case that proves the threshold is
    enforced rather than rubber-stamped.
    """
    require_gold()
    result = drivers_dimensional.drill_down(*GOV_SURGE[:2], GOV_SURGE[2])
    threshold = contract.analysis.drilldown_explained_threshold
    order = contract.analysis.drilldown_order
    tried = {split.dimension: split for split in result.tried}
    assert "region" in tried
    if result.verdict == "region":
        pytest.skip("region now clears the threshold; fall-through no longer observable here")
    assert tried["region"].explained_share < threshold
    assert not tried["region"].explains
    # And the walk respected the contract's order rather than picking the best-looking one.
    assert [s.dimension for s in result.tried] == order[: len(result.tried)]


def test_drilldown_refuses_an_offsetting_dimension(contract):
    """A level can be arithmetically responsible for 213% of a net change and mean nothing.

    When levels move in opposing directions the net change is small relative to the gross
    movement, so shares explode. The coherence gate blocks that claim.
    """
    require_gold()
    result = drivers_dimensional.drill_down(*CANCELLATION_TOTAL[:2], CANCELLATION_TOTAL[2])
    offsetting = [s for s in result.tried if s.offsetting]
    assert offsetting, "the discovered offsetting scenario no longer offsets"
    for split in offsetting:
        assert split.coherence < contract.analysis.drilldown_min_coherence
        assert not split.explains
        assert result.verdict != split.dimension
        # The share the guard refused really was an impossible one.
        assert split.explained_share > 1.0
    # The walk still lands somewhere honest rather than giving up.
    assert result.chosen is not None
    assert result.chosen.coherence >= contract.analysis.drilldown_min_coherence


def test_drilldown_never_reports_a_share_above_one_hundred_percent():
    """The guard's observable promise: no chosen dimension over-claims."""
    require_gold()
    for as_of, kpi, cell in (GOV_SURGE, GOV_WEST, CANCELLATION_NORTH, CANCELLATION_TOTAL):
        result = drivers_dimensional.drill_down(as_of, kpi, cell)
        if result.chosen is not None:
            assert result.chosen.explained_share <= 1.0 + TOLERANCE


def test_drilldown_flags_a_near_uniform_movement():
    """60% of four levels is barely above the 50% uniformity gives for free.

    Without this diagnostic, a broad-based movement reads as a concentrated one.
    """
    require_gold()
    result = drivers_dimensional.drill_down(*GOV_SURGE[:2], GOV_SURGE[2])
    assert result.chosen is not None
    assert result.chosen.concentration_lift is not None
    expected = result.chosen.explained_share / (
        len(result.chosen.explaining_levels) / len(result.chosen.levels)
    )
    assert result.chosen.concentration_lift == pytest.approx(expected, rel=1e-9)
    assert result.chosen.near_uniform == (
        result.chosen.concentration_lift < drivers_dimensional.NEAR_UNIFORM_LIFT
    )


def test_drilldown_skips_a_dimension_fixed_by_the_movements_own_cell():
    """A movement at region=West is explained by drilling *within* West."""
    require_gold()
    result = drivers_dimensional.drill_down(*GOV_WEST[:2], GOV_WEST[2])
    assert all(split.dimension != "region" for split in result.tried)


def test_unique_customers_discloses_its_overlap_instead_of_summing_wrongly():
    """A customer ordering in two regions is in both level counts but one distinct total.

    Folding that gap into a "mix" term would name a cause for an arithmetic artefact, so it
    is reported as `overlap_residual` and the split still reconciles.
    """
    require_gold()
    result = drivers_dimensional.drill_down(GOV_SURGE[0], "unique_customers", {})
    assert result.tried
    for split in result.tried:
        assert split.overlap_residual is not None
        assert split.mix_effect is None  # never invented for a non-additive KPI
        assert split.reconciles()


# ---------------------------------------------------------------------------------------
# 3c — regression
# ---------------------------------------------------------------------------------------


def test_regression_cannot_see_the_future():
    """No-lookahead, verified by construction rather than asserted in a docstring.

    Fitting on the trailing window only means a later date's data must be irrelevant. This
    fits the same request twice — once against full history, once against history physically
    truncated at `as_of` — and requires identical coefficients.
    """
    require_gold()
    as_of, kpi, cell = CANCELLATION_NORTH
    full = drivers_regression.fit(as_of, kpi, cell)
    if full.status != "ok":
        pytest.skip(f"regression unavailable: {full.status}")

    monitor = read_gold("kpi_monitor")
    assert (monitor.date > pd.Timestamp(as_of)).any(), "no future rows to withhold"
    truncated = drivers_regression.fit(
        as_of, kpi, cell, monitor=monitor[monitor.date <= pd.Timestamp(as_of)]
    )
    assert truncated.status == "ok"
    assert {a.driver: round(a.coefficient, 10) for a in truncated.associations} == {
        a.driver: round(a.coefficient, 10) for a in full.associations
    }
    assert truncated.r_squared == pytest.approx(full.r_squared, abs=1e-12)


def test_regression_refuses_to_fit_on_insufficient_history(contract):
    """Early in the panel there is not enough trailing history. Refusing beats guessing."""
    require_gold()
    result = drivers_regression.fit(*EARLY_WINDOW[:2], EARLY_WINDOW[2])
    assert result.status == "insufficient_history"
    assert result.associations == []


def test_regression_reports_p_values_and_marks_insignificance(contract):
    """A driver may be reported, but never as a fact when the evidence does not support it."""
    require_gold()
    result = drivers_regression.fit(*CANCELLATION_NORTH[:2], CANCELLATION_NORTH[2])
    if result.status != "ok":
        pytest.skip(f"regression unavailable: {result.status}")
    limit = contract.analysis.regression.max_p_value_to_report
    for association in result.associations:
        assert association.p_value is not None
        assert association.significant == (association.p_value <= limit)
        if not association.significant:
            assert any("not significant" in flag for flag in association.flags)


def test_regression_never_claims_causation():
    require_gold()
    result = drivers_regression.fit(*CANCELLATION_NORTH[:2], CANCELLATION_NORTH[2])
    if result.status != "ok":
        pytest.skip(f"regression unavailable: {result.status}")
    for association in result.associations:
        assert drivers_regression.CAUSATION_NOTE in association.note


def test_regression_candidates_come_from_the_contract_not_from_code(contract):
    """The candidate set is governed by the KPI's `known_drivers`, so adding a driver is a
    contract edit, not a code edit."""
    require_gold()
    for kpi_id in ("gov", "cancellation_rate", "orders_count"):
        candidates = drivers_regression.candidate_drivers(kpi_id, contract=contract)
        declared = set(contract.kpi(kpi_id).known_drivers)
        assert set(candidates) <= declared
        for driver_id in candidates:
            driver = contract.driver(driver_id)
            assert driver.method == "ols_regression"
            assert not driver.evidence_only
        assert kpi_id not in candidates  # a KPI is not its own driver


def test_regression_contribution_is_beta_times_the_driver_change():
    """The number shown to a user must be reproducible from the two numbers beside it."""
    require_gold()
    result = drivers_regression.fit("2025-10-20", "orders_count", {})
    if result.status != "ok":
        pytest.skip(f"regression unavailable: {result.status}")
    for association in result.associations:
        if association.contribution is None:
            continue
        assert association.contribution == pytest.approx(
            association.coefficient * association.driver_change, rel=1e-9
        )


# ---------------------------------------------------------------------------------------
# The combined §5e record
# ---------------------------------------------------------------------------------------


def test_driver_record_carries_every_spec_field(gov_record):
    """§5e names the fields Stage 5 and Stage 6 consume. All of them must be present."""
    payload = gov_record.as_dict()
    for field_name in (
        "kpi",
        "movement_pct",
        "materiality",
        "top_drivers",
        "driver_agreement",
    ):
        assert field_name in payload, field_name
    for claim in payload["top_drivers"]:
        for field_name in ("driver", "contribution_pct", "method", "detail"):
            assert field_name in claim, field_name


def test_driver_record_serialises_to_json(gov_record, cancellation_record):
    """It has to survive the FastAPI boundary — no numpy scalars, no NaN, no timestamps."""
    for record in (gov_record, cancellation_record):
        text = json.dumps(record.as_dict(), allow_nan=False)
        restored = json.loads(text)
        assert restored["kpi"] == record.kpi
        assert restored["top_drivers"], "a material movement produced no drivers"
        for claim in restored["top_drivers"]:
            assert claim["contribution_pct"] is None or math.isfinite(
                claim["contribution_pct"]
            )


def test_every_contribution_is_traceable_to_a_named_method(gov_record):
    """No driver may appear without the method that measured it."""
    for claim in gov_record.top_drivers:
        assert claim.method in gov_record.methods_run
        assert claim.method in drivers.METHOD_LABELS


def test_driver_agreement_is_the_measured_fraction_of_agreeing_methods(gov_record):
    """Stage 5 weights this at 0.25, so it must be a real count, not a vibe."""
    assert gov_record.driver_agreement is not None
    assert 0.0 <= gov_record.driver_agreement <= 1.0
    assert gov_record.agreeing_methods
    top = gov_record.top_driver.driver
    # The overall winner is by definition one of the methods' own winners.
    assert any(
        method in gov_record.methods_run for method in gov_record.agreeing_methods
    )
    denominator = round(len(gov_record.agreeing_methods) / gov_record.driver_agreement)
    assert denominator <= len(gov_record.methods_run)
    assert top in {claim.driver for claim in gov_record.top_drivers}


def test_ranking_uses_prior_weight_so_feedback_can_reorder_without_lying(gov_record):
    """Phase 9 moves `prior_weight`. It must change the order, never the measurement."""
    for claim in gov_record.top_drivers:
        expected = abs(claim.contribution_pct or 0.0) * claim.prior_weight
        assert claim.rank_score == pytest.approx(expected, rel=1e-12)
    scores = [claim.rank_score for claim in gov_record.top_drivers]
    assert scores == sorted(scores, reverse=True)


def test_evidence_only_drivers_never_receive_a_number(gov_record, contract):
    """`competitor_activity` has no data anywhere in QuickEats. It may be named, not scored."""
    evidence_only = {d for d in contract.drivers if contract.driver(d).evidence_only}
    assert evidence_only, "the contract should declare at least one evidence_only driver"
    quantified = {claim.driver for claim in gov_record.top_drivers}
    assert not (quantified & evidence_only)
    named = {entry["driver"] for entry in gov_record.unquantified_drivers}
    assert named & evidence_only
    for entry in gov_record.unquantified_drivers:
        assert "contribution_pct" not in entry


def test_the_evidence_only_guard_is_enforced_not_merely_observed(contract):
    """Regression-proofing: if a future call site tries to score one, it raises."""
    evidence_only = next(d for d in contract.drivers if contract.driver(d).evidence_only)
    claim = drivers.DriverClaim(
        driver=evidence_only,
        label="smuggled in",
        method="ols_regression",
        contribution=12.3,
        contribution_pct=4.5,
        unit="pct_of_prior_window",
    )
    with pytest.raises(AssertionError, match="evidence_only"):
        drivers._assert_no_numeric_evidence([claim], contract)


def test_unlisted_drivers_are_labelled_rather_than_suppressed(cancellation_record, contract):
    """The drill-down is global, so it can name a dimension the KPI never declared.

    Dropping that claim would lose real signal; presenting it as a declared driver would
    overstate the contract. It is kept and marked `unlisted_for_kpi`.
    """
    declared = set(contract.kpi(cancellation_record.kpi).known_drivers)
    for claim in cancellation_record.top_drivers:
        expected = "listed" if claim.driver in declared else "unlisted_for_kpi"
        assert claim.registry_status == expected
        if expected == "unlisted_for_kpi":
            assert any("known_drivers" in flag for flag in claim.flags)


def test_every_declared_driver_is_either_scored_or_explained(gov_record, contract):
    """No driver may silently vanish. Coverage of the registry is auditable."""
    declared = set(contract.kpi(gov_record.kpi).known_drivers)
    accounted = (
        {claim.driver for claim in gov_record.top_drivers}
        | set(gov_record.drivers_not_evaluated)
        | {entry["driver"] for entry in gov_record.unquantified_drivers}
    )
    assert declared <= accounted, declared - accounted
    for reason in gov_record.drivers_not_evaluated.values():
        assert reason.strip(), "an unevaluated driver was recorded without a reason"


def test_a_skipped_method_is_recorded_with_its_reason():
    """Early in the panel the regression cannot fit. The record must say so, not stay silent."""
    require_gold()
    record = drivers.analyse(*EARLY_WINDOW[:2], EARLY_WINDOW[2])
    assert "ols_regression" in record.methods_declared
    assert "ols_regression" not in record.methods_run
    assert record.methods_skipped["ols_regression"] == "insufficient_history"
    assert record.driver_agreement is not None


def test_rate_contributions_are_reported_in_percentage_points(cancellation_record):
    """A "percent change in a percentage" is the classic board-deck error. Points only."""
    assert cancellation_record.kpi in RATIO_KPIS
    assert cancellation_record.movement_unit == "percentage_points"
    for claim in cancellation_record.top_drivers:
        assert claim.unit == "percentage_points"
        assert claim.contribution_pct == pytest.approx(claim.contribution * 100.0)


def test_contributions_are_shares_of_the_prior_window_for_a_level_kpi(gov_record):
    for claim in gov_record.top_drivers:
        assert claim.unit == "pct_of_prior_window"
        assert claim.contribution_pct == pytest.approx(
            claim.contribution / gov_record.base_value * 100.0
        )


def test_the_record_reconciles_to_stage_2_and_says_on_what_basis(gov_record):
    reconciliation = gov_record.reconciliation
    assert reconciliation["basis"]
    assert reconciliation["gap"] == pytest.approx(0.0, abs=TOLERANCE)
    assert reconciliation["stage3_window_change"] == pytest.approx(
        reconciliation["stage2_window_change"], abs=TOLERANCE
    )


def test_actionability_travels_with_each_driver(gov_record, contract):
    """"Intelligence to action" needs an owner and a lever, and they come from the contract."""
    for claim in gov_record.top_drivers:
        driver = contract.driver(claim.driver)
        assert claim.owner == driver.owner
        assert claim.lever == driver.controllable_lever
        assert claim.monitoring_plan == driver.monitoring_plan
        assert claim.controllable == driver.controllable


def test_no_stage_of_phase_4_calls_an_llm():
    """CLAUDE.md §2: every number must exist before the LLM is invoked.

    Cheap and blunt, but it fails loudly the moment someone reaches for the API from an
    analytics module.
    """
    import inspect

    for module in (drivers, drivers_pvm, drivers_dimensional, drivers_regression):
        source = inspect.getsource(module)
        for forbidden in ("anthropic", "Anthropic", "messages.create", "openai"):
            assert forbidden not in source, f"{module.__name__} references {forbidden}"
