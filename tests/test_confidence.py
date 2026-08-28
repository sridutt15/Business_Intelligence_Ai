"""Phase 6 acceptance tests — confidence scoring and the abstention path.

Stage 5 is the stage a demo can fake most convincingly. A number between 0 and 1 next to the
word "confidence" reads as rigour whether or not it was computed from anything, and an
abstention message reads as caution whether or not the system would have abstained on
different data. So these tests pin the properties that make the number worth printing.

The Phase 6 acceptance criteria from `docs/BUILD_PLAN.md` map onto tests as follows:

* "Feeding the Phase 3-5 outputs through the formula reproduces the weighted score by
  hand-check on one example"
  -> `test_the_weighted_sum_is_the_contract_formula_read_straight_from_yaml`,
     `test_statistical_significance_is_recomputed_by_hand_from_stage_2s_z_score`,
     `test_data_completeness_is_recomputed_by_hand_in_sql`,
     `test_driver_agreement_and_retrieval_relevance_are_passed_through_unchanged`
* "a deliberately incomplete-data case returns < 0.40 and triggers the templated abstention
  path with zero LLM calls"
  -> `test_the_incomplete_data_case_abstains_below_the_contract_floor`,
     `test_the_abstention_text_comes_from_the_contract_and_names_the_gap`,
     `test_the_llm_guard_raises_rather_than_letting_a_call_through`,
     `test_withholding_marketing_cells_lowers_completeness_by_the_contract_weight`

The rest defend four properties:

**Nothing is recomputed that an earlier stage already produced.** Three of the four components
are pass-throughs by design — if one of them ever disagrees with its producer, an insight is
carrying two different versions of the same number. `statistical_significance` raises rather
than silently disagreeing with Stage 2.

**Every threshold lives in the contract.** The tests do not merely read the contract; they
*change* it and require the score to follow. A weight that a code constant shadows would make
those tests fail.

**A cap can only ever lower a score.** Both policies apply with `min`, so a contradiction on a
weak movement cannot rescue it into the caveated band.

**"Could not measure" and "measured as zero" stay distinguishable.** Every unavailable
component is flagged and named, because an insight that lost 30% of its confidence to a
missing baseline should say so.

Run:  py -3 -m pytest tests/test_confidence.py -q
"""

from __future__ import annotations

import inspect
import json
from dataclasses import replace

import duckdb
import pytest
import yaml

from src.analytics.anomaly import Movement
from src.analytics.materiality import find_movement
from src.confidence import abstain as abstain_module
from src.confidence import scoring as scoring_module
from src.confidence.abstain import decide, require_llm_permitted, weak_component_reasons
from src.confidence.scoring import (
    COMPONENT_ORDER,
    assess,
    cell_rows,
    check_history,
    confidence_band,
    data_completeness,
    detect_contradictions,
    driver_agreement,
    retrieval_relevance,
    score,
    statistical_significance,
)
from src.contracts import CONTRACT_PATH, load_contract
from src.ingestion.build_gold import GOLD_DIR, KPI_MONITOR_PATH
from src.analytics.windows import window_pair

# --- scenarios, all located from the real data by scripts/calibrate_confidence.py ---------
# A material GOV movement with a full window and no business document in range.
GOV_TOTAL = ("2025-10-20", "gov", {})
# The contradiction case: DOC002/EVT002 describes a South campaign while the regression
# measures campaign spend contributing +0.74%, below the contract's flat floor.
CONTRADICTION = ("2026-09-18", "orders_count", {})
# The panel's first day: the 7-day window holds one day of data, so completeness collapses.
INCOMPLETE_WINDOW = ("2025-01-01", "aov", {"region": "East"})
# Two weeks in: Stage 2 cannot score it (13 baseline observations, 14 required) and the cell
# is younger than analysis.sparse_history_days.
SPARSE_HISTORY = ("2025-01-14", "gov", {"region": "North"})


def require_gold() -> None:
    for mart in ("kpi_daily", "kpi_monitor"):
        if not (GOLD_DIR / f"{mart}.parquet").exists():
            pytest.skip(f"{mart} not built; run scripts/build_gold_marts.py")


def require_index(contract) -> None:
    from src.rag.embed_index import read_manifest

    if not read_manifest(contract):
        pytest.skip("no vector index; run py -3 -m src.rag.embed_index")


@pytest.fixture(scope="module")
def contract():
    return load_contract()


@pytest.fixture(scope="module")
def raw_contract() -> dict:
    """The YAML parsed directly, so a hand-check does not go through `src/contracts.py`."""
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def _assessment(scenario, contract, **kwargs):
    require_gold()
    require_index(contract)
    as_of, kpi, cell = scenario
    return assess(as_of, kpi, cell, contract=contract, **kwargs)


@pytest.fixture(scope="module")
def gov_total(contract):
    return _assessment(GOV_TOTAL, contract)


@pytest.fixture(scope="module")
def contradiction_case(contract):
    return _assessment(CONTRADICTION, contract)


@pytest.fixture(scope="module")
def incomplete_window(contract):
    return _assessment(INCOMPLETE_WINDOW, contract)


@pytest.fixture(scope="module")
def sparse_history(contract):
    return _assessment(SPARSE_HISTORY, contract)


def _movement(scenario, contract) -> Movement:
    require_gold()
    as_of, kpi, cell = scenario
    movement = find_movement(as_of, kpi, cell, contract=contract)
    assert movement is not None, f"no movement for {scenario}"
    return movement


def _with_confidence(contract, **updates):
    """A copy of the contract with `confidence` fields replaced. Models are frozen."""
    confidence = contract.confidence.model_copy(update=updates)
    return contract.model_copy(update={"confidence": confidence})


# ---------------------------------------------------------------------------------------
# ACCEPTANCE 1 — the formula, recomputed by hand
# ---------------------------------------------------------------------------------------


def test_the_weighted_sum_is_the_contract_formula_read_straight_from_yaml(
    gov_total, raw_contract
):
    """The §7 formula, with the weights parsed out of the YAML rather than the loader.

    Going around `src/contracts.py` matters: if the loader ever defaulted a missing weight,
    every test that read weights through it would agree with itself and be wrong.
    """
    weights = raw_contract["confidence"]["weights"]
    assert sum(weights.values()) == pytest.approx(1.0)

    by_hand = sum(
        weights[component.name] * component.value for component in gov_total.components
    )
    assert gov_total.raw_score == pytest.approx(by_hand, abs=1e-12)
    # And the components are the four §7 names, in §7's order.
    assert [c.name for c in gov_total.components] == list(COMPONENT_ORDER)
    assert set(weights) == set(COMPONENT_ORDER)


def test_the_reported_formula_string_evaluates_to_the_reported_score(gov_total):
    """`formula()` is what a judge hand-checks, so it must not drift from the arithmetic."""
    left, _, right = gov_total.formula().partition(" = ")
    terms = [term.strip().split("x") for term in left.split("+")]
    assert sum(float(weight) * float(value) for weight, value in terms) == pytest.approx(
        float(right), abs=5e-4
    )
    assert float(right) == pytest.approx(gov_total.raw_score, abs=5e-5)


def test_statistical_significance_is_recomputed_by_hand_from_stage_2s_z_score(contract):
    movement = _movement(GOV_TOTAL, contract)
    component = statistical_significance(movement, contract)
    expected = min(abs(movement.z_score) / contract.confidence.z_normalizer, 1.0)

    assert component.value == pytest.approx(expected, abs=1e-15)
    assert component.available is True
    # Stage 2 already normalised the same z-score for materiality; the two must agree.
    assert component.value == pytest.approx(movement.stat_component, abs=1e-15)


def test_significance_saturates_rather_than_exceeding_one(contract):
    movement = replace(_movement(GOV_TOTAL, contract), z_score=40.0, stat_component=None)
    assert statistical_significance(movement, contract).value == 1.0


def test_significance_raises_if_it_disagrees_with_stage_2(contract):
    """Two different significance numbers inside one insight is a bug, not a rounding issue."""
    movement = replace(_movement(GOV_TOTAL, contract), stat_component=0.123)
    with pytest.raises(AssertionError, match="stage 5 scored"):
        statistical_significance(movement, contract)


def test_data_completeness_is_recomputed_by_hand_in_sql(gov_total, contract):
    """Every completeness term re-derived with DuckDB over the parquet, then reweighted.

    This is the one component Stage 5 measures itself, so it is the one that has to be
    checked against the mart rather than against another Python function.
    """
    require_gold()
    settings = contract.confidence.completeness
    pair = window_pair(GOV_TOTAL[0], contract=contract)
    start = pair.current_start.date().isoformat()
    end = pair.current_end.date().isoformat()
    row = duckdb.sql(
        f"""
        SELECT count(DISTINCT date)                       AS days,
               sum(total_orders)                          AS orders,
               sum(orders_missing_delivery_time
                   + orders_missing_payment
                   + orders_unknown_segment)              AS order_defects,
               sum(marketing_cells_total)                 AS mk_cells,
               sum(marketing_cells_missing
                   + marketing_cells_invalid)             AS mk_defects,
               sum(CASE WHEN day_of_week   IS NOT NULL THEN 1 ELSE 0 END)
                 + sum(CASE WHEN week_of_month IS NOT NULL THEN 1 ELSE 0 END) AS calendar_cells
        FROM read_parquet('{KPI_MONITOR_PATH.as_posix()}')
        WHERE grain = 'total' AND date BETWEEN DATE '{start}' AND DATE '{end}'
        """
    ).fetchone()
    days, orders, order_defects, mk_cells, mk_defects, calendar_cells = row

    expected = {
        "orders_cell_days": days / pair.window_days,
        "orders_field_defects": 1 - order_defects / (orders * 3),
        "marketing_cells": 1 - mk_defects / mk_cells,
        "calendar_context": calendar_cells / (pair.window_days * 2),
    }
    weights = {term.name: term.weight for term in settings.terms}
    assert set(weights) == set(expected), "the contract's term names moved; update the SQL"

    component = gov_total.component("data_completeness")
    by_hand = sum(weights[name] * value for name, value in expected.items())
    assert component.value == pytest.approx(by_hand, abs=1e-12)
    for term in component.detail["terms"]:
        # `detail` rounds to 6dp for the payload; the component value itself is exact above.
        assert term["value"] == pytest.approx(expected[term["name"]], abs=1e-6)


def test_driver_agreement_and_retrieval_relevance_are_passed_through_unchanged(contract):
    """Stage 5 must not re-derive Stage 3's agreement or Stage 4's relevance."""
    require_gold()
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    movement = _movement(CONTRADICTION, contract)
    record = analyse(as_of, kpi, cell, movement=movement, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)

    assert driver_agreement(record, contract).value == pytest.approx(record.driver_agreement)
    assert retrieval_relevance(result, contract).value == pytest.approx(
        result.retrieval_relevance
    )
    # The boilerplate discount is Stage 4's job and must already be inside that number.
    assert "low_signal" not in inspect.getsource(retrieval_relevance)


# ---------------------------------------------------------------------------------------
# ACCEPTANCE 2 — the incomplete-data case abstains, with no LLM call
# ---------------------------------------------------------------------------------------


def test_the_incomplete_data_case_abstains_below_the_contract_floor(
    incomplete_window, contract
):
    """The panel's first day: one of seven window days present, so the term collapses."""
    completeness = incomplete_window.component("data_completeness")
    coverage = next(
        term for term in completeness.detail["terms"] if term["basis"] == "cell_day_coverage"
    )
    assert coverage["observed_days"] == 1
    assert coverage["expected_days"] == contract.analysis.window_days
    assert completeness.value < 1.0

    assert incomplete_window.score < contract.confidence.thresholds.low
    assert incomplete_window.band == "LOW"
    assert decide(incomplete_window, contract).action == "abstain"


def test_the_abstention_text_comes_from_the_contract_and_names_the_gap(
    incomplete_window, contract
):
    decision = decide(incomplete_window, contract)
    template = contract.confidence.abstention_template

    assert decision.abstained is True
    assert decision.template_source is not None
    # The fixed halves of the template survive verbatim; the placeholder is filled.
    head = template.split("{weak_components}")[0].strip()
    tail = template.split("{weak_components}")[1].strip().lstrip(".").strip()
    assert head in decision.text
    assert tail in decision.text
    assert "{weak_components}" not in decision.text
    assert "no LLM call was made" in decision.text
    # §7 requires the weak component be *named*, not merely counted. Case-insensitive because
    # the template opens a sentence with the placeholder, so the first phrase is capitalised.
    reasons = weak_component_reasons(incomplete_window)
    assert reasons
    assert all(reason.lower() in decision.text.lower() for reason in reasons)
    assert len(decision.weak_components) >= 1


def test_the_llm_guard_raises_rather_than_letting_a_call_through(incomplete_window, contract):
    decision = decide(incomplete_window, contract)
    assert decision.llm_calls_permitted == 0
    with pytest.raises(PermissionError, match="no LLM call is permitted"):
        require_llm_permitted(decision)


def test_a_generated_insight_gets_exactly_the_contracts_call_budget(gov_total, contract):
    decision = decide(gov_total, contract)
    assert decision.abstained is False
    assert decision.llm_calls_permitted == contract.llm.max_calls_per_insight == 1
    assert require_llm_permitted(decision) == 1


def test_withholding_marketing_cells_lowers_completeness_by_the_contract_weight(
    contract, monkeypatch
):
    """Injected incompleteness must move the term by exactly its declared weight.

    The real marts are near-complete at the monitor grains, which is a property of this
    dataset rather than of the formula. Withholding cells is how the formula's response is
    proved without waiting for bad data to appear.
    """
    require_gold()
    movement = _movement(GOV_TOTAL, contract)
    pair = window_pair(GOV_TOTAL[0], contract=contract)
    settings = contract.confidence.completeness
    term = next(t for t in settings.terms if t.basis == "reported_cell_ratio")

    before = data_completeness(movement, pair, contract)
    frame = cell_rows(settings.mart, movement.grain, movement.dimensions).copy()
    window = (frame.date >= pair.current_start) & (frame.date <= pair.current_end)
    total_cells = float(frame.loc[window, term.cells_total_column].sum())
    frame.loc[window, term.defect_columns[0]] = (
        frame.loc[window, term.defect_columns[0]] + 1
    )
    spoiled = int(window.sum())

    monkeypatch.setattr(scoring_module, "_load_mart", lambda name: frame)
    after = data_completeness(movement, pair, contract)

    expected_drop = term.weight * (spoiled / total_cells)
    assert before.value - after.value == pytest.approx(expected_drop, abs=1e-12)
    assert after.value < before.value


def test_a_term_that_cannot_be_measured_is_renormalised_and_reported(contract, monkeypatch):
    """Zero orders in the window makes `defect_share` undefined; its weight redistributes."""
    require_gold()
    movement = _movement(GOV_TOTAL, contract)
    pair = window_pair(GOV_TOTAL[0], contract=contract)
    settings = contract.confidence.completeness
    term = next(t for t in settings.terms if t.basis == "defect_share")

    frame = cell_rows(settings.mart, movement.grain, movement.dimensions).copy()
    frame[term.volume_column] = 0
    monkeypatch.setattr(scoring_module, "_load_mart", lambda name: frame)

    component = data_completeness(movement, pair, contract)
    assert term.name in component.detail["unmeasured_terms"]
    assert component.available is True
    # The remaining three terms are all 1.0 on this window, so renormalising gives 1.0 —
    # not the 0.8 that silently treating the missing term as zero would give.
    assert component.value == pytest.approx(1.0, abs=1e-12)
    assert f"renormalised over {1 - term.weight:g}" in component.basis


# ---------------------------------------------------------------------------------------
# Unavailable is not the same as zero
# ---------------------------------------------------------------------------------------


def test_an_unmeasurable_component_is_flagged_named_and_contributes_nothing(
    sparse_history, contract
):
    significance = sparse_history.component("statistical_significance")
    assert significance.available is False
    assert significance.value == 0.0
    assert significance.weighted == 0.0
    assert "insufficient_history" in significance.basis
    assert [c.name for c in sparse_history.unavailable] == ["statistical_significance"]
    assert any("could not be measured" in flag for flag in sparse_history.flags)
    # And it is always weak, whatever the threshold says, because nothing was measured.
    strict = _with_confidence(contract, weak_component_threshold=0.01)
    assert significance in sparse_history.weak(strict)


def test_a_missing_stage_leaves_its_component_unavailable_rather_than_absent(contract):
    """Stage 4 not having run must not quietly vanish from the formula."""
    require_gold()
    movement = _movement(GOV_TOTAL, contract)
    assessment = score(movement, driver_record=None, retrieval=None, contract=contract)

    assert [c.name for c in assessment.components] == list(COMPONENT_ORDER)
    for name in ("driver_agreement", "retrieval_relevance"):
        component = assessment.component(name)
        assert component.available is False
        assert component.value == 0.0
        assert "was not run" in component.basis
    assert assessment.raw_score == pytest.approx(
        sum(
            c.weighted
            for c in assessment.components
            if c.name in ("statistical_significance", "data_completeness")
        )
    )


def test_scoring_needs_at_least_one_upstream_stage(contract):
    with pytest.raises(ValueError, match="at least a stage 2 movement"):
        score(None, contract=contract)


# ---------------------------------------------------------------------------------------
# Sparse history
# ---------------------------------------------------------------------------------------


def test_a_young_cell_is_flagged_sparse_and_widens_uncertainty(sparse_history, contract):
    history = sparse_history.history
    assert history is not None and history.sparse is True
    assert history.observed_days < contract.analysis.sparse_history_days
    assert str(history.observed_days) in history.reason

    decision = decide(sparse_history, contract)
    assert decision.widen_uncertainty is contract.confidence.sparse_history_policy.widen_uncertainty
    assert any("limited history" in caveat for caveat in decision.caveats)


def test_a_mature_cell_is_not_flagged_sparse(contract):
    movement = _movement(GOV_TOTAL, contract)
    history = check_history(movement, contract)
    assert history.sparse is False
    assert history.observed_days >= contract.analysis.sparse_history_days


def test_the_sparse_cap_cannot_rescue_a_low_score(sparse_history, contract):
    """A cap is a ceiling. On an abstaining movement it must change nothing."""
    cap = next(
        c for c in sparse_history.caps_applied if c["policy"] == "sparse_history_policy"
    )
    assert cap["binding"] is False
    assert sparse_history.score == pytest.approx(sparse_history.raw_score)
    assert sparse_history.score < contract.confidence.thresholds.low
    assert decide(sparse_history, contract).action == "abstain"
    assert cap["cap_at"] > sparse_history.score  # the cap was above it and still not applied


# ---------------------------------------------------------------------------------------
# Contradictions
# ---------------------------------------------------------------------------------------


def test_the_real_contradiction_is_detected_and_caps_the_score(contradiction_case, contract):
    """§7's own example, on real data: a campaign memo against a flat spend measurement."""
    contradictions = contradiction_case.contradictions
    assert contradictions, "the 2026-09-18 orders_count contradiction stopped firing"
    marketing = [c for c in contradictions if c.driver == "marketing_spend"]
    assert marketing, [c.driver for c in contradictions]
    conflict = marketing[0]

    assert conflict.event_type.startswith("EVT")
    assert conflict.similarity >= contract.retrieval.min_similarity_to_cite
    assert conflict.kind == "quantified_flat"
    assert conflict.matched_terms
    assert all(
        term.lower() in " ".join(t.lower() for t in contract.driver("marketing_spend").evidence_terms)
        for term in conflict.matched_terms
    )

    policy = contract.confidence.contradiction_policy
    cap = next(c for c in contradiction_case.caps_applied if c["policy"] == "contradiction_policy")
    assert cap["binding"] is True
    assert contradiction_case.raw_score > policy.cap_at
    assert contradiction_case.score == pytest.approx(policy.cap_at)
    assert contradiction_case.band == "MEDIUM"
    # The conflict must reach the narrative layer, not just the log.
    decision = decide(contradiction_case, contract)
    assert decision.caveat_required is True
    assert any("conflicting evidence" in caveat for caveat in decision.caveats)


def test_a_non_citable_document_cannot_contradict_anything(contradiction_case, contract):
    """Below `min_similarity_to_cite` Stage 4 says do not quote it — so it is not evidence."""
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    record = analyse(as_of, kpi, cell, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)
    assert detect_contradictions(record, result, contract), "baseline case must fire"

    for document in result.documents:
        document.citable = False
    assert detect_contradictions(record, result, contract) == []


def test_boilerplate_cannot_contradict_a_measurement(contract):
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.chunker import LOW_SIGNAL
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    record = analyse(as_of, kpi, cell, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)
    for document in result.documents:
        document.signal_class = LOW_SIGNAL
    assert detect_contradictions(record, result, contract) == []


def test_a_driver_that_did_move_is_not_a_contradiction(contradiction_case, contract):
    """If both sources agree something moved, there is nothing to flag."""
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    record = analyse(as_of, kpi, cell, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)
    floor = contract.confidence.contradiction_policy.flat_contribution_pct

    for claim in record.top_drivers:
        if claim.driver == "marketing_spend":
            claim.contribution_pct = floor * 100.0
    remaining = [c.driver for c in detect_contradictions(record, result, contract)]
    assert "marketing_spend" not in remaining


def test_an_evidence_only_driver_is_never_reported_as_contradicted(contract):
    """`competitor_activity` has no measurement, so no document can contradict it."""
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    record = analyse(as_of, kpi, cell, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)
    # Give every document the competitor vocabulary outright.
    terms = " ".join(contract.driver("competitor_activity").evidence_terms)
    for document in result.documents:
        document.text = f"{document.text} {terms}"
        document.citable = True
    drivers = {c.driver for c in detect_contradictions(record, result, contract)}
    assert "competitor_activity" not in drivers


def test_a_structural_driver_is_only_contradicted_when_quantified_flat(contract):
    """The drill-down names one dimension by design; the others are not claims of flatness."""
    require_index(contract)
    from src.analytics.drivers import analyse
    from src.rag.retrieve import retrieve

    as_of, kpi, cell = CONTRADICTION
    record = analyse(as_of, kpi, cell, contract=contract)
    result = retrieve(as_of, kpi, dimensions=cell, driver_record=record, contract=contract)
    quantified = {claim.driver for claim in record.top_drivers}

    for conflict in detect_contradictions(record, result, contract):
        if contract.driver(conflict.driver).is_structural:
            assert conflict.kind == "quantified_flat"
            assert conflict.driver in quantified


def test_no_contradiction_without_both_upstream_stages(contract):
    assert detect_contradictions(None, None, contract) == []


# ---------------------------------------------------------------------------------------
# Bands, and the fact that they come from the contract
# ---------------------------------------------------------------------------------------


def test_band_boundaries_are_inclusive_at_the_contracts_thresholds(contract):
    thresholds = contract.confidence.thresholds
    assert confidence_band(thresholds.high, contract) == "HIGH"
    assert confidence_band(thresholds.high - 1e-9, contract) == "MEDIUM"
    assert confidence_band(thresholds.low, contract) == "MEDIUM"
    assert confidence_band(thresholds.low - 1e-9, contract) == "LOW"


def test_changing_the_contracts_weights_changes_the_score(gov_total, contract):
    """The strong form of "no constants in code": retune the contract, the score follows."""
    require_gold()
    movement = _movement(GOV_TOTAL, contract)
    flipped = contract.confidence.weights.model_copy(
        update={
            "statistical_significance": 0.20,
            "data_completeness": 0.20,
            "driver_agreement": 0.20,
            "retrieval_relevance": 0.40,
        }
    )
    retuned = _with_confidence(contract, weights=flipped)
    after = score(movement, contract=retuned)
    expected = sum(
        getattr(flipped, c.name) * c.value for c in after.components
    )
    assert after.raw_score == pytest.approx(expected, abs=1e-12)
    assert after.raw_score != pytest.approx(gov_total.raw_score)


def test_changing_the_contracts_thresholds_moves_the_band(gov_total, contract):
    thresholds = contract.confidence.thresholds.model_copy(
        update={"high": 0.05, "low": 0.01}
    )
    generous = _with_confidence(contract, thresholds=thresholds)
    assert confidence_band(gov_total.score, generous) == "HIGH"

    strict = _with_confidence(
        contract, thresholds=contract.confidence.thresholds.model_copy(
            update={"high": 0.99, "low": 0.98}
        )
    )
    assert confidence_band(gov_total.score, strict) == "LOW"
    assert decide(
        score(_movement(GOV_TOTAL, contract), contract=strict), strict
    ).action == "abstain"


def test_changing_the_completeness_weights_changes_the_component(contract):
    require_gold()
    movement = _movement(INCOMPLETE_WINDOW, contract)
    pair = window_pair(INCOMPLETE_WINDOW[0], contract=contract)
    base = data_completeness(movement, pair, contract)

    settings = contract.confidence.completeness
    # Put all the weight on the term that collapsed, and the component must collapse with it.
    terms = [
        term.model_copy(update={"weight": 1.0 if term.basis == "cell_day_coverage" else 0.0})
        for term in settings.terms
    ]
    reweighted = _with_confidence(
        contract, completeness=settings.model_copy(update={"terms": terms})
    )
    after = data_completeness(movement, pair, reweighted)
    coverage = next(
        t for t in base.detail["terms"] if t["basis"] == "cell_day_coverage"
    )
    # The per-term values in `detail` are rounded to 6dp for the JSON payload, so this is a
    # 6dp comparison by construction rather than by tolerance shopping.
    assert after.value == pytest.approx(coverage["value"], abs=1e-6)
    assert after.value < base.value


# ---------------------------------------------------------------------------------------
# Caps, generally
# ---------------------------------------------------------------------------------------


def test_every_cap_is_a_ceiling_never_a_floor(
    gov_total, contradiction_case, incomplete_window, sparse_history
):
    for assessment in (gov_total, contradiction_case, incomplete_window, sparse_history):
        assert assessment.score <= assessment.raw_score + 1e-12
        for cap in assessment.caps_applied:
            assert cap["score_after"] <= cap["score_before"] + 1e-12
            assert cap["binding"] == (cap["score_after"] < cap["score_before"])


def test_a_cap_lands_in_the_medium_band_by_construction(contract):
    """The contract validator's promise: a cap can neither abstain nor stay confident."""
    thresholds = contract.confidence.thresholds
    for policy in (
        contract.confidence.contradiction_policy,
        contract.confidence.sparse_history_policy,
    ):
        assert thresholds.low <= policy.cap_at < thresholds.high
        assert confidence_band(policy.cap_at, contract) == "MEDIUM"


# ---------------------------------------------------------------------------------------
# The decision, and what it hands to Stage 6
# ---------------------------------------------------------------------------------------


def test_the_medium_band_requires_caveats_that_name_real_numbers(gov_total, contract):
    decision = decide(gov_total, contract)
    assert gov_total.band == "MEDIUM"
    assert decision.action == "generate_with_caveats"
    assert decision.caveat_required is True
    assert decision.caveats
    for reason in weak_component_reasons(gov_total, contract):
        assert reason in decision.caveats


def test_every_weak_component_gets_a_reason_in_its_own_terms(
    gov_total, contradiction_case, incomplete_window, sparse_history, contract
):
    for assessment in (gov_total, contradiction_case, incomplete_window, sparse_history):
        weak = assessment.weak(contract)
        reasons = weak_component_reasons(assessment, contract)
        assert len(reasons) == len(weak)
        assert all(reason and not reason.endswith(".") for reason in reasons)
        # Weakest first, so a truncated caveat list keeps the worst problem.
        assert [c.value for c in weak] == sorted(c.value for c in weak)


def test_a_confident_assessment_needs_no_caveats(contract):
    """Synthesised from a real movement with every component at full strength."""
    require_gold()
    movement = _movement(GOV_TOTAL, contract)
    assessment = score(movement, contract=contract)
    for component in assessment.components:
        component.value = 1.0
        component.available = True
    assessment.raw_score = sum(c.weighted for c in assessment.components)
    assessment.score = assessment.raw_score
    assessment.history = check_history(movement, contract)
    assessment.band = confidence_band(assessment.score, contract)

    decision = decide(assessment, contract)
    assert assessment.raw_score == pytest.approx(1.0)
    assert decision.action == "generate_confident"
    assert decision.caveat_required is False
    assert decision.weak_components == []
    assert decision.text is None


def test_the_assessment_and_decision_serialise_as_strict_json(
    contradiction_case, incomplete_window, contract
):
    """NaN is not JSON. A payload for the API and the LLM must be clean without coercion."""
    for assessment in (contradiction_case, incomplete_window):
        payload = {
            "confidence": assessment.as_dict(),
            "decision": decide(assessment, contract).as_dict(),
        }
        text = json.dumps(payload, allow_nan=False)
        restored = json.loads(text)
        assert restored["confidence"]["confidence_band"] in ("HIGH", "MEDIUM", "LOW")
        assert len(restored["confidence"]["components"]) == 4
        assert "NaN" not in text and "Infinity" not in text


def test_the_payload_carries_the_lineage_a_judge_would_ask_for(gov_total):
    payload = gov_total.as_dict()
    assert payload["window"]["current_window"] and payload["window"]["prior_window"]
    for component in payload["components"]:
        assert component["source_stage"], component["component"]
        assert component["basis"]
    assert payload["formula"]


# ---------------------------------------------------------------------------------------
# No LLM anywhere in this stage
# ---------------------------------------------------------------------------------------


def test_stage_5_never_calls_an_llm():
    """CLAUDE.md §2: deciding whether evidence is strong enough is a formula, not an opinion."""
    for module in (scoring_module, abstain_module):
        source = inspect.getsource(module)
        for forbidden in ("anthropic", "Anthropic", "messages.create", "openai"):
            assert forbidden not in source, f"{module.__name__} references {forbidden}"


def test_no_confidence_number_is_hardcoded_in_the_stage_5_modules(raw_contract):
    """The contract's own values must not appear as literals in the modules that read them."""
    settings = raw_contract["confidence"]
    literals = {
        *(str(value) for value in settings["weights"].values()),
        str(settings["thresholds"]["high"]),
        str(settings["thresholds"]["low"]),
        str(settings["weak_component_threshold"]),
        str(settings["contradiction_policy"]["cap_at"]),
        *(str(term["weight"]) for term in settings["completeness"]["terms"]),
    }
    for module in (scoring_module, abstain_module):
        # The module docstring quotes §7's formula verbatim, which is the point of it, and
        # comments cite contract values on purpose. Executable lines may not.
        body = inspect.getsource(module).replace(module.__doc__ or "", "")
        source = "\n".join(
            line for line in body.splitlines() if not line.lstrip().startswith("#")
        )
        for literal in literals:
            assert f"= {literal}" not in source, (
                f"{module.__name__} assigns {literal}, which is a contract value"
            )
