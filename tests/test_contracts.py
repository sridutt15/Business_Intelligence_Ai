"""Phase 0 acceptance tests for the semantic contract.

Two halves, and the second matters more than the first:

- the real `contracts/kpi_contracts.yaml` validates and matches the schema-inspected data
- the validator *rejects* broken contracts

A validator that accepts everything would pass the first half. Each `test_rejects_*` case
mutates one field of the real contract and asserts the loader refuses it, which is the
only way to show the guard rails are load-bearing.

Run:  py -3 -m pytest tests/test_contracts.py -q
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from src.contracts import (
    CONTRACT_PATH,
    KpiContract,
    load_contract,
    validate_against_filesystem,
)

RAW: dict[str, Any] = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def mutated(**changes: Any) -> dict[str, Any]:
    """Deep-copy the real contract and apply a nested mutation via dotted paths."""
    data = copy.deepcopy(RAW)
    for dotted, value in changes.items():
        *parents, leaf = dotted.split(".")
        node = data
        for key in parents:
            node = node[key]
        if value is ...:
            del node[leaf]
        else:
            node[leaf] = value
    return data


def expect_rejected(data: dict[str, Any], *, because: str) -> None:
    with pytest.raises(ValidationError) as caught:
        KpiContract.model_validate(data)
    assert because in str(caught.value), (
        f"rejected, but not for the expected reason {because!r}:\n{caught.value}"
    )


# ------------------------------------------------------------------ the real contract


def test_real_contract_validates():
    contract = load_contract()
    assert contract.version == "1.0.0"


def test_real_contract_source_files_all_exist():
    assert validate_against_filesystem(load_contract()) == []


def test_kpi_count_inside_the_briefs_required_range():
    # Minimum Prototype Expectation 1: "three to five connected KPIs".
    assert 3 <= len(load_contract().kpis) <= 5


def test_three_personas_with_distinct_region_scopes():
    # Expectation 3: at least two personas receiving different narratives.
    personas = load_contract().personas
    assert len(personas) >= 2
    assert len({p.region_scope for p in personas.values()}) == len(personas)


def test_sources_span_at_least_three_refresh_cadences():
    # Expectation 1: "two or three data sources with different grains or refresh cadences".
    sources = load_contract().sources
    assert len({s.refresh_cadence for s in sources.values()}) >= 3
    assert len({s.grain for s in sources.values()}) >= 3


def test_every_kpi_declares_lineage_thresholds_and_access_control():
    # Expectation 2: the contract must carry definitions, calculations, drivers,
    # thresholds, lineage and access restrictions.
    contract = load_contract()
    for kpi_id, kpi in contract.kpis.items():
        assert kpi.formula, kpi_id
        assert kpi.lineage, kpi_id
        assert kpi.known_drivers, kpi_id
        assert kpi.materiality.statistical_z_threshold > 0, kpi_id
        assert set(kpi.access_control) == set(contract.personas), kpi_id


def test_monitor_grains_exclude_the_sparse_dimensions():
    # docs/DATA_DICTIONARY.md section 5: segment and customer_type are drill-down only,
    # because the median 4-dimension cell holds 2 orders/day.
    contract = load_contract()
    banned = {"restaurant_segment", "customer_type"}
    for kpi_id, kpi in contract.kpis.items():
        for grain in kpi.monitor_grains:
            assert not banned & set(grain), f"{kpi_id} monitors a too-sparse grain: {grain}"
    for grain in contract.analysis.monitor_grains:
        assert not banned & set(grain)


def test_drilldown_order_matches_the_given_investigation_logic():
    assert load_contract().analysis.drilldown_order == [
        "region",
        "restaurant_segment",
        "channel",
        "customer_type",
    ]


def test_canonical_dimension_values_match_the_inspected_data():
    contract = load_contract()
    assert contract.canonical_values("region") == ["North", "South", "East", "West"]
    assert set(contract.canonical_values("channel")) == {
        "Mobile App",
        "Website",
        "Partner Platform",
    }
    # Six order statuses, not the three the screenshot draft claimed.
    assert len(contract.canonical_values("order_status")) == 6
    assert "Picked Up" in contract.canonical_values("order_status")
    # Ten food categories: Chinese and Burger were missing from the draft.
    assert len(contract.canonical_values("food_category")) == 10
    assert {"Chinese", "Burger"} <= set(contract.canonical_values("food_category"))


def test_frontline_persona_cannot_see_financial_kpis_or_columns():
    # Expectation 7 / Stage 7: the role-based entitlement rules.
    contract = load_contract()
    frontline = contract.persona("frontline")
    assert "gov" in frontline.hidden_kpis
    assert "aov" in frontline.hidden_kpis
    assert set(contract.financial_columns) <= set(frontline.hidden_columns)
    assert frontline.cross_region_comparison is False

    executive = contract.persona("executive")
    assert executive.hidden_columns == []
    assert executive.cross_region_comparison is True


def test_unmeasurable_driver_is_evidence_only():
    # The integrity guard: nothing in this dataset measures competitor activity, so it may
    # never be handed a numeric contribution.
    competitor = load_contract().driver("competitor_activity")
    assert competitor.evidence_only is True
    assert competitor.method == "retrieval_only"
    assert competitor.measurable_from == ["business_documents"]


def test_exactly_one_llm_call_per_insight_and_an_unsuffixed_model_id():
    llm = load_contract().llm
    assert llm.max_calls_per_insight == 1
    assert llm.model == "claude-haiku-4-5"
    assert llm.pricing.input_per_mtok > 0 and llm.pricing.output_per_mtok > 0


def test_accessors_raise_informative_errors():
    contract = load_contract()
    with pytest.raises(KeyError, match="unknown KPI"):
        contract.kpi("revenue")
    with pytest.raises(KeyError, match="unknown persona"):
        contract.persona("intern")
    with pytest.raises(KeyError, match="unknown driver"):
        contract.driver("vibes")


# ---------------------------------------------------- the validator rejects bad input


def test_rejects_unknown_key():
    expect_rejected(mutated(**{"analysis.baselinedays": 28}), because="Extra inputs")


def test_rejects_confidence_weights_that_do_not_sum_to_one():
    expect_rejected(
        mutated(**{"confidence.weights.driver_agreement": 0.40}),
        because="confidence weights sum to",
    )


def test_rejects_materiality_weights_that_do_not_sum_to_one():
    expect_rejected(
        mutated(**{"materiality.weights.business": 0.9}),
        because="materiality weights sum to",
    )


def test_rejects_unknown_driver_reference():
    expect_rejected(
        mutated(**{"kpis.gov.known_drivers": ["volume_orders", "moon_phase"]}),
        because="unknown driver 'moon_phase'",
    )


def test_rejects_unknown_dimension_in_monitor_grain():
    expect_rejected(
        mutated(**{"kpis.gov.monitor_grains": [["region"], ["weather"]]}),
        because="unknown dimension 'weather'",
    )


def test_rejects_persona_visibility_conflicting_with_kpi_access_control():
    # gov is hidden from frontline in personas; flip only the KPI-level rule.
    data = mutated()
    data["kpis"]["gov"]["access_control"]["frontline"]["visible"] = True
    expect_rejected(data, because="visibility conflict")


def test_rejects_kpi_missing_a_persona_access_rule():
    data = mutated()
    del data["kpis"]["gov"]["access_control"]["frontline"]
    expect_rejected(data, because="missing rule for persona 'frontline'")


def test_rejects_persona_that_ignores_a_kpi_entirely():
    data = mutated()
    data["personas"]["executive"]["visible_kpis"] = ["gov"]
    expect_rejected(data, because="neither visible nor hidden")


def test_rejects_financial_column_left_visible_to_a_scoped_persona():
    data = mutated()
    data["personas"]["regional_manager"]["hidden_columns"] = ["discount_amount"]
    expect_rejected(data, because="missing financial column")


def test_rejects_more_than_one_llm_call_per_insight():
    expect_rejected(
        mutated(**{"llm.max_calls_per_insight": 2}), because="max_calls_per_insight must be 1"
    )


def test_rejects_date_suffixed_model_id():
    # ARCHITECTURE_SPEC.md section 8 still shows this form; the current API rejects it.
    expect_rejected(
        mutated(**{"llm.model": "claude-haiku-4-5-20251001"}), because="carries a date suffix"
    )


def test_rejects_evidence_only_driver_routed_through_a_numeric_method():
    data = mutated()
    data["drivers"]["competitor_activity"]["method"] = "ols_regression"
    expect_rejected(data, because="evidence_only driver must use method 'retrieval_only'")


def test_rejects_confidence_cap_outside_the_medium_band():
    # A cap of 0.2 would trigger abstention rather than force a caveated narrative.
    expect_rejected(
        mutated(**{"confidence.contradiction_policy.cap_at": 0.2}),
        because="to land in the medium band",
    )


def test_rejects_abstention_template_without_its_placeholder():
    expect_rejected(
        mutated(**{"confidence.abstention_template": "Not enough evidence."}),
        because="{weak_components} placeholder",
    )


def test_rejects_band_thresholds_in_the_wrong_order():
    expect_rejected(mutated(**{"confidence.thresholds.low": 0.9}), because="must be below high")


def test_rejects_too_many_kpis():
    data = mutated()
    for extra in ("kpi_six", "kpi_seven"):
        data["kpis"][extra] = copy.deepcopy(RAW["kpis"]["gov"])
    expect_rejected(data, because="the brief requires 3-5")


def test_rejects_orphaned_driver():
    data = mutated()
    data["drivers"]["astrology"] = copy.deepcopy(RAW["drivers"]["volume_orders"])
    expect_rejected(data, because="not referenced by any KPI")


def test_rejects_impossible_baseline_window():
    expect_rejected(
        mutated(**{"analysis.min_baseline_observations": 400}),
        because="exceeds baseline_days",
    )


# ------------------------------------------------- Stage 5 additions (Phase 6)


def test_rejects_completeness_weights_that_do_not_sum_to_one():
    data = mutated()
    data["confidence"]["completeness"]["terms"][0]["weight"] = 0.9
    expect_rejected(data, because="completeness term weights sum to")


def test_rejects_a_completeness_basis_missing_the_columns_it_needs():
    data = mutated()
    term = next(
        t for t in data["confidence"]["completeness"]["terms"] if t["basis"] == "defect_share"
    )
    del term["volume_column"]
    expect_rejected(data, because="requires ['volume_column']")


def test_rejects_completeness_columns_a_basis_never_reads():
    """A leftover column list means the basis was changed and the columns were not."""
    data = mutated()
    term = next(
        t
        for t in data["confidence"]["completeness"]["terms"]
        if t["basis"] == "cell_day_coverage"
    )
    term["required_columns"] = ["day_of_week"]
    expect_rejected(data, because="which that basis never reads")


def test_rejects_a_completeness_source_that_is_not_a_declared_source():
    data = mutated()
    data["confidence"]["completeness"]["terms"][0]["source"] = "spreadsheet_from_finance"
    expect_rejected(data, because="unknown source 'spreadsheet_from_finance'")


def test_rejects_duplicate_completeness_term_names():
    data = mutated()
    terms = data["confidence"]["completeness"]["terms"]
    terms[1]["name"] = terms[0]["name"]
    expect_rejected(data, because="duplicate completeness term name")


def test_rejects_a_weak_component_threshold_at_the_confident_ceiling():
    expect_rejected(
        mutated(**{"confidence.weak_component_threshold": 0.85}),
        because="must be below thresholds.high",
    )


def test_rejects_a_measurable_driver_with_no_evidence_terms():
    """Without them Stage 5 can never detect a document that contradicts the measurement."""
    data = mutated()
    data["drivers"]["marketing_spend"]["evidence_terms"] = []
    expect_rejected(data, because="must declare evidence_terms")


def test_rejects_a_blank_evidence_term():
    data = mutated()
    data["drivers"]["marketing_spend"]["evidence_terms"] = ["campaign", "  "]
    expect_rejected(data, because="must not contain blank terms")


def test_the_sparse_history_policy_cannot_borrow_the_contradiction_matching_rule():
    """Two policies, two shapes: a matching rule on the sparse block would be inert."""
    data = mutated()
    data["confidence"]["sparse_history_policy"]["match_basis"] = "driver_evidence_terms"
    expect_rejected(data, because="Extra inputs are not permitted")


# ------------------------------------------------- Stage 7 additions (Phase 7)
#
# The access policy is the only block where a validation gap becomes a security gap: a
# malformed derivation does not crash, it quietly narrows the deny-set. Each test below is
# a way the contract could describe a leak it then fails to close.


def a_derivation(**overrides: Any) -> dict[str, Any]:
    """A well-formed derivation, so each test varies exactly one thing."""
    return {
        "target": "gov",
        "inputs": ["total_order_value", "cancelled_order_value"],
        "basis": "difference",
        "verified": "synthetic fixture",
    } | overrides


def test_rejects_the_same_reconstruction_route_declared_twice():
    """Harmless in effect, but it doubles a reason string and hides a copy-paste slip."""
    data = mutated()
    data["access_policy"]["column_derivations"].append(a_derivation())
    expect_rejected(data, because="declares the same route to 'gov' twice")


def test_rejects_a_derivation_cycle():
    """The closure walks to a fixed point; a cycle in the contract is an infinite regress."""
    data = mutated()
    data["access_policy"]["column_derivations"].append(
        a_derivation(target="total_order_value", inputs=["gov", "orders_count"], basis="sum")
    )
    expect_rejected(data, because="cycle through")


def test_rejects_a_cut_that_is_not_one_of_the_inputs():
    """Cutting a column outside the identity leaves every input in place — a silent no-op."""
    data = mutated()
    data["access_policy"]["column_derivations"][0]["cut"] = ["orders_count"]
    expect_rejected(data, because="cut columns that are not inputs")


def test_rejects_a_derivation_of_a_column_from_itself():
    data = mutated()
    data["access_policy"]["column_derivations"][0]["inputs"] = ["gov", "orders_count"]
    expect_rejected(data, because="lists itself as an input")


def test_rejects_declared_derivations_while_the_closure_is_switched_off():
    """The worst configuration: measured leaks on record, and nothing acting on them."""
    data = mutated()
    data["access_policy"]["derivation_closure"] = False
    expect_rejected(data, because="derivation_closure is false")


def test_rejects_a_derivation_whose_target_no_persona_is_denied():
    """An identity reaching a universally visible column closes nothing.

    `unique_customers` is visible to every persona and is not an input to any other route,
    so nothing the closure does could ever consult this rule.
    """
    data = mutated()
    data["access_policy"]["column_derivations"].append(
        a_derivation(
            target="unique_customers", inputs=["orders_count", "cancellation_rate"],
            basis="sum",
        )
    )
    expect_rejected(data, because="is never denied to any persona")


def test_accepts_a_derivation_reachable_only_through_another_derivation():
    """The mirror of the test above — reachability is transitive, not just direct.

    `orders_count` is visible to every persona, so a direct reading would call a route to it
    dead weight. But it is an input to the `aov` identity, and `aov` is denied to frontline,
    so the closure can reach `orders_count` and a route to it would have to be shut.
    """
    data = mutated()
    data["access_policy"]["column_derivations"].append(
        a_derivation(target="orders_count", inputs=["unique_customers"], basis="sum")
    )
    assert KpiContract.model_validate(data).access_policy.derivations_for("orders_count")


def test_rejects_a_min_exact_fraction_outside_the_useful_range():
    """A route reconstructing 0% of rows is not a route; above 1 is not a fraction."""
    for bad in (0, 1.5):
        data = mutated()
        data["access_policy"]["column_derivations"][0]["min_exact_fraction"] = bad
        with pytest.raises(ValidationError):
            KpiContract.model_validate(data)


def test_the_row_filter_basis_cannot_be_relaxed_to_something_the_code_does_not_do():
    """rbac.filter_frame only does dimension equality; any other value would be a fiction."""
    data = mutated(**{"access_policy.row_filter_basis": "fuzzy_match"})
    expect_rejected(data, because="row_filter_basis")


def test_a_missing_scope_dimension_cannot_be_configured_to_pass_silently():
    """Filtering on an absent column returns every row, so 'warn' would mean 'no filter'."""
    data = mutated(**{"access_policy.missing_dimension": "warn"})
    expect_rejected(data, because="missing_dimension")


def test_an_unresolvable_rule_cannot_be_configured_to_be_ignored():
    data = mutated(**{"access_policy.unresolvable": "skip"})
    expect_rejected(data, because="unresolvable")


def test_every_declared_hidden_column_is_a_real_column_name():
    """An inert deny-list entry looks like protection and provides none.

    This is the check that caught `order_value` in the frontline rule: a plausible name
    that no gold mart actually carries. Column names are compared against the union of the
    marts' columns, which is the same surface Stage 7 filters.
    """
    from src.ingestion.build_gold import read_gold

    real = set()
    for mart in ("kpi_daily", "kpi_marketing", "kpi_monitor"):
        real |= set(read_gold(mart).columns)

    contract = load_contract()
    for persona_id, persona in contract.personas.items():
        for column in persona.hidden_columns:
            assert column in real, (
                f"persona {persona_id!r} hides {column!r}, which no gold mart has; "
                f"the rule is inert"
            )
