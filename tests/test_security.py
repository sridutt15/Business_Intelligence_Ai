"""Phase 7 acceptance tests for Stage 7 — row/column entitlements.

The acceptance criterion in `docs/BUILD_PLAN.md` is that the same KPI and date returns
visibly different data to a regional manager and an executive, and that frontline never sees
`gov` / `aov` / financial columns. Those are the first two tests below and they run against
the real gold marts.

The rest of the file exists because passing that criterion does not make the filtering
*sufficient*. `gov` is exactly `total_order_value - cancelled_order_value` on all 66,528
rows of `kpi_daily`, so a frontline frame with `gov` merely dropped still contains GOV — it
just spells it differently. Most of what follows attacks the filtered frame rather than
inspecting it: reconstruct the hidden figure, and assert the attempt fails for want of a
column rather than passing for want of a test.

Run:  py -3 -m pytest tests/test_security.py -q
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from src.contracts import CONTRACT_PATH, KpiContract, load_contract
from src.ingestion.build_gold import read_gold
from src.security import rbac
from src.security.rbac import (
    AccessDecision,
    Principal,
    can_compare_regions,
    check_kpi_access,
    denied_columns,
    filter_frame,
    permitted_regions,
    scope_filters,
    visible_columns,
    visible_kpis,
)

# A date with rows at every grain, so the persona comparison is not an artefact of an empty
# slice. Pinned rather than "the latest date" so the assertions below stay reproducible.
AS_OF = pd.Timestamp("2025-10-20")
REGION = "North"
SEGMENT = "Quick Service"


@pytest.fixture(scope="module")
def contract() -> KpiContract:
    return load_contract()


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return read_gold("kpi_daily")


@pytest.fixture(scope="module")
def marketing() -> pd.DataFrame:
    return read_gold("kpi_marketing")


@pytest.fixture(scope="module")
def one_day(daily: pd.DataFrame) -> pd.DataFrame:
    day = daily[daily.date == AS_OF]
    assert len(day) > 0, f"no rows on {AS_OF.date()}; pick another pinned date"
    return day


@pytest.fixture(scope="module")
def raw_contract() -> dict:
    """The contract as YAML, bypassing src/contracts.py.

    Used where a test must not be able to agree with itself through a model default.
    """
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def _retuned(contract: KpiContract, **policy_changes) -> KpiContract:
    """A copy of the real contract with `access_policy` fields replaced. Models are frozen."""
    policy = contract.access_policy.model_copy(update=policy_changes)
    return contract.model_copy(update={"access_policy": policy})


EXEC = Principal("executive")
MANAGER = Principal("regional_manager", region=REGION)
FRONTLINE = Principal("frontline", region=REGION, segment=SEGMENT)


# ---------------------------------------------------------------------------------------
# AC1 — the same KPI and date returns visibly different data per persona
# ---------------------------------------------------------------------------------------


def test_manager_and_executive_get_different_rows_and_columns(one_day, contract):
    """The Phase 7 acceptance criterion, on real data for one real date."""
    exec_frame, exec_decision = filter_frame(one_day, EXEC, contract)
    mgr_frame, mgr_decision = filter_frame(one_day, MANAGER, contract)

    # Rows: the executive sees every region, the manager only their own.
    assert exec_decision.rows_out == len(one_day)
    assert 0 < mgr_decision.rows_out < exec_decision.rows_out
    assert set(exec_frame.region.unique()) > {REGION}
    assert set(mgr_frame.region.unique()) == {REGION}
    assert mgr_decision.row_filters == {"region": REGION}

    # Columns: the manager loses the financial columns and only those.
    assert exec_decision.columns_removed == []
    removed = set(mgr_decision.columns_removed)
    assert removed == set(contract.financial_columns) & set(one_day.columns)
    assert removed, "the financial columns are not in this mart; the test proves nothing"
    for column in removed:
        assert column not in mgr_frame.columns


def test_frontline_is_narrower_than_the_manager(one_day, contract):
    """Frontline is region x segment, so a strict subset of the manager's rows."""
    _, mgr_decision = filter_frame(one_day, MANAGER, contract)
    front_frame, front_decision = filter_frame(one_day, FRONTLINE, contract)

    assert 0 < front_decision.rows_out < mgr_decision.rows_out
    assert set(front_frame.region.unique()) == {REGION}
    assert set(front_frame.restaurant_segment.unique()) == {SEGMENT}
    assert front_decision.row_filters == {"region": REGION, "restaurant_segment": SEGMENT}
    assert len(front_frame.columns) < len(one_day.columns)


# ---------------------------------------------------------------------------------------
# AC2 — frontline never sees gov / aov / the financial columns
# ---------------------------------------------------------------------------------------


def test_frontline_never_sees_gov_aov_or_financial_columns(daily, marketing, contract):
    """The criterion's second half, over every mart that carries the columns."""
    forbidden = {"gov", "aov", *contract.financial_columns}
    for frame in (daily, marketing):
        scoped, _ = filter_frame(frame, FRONTLINE, contract, require_dimensions=False)
        leaked = forbidden & set(scoped.columns)
        assert not leaked, f"frontline still holds {sorted(leaked)}"


def test_frontline_keeps_every_kpi_it_is_entitled_to(one_day, contract):
    """The filter must not be a blunt instrument: the three visible KPIs survive."""
    scoped, _ = filter_frame(one_day, FRONTLINE, contract)
    for kpi_id in contract.persona("frontline").visible_kpis:
        assert kpi_id in scoped.columns, f"frontline lost entitled KPI {kpi_id!r}"


# ---------------------------------------------------------------------------------------
# The derivation closure — attack the filtered frame rather than inspecting it
# ---------------------------------------------------------------------------------------


def test_gov_really_is_reconstructible_so_the_closure_defends_something_real(daily):
    """Establish the threat before testing the defence, on all rows of the real mart."""
    rebuilt = daily.total_order_value - daily.cancelled_order_value
    assert np.allclose(daily.gov, rebuilt), "the leak this module closes does not exist"
    assert float((daily.gov - rebuilt).abs().max()) < 1e-9


def test_frontline_cannot_reconstruct_gov_from_what_it_is_left(one_day, contract):
    """The attack: subtract the two columns that equal GOV. It must fail for a missing key."""
    scoped, decision = filter_frame(one_day, FRONTLINE, contract)
    for column in ("total_order_value", "cancelled_order_value"):
        assert column not in scoped.columns
        with pytest.raises(KeyError):
            scoped[column]
    # And the audit record says why, rather than leaving it to be inferred.
    assert "total_order_value" in decision.columns_removed_by_closure
    assert "gov" in decision.columns_removed_by_closure["total_order_value"]


def test_frontline_cannot_reconstruct_campaign_spend_by_either_route(
    marketing, contract
):
    """Two independent routes to the same figure; closing one is not enough."""
    scoped, _ = filter_frame(marketing, FRONTLINE, contract, require_dimensions=False)
    routes = contract.access_policy.derivations_for("campaign_spend")
    assert len(routes) >= 2, "this test is only meaningful with more than one route"
    for route in routes:
        surviving = set(route.inputs) & set(scoped.columns)
        assert surviving != set(route.inputs), (
            f"every input of the {route.basis} route survived: {sorted(route.inputs)}"
        )


def test_the_closure_cuts_the_declared_column_and_not_its_collateral(contract):
    """`cut` is load-bearing: the narrow cut is taken, the wide one is not.

    Cutting `marketing_cells_total` would also break Stage 5's completeness measurement,
    which reads it as `confidence.completeness.terms[marketing_cells].cells_total_column`.
    """
    denied, _ = denied_columns("regional_manager", contract)
    assert "campaign_spend_excess" in denied
    assert "marketing_cells_total" not in denied
    assert "campaign_spend_baseline" not in denied

    term = next(
        t for t in contract.confidence.completeness.terms if t.name == "marketing_cells"
    )
    assert term.cells_total_column == "marketing_cells_total", (
        "the collateral this cut avoids has moved; re-check access_policy.cut"
    )
    assert term.cells_total_column not in denied


def test_closure_never_strips_a_column_the_persona_is_entitled_to(contract):
    """`aov = gov / orders_count`, but frontline must keep orders_count."""
    routes = contract.access_policy.derivations_for("aov")
    assert routes and "orders_count" in routes[0].inputs
    denied, _ = denied_columns("frontline", contract)
    assert "aov" in denied
    assert "orders_count" not in denied
    assert "orders_count" in contract.persona("frontline").visible_kpis


def test_closure_is_transitive_to_a_fixed_point(contract):
    """A synthetic chain: hiding the head must reach the tail, not stop one link in."""
    policy = contract.access_policy
    chain = [
        policy.column_derivations[0].model_copy(
            update={"target": "alpha", "inputs": ["beta", "delta"], "cut": []}
        ),
        policy.column_derivations[0].model_copy(
            update={"target": "beta", "inputs": ["gamma", "epsilon"], "cut": []}
        ),
    ]
    persona = contract.persona("frontline").model_copy(
        update={"hidden_columns": ["alpha"], "hidden_kpis": []}
    )
    retuned = _retuned(contract, column_derivations=chain).model_copy(
        update={"personas": {**contract.personas, "frontline": persona}}
    )
    denied, reasons = denied_columns("frontline", retuned)
    assert {"alpha", "beta", "delta", "gamma", "epsilon"} <= denied
    assert "alpha" in reasons["beta"]
    assert "beta" in reasons["gamma"], "the second link was not followed"


def test_an_unresolvable_rule_raises_instead_of_leaking(contract):
    """If every route input is a granted KPI, no cut exists. That must not pass quietly."""
    route = contract.access_policy.column_derivations[0].model_copy(
        update={
            "target": "gov",
            # Both inputs are KPIs frontline is entitled to, so nothing is cuttable.
            "inputs": ["orders_count", "cancellation_rate"],
            "cut": [],
        }
    )
    retuned = _retuned(contract, column_derivations=[route])
    with pytest.raises(PermissionError) as caught:
        denied_columns("frontline", retuned)
    message = str(caught.value)
    assert "gov" in message
    assert "reconstructible" in message
    assert "Fix the contract" in message


def test_disabling_the_closure_reopens_the_leak(one_day, contract):
    """Guards the guard: with closure off, the reconstruction columns come back.

    If this test ever passes with the closure *on*, the closure is not doing the work.
    """
    retuned = _retuned(contract, derivation_closure=False)
    scoped, decision = filter_frame(one_day, FRONTLINE, retuned)
    assert "total_order_value" in scoped.columns
    assert "cancelled_order_value" in scoped.columns
    assert decision.columns_removed_by_closure == {}
    rebuilt = scoped.total_order_value - scoped.cancelled_order_value
    assert rebuilt.notna().any(), "GOV would be recoverable, which is the point"


def test_visible_columns_agrees_with_the_frame_filter(one_day, contract):
    scoped, _ = filter_frame(one_day, FRONTLINE, contract)
    assert visible_columns(one_day.columns, "frontline", contract) == list(scoped.columns)


# ---------------------------------------------------------------------------------------
# Row scope is a mask, not a re-aggregation
# ---------------------------------------------------------------------------------------


def test_scoping_removes_rows_without_changing_the_numbers(daily, contract):
    """Two personas in the same meeting must read the same GOV for the same region."""
    exec_frame, _ = filter_frame(daily, EXEC, contract)
    mgr_frame, _ = filter_frame(daily, MANAGER, contract)
    exec_region = exec_frame[exec_frame.region == REGION]

    assert len(exec_region) == len(mgr_frame)
    assert exec_region.gov.sum() == pytest.approx(mgr_frame.gov.sum(), abs=0.01)
    assert exec_region.orders_count.sum() == mgr_frame.orders_count.sum()


def test_executive_receives_the_frame_untouched(one_day, contract):
    scoped, decision = filter_frame(one_day, EXEC, contract)
    assert list(scoped.columns) == list(one_day.columns)
    assert decision.rows_in == decision.rows_out == len(one_day)
    assert decision.row_filters == {}
    assert decision.kpis_denied == []


def test_an_empty_slice_is_reported_as_scope_not_as_a_data_gap(one_day, contract):
    """A principal whose slice has no rows must be distinguishable from missing data."""
    empty = one_day[one_day.region == "South"]
    _, decision = filter_frame(empty, MANAGER, contract)
    assert decision.rows_out == 0
    assert any("scope result" in note for note in decision.notes)


# ---------------------------------------------------------------------------------------
# Refusals — the enforcement points
# ---------------------------------------------------------------------------------------


def test_frontline_asking_for_gov_is_refused_with_a_reason(contract):
    with pytest.raises(PermissionError) as caught:
        check_kpi_access(FRONTLINE, "gov", contract)
    message = str(caught.value)
    assert "gov" in message
    assert "frontline" in message
    assert "visible=false" in message, "the refusal should cite the contract rule"


@pytest.mark.parametrize("kpi_id", ["orders_count", "cancellation_rate", "unique_customers"])
def test_frontline_may_ask_for_its_own_kpis(kpi_id, contract):
    check_kpi_access(FRONTLINE, kpi_id, contract)  # must not raise


def test_manager_and_executive_may_ask_for_gov(contract):
    check_kpi_access(MANAGER, "gov", contract)
    check_kpi_access(EXEC, "gov", contract)


def test_an_unknown_kpi_is_refused_before_the_persona_check(contract):
    with pytest.raises(KeyError):
        check_kpi_access(EXEC, "not_a_kpi", contract)


def test_a_frame_without_the_scope_dimension_is_refused(one_day, contract):
    """Filtering on an absent column would silently return everything."""
    stripped = one_day.drop(columns=["region"])
    with pytest.raises(PermissionError) as caught:
        filter_frame(stripped, MANAGER, contract)
    assert "region" in str(caught.value)
    assert "Refusing" in str(caught.value)


def test_the_refusal_is_the_contract_policy_not_a_hardcoded_choice(one_day, contract):
    """`missing_dimension: error` drives it; the opt-out path notes the gap instead."""
    assert contract.access_policy.missing_dimension == "error"
    stripped = one_day.drop(columns=["region"])
    scoped, decision = filter_frame(stripped, MANAGER, contract, require_dimensions=False)
    assert decision.row_filters == {}
    assert any("no 'region' column" in note for note in decision.notes)
    assert len(scoped) == len(stripped)


# ---------------------------------------------------------------------------------------
# Principal validation — a bad scope must fail loudly, not mask to zero rows
# ---------------------------------------------------------------------------------------


def test_a_scoped_persona_without_a_region_is_refused(contract):
    with pytest.raises(ValueError, match="no region was supplied"):
        Principal("regional_manager").resolve(contract)


def test_frontline_without_a_segment_is_refused(contract):
    with pytest.raises(ValueError, match="no restaurant_segment was supplied"):
        Principal("frontline", region=REGION).resolve(contract)


def test_a_non_canonical_region_is_refused_rather_than_masking_to_nothing(contract):
    """The casing defect in the raw data makes this a live hazard, not a hypothetical."""
    with pytest.raises(ValueError, match="canonical"):
        Principal("regional_manager", region="north").resolve(contract)


def test_an_unknown_persona_names_the_known_ones(contract):
    with pytest.raises(KeyError, match="frontline"):
        Principal("ceo").resolve(contract)


def test_an_executive_may_narrow_to_one_region_without_being_entitled_to_only_that(
    one_day, contract
):
    """Scope requests and entitlements are different things."""
    narrowing = Principal("executive", region=REGION)
    narrowing.resolve(contract)  # must not raise
    scoped, decision = filter_frame(one_day, narrowing, contract)
    # An executive's entitlement is all_regions, so the row filter stays empty...
    assert decision.row_filters == {}
    assert len(scoped) == len(one_day)
    # ...while a region-narrowed retrieval scope is still honoured on request.
    assert permitted_regions("executive", {"region": REGION}, contract) == [REGION]
    assert permitted_regions("executive", {}, contract) is None


# ---------------------------------------------------------------------------------------
# One definition of region scope, shared with Stage 4
# ---------------------------------------------------------------------------------------


def test_stage_4_delegates_region_scope_to_stage_7(contract):
    """Retrieval and dataframe scoping must not be able to drift apart."""
    from src.rag import retrieve as retrieve_module

    for dimensions in ({"region": "West"}, {"region": "East"}):
        assert retrieve_module.permitted_regions("executive", dimensions, contract) == \
            permitted_regions("executive", dimensions, contract)
        assert retrieve_module.permitted_regions("frontline", dimensions, contract) == \
            permitted_regions("frontline", dimensions, contract)


def test_a_region_scoped_persona_cannot_retrieve_unscoped(contract):
    scoped = [p for p, v in contract.personas.items() if v.document_scope == "own_region"]
    assert scoped, "no region-scoped persona to test"
    for persona_id in scoped:
        with pytest.raises(ValueError, match="cannot be scoped safely"):
            permitted_regions(persona_id, {}, contract)


def test_scope_filters_match_the_persona_region_scope(contract):
    assert scope_filters(EXEC, contract) == {}
    assert scope_filters(MANAGER, contract) == {"region": REGION}
    assert scope_filters(FRONTLINE, contract) == {
        "region": REGION,
        "restaurant_segment": SEGMENT,
    }


def test_cross_region_comparison_follows_the_contract(contract):
    assert can_compare_regions(EXEC, contract) is True
    assert can_compare_regions(MANAGER, contract) is False
    assert can_compare_regions(FRONTLINE, contract) is False
    assert visible_kpis(FRONTLINE, contract) == contract.persona("frontline").visible_kpis


# ---------------------------------------------------------------------------------------
# The audit record
# ---------------------------------------------------------------------------------------


def test_every_removed_column_is_accounted_for(one_day, contract):
    """No column may vanish without the record saying which rule took it."""
    scoped, decision = filter_frame(one_day, FRONTLINE, contract)
    vanished = set(one_day.columns) - set(scoped.columns)
    accounted = set(decision.columns_removed_directly) | set(
        decision.columns_removed_by_closure
    )
    assert vanished == accounted
    assert set(decision.columns_removed) == vanished


def test_an_inert_rule_is_reported_rather_than_assumed_effective(marketing, contract):
    """A deny rule matching nothing in this frame must show up as not applicable.

    This is why `order_value` was removed from the contract: a rule naming a column no mart
    has looks like protection and is not.
    """
    _, decision = filter_frame(marketing, MANAGER, contract, require_dimensions=False)
    assert "campaign_spend" in decision.columns_removed
    assert "discount_amount" in decision.rules_not_applicable
    assert "discount_amount" not in marketing.columns


def test_every_declared_hidden_column_exists_in_some_real_mart(contract):
    """The guard that caught the inert `order_value` rule. Runs against the real gold layer."""
    marts = ("kpi_daily", "kpi_marketing", "kpi_monitor")
    known: set[str] = set()
    for name in marts:
        known |= set(read_gold(name).columns)
    known |= set(contract.kpis)

    for persona_id, persona in contract.personas.items():
        for column in persona.hidden_columns:
            assert column in known, (
                f"personas.{persona_id}.hidden_columns names {column!r}, which no gold mart "
                f"has — an inert entry in a deny-list"
            )
    for derivation in contract.access_policy.column_derivations:
        for column in (derivation.target, *derivation.inputs):
            assert column in known, (
                f"access_policy derivation of {derivation.target!r} names {column!r}, which "
                f"no gold mart has"
            )


def test_the_decision_serialises_to_strict_json(one_day, contract):
    import json

    _, decision = filter_frame(one_day, FRONTLINE, contract)
    payload = json.dumps(decision.as_dict(), allow_nan=False)
    restored = json.loads(payload)
    assert restored["principal"]["persona"] == "frontline"
    assert restored["rows_removed"] == decision.rows_in - decision.rows_out
    assert isinstance(restored["columns_removed_by_closure"], dict)


def test_a_principal_cannot_be_edited_after_a_decision_records_it(contract):
    """The scope that was enforced must be the scope that was recorded."""
    with pytest.raises(Exception):
        FRONTLINE.region = "South"  # frozen dataclass


# ---------------------------------------------------------------------------------------
# Stage 7 contains no LLM and no hardcoded rule
# ---------------------------------------------------------------------------------------


def test_stage_7_never_calls_an_llm(one_day, contract):
    """§9 is deterministic filtering. Nothing here may reach an API."""
    before = {name for name in sys.modules if name.startswith("anthropic")}
    filter_frame(one_day, FRONTLINE, contract)
    denied_columns("frontline", contract)
    with pytest.raises(PermissionError):
        check_kpi_access(FRONTLINE, "gov", contract)
    assert {name for name in sys.modules if name.startswith("anthropic")} == before


def test_no_persona_rule_is_hardcoded_in_the_rbac_module(raw_contract):
    """Every KPI name and column in the deny logic must come from the contract."""
    source = rbac.__file__
    text = open(source, encoding="utf-8").read()
    body = "\n".join(
        line for line in text.replace(rbac.__doc__ or "", "").splitlines()
        if not line.strip().startswith("#")
    )
    for column in raw_contract["financial_columns"]:
        assert f'"{column}"' not in body, (
            f"{column!r} is written into rbac.py; it must be read from the contract"
        )
    for kpi_id in raw_contract["kpis"]:
        assert f'"{kpi_id}"' not in body, f"KPI {kpi_id!r} is hardcoded in rbac.py"
    for persona_id in raw_contract["personas"]:
        assert f'"{persona_id}"' not in body, f"persona {persona_id!r} is hardcoded in rbac.py"


def test_the_weights_of_this_stage_come_from_yaml_not_from_a_default(raw_contract):
    """Read the policy straight from YAML, so a model default cannot make this agree."""
    policy = raw_contract["access_policy"]
    assert policy["derivation_closure"] is True
    assert policy["unresolvable"] == "error"
    assert policy["missing_dimension"] == "error"
    targets = [d["target"] for d in policy["column_derivations"]]
    assert "gov" in targets and "aov" in targets
    assert targets.count("campaign_spend") >= 2, "the second marketing route is missing"


def test_the_audit_script_and_the_module_agree_on_what_is_denied(contract):
    """The evidence file must describe the code as it stands, not as it once did."""
    import json
    from pathlib import Path

    path = Path("docs/access_audit.json")
    if not path.exists():
        pytest.skip("docs/access_audit.json not generated yet")
    audit = json.loads(path.read_text(encoding="utf-8"))
    for persona_id, recorded in audit["denied_columns_by_persona"].items():
        denied, _ = denied_columns(persona_id, contract)
        assert set(recorded) == denied, (
            f"docs/access_audit.json is stale for {persona_id!r}; "
            f"re-run py -3 scripts/audit_access.py"
        )
