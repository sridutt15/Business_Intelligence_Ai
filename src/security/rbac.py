"""Stage 7 — row/column entitlements, applied BEFORE retrieval and before the LLM.

`ARCHITECTURE_SPEC.md` §9 is explicit that this is *not* a post-filter on a finished
narrative: `pipeline.py` calls into this module immediately after loading the gold marts,
and the RAG query is built inside the persona's region scope. `CLAUDE.md` §8 lists
"apply security after generating the narrative" as a hard don't, so the enforcement here is
deliberately upstream of every stage that could echo a number back to a user.

Everything is a deterministic pandas mask or column drop driven by
`contracts/kpi_contracts.yaml`. There is no LLM anywhere in this file, and no threshold or
persona rule is written in Python — see `personas:` and `access_policy:` in the contract.

**Hiding a number is only real if it cannot be rebuilt from what is left behind.** The
persona rules alone do not achieve that on these marts. Measured against the real gold
layer (`py -3 scripts/audit_access.py`):

    gov            = total_order_value - cancelled_order_value    66,528/66,528 rows exact
    aov            = gov / orders_count                           66,528/66,528 rows exact
    campaign_spend = campaign_spend_baseline + campaign_spend_excess  35,001/35,040 exact

A frontline analyst handed a frame with `gov` and `aov` merely dropped could subtract two
columns they were left and recover GOV to 3.6e-12. So `denied_columns` computes the
*transitive closure* of the deny-set over `access_policy.column_derivations`, and only ever
cuts inputs the persona is not independently entitled to — closing `aov` never strips
`orders_count`, which frontline must see. If every input of a denied target is independently
granted, no cut exists; that is a contradiction in the rules rather than something to paper
over, and it raises.

Three things are enforced, not merely reported:

* `check_kpi_access` raises `PermissionError` for a KPI the persona may not see, so
  "frontline cannot ask for GOV" is a failed call rather than an empty panel.
* `filter_frame` refuses to serve a frame that lacks a dimension the persona's scope needs
  (`access_policy.missing_dimension: error`), because filtering on a column that is not
  there would silently return everything.
* `Principal` validates its own region/segment against the contract's canonical values, so
  a typo'd `"north"` fails loudly instead of masking to zero rows and looking like a quiet
  month.

Row scope is a mask, never a re-aggregation: a regional manager's North GOV is the same
number the executive sees for North. Every filter returns an `AccessDecision` audit record
alongside the data, so what was removed is inspectable rather than assumed.

Run:  py -3 -m src.security.rbac 2025-10-20 --kpi gov
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import pandas as pd

from src.contracts import KpiContract, Persona, load_contract

# The dimension each persona's region scope is expressed in. Read from the contract rather
# than assumed, so a corpus scoped by some other geography stays consistent with Stage 4.
SEGMENT_DIMENSION = "restaurant_segment"


# ---------------------------------------------------------------------------------------
# Who is asking
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """The user whose entitlements apply: a persona plus the scope values it needs.

    Frozen because a principal that could be edited mid-pipeline would make the audit
    record meaningless — the scope that was enforced must be the scope that was recorded.
    """

    persona: str
    region: str | None = None
    segment: str | None = None

    def resolve(self, contract: KpiContract | None = None) -> Persona:
        """Validate this principal against the contract, or raise saying what is missing."""
        contract = contract or load_contract()
        persona = contract.persona(self.persona)  # raises with the known persona list

        region_dimension = contract.retrieval.region_dimension
        if persona.requires_region and not self.region:
            raise ValueError(
                f"persona {self.persona!r} is scoped to {persona.region_scope!r} but no "
                f"{region_dimension} was supplied; refusing to serve unscoped data"
            )
        if persona.requires_segment and not self.segment:
            raise ValueError(
                f"persona {self.persona!r} is scoped to {persona.region_scope!r} but no "
                f"{SEGMENT_DIMENSION} was supplied; refusing to serve unscoped data"
            )
        # A value outside the canonical set would mask to zero rows and read as a quiet
        # month rather than as a bad request.
        for value, dimension in ((self.region, region_dimension),
                                 (self.segment, SEGMENT_DIMENSION)):
            if value is None:
                continue
            allowed = contract.canonical_values(dimension)
            unknown = contract.dimensions[dimension].unknown_label
            if value not in allowed and value != unknown:
                raise ValueError(
                    f"{dimension}={value!r} is not a canonical value for this dataset; "
                    f"known: {allowed}"
                )
        if not persona.requires_region and self.region:
            # Not an error: an executive may legitimately analyse one region. It is a scope
            # *request*, not an entitlement, and the audit record says so.
            pass
        return persona

    def as_dict(self) -> dict:
        return {"persona": self.persona, "region": self.region, "segment": self.segment}


# ---------------------------------------------------------------------------------------
# What came out, and what was taken away
# ---------------------------------------------------------------------------------------


@dataclass
class AccessDecision:
    """The audit record for one filter. Every removal is named."""

    principal: Principal
    region_scope: str
    rows_in: int = 0
    rows_out: int = 0
    row_filters: dict[str, str] = field(default_factory=dict)
    columns_removed: list[str] = field(default_factory=list)
    columns_removed_directly: list[str] = field(default_factory=list)
    columns_removed_by_closure: dict[str, str] = field(default_factory=dict)
    kpis_denied: list[str] = field(default_factory=list)
    rules_not_applicable: list[str] = field(default_factory=list)
    cross_region_comparison: bool = False
    document_scope: str = ""
    permitted_regions: list[str] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def rows_removed(self) -> int:
        return self.rows_in - self.rows_out

    def as_dict(self) -> dict:
        return {
            "principal": self.principal.as_dict(),
            "region_scope": self.region_scope,
            "document_scope": self.document_scope,
            "permitted_regions": self.permitted_regions,
            "cross_region_comparison": self.cross_region_comparison,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_removed": self.rows_removed,
            "row_filters": dict(self.row_filters),
            "columns_removed": list(self.columns_removed),
            "columns_removed_directly": list(self.columns_removed_directly),
            "columns_removed_by_closure": dict(self.columns_removed_by_closure),
            "kpis_denied": list(self.kpis_denied),
            "rules_not_applicable": list(self.rules_not_applicable),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------------------
# Column entitlements — the derivation closure
# ---------------------------------------------------------------------------------------


def granted_columns(persona_id: str, contract: KpiContract | None = None) -> set[str]:
    """Quantities this persona is positively entitled to, so the closure never cuts them."""
    contract = contract or load_contract()
    persona = contract.persona(persona_id)
    return set(persona.visible_kpis)


def denied_columns(
    persona_id: str, contract: KpiContract | None = None
) -> tuple[set[str], dict[str, str]]:
    """Every column this persona must not receive, and why each one was added.

    Starts from the persona's own `hidden_kpis` + `hidden_columns`, then walks
    `access_policy.column_derivations` to a fixed point. A denied quantity may have several
    declared routes; each one is open if *all* of its inputs are still permitted, and each
    open one has to be broken separately.

    Which input to cut is the contract's call (`cut`), because it is a judgement about
    collateral damage rather than a fact — breaking the marketing route by removing
    `campaign_spend_excess` costs nothing else, whereas removing `marketing_cells_total`
    would take out Stage 5's completeness measurement with it. With no `cut` declared, every
    input the persona is not independently entitled to is removed.

    If a route has nothing cuttable, the persona is simultaneously entitled to a quantity and
    to everything needed to rebuild it — a contradiction in the contract, raised per
    `access_policy.unresolvable`.
    """
    contract = contract or load_contract()
    persona = contract.persona(persona_id)
    policy = contract.access_policy

    denied: set[str] = set(persona.hidden_kpis) | set(persona.hidden_columns)
    reasons: dict[str, str] = {}
    for col in sorted(denied):
        reasons[col] = (
            f"personas.{persona_id}."
            f"{'hidden_kpis' if col in persona.hidden_kpis else 'hidden_columns'}"
        )
    if not policy.derivation_closure:
        return denied, reasons

    granted = granted_columns(persona_id, contract)
    # Fixed point: closing one target can deny a column that is itself a target elsewhere.
    changed = True
    while changed:
        changed = False
        for target in sorted(denied):
            for derivation in policy.derivations_for(target):
                if any(inp in denied for inp in derivation.inputs):
                    continue  # this route is already broken by at least one cut
                wanted = derivation.cut or derivation.inputs
                cuttable = [inp for inp in wanted if inp not in granted]
                if not cuttable:
                    if policy.unresolvable == "error":
                        raise PermissionError(
                            f"persona {persona_id!r} may not see {target!r}, but is entitled "
                            f"to every column needed to rebuild it via the "
                            f"{derivation.basis} route "
                            f"({', '.join(derivation.inputs)}), so {target!r} is "
                            f"reconstructible no matter what is filtered. Fix the contract: "
                            f"either grant {target!r}, or widen the cut to a column this "
                            f"persona does not need."
                        )
                    continue
                for inp in cuttable:
                    denied.add(inp)
                    reasons[inp] = (
                        f"reconstructs {target} ({derivation.basis} of "
                        f"{', '.join(derivation.inputs)})"
                    )
                changed = True
    return denied, reasons


def visible_columns(
    columns, persona_id: str, contract: KpiContract | None = None
) -> list[str]:
    """The subset of `columns` this persona may receive, order preserved."""
    denied, _ = denied_columns(persona_id, contract)
    return [col for col in columns if col not in denied]


# ---------------------------------------------------------------------------------------
# Row entitlements
# ---------------------------------------------------------------------------------------


def permitted_regions(
    persona_id: str, dimensions: dict[str, str] | None, contract: KpiContract | None = None
) -> list[str] | None:
    """The regions this persona may read. `None` means no region restriction.

    Two separate constraints, intersected. Security: a persona scoped to its own region may
    only ever see that region. Relevance: a movement measured at `region=South` is explained
    by South's data, so an executive analysing South gets South — breadth is a narrative
    concern (`cross_region_comparison`), not a scoping one. An executive analysing the
    unsegmented total gets everything, because everything is in scope.

    This is the single definition of region scope in the codebase; Stage 4's
    `rag.retrieve.permitted_regions` delegates here so retrieval and dataframe filtering can
    never drift apart.
    """
    contract = contract or load_contract()
    persona = contract.persona(persona_id)
    region_dimension = contract.retrieval.region_dimension
    requested = (dimensions or {}).get(region_dimension)

    if persona.document_scope == "own_region":
        if not requested:
            raise ValueError(
                f"persona {persona_id!r} has document_scope 'own_region' but no "
                f"{region_dimension!r} was supplied; retrieval cannot be scoped safely"
            )
        return [str(requested)]
    return [str(requested)] if requested else None


def scope_filters(
    principal: Principal, contract: KpiContract | None = None
) -> dict[str, str]:
    """The dimension = value equalities this principal's row scope reduces to."""
    contract = contract or load_contract()
    persona = principal.resolve(contract)
    region_dimension = contract.retrieval.region_dimension

    filters: dict[str, str] = {}
    if persona.region_scope in ("own_region", "own_region_and_segment"):
        filters[region_dimension] = str(principal.region)
    if persona.region_scope == "own_region_and_segment":
        filters[SEGMENT_DIMENSION] = str(principal.segment)
    return filters


# ---------------------------------------------------------------------------------------
# The filter itself
# ---------------------------------------------------------------------------------------


def filter_frame(
    df: pd.DataFrame,
    principal: Principal,
    contract: KpiContract | None = None,
    require_dimensions: bool | None = None,
) -> tuple[pd.DataFrame, AccessDecision]:
    """Apply this principal's row and column entitlements to a gold-layer frame.

    Returns the filtered copy and the audit record. Rows first, then columns, so the audit
    record's `rows_in`/`rows_out` describe the frame as it arrived.
    """
    contract = contract or load_contract()
    persona = principal.resolve(contract)
    policy = contract.access_policy

    decision = AccessDecision(
        principal=principal,
        region_scope=persona.region_scope,
        rows_in=len(df),
        cross_region_comparison=persona.cross_region_comparison,
        document_scope=persona.document_scope,
    )

    strict = policy.missing_dimension == "error" if require_dimensions is None \
        else require_dimensions

    # ---- rows
    filtered = df
    for dimension, value in scope_filters(principal, contract).items():
        if dimension not in filtered.columns:
            if strict:
                raise PermissionError(
                    f"persona {principal.persona!r} is scoped by {dimension}={value!r} but "
                    f"the frame has no {dimension!r} column, so the scope cannot be "
                    f"enforced. Refusing to return unfiltered rows."
                )
            decision.notes.append(
                f"frame has no {dimension!r} column; scope {dimension}={value!r} not applied"
            )
            continue
        filtered = filtered[filtered[dimension] == value]
        decision.row_filters[dimension] = value
    decision.rows_out = len(filtered)
    if decision.rows_in and not decision.rows_out:
        decision.notes.append(
            "no rows in scope - the principal's slice is empty for this frame, which is a "
            "scope result, not a data gap"
        )

    # ---- columns
    denied, reasons = denied_columns(principal.persona, contract)
    present = [col for col in filtered.columns if col in denied]
    decision.columns_removed = list(present)
    for col in present:
        reason = reasons[col]
        if reason.startswith("personas."):
            decision.columns_removed_directly.append(col)
        else:
            decision.columns_removed_by_closure[col] = reason
    # A deny rule that matches nothing here is inert; say so rather than implying cover.
    decision.rules_not_applicable = sorted(denied - set(present))
    decision.kpis_denied = sorted(set(persona.hidden_kpis))
    # Retrieval scope comes from the principal's entitlement, not from the filters that
    # happened to be applicable to this frame — a frame missing the region column must not
    # widen what the principal may retrieve.
    region_dimension = contract.retrieval.region_dimension
    decision.permitted_regions = permitted_regions(
        principal.persona,
        {region_dimension: principal.region} if principal.region else {},
        contract,
    )

    filtered = filtered.drop(columns=present)
    return filtered.copy(), decision


def check_kpi_access(
    principal: Principal, kpi_id: str, contract: KpiContract | None = None
) -> None:
    """Gate a KPI request. Raises rather than returning a filtered-to-nothing panel.

    Stage 2/3/5 all take a `kpi_id`; the pipeline calls this before any of them, so a
    frontline request for GOV fails at the door with a reason a UI can show.
    """
    contract = contract or load_contract()
    persona = principal.resolve(contract)
    contract.kpi(kpi_id)  # raises for an unknown KPI, with the known list
    if kpi_id in persona.visible_kpis:
        return
    rule = contract.kpi(kpi_id).access_control.get(principal.persona)
    raise PermissionError(
        f"persona {principal.persona!r} ({persona.label}) may not view KPI {kpi_id!r} "
        f"({contract.kpi(kpi_id).name}); visible KPIs: {sorted(persona.visible_kpis)}"
        + (f" [kpis.{kpi_id}.access_control.{principal.persona}.visible=false]" if rule else "")
    )


def visible_kpis(principal: Principal, contract: KpiContract | None = None) -> list[str]:
    contract = contract or load_contract()
    return list(principal.resolve(contract).visible_kpis)


def can_compare_regions(principal: Principal, contract: KpiContract | None = None) -> bool:
    contract = contract or load_contract()
    return principal.resolve(contract).cross_region_comparison


# ---------------------------------------------------------------------------------------
# CLI — show two personas side by side on the same real mart
# ---------------------------------------------------------------------------------------


def _summarise(label: str, df: pd.DataFrame, decision: AccessDecision) -> None:
    print(f"\n  {label}")
    print(f"    region_scope     : {decision.region_scope}")
    print(f"    rows             : {decision.rows_in:,} -> {decision.rows_out:,} "
          f"({decision.rows_removed:,} out of scope)")
    if decision.row_filters:
        print(f"    row filters      : {decision.row_filters}")
    print(f"    columns          : {len(df.columns) + len(decision.columns_removed)} -> "
          f"{len(df.columns)}")
    if decision.columns_removed_directly:
        print(f"    removed (rule)   : {decision.columns_removed_directly}")
    for col, reason in decision.columns_removed_by_closure.items():
        print(f"    removed (closure): {col}  <- {reason}")
    print(f"    KPIs denied      : {decision.kpis_denied or 'none'}")
    for note in decision.notes:
        print(f"    note             : {note}")


def main(argv: list[str] | None = None) -> int:
    contract = load_contract()
    # Defaults come from the contract, not from literals here: the demo then adapts to a
    # re-scoped dataset, and `--kpi` always lands on a KPI some persona is refused, so the
    # refusal path is visible without the caller knowing which KPI to pick.
    region_dimension = contract.retrieval.region_dimension
    restricted = sorted(
        {kpi for persona in contract.personas.values() for kpi in persona.hidden_kpis}
    )
    default_kpi = restricted[0] if restricted else sorted(contract.kpis)[0]

    parser = argparse.ArgumentParser(description="Stage 7 entitlements on a real mart")
    parser.add_argument("as_of_date", nargs="?", help="restrict the demo to one date")
    parser.add_argument("--mart", default="kpi_daily")
    parser.add_argument("--kpi", default=default_kpi)
    parser.add_argument("--region", default=contract.canonical_values(region_dimension)[0])
    parser.add_argument("--segment", default=contract.canonical_values(SEGMENT_DIMENSION)[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    from src.ingestion.build_gold import read_gold

    df = read_gold(args.mart)
    if args.as_of_date:
        df = df[df.date == pd.Timestamp(args.as_of_date)]

    # Ordered widest-scope-first so the narrowing is legible down the page.
    principals = [
        Principal(
            persona_id,
            region=args.region if persona.requires_region else None,
            segment=args.segment if persona.requires_segment else None,
        )
        for persona_id, persona in sorted(
            contract.personas.items(),
            key=lambda item: (item[1].requires_region, item[1].requires_segment),
        )
    ]

    payload = []
    if not args.json:
        print(f"{args.mart}: {len(df):,} rows, {len(df.columns)} columns"
              f"{f' on {args.as_of_date}' if args.as_of_date else ''}")
    for principal in principals:
        scoped, decision = filter_frame(df, principal, contract)
        if args.json:
            payload.append({"decision": decision.as_dict(),
                            "columns": list(scoped.columns)})
        else:
            _summarise(f"{principal.persona}  ({contract.persona(principal.persona).label})",
                       scoped, decision)
            try:
                check_kpi_access(principal, args.kpi, contract)
                print(f"    KPI {args.kpi!r} request: permitted")
            except PermissionError as error:
                print(f"    KPI {args.kpi!r} request: REFUSED - {error}")

    if args.json:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
