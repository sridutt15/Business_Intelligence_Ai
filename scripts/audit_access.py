"""Audit Stage 7's entitlements against the real gold marts, and prove the closure works.

Phase 7's acceptance criteria compare personas on one KPI and one date. That shows the
filtering happens; it does not show the filtering is *sufficient*. This script asks the
harder question a judge would ask — "fine, frontline cannot see GOV, but can they compute
it?" — and answers it with arithmetic on the real marts rather than by assertion.

Four checks, each of which exits the script non-zero on failure:

1. **The declared identities hold.** Every `access_policy.column_derivations` entry is
   evaluated on the mart that carries its columns. If `gov` were not in fact
   `total_order_value - cancelled_order_value`, the closure would be defending against a
   leak that does not exist and missing one that does.
2. **The naive implementation leaks.** With the persona's own `hidden_kpis` /
   `hidden_columns` applied but the closure switched off, every hidden target is
   recomputed. This is the finding, quantified, and it is what makes the closure load-bearing
   rather than decorative.
3. **The closure closes it.** With the real filter applied, no hidden target has all of its
   reconstruction inputs left in the frame.
4. **Row scope is a mask, not a re-aggregation.** A regional manager's GOV for their region
   must equal the executive's GOV for that same region, to the cent. If scoping changed the
   numbers, two personas in the same meeting would be reading different books.

Run:  py -3 scripts/audit_access.py
Writes: docs/access_audit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.contracts import load_contract  # noqa: E402
from src.ingestion.build_gold import read_gold  # noqa: E402
from src.security.rbac import Principal, denied_columns, filter_frame  # noqa: E402

OUTPUT_PATH = REPO_ROOT / "docs" / "access_audit.json"
MARTS = ("kpi_daily", "kpi_marketing", "kpi_monitor")

# How each declared basis is evaluated. The contract documents the shape; this is the only
# place that computes it, and only ever to *test* the identity, never to serve a value.
# `baseline_offset_sum` takes its multiplier from drivers.marketing_spend.baseline_spend, so
# no constant is introduced here either.
BASES = {
    "difference": lambda cols, baseline: cols[0] - cols[1],
    "sum": lambda cols, baseline: cols[0] + cols[1],
    "ratio": lambda cols, baseline: cols[0] / cols[1].replace(0, np.nan),
    "baseline_offset_sum": lambda cols, baseline: cols[0] + baseline * cols[1],
}


def frames() -> dict[str, pd.DataFrame]:
    return {name: read_gold(name) for name in MARTS}


def check_identities(contract, marts: dict[str, pd.DataFrame]) -> list[dict]:
    """Check 1 — every declared reconstruction identity holds as strongly as it claims."""
    baseline = contract.driver("marketing_spend").baseline_spend
    results = []
    for derivation in contract.access_policy.column_derivations:
        needed = {derivation.target, *derivation.inputs}
        hosts = [name for name, df in marts.items() if needed <= set(df.columns)]
        if not hosts:
            results.append({
                "target": derivation.target,
                "basis": derivation.basis,
                "inputs": list(derivation.inputs),
                "status": "unverifiable",
                "detail": "no single mart carries the target and all inputs",
            })
            continue
        for host in hosts:
            df = marts[host]
            rebuilt = BASES[derivation.basis]([df[c] for c in derivation.inputs], baseline)
            actual = df[derivation.target]
            comparable = actual.notna() & rebuilt.notna()
            exact = int(np.isclose(actual[comparable], rebuilt[comparable]).sum())
            total = int(comparable.sum())
            gap = float((actual[comparable] - rebuilt[comparable]).abs().max()) if total else 0.0
            fraction = exact / total if total else 0.0
            results.append({
                "target": derivation.target,
                "basis": derivation.basis,
                "inputs": list(derivation.inputs),
                "cut": list(derivation.cut),
                "mart": host,
                "rows_compared": total,
                "rows_exact": exact,
                "exact_fraction": round(fraction, 6),
                "min_exact_fraction": derivation.min_exact_fraction,
                "max_abs_error": gap,
                "contract_says": derivation.verified,
                # An identity "holds" if it reconstructs at least the fraction of rows it
                # claims. Falling short means the closure is cutting columns to defend
                # against a route that is weaker than documented; overshooting a partial
                # claim is fine, and the recorded fraction shows it.
                "status": "holds" if total and fraction >= derivation.min_exact_fraction
                else "does_not_hold",
            })
    return results


def naive_leak(contract, marts: dict[str, pd.DataFrame]) -> list[dict]:
    """Check 2 — what the persona rules alone leave recoverable."""
    baseline = contract.driver("marketing_spend").baseline_spend
    findings = []
    for persona_id, persona in contract.personas.items():
        targets = set(persona.hidden_kpis) | set(persona.hidden_columns)
        for derivation in contract.access_policy.column_derivations:
            if derivation.target not in targets:
                continue
            for name, df in marts.items():
                if not set(derivation.inputs) <= set(df.columns):
                    continue
                # The naive frame: drop only what the persona rules name.
                naive = df.drop(columns=[c for c in targets if c in df.columns])
                if not set(derivation.inputs) <= set(naive.columns):
                    continue
                rebuilt = BASES[derivation.basis](
                    [naive[c] for c in derivation.inputs], baseline
                )
                recovered = int(rebuilt.notna().sum())
                findings.append({
                    "persona": persona_id,
                    "mart": name,
                    "hidden_target": derivation.target,
                    "recoverable_from": list(derivation.inputs),
                    "basis": derivation.basis,
                    "rows_recovered": recovered,
                    "severity": "leak" if recovered else "no_rows",
                })
    return findings


def closure_holds(contract, marts: dict[str, pd.DataFrame]) -> list[dict]:
    """Check 3 — with the real filter applied, no hidden target is rebuildable."""
    principals = {
        "executive": Principal("executive"),
        "regional_manager": Principal("regional_manager", region="North"),
        "frontline": Principal("frontline", region="North", segment="Quick Service"),
    }
    results = []
    for persona_id, principal in principals.items():
        denied, _reasons = denied_columns(persona_id, contract)
        for name, df in marts.items():
            scoped, decision = filter_frame(df, principal, contract,
                                            require_dimensions=False)
            open_paths = [
                f"{derivation.target} <- {', '.join(derivation.inputs)}"
                for derivation in contract.access_policy.column_derivations
                if derivation.target in denied
                and set(derivation.inputs) <= set(scoped.columns)
            ]
            leaked = sorted(set(scoped.columns) & denied)
            results.append({
                "persona": persona_id,
                "mart": name,
                "rows": [decision.rows_in, decision.rows_out],
                "columns_removed": decision.columns_removed,
                "removed_by_closure": decision.columns_removed_by_closure,
                "denied_columns_still_present": leaked,
                "open_reconstruction_paths": open_paths,
                "status": "closed" if not leaked and not open_paths else "OPEN",
            })
    return results


def mask_not_reaggregation(contract) -> dict:
    """Check 4 — scoping removes rows, it does not change the numbers that remain."""
    df = read_gold("kpi_daily")
    region = "North"
    executive, _ = filter_frame(df, Principal("executive"), contract)
    manager, _ = filter_frame(df, Principal("regional_manager", region=region), contract)

    exec_region = executive[executive.region == region]
    exec_gov = float(exec_region.gov.sum())
    manager_gov = float(manager.gov.sum())
    return {
        "region": region,
        "executive_gov_for_region": round(exec_gov, 2),
        "regional_manager_gov": round(manager_gov, 2),
        "abs_difference": round(abs(exec_gov - manager_gov), 6),
        "rows_executive_for_region": int(len(exec_region)),
        "rows_regional_manager": int(len(manager)),
        "status": "identical" if abs(exec_gov - manager_gov) < 0.01 else "DIVERGED",
    }


def main() -> int:
    contract = load_contract()
    marts = frames()

    identities = check_identities(contract, marts)
    leaks = naive_leak(contract, marts)
    closure = closure_holds(contract, marts)
    mask = mask_not_reaggregation(contract)

    audit = {
        "generated_from": "real gold marts in data/gold/, one filter_frame call per row",
        "contract_version": contract.version,
        "marts": {name: {"rows": len(df), "columns": len(df.columns)}
                  for name, df in marts.items()},
        "check_1_declared_identities": identities,
        "check_2_naive_implementation_leaks": leaks,
        "check_3_closure_holds": closure,
        "check_4_row_scope_is_a_mask": mask,
        "denied_columns_by_persona": {
            persona_id: {col: reason for col, reason
                         in sorted(denied_columns(persona_id, contract)[1].items())}
            for persona_id in sorted(contract.personas)
        },
    }
    OUTPUT_PATH.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")

    print(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}\n")
    print("CHECK 1  declared identities hold on real rows")
    for row in identities:
        if row["status"] == "unverifiable":
            print(f"    ?  {row['target']:16s} {row['detail']}")
            continue
        print(f"    {'OK' if row['status'] == 'holds' else 'NO':2s} {row['target']:16s} "
              f"= {row['basis']:19s} of {', '.join(row['inputs'])}"
              f"   {row['rows_exact']:,}/{row['rows_compared']:,} rows "
              f"({row['exact_fraction']:.2%} vs {row['min_exact_fraction']:.0%} claimed) "
              f"in {row['mart']}   max err {row['max_abs_error']:.2e}")

    print("\nCHECK 2  what the persona rules ALONE leave recoverable (the leak this closes)")
    real_leaks = [row for row in leaks if row["severity"] == "leak"]
    for row in real_leaks:
        print(f"    LEAK  {row['persona']:17s} could rebuild {row['hidden_target']:15s} "
              f"from {', '.join(row['recoverable_from'])}  "
              f"({row['rows_recovered']:,} rows of {row['mart']})")
    if not real_leaks:
        print("    none")

    print("\nCHECK 3  with the real filter applied, is anything still rebuildable?")
    open_rows = [row for row in closure if row["status"] == "OPEN"]
    for row in closure:
        if row["status"] == "OPEN":
            print(f"    OPEN  {row['persona']} / {row['mart']}: "
                  f"present={row['denied_columns_still_present']} "
                  f"paths={row['open_reconstruction_paths']}")
    print(f"    {len(closure) - len(open_rows)}/{len(closure)} persona x mart "
          f"combinations closed")

    print("\nCHECK 4  row scope is a mask, not a re-aggregation")
    print(f"    executive's {mask['region']} GOV : {mask['executive_gov_for_region']:,.2f} "
          f"({mask['rows_executive_for_region']:,} rows)")
    print(f"    regional manager's GOV  : {mask['regional_manager_gov']:,.2f} "
          f"({mask['rows_regional_manager']:,} rows)")
    print(f"    difference              : {mask['abs_difference']}  [{mask['status']}]")

    failures = []
    if any(row["status"] == "does_not_hold" for row in identities):
        failures.append("a declared derivation identity does not hold on the real data")
    if not real_leaks:
        failures.append(
            "no leak found for the naive implementation; either the marts changed or the "
            "closure is defending against nothing; re-derive access_policy before trusting it"
        )
    if open_rows:
        failures.append(f"{len(open_rows)} persona x mart combination(s) still leak")
    if mask["status"] != "identical":
        failures.append("row scoping changed a KPI value; it must only remove rows")

    if failures:
        print()
        for failure in failures:
            print(f"FAIL  {failure}")
        return 1
    print("\nPASS  identities hold, the naive leak is real, the closure shuts it, "
          "and scoping is a pure mask")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
