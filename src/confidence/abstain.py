"""Stage 5b — the abstention path: when to stay quiet, and what to say instead.

`ARCHITECTURE_SPEC.md` §7 gives three behaviours, and this module is the only place that
picks between them:

| confidence | behaviour |
|---|---|
| >= `thresholds.high` | generate a confident narrative |
| `thresholds.low` .. `high` | generate, but the prompt must carry caveats naming the weak component(s) |
| < `thresholds.low` | **abstain** — return the contract's template, and make no LLM call |

`CLAUDE.md` §8 lists skipping this path as a hard "don't": a low-confidence scenario with a
templated response is a required demo scenario. It is also the cheapest possible answer, and
that is the point — the system's response to weak evidence should cost nothing and claim
nothing.

**The decision carries a budget, not a suggestion.** `llm_calls_permitted` is 0 when
abstaining and `llm.max_calls_per_insight` otherwise. Stage 6 is expected to call
`require_llm_permitted` before touching the API, so "no LLM call was made" is enforced by a
raised exception rather than by a comment. Stage 9's telemetry can then assert the count it
logged matches the count that was permitted.

**Weak components are named from their own inputs, never invented.** Every phrase below is
built out of the numbers Stage 5's components already carry — the z-score and its baseline
length, the specific completeness term that dipped and its cell counts, which methods ran and
which agreed, the top document's id and similarity against the citation floor. The abstention
text a judge reads names the actual gap, because §7's template demands a named weak component
and "confidence was low" is not one.

Run:  py -3 -m src.confidence.abstain 2025-01-14 gov --region North
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from typing import Literal

from src.confidence.scoring import (
    Component,
    ConfidenceAssessment,
    assess,
    print_assessment,
)
from src.contracts import KpiContract, load_contract

Action = Literal["generate_confident", "generate_with_caveats", "abstain"]


@dataclass
class AbstentionDecision:
    """What Stage 6 is allowed to do with this insight, and why."""

    action: Action
    abstained: bool
    band: str
    confidence: float
    llm_calls_permitted: int
    weak_components: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    caveat_required: bool = False
    widen_uncertainty: bool = False
    text: str | None = None
    template_source: str | None = None

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 6),
            "confidence_band": self.band,
            "llm_calls_permitted": self.llm_calls_permitted,
            "caveat_required": self.caveat_required,
            "widen_uncertainty": self.widen_uncertainty,
            "weak_components": list(self.weak_components),
            "caveats": list(self.caveats),
            "text": self.text,
            "template_source": self.template_source,
        }


# ---------------------------------------------------------------------------------------
# Naming the weakness
# ---------------------------------------------------------------------------------------


def _significance_reason(component: Component, contract: KpiContract) -> str:
    if not component.available:
        return f"no baseline to test the movement against ({component.basis})"
    detail = component.detail
    return (
        f"the movement is only {abs(detail['z_score']):.2f} standard deviations from this "
        f"cell's own {detail['baseline_observations']}-day baseline, against the contract's "
        f"z-normalizer of {detail['z_normalizer']:g}"
    )


def _completeness_reason(component: Component, contract: KpiContract) -> str:
    if not component.available:
        return f"data completeness could not be measured for this cell ({component.basis})"
    dips = [
        term
        for term in component.detail.get("terms", [])
        if term.get("value") is not None and term["value"] < 1.0
    ]
    if not dips:
        return (
            f"data completeness is {component.value:.2%} across "
            f"{len(component.detail.get('terms', []))} sources for this window"
        )
    phrases = []
    for term in sorted(dips, key=lambda t: t["value"]):
        if term["basis"] == "cell_day_coverage":
            phrases.append(
                f"{term['source']} has {term['observed_days']} of "
                f"{term['expected_days']} days present in this window"
            )
        elif term["basis"] == "date_coverage":
            phrases.append(
                f"{term['source']} is missing "
                f"{term['expected_cells'] - term['populated_cells']} of "
                f"{term['expected_cells']} required context values"
            )
        else:
            phrases.append(
                f"{term['source']} data is missing or invalid for "
                f"{term['defective_cells']:,.0f} of {term['cells']:,.0f} required cells "
                f"in this window"
            )
    return "; ".join(phrases)


def _agreement_reason(component: Component, contract: KpiContract) -> str:
    if not component.available:
        return f"no driver could be quantified ({component.basis})"
    detail = component.detail
    run, agreeing = detail.get("methods_run", []), detail.get("agreeing_methods", [])
    reason = (
        f"only {len(agreeing)} of the {len(run)} analysis method(s) that ran point at "
        f"{detail.get('top_driver')} as the leading driver"
    )
    skipped = detail.get("methods_skipped") or {}
    if skipped:
        reason += f"; {', '.join(sorted(skipped))} did not run"
    return reason


def _retrieval_reason(component: Component, contract: KpiContract) -> str:
    if not component.available:
        return f"no supporting evidence was retrieved ({component.basis})"
    detail = component.detail
    if detail.get("matched_filter", 0) == 0:
        return "no business document exists for this region and date window"
    if detail.get("citable_documents", 0) == 0:
        return (
            f"the closest business document ({detail.get('top_document')}) scores "
            f"{component.value:.2f}, below the {detail['min_similarity_to_cite']:.2f} "
            f"citation floor, so nothing retrieved may be quoted as support"
        )
    return (
        f"supporting evidence is thin: {detail.get('citable_documents')} of "
        f"{detail.get('documents_returned')} retrieved document(s) clear the "
        f"{detail['min_similarity_to_cite']:.2f} citation floor, best relevance "
        f"{component.value:.2f}"
    )


_REASONS = {
    "statistical_significance": _significance_reason,
    "data_completeness": _completeness_reason,
    "driver_agreement": _agreement_reason,
    "retrieval_relevance": _retrieval_reason,
}


def weak_component_reasons(
    assessment: ConfidenceAssessment, contract: KpiContract | None = None
) -> list[str]:
    """One plain-language reason per weak component, weakest first."""
    contract = contract or load_contract()
    return [
        _REASONS[component.name](component, contract)
        for component in assessment.weak(contract)
    ]


# ---------------------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------------------


def decide(
    assessment: ConfidenceAssessment, contract: KpiContract | None = None
) -> AbstentionDecision:
    """Turn a scored assessment into the behaviour §7 requires. No LLM, no judgement call."""
    contract = contract or load_contract()
    settings = contract.confidence
    reasons = weak_component_reasons(assessment, contract)

    caveats = list(reasons)
    caveats.extend(
        f"conflicting evidence: {contradiction.describe()}"
        for contradiction in assessment.contradictions
    )
    widen = False
    if assessment.history is not None and assessment.history.sparse:
        widen = settings.sparse_history_policy.widen_uncertainty
        caveats.append(f"limited history: {assessment.history.reason}")
    for cap in assessment.caps_applied:
        if cap["binding"]:
            caveats.append(
                f"confidence was capped at {cap['cap_at']} by {cap['policy']} "
                f"(uncapped score {cap['score_before']:.4f})"
            )

    if assessment.band == "LOW":
        # §7's template, filled with the named weak components. The template lives in the
        # contract so the wording is reviewable without reading code.
        weak_text = "; ".join(reasons) if reasons else (
            "no component of the confidence formula reached its threshold"
        )
        # The placeholder opens a sentence in the template, so it starts with a capital.
        weak_text = weak_text[:1].upper() + weak_text[1:]
        text = settings.abstention_template.format(weak_components=weak_text)
        return AbstentionDecision(
            action="abstain",
            abstained=True,
            band=assessment.band,
            confidence=assessment.score,
            llm_calls_permitted=0,
            weak_components=[c.name for c in assessment.weak(contract)],
            caveats=caveats,
            caveat_required=False,
            widen_uncertainty=widen,
            text=text,
            template_source="contracts/kpi_contracts.yaml confidence.abstention_template",
        )

    caveat_required = assessment.band == "MEDIUM" or bool(assessment.contradictions) or widen
    return AbstentionDecision(
        action="generate_with_caveats" if caveat_required else "generate_confident",
        abstained=False,
        band=assessment.band,
        confidence=assessment.score,
        llm_calls_permitted=contract.llm.max_calls_per_insight,
        weak_components=[c.name for c in assessment.weak(contract)],
        caveats=caveats,
        caveat_required=caveat_required,
        widen_uncertainty=widen,
    )


def require_llm_permitted(decision: AbstentionDecision) -> int:
    """Stage 6's gate. Returns the call budget, or raises rather than letting a call slip.

    An abstention that still costs an API call is an abstention in name only, and the demo
    claim ("zero LLM calls on the low-confidence scenario") would be unverifiable.
    """
    if decision.llm_calls_permitted <= 0:
        raise PermissionError(
            f"stage 5 returned {decision.action} at confidence {decision.confidence:.4f}; "
            f"no LLM call is permitted. Use decision.text, which is already the answer."
        )
    return decision.llm_calls_permitted


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def print_decision(decision: AbstentionDecision) -> None:
    print(f"\n  action              : {decision.action}")
    print(f"  llm_calls_permitted : {decision.llm_calls_permitted}")
    if decision.caveat_required:
        print("  caveats REQUIRED in the narrative prompt:")
    elif decision.caveats:
        print("  caveats available to the narrative prompt:")
    for caveat in decision.caveats:
        print(f"    - {caveat}")
    if decision.widen_uncertainty:
        print("  widen_uncertainty   : the output must name the limited history explicitly")
    if decision.text:
        print(f"\n  TEMPLATED RESPONSE (no LLM call, source: {decision.template_source}):")
        print(f"    {decision.text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5 confidence + abstention decision")
    parser.add_argument("as_of_date")
    parser.add_argument("kpi")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--persona", default="executive")
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    contract = load_contract()
    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    assessment = assess(
        args.as_of_date,
        args.kpi,
        dimensions,
        persona=args.persona,
        contract=contract,
        with_retrieval=not args.no_retrieval,
    )
    decision = decide(assessment, contract)

    if args.json:
        print(json.dumps(
            {"confidence": assessment.as_dict(), "decision": decision.as_dict()},
            indent=2,
            allow_nan=False,
        ))
        return 0

    print_assessment(assessment, contract)
    print_decision(decision)

    # The guard is the whole point of the module, so exercise it rather than describing it.
    if decision.abstained:
        try:
            require_llm_permitted(decision)
        except PermissionError as error:
            print(f"\n  guard held: {error}")
            return 0
        print("\nFAIL  abstained but the LLM guard let a call through")
        return 1
    print(f"\n  guard: {require_llm_permitted(decision)} LLM call(s) permitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
