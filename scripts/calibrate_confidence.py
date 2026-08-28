"""Calibrate and evidence Stage 5's confidence formula against the real pipeline.

Phase 6's two acceptance criteria are about one movement each, which is enough to prove the
arithmetic and the abstention path but not enough to know whether the thresholds in
`contracts/kpi_contracts.yaml` mean anything on this dataset. This script sweeps real
movements through Stages 2 -> 3 -> 4 -> 5 and writes what it measured to
`docs/confidence_calibration.json`, so the numbers in the contract's comments are checkable
rather than asserted.

It answers four questions:

1. Where does the band boundary actually fall? A `thresholds.low` that nothing ever crosses
   makes the abstention path decorative; one that everything crosses makes the system mute.
2. Which components dominate, and which are saturated? A term that is always 1.0 carries no
   information on this data, and saying so is more useful than pretending otherwise.
3. At `weak_component_threshold`, how many components get named per assessment? Naming all
   four every time is the same as naming none.
4. Does the contradiction check ever fire on the real corpus, and on what?

Run:  py -3 scripts/calibrate_confidence.py [--stride 60] [--per-date 3]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analytics.materiality import detect_material_movements  # noqa: E402
from src.confidence.abstain import decide  # noqa: E402
from src.confidence.scoring import COMPONENT_ORDER, assess  # noqa: E402
from src.contracts import load_contract  # noqa: E402
from src.ingestion.build_gold import read_gold  # noqa: E402

OUTPUT_PATH = REPO_ROOT / "docs" / "confidence_calibration.json"


def sample_dates(stride: int) -> list[pd.Timestamp]:
    """Dates spread evenly across the whole panel, including its sparse-history start."""
    monitor = read_gold("kpi_monitor")
    dates = sorted(monitor.date.unique())
    return [pd.Timestamp(d) for d in dates[::stride]]


def describe(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": round(ordered[0], 4),
        "median": round(statistics.median(ordered), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 4),
        "max": round(ordered[-1], 4),
        "fraction_saturated": round(sum(v >= 0.9999 for v in ordered) / len(ordered), 4),
        "fraction_zero": round(sum(v <= 1e-9 for v in ordered) / len(ordered), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=60,
                        help="take every Nth date from the panel")
    parser.add_argument("--per-date", type=int, default=3,
                        help="how many of each date's top material movements to score")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    contract = load_contract()
    settings = contract.confidence
    records: list[dict] = []

    for as_of in sample_dates(args.stride):
        report = detect_material_movements(as_of, contract=contract)
        # Top material movements, plus one unscorable cell when the date has any, because a
        # cell Stage 2 could not score is exactly the case Stage 5 must still handle.
        chosen = report.material[: args.per_date] + report.unscorable[:1]
        for movement in chosen:
            assessment = assess(
                as_of,
                movement.kpi,
                movement.dimensions,
                persona="executive",
                contract=contract,
                movement=movement,
            )
            decision = decide(assessment, contract)
            records.append(
                {
                    "as_of_date": assessment.as_of_date,
                    "kpi": movement.kpi,
                    "cell": movement.cell,
                    "movement_status": movement.status,
                    "materiality": movement.materiality_score,
                    "components": {c.name: round(c.value, 6) for c in assessment.components},
                    "unavailable": [c.name for c in assessment.unavailable],
                    "raw_score": round(assessment.raw_score, 6),
                    "confidence": round(assessment.score, 6),
                    "band": assessment.band,
                    "action": decision.action,
                    "weak_components": list(decision.weak_components),
                    "caps": [
                        {"policy": cap["policy"], "binding": cap["binding"]}
                        for cap in assessment.caps_applied
                    ],
                    "contradictions": [c.as_dict() for c in assessment.contradictions],
                }
            )
            print(f"  {assessment.as_of_date}  {movement.cell:44s} "
                  f"conf {assessment.score:.4f} {assessment.band:6s} {decision.action}")

    bands = {band: sum(r["band"] == band for r in records) for band in ("HIGH", "MEDIUM", "LOW")}
    weak_counts = [len(r["weak_components"]) for r in records]
    summary = {
        "generated_from": "real gold marts + real vector store, one assess() call per row",
        "contract_version": contract.version,
        "sample": {
            "movements_scored": len(records),
            "dates": sorted({r["as_of_date"] for r in records}),
            "kpis": sorted({r["kpi"] for r in records}),
        },
        "thresholds": {"high": settings.thresholds.high, "low": settings.thresholds.low},
        "weights": {
            name: getattr(settings.weights, name) for name in COMPONENT_ORDER
        },
        "band_counts": bands,
        "band_fractions": {
            band: round(count / len(records), 4) for band, count in bands.items()
        } if records else {},
        "component_distributions": {
            name: describe([r["components"][name] for r in records])
            for name in COMPONENT_ORDER
        },
        "confidence_distribution": describe([r["confidence"] for r in records]),
        "weak_component_threshold": settings.weak_component_threshold,
        "weak_components_named_per_assessment": {
            # Counts, not 0-1 values, so the saturation fractions would be meaningless here.
            key: value
            for key, value in describe([float(c) for c in weak_counts]).items()
            if key not in ("fraction_saturated", "fraction_zero")
        },
        "weak_component_frequency": {
            name: sum(name in r["weak_components"] for r in records)
            for name in COMPONENT_ORDER
        },
        "unavailable_frequency": {
            name: sum(name in r["unavailable"] for r in records)
            for name in COMPONENT_ORDER
        },
        "actions": {
            action: sum(r["action"] == action for r in records)
            for action in ("generate_confident", "generate_with_caveats", "abstain")
        },
        "caps_bound": {
            policy: sum(
                any(c["policy"] == policy and c["binding"] for c in r["caps"]) for r in records
            )
            for policy in ("contradiction_policy", "sparse_history_policy")
        },
        "contradictions_detected": sum(bool(r["contradictions"]) for r in records),
        "abstentions": [r for r in records if r["band"] == "LOW"],
        "contradiction_examples": [r for r in records if r["contradictions"]][:5],
        "rows": records,
    }

    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nwrote {OUTPUT_PATH.relative_to(REPO_ROOT)}  ({len(records)} movements scored)")
    print(f"  bands            : {bands}")
    print(f"  actions          : {summary['actions']}")
    print(f"  weak named/assess: median "
          f"{summary['weak_components_named_per_assessment'].get('median')}")
    print(f"  contradictions   : {summary['contradictions_detected']}")
    for name in COMPONENT_ORDER:
        distribution = summary["component_distributions"][name]
        print(f"  {name:26s} median {distribution['median']:.4f}  "
              f"saturated {distribution['fraction_saturated']:.0%}  "
              f"zero {distribution['fraction_zero']:.0%}")

    if not records:
        print("\nFAIL  no movements scored")
        return 1
    # The two properties that make the thresholds meaningful rather than decorative.
    if bands["LOW"] == 0:
        print("\nFAIL  nothing in the sample abstains — thresholds.low is unreachable")
        return 1
    if bands["LOW"] == len(records):
        print("\nFAIL  everything in the sample abstains — the pipeline would never speak")
        return 1
    print("\nPASS  the abstention band is reachable and not universal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
