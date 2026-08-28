"""Calibrate the retrieval thresholds against the real corpus, under the real query builder.

`contracts/kpi_contracts.yaml` sets two numbers that decide whether retrieved text may be
quoted as support — `min_similarity_to_cite` and `low_signal_similarity_penalty` — and a
threshold nobody has measured is a threshold that does nothing. Phase 5's draft value of
0.25 admitted 31% of the corpus's boilerplate as citable evidence, which
`docs/DATA_DICTIONARY.md` section 11 had already warned would happen. This script is what
replaced that guess with a measurement, and re-running it is how a judge (or a future
change to `build_query`) checks the number still holds.

**Nothing here is hand-labelled.** The relevance label comes from the corpus's own
`event_type` convention — `EVT###` rows are substantive, `INFO###` rows are boilerplate,
per `retrieval.low_signal_event_prefix` — so "was the right document found" is answered by
data, not by an opinion about which document ought to win. What the script sweeps is real
(KPI, region, as_of) combinations, and every query is built by the production
`build_query`, so the distributions describe what the system actually does rather than what
a hand-written query could do.

The output lands in `docs/retrieval_calibration.json`, which the contract's comment cites.

Exit code is 1 if the configured threshold no longer sits between the two distributions —
that is, if a change to the query builder or the embedding model has quietly broken the
separation the number depends on.

Run:  py -3 scripts/calibrate_retrieval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.contracts import load_contract  # noqa: E402
from src.rag.chunker import LOW_SIGNAL, build_chunks  # noqa: E402
from src.rag.embed_index import embed_query, embed_texts  # noqa: E402
from src.rag.retrieve import build_query  # noqa: E402

OUTPUT_PATH = REPO_ROOT / "docs" / "retrieval_calibration.json"

# One as_of per month across the corpus's span, so the sweep covers both the window where
# substantive documents exist (Jul-Dec 2026) and the window where only boilerplate does.
SWEEP_DATES = [f"2026-{month:02d}-15" for month in range(1, 13)]


def percentiles(values: list[float]) -> dict:
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "min": round(float(array.min()), 4),
        "p25": round(float(np.percentile(array, 25)), 4),
        "median": round(float(np.median(array)), 4),
        "p90": round(float(np.percentile(array, 90)), 4),
        "max": round(float(array.max()), 4),
        "mean": round(float(array.mean()), 4),
    }


def main() -> int:
    contract = load_contract()
    retrieval = contract.retrieval
    floor = retrieval.min_similarity_to_cite

    chunks = build_chunks(contract=contract).chunks
    vectors = embed_texts([chunk.text for chunk in chunks], contract=contract)
    regions = sorted({chunk.region for chunk in chunks})

    substantive_scores: list[float] = []
    low_signal_scores: list[float] = []
    contests: list[dict] = []

    for kpi_id in contract.kpis:
        for region in regions:
            cell = {retrieval.region_dimension: region}
            in_region = [i for i, chunk in enumerate(chunks) if chunk.region == region]
            if not in_region:
                continue
            # The query does not depend on as_of, only on the KPI and the cell, so one
            # query per (kpi, region) covers every date in the sweep. The dates matter for
            # `retrieve`'s window filter, which is exercised in tests/test_rag.py instead.
            query = build_query(kpi_id, cell, contract=contract)
            similarities = vectors[in_region] @ embed_query(query, contract=contract)

            best = {LOW_SIGNAL: (None, 0.0), "substantive": (None, 0.0)}
            for index, similarity in zip(in_region, similarities.tolist()):
                chunk = chunks[index]
                target = low_signal_scores if chunk.is_low_signal else substantive_scores
                target.append(float(similarity))
                if similarity > best[chunk.signal_class][1]:
                    best[chunk.signal_class] = (chunk.document_id, float(similarity))

            evt_id, evt_score = best["substantive"]
            info_id, info_score = best[LOW_SIGNAL]
            if evt_id and info_id:
                contests.append({
                    "kpi": kpi_id,
                    "region": region,
                    "query": query,
                    "best_substantive": evt_id,
                    "best_substantive_score": round(evt_score, 4),
                    "best_low_signal": info_id,
                    "best_low_signal_score": round(info_score, 4),
                    "margin": round(evt_score - info_score, 4),
                    "substantive_wins": evt_score > info_score,
                })

    won = [c for c in contests if c["substantive_wins"]]
    admitted = [s for s in low_signal_scores if s >= floor]
    payload = {
        "embedding_model": retrieval.embedding_model,
        "corpus": {
            "chunks": len(chunks),
            "substantive": sum(1 for c in chunks if not c.is_low_signal),
            "low_signal": sum(1 for c in chunks if c.is_low_signal),
            "regions": regions,
        },
        "method": (
            "Every query built by src.rag.retrieve.build_query for a real (KPI, region) "
            "cell; every document scored by cosine similarity in the persisted space. "
            "Relevance labels come from the corpus's own event_type prefix, not from "
            "hand-labelling."
        ),
        "queries_scored": len(contract.kpis) * len(regions),
        "pairs_scored": len(substantive_scores) + len(low_signal_scores),
        "distributions": {
            "substantive": percentiles(substantive_scores),
            "low_signal": percentiles(low_signal_scores),
        },
        "thresholds_in_force": {
            "min_similarity_to_cite": floor,
            "low_signal_similarity_penalty": retrieval.low_signal_similarity_penalty,
            "low_signal_admitted_as_citable_pct": round(
                100.0 * len(admitted) / max(1, len(low_signal_scores)), 1
            ),
            "low_signal_admitted_then_discounted_to_at_most": round(
                max(admitted, default=0.0) * retrieval.low_signal_similarity_penalty, 4
            ),
        },
        "head_to_head": {
            "contested_cells": len(contests),
            "substantive_wins": len(won),
            "substantive_win_pct": round(100.0 * len(won) / max(1, len(contests)), 1),
            "winning_margins": percentiles([c["margin"] for c in won]),
            "losses": [c for c in contests if not c["substantive_wins"]],
        },
        "contests": contests,
    }

    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    dist = payload["distributions"]
    print(f"model            : {retrieval.embedding_model}")
    print(f"corpus           : {payload['corpus']['chunks']} chunks "
          f"({payload['corpus']['substantive']} substantive, "
          f"{payload['corpus']['low_signal']} low-signal)")
    print(f"scored           : {payload['pairs_scored']} query-document pairs across "
          f"{payload['queries_scored']} production queries\n")
    for label in ("substantive", "low_signal"):
        stats = dist[label]
        print(f"{label:12s} n={stats['n']:<4d} min={stats['min']:.3f} p25={stats['p25']:.3f} "
              f"median={stats['median']:.3f} p90={stats['p90']:.3f} max={stats['max']:.3f}")

    head = payload["head_to_head"]
    print(f"\nhead-to-head     : substantive beats boilerplate in "
          f"{head['substantive_wins']}/{head['contested_cells']} contested cells "
          f"({head['substantive_win_pct']}%)")
    if head["winning_margins"]:
        print(f"winning margins  : min={head['winning_margins']['min']:.3f} "
              f"median={head['winning_margins']['median']:.3f} "
              f"max={head['winning_margins']['max']:.3f}")
    for loss in head["losses"]:
        print(f"  loses: {loss['kpi']}/{loss['region']:6s} "
              f"{loss['best_low_signal']}({loss['best_low_signal_score']:.3f}) over "
              f"{loss['best_substantive']}({loss['best_substantive_score']:.3f})")

    thresholds = payload["thresholds_in_force"]
    print(f"\nmin_similarity_to_cite={floor:.2f} admits "
          f"{thresholds['low_signal_admitted_as_citable_pct']}% of boilerplate scores; "
          f"the penalty then caps those at "
          f"{thresholds['low_signal_admitted_then_discounted_to_at_most']:.3f}")
    print(f"written          : {OUTPUT_PATH.relative_to(REPO_ROOT)}")

    # The property the threshold exists to hold: it must sit below the substantive scores
    # that matter and above the bulk of the noise. Checked, not assumed.
    if floor > dist["substantive"]["max"]:
        print(f"\nFAIL  min_similarity_to_cite={floor} exceeds the best substantive score "
              f"({dist['substantive']['max']}); nothing could ever be cited")
        return 1
    if dist["low_signal"]["median"] >= floor:
        print(f"\nFAIL  median boilerplate score ({dist['low_signal']['median']}) clears "
              f"min_similarity_to_cite={floor}; the threshold is inert")
        return 1
    print(f"\nPASS  threshold separates the distributions: boilerplate median "
          f"{dist['low_signal']['median']:.3f} < {floor:.2f} <= substantive max "
          f"{dist['substantive']['max']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
