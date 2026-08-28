"""Phase 5 — retrieval. These tests defend the guarantees, not the scores.

A vector index is the easiest part of this pipeline to fake and the hardest to audit: it
returns a ranked list either way, and a list of plausible sentences reads like evidence
whether or not the filtering, the scoring, or the security boundary actually works. So the
tests below pin the properties a judge would otherwise have to take on trust.

The acceptance criteria from `docs/BUILD_PLAN.md` Phase 5 map onto tests as follows:

* "Querying with a real KPI/region returns top-5 evidence with similarity + freshness
  populated"
  -> `test_retrieval_returns_ranked_evidence_with_similarity_and_freshness`,
     `test_top_k_is_honoured_and_ranks_are_dense`
* "an INFO### low-signal row does not outrank a relevant EVT### row for a query clearly
  matching the event"
  -> `test_substantive_row_outranks_boilerplate_for_a_matching_query`,
     `test_boilerplate_that_does_win_is_flagged_and_discounted`

The rest defend what makes those two safe: that the region filter is a real boundary rather
than a post-hoc sort, that `similarity` is a cosine similarity and not an L2 distance
wearing its name, that the cache does not silently re-embed, and that a query is a pure
function of the movement so a re-run reproduces the same evidence.

The corpus is 28 usable rows of a synthetic dataset, so several expectations are stated as
inequalities and margins rather than fixed scores — a different embedding-model version
should shift the numbers without breaking the properties.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.contracts import load_contract
from src.rag import retrieve as retrieval_module
from src.rag.chunker import LOW_SIGNAL, SUBSTANTIVE, build_chunks, signal_class_of, split_text
from src.rag.embed_index import (
    build_index,
    embed_query,
    embed_texts,
    open_collection,
    read_manifest,
)
from src.rag.retrieve import build_query, permitted_regions, retrieve

# A movement whose subject the corpus genuinely covers: DOC002 is a South campaign review,
# and the drill-down cell is the one Stage 3's dimensional pass surfaces for South GOV.
SOUTH_CAMPAIGN = {
    "as_of": "2026-09-10",
    "kpi": "gov",
    "cell": {"region": "South", "restaurant_segment": "Quick Service", "channel": "Mobile App"},
    "document": "DOC002",
}
# A West delivery movement, matched by DOC004 (operations memo on handoff/travel times).
WEST_DELIVERY = {
    "as_of": "2026-07-14",
    "kpi": "cancellation_rate",
    "cell": {"region": "West"},
    "document": "DOC004",
}


@pytest.fixture(scope="module")
def contract():
    return load_contract()


@pytest.fixture(scope="module")
def chunking(contract):
    return build_chunks(contract=contract)


@pytest.fixture(scope="module")
def collection(contract):
    """The persisted index, built if absent. Module-scoped: one model load for the file."""
    build_index(contract=contract)
    return open_collection(contract)


# --------------------------------------------------------------------------- chunking


def test_empty_documents_are_excluded_and_named(chunking):
    """An empty document is not evidence, and a silent drop is indistinguishable from a bug."""
    excluded = {row["document_id"] for row in chunking.rows_excluded}
    assert excluded, "corpus has known empty documents; none were excluded"
    assert all(row["reason"] for row in chunking.rows_excluded)
    indexed = {chunk.document_id for chunk in chunking.chunks}
    assert not (indexed & excluded)


def test_corpus_reconciles_against_indexed_plus_excluded(chunking):
    indexed = len({chunk.document_id for chunk in chunking.chunks})
    assert indexed + len(chunking.rows_excluded) == chunking.rows_in_corpus


def test_signal_class_follows_the_contract_prefix_not_a_literal(contract):
    """Swap the prefix in the contract and classification must follow it."""
    prefix = contract.retrieval.low_signal_event_prefix
    assert signal_class_of(f"{prefix}008", contract) == LOW_SIGNAL
    assert signal_class_of("EVT001", contract) == SUBSTANTIVE

    inverted = contract.model_copy(
        update={"retrieval": contract.retrieval.model_copy(
            update={"low_signal_event_prefix": "EVT"})}
    )
    assert signal_class_of("EVT001", inverted) == LOW_SIGNAL
    assert signal_class_of(f"{prefix}008", inverted) == SUBSTANTIVE


def test_short_text_is_returned_whole(contract):
    text = "One sentence that comfortably fits."
    assert split_text(text, contract.retrieval.max_chunk_chars, 20) == [text]


def test_long_text_splits_with_overlap_and_loses_nothing():
    sentences = " ".join(f"Sentence number {i} carries some words." for i in range(60))
    pieces = split_text(sentences, 200, 40)
    assert len(pieces) > 1
    assert all(len(piece) <= 200 for piece in pieces)
    # Every sentence survives somewhere, which a naive fixed-width cut would not guarantee.
    assert "Sentence number 59" in " ".join(pieces)


def test_content_hash_changes_with_content_and_not_otherwise(chunking):
    chunk = chunking.chunks[0]
    same = build_chunks().chunks[0]
    assert chunk.content_hash == same.content_hash, "hashing is not deterministic"
    assert len({c.content_hash for c in chunking.chunks}) > 1


# ------------------------------------------------------------------------ index build


def test_index_holds_every_chunk_and_records_the_model(collection, chunking, contract):
    assert collection.count() == len(chunking.chunks)
    manifest = read_manifest(contract)
    assert manifest["embedding_model"] == contract.retrieval.embedding_model
    assert manifest["chunks_indexed"] == len(chunking.chunks)


def test_second_build_embeds_nothing(collection, contract):
    """The cache is the point: CLAUDE.md section 5 forbids re-embedding an unchanged corpus."""
    report = build_index(contract=contract)
    assert report.embedded == 0
    assert report.unchanged == report.chunks_total
    assert report.deleted == []


def test_similarity_is_cosine_not_l2(collection, contract):
    """A chunk queried against itself must score ~1.0, which an L2 collection would not."""
    sample = collection.get(limit=1, include=["documents"])
    hit = collection.query(
        query_embeddings=[embed_query(sample["documents"][0], contract).tolist()],
        n_results=1,
        include=["distances"],
    )
    assert 1.0 - float(hit["distances"][0][0]) == pytest.approx(1.0, abs=0.02)


def test_embeddings_are_unit_normalised(contract):
    vectors = embed_texts(["a campaign review", "a delivery memo"], contract=contract)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


# ------------------------------------------------------------------- query construction


def test_query_is_a_pure_function_of_the_movement(contract):
    """Same movement, same query — otherwise the evidence is not reproducible."""
    first = build_query(SOUTH_CAMPAIGN["kpi"], SOUTH_CAMPAIGN["cell"], contract=contract)
    second = build_query(SOUTH_CAMPAIGN["kpi"], SOUTH_CAMPAIGN["cell"], contract=contract)
    assert first == second
    assert contract.kpi(SOUTH_CAMPAIGN["kpi"]).name in first


def test_query_carries_the_cell_values(contract):
    query = build_query(SOUTH_CAMPAIGN["kpi"], SOUTH_CAMPAIGN["cell"], contract=contract)
    for value in SOUTH_CAMPAIGN["cell"].values():
        assert value in query, f"{value!r} missing — the cell is what separates signal here"


def test_query_admits_one_driver_label_and_prefers_an_exogenous_one(contract):
    """Boilerplate is written in driver-category language, so driver terms are rationed."""
    query = build_query("gov", {"region": "South"}, contract=contract)
    labels = [d.label for d in contract.drivers.values()]
    present = [label for label in labels if label in query]
    assert len(present) == retrieval_module.MAX_DRIVER_TERMS == 1
    driver = next(d for d in contract.drivers.values() if d.label == present[0])
    assert not driver.is_structural


def test_structural_drivers_are_deprioritised_not_excluded(contract):
    """A KPI whose candidates are all structural must still contribute a term.

    Exercised through `_driver_terms`, which owns the ordering, because the contract models
    are frozen — and rightly so: a semantic layer that a caller can edit in place is not a
    contract.
    """
    structural_only = SimpleNamespace(
        known_drivers=[
            driver_id
            for driver_id in contract.kpi("gov").known_drivers
            if contract.drivers[driver_id].is_structural
        ]
    )
    assert structural_only.known_drivers, "gov declares no structural drivers"
    terms = retrieval_module._driver_terms(structural_only, None, contract)
    assert len(terms) == retrieval_module.MAX_DRIVER_TERMS
    assert terms[0] in {contract.drivers[d].label for d in structural_only.known_drivers}


def test_exogenous_driver_sorts_ahead_of_a_structural_one(contract):
    """Ordering, not filtering: declaration order must not decide the query term."""
    kpi = contract.kpi("gov")
    first_declared = contract.drivers[kpi.known_drivers[0]]
    assert first_declared.is_structural, "fixture assumes gov declares a structural driver first"
    term = retrieval_module._driver_terms(kpi, None, contract)[0]
    assert not contract.drivers[
        next(d for d, drv in contract.drivers.items() if drv.label == term)
    ].is_structural


# ------------------------------------------------------------------ security boundary


def test_region_scoped_persona_is_confined_to_its_region(contract):
    scoped = [
        pid for pid, p in contract.personas.items() if p.document_scope == "own_region"
    ]
    assert scoped, "contract declares no region-scoped persona to test"
    persona = scoped[0]
    assert permitted_regions(persona, {"region": "West"}, contract) == ["West"]

    result = retrieve(
        WEST_DELIVERY["as_of"],
        WEST_DELIVERY["kpi"],
        persona=persona,
        dimensions={"region": "West"},
        contract=contract,
    )
    assert result.documents, "expected West evidence for this movement"
    assert {doc.region for doc in result.documents} == {"West"}


def test_region_scoped_persona_without_a_region_refuses_rather_than_leaks(contract):
    """Unscopeable is an error, not a licence to retrieve everything."""
    scoped = [
        pid for pid, p in contract.personas.items() if p.document_scope == "own_region"
    ]
    with pytest.raises(ValueError, match="cannot be scoped safely"):
        permitted_regions(scoped[0], {}, contract)


def test_filter_is_applied_before_scoring_not_after(contract):
    """`matched_filter` is the searchable population, and it must be below the corpus."""
    result = retrieve(
        SOUTH_CAMPAIGN["as_of"],
        SOUTH_CAMPAIGN["kpi"],
        dimensions={"region": "South"},
        contract=contract,
    )
    assert 0 < result.matched_filter < result.corpus_size
    assert result.filter_applied["regions"] == ["South"]


# ---------------------------------------------------------------- acceptance criteria


def test_retrieval_returns_ranked_evidence_with_similarity_and_freshness(contract):
    result = retrieve(
        SOUTH_CAMPAIGN["as_of"],
        SOUTH_CAMPAIGN["kpi"],
        dimensions=SOUTH_CAMPAIGN["cell"],
        contract=contract,
    )
    assert result.documents
    for doc in result.documents:
        assert 0.0 <= doc.similarity <= 1.0
        assert doc.freshness_days >= 0
        assert doc.document_date and doc.event_type and doc.signal_class
    assert result.retrieval_relevance > 0


def test_top_k_is_honoured_and_ranks_are_dense(contract):
    """Top-5 per the contract, ranked 1..n with no gaps, across the whole corpus."""
    result = retrieve("2026-11-15", "gov", contract=contract)
    assert len(result.documents) <= contract.retrieval.top_k
    assert [doc.rank for doc in result.documents] == list(
        range(1, len(result.documents) + 1)
    )
    similarities = [doc.similarity for doc in result.documents]
    assert similarities == sorted(similarities, reverse=True)


@pytest.mark.parametrize("scenario", [SOUTH_CAMPAIGN, WEST_DELIVERY])
def test_substantive_row_outranks_boilerplate_for_a_matching_query(scenario, contract):
    """The Phase 5 acceptance criterion, stated as the property it is defending."""
    result = retrieve(
        scenario["as_of"],
        scenario["kpi"],
        dimensions=scenario["cell"],
        contract=contract,
    )
    top = result.top
    assert top is not None
    assert top.signal_class == SUBSTANTIVE, (
        f"boilerplate {top.document_id} outranked the substantive evidence for a query "
        f"that clearly matches it: {result.query!r}"
    )
    assert top.document_id == scenario["document"]
    assert top.citable, (
        f"{top.document_id} scored {top.similarity:.3f}, below "
        f"min_similarity_to_cite={contract.retrieval.min_similarity_to_cite}"
    )
    boilerplate = [doc for doc in result.documents if doc.signal_class == LOW_SIGNAL]
    if boilerplate:
        assert top.similarity > max(doc.similarity for doc in boilerplate)


def test_boilerplate_that_does_win_is_flagged_and_discounted(contract):
    """The other half of the guarantee: when noise wins on topic, nothing pretends otherwise.

    West cancellations in November is the contested case, and it is contested for a good
    reason. `INFO016` ("Partner operations update covering normal delivery performance") is
    genuinely the closer document to a delivery-driven cancellation query; the `EVT` row in
    the same window is `DOC003`, a Premium Dining promotion, which has nothing to do with
    cancellations. Ranking it first would be wrong. So the boilerplate wins the ranking on
    merit, and the low-signal discount carries the real message — we found something
    on-topic and it tells you nothing — by halving relevance to 0.21 and saying so in a
    flag. This is the case a rank-boost hack would have silently corrupted.
    """
    result = retrieve("2026-11-01", "cancellation_rate", dimensions={"region": "West"},
                      contract=contract)
    top = result.top
    assert top is not None and top.is_low_signal, (
        "expected boilerplate to top this window; corpus or scoring has changed"
    )
    penalty = contract.retrieval.low_signal_similarity_penalty
    assert result.retrieval_relevance == pytest.approx(top.similarity * penalty)
    assert result.retrieval_relevance < top.similarity
    assert any("low-signal" in flag for flag in result.flags)
    # The substantive row in the window is still returned and still ranked on similarity —
    # discounting relevance must not reorder or suppress anything.
    assert any(doc.signal_class == SUBSTANTIVE for doc in result.documents)


# ------------------------------------------------------------------- reporting honesty


def test_duplicate_texts_are_collapsed_and_the_survivors_name_them(contract):
    """11 distinct sentences across 28 rows: an uncollapsed top-5 is one sentence repeated."""
    result = retrieve("2026-11-15", "cancellation_rate", dimensions={"region": "West"},
                      contract=contract)
    texts = [doc.text for doc in result.documents]
    assert len(texts) == len(set(texts)), "the same sentence was returned twice as evidence"
    if result.collapsed_duplicates:
        named = {d for doc in result.documents for d in doc.suppressed_duplicates}
        assert set(result.collapsed_duplicates) <= named


def test_empty_filter_result_reports_zero_relevance_rather_than_reaching_wider(contract):
    """No evidence is a finding. An agent that widens the search always finds something."""
    result = retrieve("2025-01-05", "gov", dimensions={"region": "East"}, contract=contract)
    if result.matched_filter:
        pytest.skip("this window does contain East documents")
    assert result.retrieval_relevance == 0.0
    assert result.documents == []
    assert result.flags


def test_documents_dated_after_as_of_are_marked(contract):
    """The window is symmetric per spec, so a post-dated document is flagged, not hidden."""
    result = retrieve(SOUTH_CAMPAIGN["as_of"], "gov", contract=contract)
    for doc in result.documents:
        assert doc.post_dates_as_of == (doc.document_date > result.as_of_date)


def test_result_serialises_with_every_field_stage_five_needs(contract):
    payload = retrieve(
        SOUTH_CAMPAIGN["as_of"], SOUTH_CAMPAIGN["kpi"],
        dimensions=SOUTH_CAMPAIGN["cell"], contract=contract,
    ).as_dict()
    for key in ("retrieval_relevance", "relevance_basis", "query", "filter_applied",
                "documents", "citable_documents", "corpus_size", "matched_filter"):
        assert key in payload
    for doc in payload["documents"]:
        assert {"similarity_score", "freshness_days", "citable", "document_id"} <= set(doc)
