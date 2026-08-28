"""Stage 4b — building and persisting the vector index.

`all-MiniLM-L6-v2` runs locally, so embedding this corpus is free and takes about a
second. That makes it tempting to rebuild from scratch on every run, and CLAUDE.md section 5
explicitly forbids it — not because 28 documents are expensive, but because the habit is
what fails when the corpus is 28,000. So this module is incremental by construction: it
reads the content hashes already in the collection, embeds only the chunks whose hash is
new or changed, and deletes ids that no longer exist upstream. A second run does no
embedding work at all and says so.

Three details worth stating because getting them wrong is silent rather than loud:

**Cosine space, set at collection creation.** Chroma's default is L2. With L2 the number it
returns is a squared distance that does not map onto a 0-1 similarity, so `1 - distance`
would be meaningless — and it would still *rank* correctly for normalized vectors, which is
exactly why nobody notices. `hnsw:space: cosine` plus `normalize_embeddings=True` makes
`similarity = 1 - distance` an honest cosine similarity, which is what Stage 5 divides its
confidence weight by.

**Embeddings are computed here and passed in explicitly.** Chroma can call an embedding
function itself, but then the model that produced the index is a Chroma configuration
detail rather than a contract value, and a silent default-model swap would change every
score. The contract names the model; this module loads that model and hands over vectors.

**The Keras 3 guard.** `sentence-transformers` imports `transformers`, which probes for
TensorFlow, and a Keras 3 install makes that probe raise. Setting `TRANSFORMERS_NO_TF`
before the import is the documented escape hatch; it must run before any transitive import
of `transformers`, which is why it sits above the imports rather than inside a function.

Run:  py -3 -m src.rag.embed_index          # incremental
      py -3 -m src.rag.embed_index --rebuild
"""

from __future__ import annotations

import os

# Must precede any transitive `transformers` import — see the module docstring.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.contracts import KpiContract, load_contract
from src.rag.chunker import ChunkingReport, DocumentChunk, build_chunks

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "_index_manifest.json"

# Cosine, so `1 - distance` is a similarity in [0, 1]. See the module docstring.
COLLECTION_METADATA = {"hnsw:space": "cosine"}

_MODEL_CACHE: dict[str, object] = {}


def persist_directory(contract: KpiContract | None = None) -> Path:
    contract = contract or load_contract()
    return REPO_ROOT / contract.retrieval.persist_directory


def load_model(contract: KpiContract | None = None):
    """The embedding model named by the contract, loaded once per process.

    Cached because a `SentenceTransformer` costs a few seconds to construct and both the
    index build and every subsequent query need the same one — and because the index and
    the queries embedded against it *must* be the same model or the scores are nonsense.
    """
    contract = contract or load_contract()
    name = contract.retrieval.embedding_model
    if name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer  # deferred: slow import

        _MODEL_CACHE[name] = SentenceTransformer(name)
    return _MODEL_CACHE[name]


def embed_texts(texts: list[str], contract: KpiContract | None = None) -> np.ndarray:
    """Unit-normalized embeddings, the form cosine distance assumes."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = load_model(contract)
    return np.asarray(
        model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )


def embed_query(text: str, contract: KpiContract | None = None) -> np.ndarray:
    return embed_texts([text], contract=contract)[0]


def _client(contract: KpiContract):
    import chromadb

    directory = persist_directory(contract)
    directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(directory))


def open_collection(contract: KpiContract | None = None, create: bool = False):
    """Handle on the persisted collection. `create=False` fails loudly if it is missing."""
    contract = contract or load_contract()
    client = _client(contract)
    name = contract.retrieval.collection
    if create:
        return client.get_or_create_collection(name=name, metadata=COLLECTION_METADATA)
    try:
        return client.get_collection(name=name)
    except Exception as error:  # chroma raises its own NotFoundError subclass
        raise FileNotFoundError(
            f"vector collection {name!r} not found in {persist_directory(contract)}. "
            f"Build it first:  py -3 -m src.rag.embed_index"
        ) from error


@dataclass
class IndexReport:
    """What the build did. `embedded` of 0 on an unchanged corpus is the cache working."""

    collection: str
    model: str
    dimensions: int = 0
    chunks_total: int = 0
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    rebuilt: bool = False
    chunking: dict = field(default_factory=dict)

    @property
    def embedded(self) -> int:
        return len(self.added) + len(self.updated)

    def as_dict(self) -> dict:
        return {
            "collection": self.collection,
            "embedding_model": self.model,
            "dimensions": self.dimensions,
            "chunks_indexed": self.chunks_total,
            "embedded_this_run": self.embedded,
            "added": list(self.added),
            "updated": list(self.updated),
            "deleted": list(self.deleted),
            "unchanged": self.unchanged,
            "full_rebuild": self.rebuilt,
            "chunking": dict(self.chunking),
        }


def build_index(
    rebuild: bool = False,
    contract: KpiContract | None = None,
    chunking: ChunkingReport | None = None,
) -> IndexReport:
    """Bring the persisted collection in line with silver, embedding only what changed."""
    contract = contract or load_contract()
    chunking = chunking or build_chunks(contract=contract)
    chunks: list[DocumentChunk] = chunking.chunks

    client = _client(contract)
    name = contract.retrieval.collection
    if rebuild:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass  # nothing to delete on a first run; not an error
    collection = client.get_or_create_collection(name=name, metadata=COLLECTION_METADATA)

    report = IndexReport(
        collection=name,
        model=contract.retrieval.embedding_model,
        chunks_total=len(chunks),
        rebuilt=rebuild,
        chunking=chunking.as_dict(),
    )

    existing = collection.get(include=["metadatas"])
    existing_hashes = {
        chunk_id: (metadata or {}).get("content_hash")
        for chunk_id, metadata in zip(existing.get("ids", []), existing.get("metadatas", []))
    }
    desired = {chunk.chunk_id: chunk for chunk in chunks}

    stale = [chunk_id for chunk_id in existing_hashes if chunk_id not in desired]
    if stale:
        collection.delete(ids=stale)
        report.deleted = sorted(stale)

    pending: list[DocumentChunk] = []
    for chunk_id, chunk in desired.items():
        if chunk_id not in existing_hashes:
            report.added.append(chunk_id)
            pending.append(chunk)
        elif existing_hashes[chunk_id] != chunk.content_hash:
            report.updated.append(chunk_id)
            pending.append(chunk)
        else:
            report.unchanged += 1

    if pending:
        vectors = embed_texts([chunk.text for chunk in pending], contract=contract)
        report.dimensions = int(vectors.shape[1])
        collection.upsert(
            ids=[chunk.chunk_id for chunk in pending],
            embeddings=vectors.tolist(),
            documents=[chunk.text for chunk in pending],
            metadatas=[chunk.metadata() for chunk in pending],
        )
    else:
        # Nothing to embed, so read the width off the index rather than loading the model.
        probe = collection.get(limit=1, include=["embeddings"])
        vectors = probe.get("embeddings")
        if vectors is not None and len(vectors):
            report.dimensions = int(len(vectors[0]))

    report.added = sorted(report.added)
    report.updated = sorted(report.updated)
    _write_manifest(report, contract)
    return report


def _write_manifest(report: IndexReport, contract: KpiContract) -> Path:
    path = persist_directory(contract) / MANIFEST_NAME
    payload = report.as_dict()
    payload["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["source"] = f"data/silver/{contract.retrieval.collection}.parquet"
    payload["retrieval_config"] = contract.retrieval.model_dump(exclude={"corpus_note"})
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_manifest(contract: KpiContract | None = None) -> dict:
    contract = contract or load_contract()
    path = persist_directory(contract) / MANIFEST_NAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    rebuild = "--rebuild" in argv
    contract = load_contract()

    report = build_index(rebuild=rebuild, contract=contract)
    print(f"collection : {report.collection}  ({report.chunks_total} chunks, "
          f"{report.dimensions}-dim)")
    print(f"model      : {report.model}")
    print(f"persisted  : {persist_directory(contract).relative_to(REPO_ROOT)}")
    print(f"embedded   : {report.embedded} this run "
          f"({len(report.added)} added, {len(report.updated)} updated, "
          f"{report.unchanged} unchanged, {len(report.deleted)} deleted)")

    collection = open_collection(contract)
    count = collection.count()
    if count != report.chunks_total:
        print(f"\nFAIL  collection holds {count} vectors, expected {report.chunks_total}")
        return 1

    # A round trip proves cosine space is really in force: a chunk queried against itself
    # must come back at similarity 1.0, not at some L2 number that merely ranks first.
    sample = collection.get(limit=1, include=["documents"])
    text = sample["documents"][0]
    hit = collection.query(
        query_embeddings=[embed_query(text, contract).tolist()],
        n_results=1,
        include=["distances"],
    )
    similarity = 1.0 - float(hit["distances"][0][0])
    if not 0.98 <= similarity <= 1.001:
        print(f"\nFAIL  self-similarity {similarity:.4f} is not ~1.0 — the collection is "
              f"probably not in cosine space")
        return 1

    print(f"\nPASS  {count} vectors persisted, self-similarity {similarity:.4f} confirms "
          f"cosine space; manifest written to "
          f"{(persist_directory(contract) / MANIFEST_NAME).relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
