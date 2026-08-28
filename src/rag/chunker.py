"""Stage 4a — turning `business_documents` into index-ready records.

The name promises more splitting than this corpus needs: every one of the 28 usable
documents is a single sentence, so `split_text` returns the whole text unchanged for all
of them. It is written anyway, and driven by `retrieval.max_chunk_chars`, because the
corpus is the one part of this pipeline guaranteed to be replaced — a real company's
"business documents" are memos and decks, not one-liners — and a chunker that only exists
once the data demands it is a chunker that gets written under pressure.

What this module actually decides, and why each decision is here rather than downstream:

**Eligibility.** Two rows (`DOC014`, `DOC026`) have no `document_text`. Phase 1 already
marked them `_index_eligible = False`; this module drops them and *names them* in the
report. An empty document is not evidence, and silently indexing an empty string would
give it a similarity score, which is worse than having no row at all.

**Signal class.** `event_type` carries the corpus's own quality signal: `EVT001`-`EVT007`
are substantive, `INFO008`-`INFO030` are boilerplate. That split becomes metadata here so
Stage 5 can discount it later. It is derived from `retrieval.low_signal_event_prefix`, not
from a literal `"INFO"` in this file, so a corpus that marks its noise differently needs a
contract edit and no code change.

**What gets embedded is the text and nothing else.** It is tempting to prepend the region
and date to improve retrieval, and it does — but then a query mentioning "North" scores
North documents higher for a reason that has nothing to do with what they say, and the
region pre-filter in `retrieve.py` is already doing that job precisely. Mixing the two
would make similarity un-auditable. Text only.

**A content hash per chunk.** `embed_index.py` re-embeds only what changed, and it can
only know that if the thing that would change is hashed here.

Run:  py -3 -m src.rag.chunker
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field

import pandas as pd

from src.contracts import KpiContract, load_contract
from src.ingestion.clean import read_silver

# Silver's own eligibility flag, set in Phase 1. Read, never recomputed — deciding
# "is this row usable" in two places is how the two answers drift apart.
ELIGIBLE_FLAG = "_index_eligible"

SUBSTANTIVE = "substantive"
LOW_SIGNAL = "low_signal"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DocumentChunk:
    """One embeddable unit. `chunk_id` is the vector-store key; `document_id` is the citation."""

    chunk_id: str
    document_id: str
    text: str
    document_date: pd.Timestamp
    region: str
    event_type: str
    signal_class: str
    chunk_index: int
    chunk_count: int
    text_hash: str
    content_hash: str

    @property
    def is_low_signal(self) -> bool:
        return self.signal_class == LOW_SIGNAL

    def metadata(self) -> dict:
        """Everything `retrieve.py` filters or reports on. Chroma accepts scalars only.

        `date_ordinal` exists because the date window is a range query and Chroma compares
        `$gte`/`$lte` numerically — an ISO string would sort correctly by luck of the
        format rather than by design. Both forms are stored: the ordinal to filter on, the
        string to display.
        """
        return {
            "document_id": self.document_id,
            "document_date": self.document_date.date().isoformat(),
            "date_ordinal": int(self.document_date.toordinal()),
            "region": self.region,
            "event_type": self.event_type,
            "signal_class": self.signal_class,
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
            "text_hash": self.text_hash,
            "content_hash": self.content_hash,
        }


@dataclass
class ChunkingReport:
    """What went in, what came out, and what was refused — the third list is the point."""

    chunks: list[DocumentChunk] = field(default_factory=list)
    rows_in_corpus: int = 0
    rows_excluded: list[dict] = field(default_factory=list)
    documents_split: list[str] = field(default_factory=list)
    duplicate_text_groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def distinct_texts(self) -> int:
        return len({chunk.text_hash for chunk in self.chunks})

    @property
    def substantive_count(self) -> int:
        return sum(1 for chunk in self.chunks if not chunk.is_low_signal)

    def as_dict(self) -> dict:
        return {
            "rows_in_corpus": self.rows_in_corpus,
            "rows_indexed": len({chunk.document_id for chunk in self.chunks}),
            "chunks": len(self.chunks),
            "chunks_substantive": self.substantive_count,
            "chunks_low_signal": len(self.chunks) - self.substantive_count,
            "distinct_texts": self.distinct_texts,
            "rows_excluded": list(self.rows_excluded),
            "documents_split": list(self.documents_split),
            "duplicate_text_groups": {
                text_hash: list(ids)
                for text_hash, ids in self.duplicate_text_groups.items()
                if len(ids) > 1
            },
        }


def split_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split on sentence boundaries, falling back to a hard cut only when forced.

    Returns `[text]` untouched when it already fits, which is every document in this
    corpus. Splitting prefers to end a chunk at `. ` so a chunk is still a readable claim;
    a single sentence longer than `max_chars` is cut mid-word rather than dropped, because
    a truncated memo is still evidence and a discarded one is not.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start + overlap_chars, end)
            if boundary != -1:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return [chunk for chunk in chunks if chunk]


def signal_class_of(event_type: str, contract: KpiContract) -> str:
    """Substantive or boilerplate, per the corpus's own `event_type` convention."""
    prefix = contract.retrieval.low_signal_event_prefix
    return LOW_SIGNAL if str(event_type).startswith(prefix) else SUBSTANTIVE


def build_chunks(
    frame: pd.DataFrame | None = None, contract: KpiContract | None = None
) -> ChunkingReport:
    """Silver corpus in, embeddable chunks plus an exclusion ledger out."""
    contract = contract or load_contract()
    retrieval = contract.retrieval
    source_id = retrieval.collection
    if frame is None:
        frame = read_silver(source_id)

    report = ChunkingReport(rows_in_corpus=len(frame))
    date_column = contract.source(source_id).date_column or "document_date"

    for row in frame.sort_values("document_id").itertuples(index=False):
        document_id = str(getattr(row, "document_id"))
        text = getattr(row, "document_text")
        eligible = getattr(row, ELIGIBLE_FLAG, True)

        # Silver's verdict first, then our own read of the text. Both are recorded with a
        # reason so "why is DOC014 not in the index" is answerable without rerunning anything.
        if eligible is not True or pd.isna(text) or not str(text).strip():
            report.rows_excluded.append({
                "document_id": document_id,
                "reason": "empty document_text" if (pd.isna(text) or not str(text).strip())
                else "silver marked the row ineligible for indexing",
                "event_type": str(getattr(row, "event_type", "")),
            })
            continue

        pieces = split_text(str(text), retrieval.max_chunk_chars, retrieval.chunk_overlap_chars)
        if len(pieces) > 1:
            report.documents_split.append(document_id)
        event_type = str(getattr(row, "event_type"))
        signal = signal_class_of(event_type, contract)
        document_date = pd.Timestamp(getattr(row, date_column)).normalize()
        region = str(getattr(row, "region")).strip()

        for index, piece in enumerate(pieces):
            text_hash = _sha256(piece)
            chunk = DocumentChunk(
                chunk_id=f"{document_id}#{index}",
                document_id=document_id,
                text=piece,
                document_date=document_date,
                region=region,
                event_type=event_type,
                signal_class=signal,
                chunk_index=index,
                chunk_count=len(pieces),
                text_hash=text_hash,
                # The identity of an indexed record: change the text, the date, the region
                # or the class and it must be re-embedded; change nothing and it must not be.
                content_hash=_sha256(
                    "|".join([piece, document_date.date().isoformat(), region, event_type, signal])
                ),
            )
            report.chunks.append(chunk)
            report.duplicate_text_groups.setdefault(text_hash, []).append(chunk.chunk_id)

    return report


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    contract = load_contract()
    report = build_chunks(contract=contract)

    print(f"corpus: {report.rows_in_corpus} rows -> {len(report.chunks)} chunks "
          f"({report.substantive_count} substantive, "
          f"{len(report.chunks) - report.substantive_count} low-signal)")
    print(f"distinct texts: {report.distinct_texts} across {len(report.chunks)} chunks")

    if report.rows_excluded:
        print(f"\nexcluded {len(report.rows_excluded)} row(s), named rather than dropped:")
        for excluded in report.rows_excluded:
            print(f"  {excluded['document_id']:8s} {excluded['event_type']:8s} {excluded['reason']}")

    repeated = {h: ids for h, ids in report.duplicate_text_groups.items() if len(ids) > 1}
    if repeated:
        print(f"\n{len(repeated)} text(s) appear on more than one document — "
              f"identical text scores identically, so retrieval collapses these:")
        for ids in sorted(repeated.values(), key=len, reverse=True)[:4]:
            sample = next(c.text for c in report.chunks if c.chunk_id == ids[0])
            print(f"  x{len(ids):<3d} {sample[:64]}")

    if not report.chunks:
        print("\nFAIL  no chunks produced")
        return 1
    if len(report.rows_excluded) != report.rows_in_corpus - len(
        {chunk.document_id for chunk in report.chunks}
    ):
        print("\nFAIL  rows in corpus do not reconcile against indexed + excluded")
        return 1
    print(f"\nPASS  {len(report.chunks)} chunks from "
          f"{len({c.document_id for c in report.chunks})} documents; "
          f"{len(report.rows_excluded)} excluded and accounted for.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
