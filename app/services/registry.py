"""JSON-backed registry of ingested documents (metadata + their chunk ids)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    sha256: str
    pages: int
    chunk_ids: list[str]
    size_bytes: int
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def chunks(self) -> int:
        return len(self.chunk_ids)


class DocumentRegistry:
    """In-memory dict with O(1) lookup by id and by content hash, persisted atomically."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._by_id: dict[str, DocumentRecord] = {}
        self._by_hash: dict[str, str] = {}

    def load(self) -> None:
        if not self._path.exists():
            return
        for raw in json.loads(self._path.read_text()):
            self._index(DocumentRecord(**raw))

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in self._by_id.values()], indent=2))
        os.replace(tmp, self._path)  # atomic on POSIX and Windows

    def _index(self, record: DocumentRecord) -> None:
        self._by_id[record.doc_id] = record
        self._by_hash[record.sha256] = record.doc_id

    def add(self, record: DocumentRecord) -> None:
        self._index(record)

    def remove(self, doc_id: str) -> DocumentRecord | None:
        record = self._by_id.pop(doc_id, None)
        if record is not None:
            self._by_hash.pop(record.sha256, None)
        return record

    def get(self, doc_id: str) -> DocumentRecord | None:
        return self._by_id.get(doc_id)

    def get_by_hash(self, sha256: str) -> DocumentRecord | None:
        doc_id = self._by_hash.get(sha256)
        return self._by_id.get(doc_id) if doc_id else None

    def list(self) -> list[DocumentRecord]:
        return sorted(self._by_id.values(), key=lambda r: r.created_at, reverse=True)

    def __len__(self) -> int:
        return len(self._by_id)
