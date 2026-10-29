"""Local filesystem implementations of the storage interfaces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_evidence_index.storage.base import IndexStore, VectorStore


class LocalIndexStore(IndexStore):
    """Local filesystem JSON writer for validated evidence indexes."""

    def save_index(self, video_id: str, document: dict[str, Any], output_dir: str | Path) -> Path:
        """Persist ``document`` to ``<output_dir>/indexes/<video_id>.json``.

        Args:
            video_id: Identifier of the video the index belongs to.
            document: Validated video evidence index document.
            output_dir: Root directory for persisted indexes.

        Returns:
            The filesystem path of the written index document.

        Raises:
            OSError: If the index file cannot be written.
        """
        directory = Path(output_dir) / "indexes"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{video_id}.json"
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return path

    def load_index(self, video_id: str, output_dir: str | Path) -> dict[str, Any] | None:
        """Load the persisted index document for ``video_id``, if present.

        Args:
            video_id: Identifier of the video the index belongs to.
            output_dir: Root directory for persisted indexes.

        Returns:
            The parsed index document, or ``None`` when absent.
        """
        path = Path(output_dir) / "indexes" / f"{video_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


class StubVectorStore(VectorStore):
    """In-memory vector store stub used until a real vector backend is configured."""

    def __init__(self) -> None:
        """Initialize the stub with an empty collection registry."""
        self._collections: dict[str, list[list[float]]] = {}

    def upsert(
        self,
        collection: str,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        """Store ``vectors`` into ``collection`` in memory.

        Args:
            collection: Collection name.
            vectors: Embedding vectors to store.
            payloads: Optional parallel payloads per vector.
        """
        self._collections[collection] = list(vectors)

    def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return no neighbours from the in-memory stub.

        Args:
            collection: Collection name.
            query_vector: Query embedding.
            limit: Maximum number of neighbours to return.

        Returns:
            An empty list; semantic search is not implemented yet.
        """
        return []


__all__ = ["LocalIndexStore", "StubVectorStore"]
