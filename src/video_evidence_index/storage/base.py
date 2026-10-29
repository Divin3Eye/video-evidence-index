"""Storage layer interfaces for vector similarity and metadata persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from video_evidence_index.models.base import EvidenceFact


class VectorStore(ABC):
    """Vector similarity store for embedding-backed evidence retrieval."""

    @abstractmethod
    def upsert(
        self,
        collection: str,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        """Insert or update ``vectors`` into ``collection``."""

    @abstractmethod
    def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return ``limit`` nearest neighbours for ``query_vector``."""


class MetadataStore(ABC):
    """Metadata persistence for evidence records."""

    @abstractmethod
    def save(self, fact: EvidenceFact) -> None:
        """Persist an evidence fact."""

    @abstractmethod
    def get(self, fact_id: str) -> EvidenceFact | None:
        """Load an evidence fact by identifier."""


class IndexStore(ABC):
    """Persistence interface for validated video evidence index documents."""

    @abstractmethod
    def save_index(self, video_id: str, document: dict[str, Any], output_dir: str | Path) -> Path:
        """Persist ``document`` as ``<output_dir>/indexes/<video_id>.json``."""

    @abstractmethod
    def load_index(self, video_id: str, output_dir: str | Path) -> dict[str, Any] | None:
        """Load the persisted index document for ``video_id``, if present."""
