"""Agent-facing query tools for the evidence index."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from video_evidence_index.models.base import EvidenceFact


class EvidenceQueryTool(ABC):
    """Interface for querying indexed video evidence."""

    @abstractmethod
    def search_facts(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[EvidenceFact]:
        """Return candidate evidence facts matching ``query``."""


class StubEvidenceQueryTool(EvidenceQueryTool):
    """Placeholder query tool used until semantic search is implemented."""

    def search_facts(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[EvidenceFact]:
        """Not implemented yet."""
        raise NotImplementedError("StubEvidenceQueryTool is not implemented yet")
