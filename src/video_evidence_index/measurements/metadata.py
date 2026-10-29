"""Deterministic container and stream metadata measurement interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from video_evidence_index.models.base import Measurement


class MetadataMeasurer(ABC):
    """Interface for deterministic container/stream metadata measurements."""

    @abstractmethod
    def measure(self, video_path: str) -> list[Measurement]:
        """Return deterministic container/stream metadata measurements.

        Args:
            video_path: Local filesystem path to the source video.

        Returns:
            A list of metadata measurements with container and stream properties.

        Raises:
            NotImplementedError: Metadata measurement algorithm is not implemented yet.
        """
        raise NotImplementedError("MetadataMeasurer is not implemented yet")
