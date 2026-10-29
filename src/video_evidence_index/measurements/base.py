"""Interfaces for the deterministic measurement layer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from video_evidence_index.models.base import Measurement


class MeasurementRunner(ABC):
    """Contract for running deterministic measurement protocols over source media."""

    @abstractmethod
    def measure(
        self, video_path: str, context: dict[str, Any] | None = None
    ) -> list[Measurement]:
        """Return deterministic measurements with exact timestamps for ``video_path``.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.

        Returns:
            Deterministic measurements with exact timestamps and confidence 1.0.

        Raises:
            NotImplementedError: If the concrete measurement runner is not implemented yet.
        """
        raise NotImplementedError("MeasurementRunner implementation is pending")
