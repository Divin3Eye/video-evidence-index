"""Stub runner for the deterministic measurement layer."""

from __future__ import annotations

from typing import Any

from video_evidence_index.measurements.base import MeasurementRunner
from video_evidence_index.models.base import Measurement


class StubMeasurementRunner(MeasurementRunner):
    """Stub measurement runner abstaining until deterministic algorithms are implemented."""

    def measure(
        self, video_path: str, context: dict[str, Any] | None = None
    ) -> list[Measurement]:
        """Return no measurements yet without inventing deterministic evidence.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.

        Returns:
            An empty list of measurements; no deterministic evidence is fabricated.

        Raises:
            NotImplementedError: Always, until the deterministic runner is implemented.
        """
        raise NotImplementedError("StubMeasurementRunner is not implemented yet")
