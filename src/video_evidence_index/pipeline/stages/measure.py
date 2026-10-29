"""Measurement stage: run the deterministic, non-ML measurement layer."""

from __future__ import annotations

from typing import Any

from video_evidence_index.errors import MeasurementError
from video_evidence_index.measurements import DeterministicMeasurementRunner
from video_evidence_index.pipeline.context import IngestResult, MeasurementResult
from video_evidence_index.pipeline.stages.base import Stage


class MeasurementStage(Stage):
    """Run deterministic measurements over the ingested source video."""

    def name(self) -> str:
        """Return the measurement stage identifier."""
        return "measure"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Run all deterministic measurers over the ingested video.

        Args:
            context: Pipeline context with a completed ``ingest`` result.

        Returns:
            The updated pipeline context with a ``measurements`` result.

        Raises:
            MeasurementError: If required context is missing or the runner fails.
        """
        ingest = context.get("ingest")
        if not isinstance(ingest, IngestResult):
            raise MeasurementError("MeasurementStage requires a completed ingest result in context['ingest'].")
        video_path = str(ingest.path)
        runner = DeterministicMeasurementRunner(artifacts_dir=str(context.get("artifacts_dir") or ""))
        measurements = runner.measure(video_path, context=context)
        context["measurements"] = MeasurementResult(measurements=list(measurements))
        return context
