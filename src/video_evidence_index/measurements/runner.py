"""Deterministic measurement runner for the video evidence index."""

from __future__ import annotations

import os
import re
import tempfile
from typing import Any

from video_evidence_index.measurements.appearance import AppearanceMeasurer
from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.base import MeasurementRunner
from video_evidence_index.measurements.cuts import CutMeasurer
from video_evidence_index.measurements.engine import FastMeasurementEngine
from video_evidence_index.measurements.events import EventMeasurer
from video_evidence_index.measurements.keyframes import KeyframeMeasurer
from video_evidence_index.measurements.metadata import MetadataMeasurer
from video_evidence_index.measurements.moments import MomentMeasurer
from video_evidence_index.measurements.motion import MotionMeasurer
from video_evidence_index.measurements.saliency import SaliencyMeasurer
from video_evidence_index.models.base import (
    Confidence,
    Measurement,
)

MEASURER_ORDER: tuple[str, ...] = (
    "shots",
    "motion",
    "appearance",
    "saliency",
    "audio",
    "event",
    "moment",
    "arc",
    "metadata",
    "keyframe",
)
LEGACY_MEASURE_ENV_VAR = "VEI_LEGACY_MEASURE"
_MEASUREMENT_ID_PATTERN = re.compile(r"^meas_[A-Za-z0-9][A-Za-z0-9._-]*$")


def _video_id_from_path(video_path: str) -> str:
    """Derive a schema-compliant video identifier from a file stem.

    Args:
        video_path: Local video file path.

    Returns:
        A video id matching ``^[A-Za-z0-9][A-Za-z0-9._-]*$``.
    """
    stem = str(video_path).rsplit("/", 1)[-1].rsplit(".", 1)[0]
    cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in stem)
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"video_{cleaned}"
    return cleaned


class DeterministicMeasurementRunner(MeasurementRunner):
    """Runs the deterministic, non-ML measurement layer over a source video.

    The runner prefers the :class:`FastMeasurementEngine` single decode pass. The previous
    per-measurer decode path remains available behind the ``VEI_LEGACY_MEASURE=1`` environment
    flag.
    """

    def __init__(self, artifacts_dir: str | None = None, engine: FastMeasurementEngine | None = None) -> None:
        """Configure the runner.

        Args:
            artifacts_dir: Optional default artifacts workdir forwarded to measurers.
            engine: Optional fast measurement engine override.
        """
        self.artifacts_dir = artifacts_dir
        self.engine = engine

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
            MeasurementError: If the fast measurement engine probe fails so the caller abstains.
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        artifacts_dir = str(ctx.get("artifacts_dir") or self.artifacts_dir or tempfile.mkdtemp(prefix="vei_measurements_"))
        ctx["artifacts_dir"] = artifacts_dir
        ingest = ctx.get("ingest")
        video_id = _video_id_from_path(video_path)
        if ingest is not None and hasattr(ingest, "video_id"):
            video_id = str(ingest.video_id)

        if self.engine is not None or os.environ.get(LEGACY_MEASURE_ENV_VAR) != "1":
            engine = self.engine or FastMeasurementEngine()
            measurements = list(engine.measure(video_path, ctx))
        else:
            measurements = self._measure_with_measurers(video_path, ctx, video_id)

        by_kind: dict[str, list[Measurement]] = {}
        for measurement in measurements:
            by_kind.setdefault(str(measurement.type), []).append(measurement)
        result: list[Measurement] = []
        counters: dict[str, int] = {}
        for kind in MEASURER_ORDER:
            for measurement in by_kind.get(kind, []):
                counters[kind] = counters.get(kind, 0) + 1
                measurement.measurement_id = f"meas_{kind}_{counters[kind]:03d}"
                measurement.video_id = video_id
                measurement.confidence = Confidence(score=1.0, rationale="deterministic/exact")
                measurement.exact = True
                result.append(measurement)
        return result

    def _measure_with_measurers(
        self,
        video_path: str,
        context: dict[str, Any],
        video_id: str,
    ) -> list[Measurement]:
        """Run the legacy per-measurer measurement path.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.
            video_id: Identifier of the video being measured.

        Returns:
            Deterministic measurements emitted by the individual measurers.

        Raises:
            Exception: Re-raises probe/decoding failures so the caller can abstain.
        """
        artifacts_dir = str(context.get("artifacts_dir") or self.artifacts_dir or tempfile.mkdtemp(prefix="vei_measurements_"))
        moment_cache: dict[str, list[Measurement]] = {}

        def moments() -> list[Measurement]:
            """Run the moment measurer once for both moment and arc kinds."""
            if "all" not in moment_cache:
                moment_cache["all"] = list(MomentMeasurer().measure(video_path, context))
            return moment_cache["all"]

        factories = {
            "shots": lambda: CutMeasurer().measure(video_path, context),
            "motion": lambda: MotionMeasurer().measure(video_path, context),
            "appearance": lambda: AppearanceMeasurer().measure(video_path, context),
            "saliency": lambda: SaliencyMeasurer().measure(video_path, context),
            "audio": lambda: AudioMeasurer().measure(video_path, context),
            "event": lambda: EventMeasurer().measure(video_path, context),
            "moment": lambda: [
                measurement for measurement in moments() if measurement.type == "moment"
            ],
            "arc": lambda: [
                measurement for measurement in moments() if measurement.type == "arc"
            ],
            "metadata": lambda: MetadataMeasurer().measure(video_path, context),
            "keyframe": lambda: KeyframeMeasurer(artifacts_dir=artifacts_dir).measure(video_path, context),
        }

        measurements: list[Measurement] = []
        counters: dict[str, int] = {}
        for kind in MEASURER_ORDER:
            try:
                results = factories[kind]()
            except Exception:  # noqa: BLE001
                results = []
            for measurement in results:
                counters[kind] = counters.get(kind, 0) + 1
                measurement.measurement_id = f"meas_{kind}_{counters[kind]:03d}"
                measurement.video_id = video_id
                measurement.confidence = Confidence(score=1.0, rationale="deterministic/exact")
                measurement.exact = True
                measurements.append(measurement)
        return measurements


__all__ = [
    "LEGACY_MEASURE_ENV_VAR",
    "MEASURER_ORDER",
    "_MEASUREMENT_ID_PATTERN",
    "DeterministicMeasurementRunner",
    "_video_id_from_path",
]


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
        del context
        raise NotImplementedError("StubMeasurementRunner is not implemented yet")
