"""Deterministic measurement runner for the video evidence index."""

from __future__ import annotations

import re
import tempfile
from typing import Any

from video_evidence_index.measurements.appearance import AppearanceMeasurer
from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.base import MeasurementRunner
from video_evidence_index.measurements.cuts import CutMeasurer
from video_evidence_index.measurements.keyframes import KeyframeMeasurer
from video_evidence_index.measurements.metadata import MetadataMeasurer
from video_evidence_index.measurements.motion import MotionMeasurer
from video_evidence_index.measurements.saliency import SaliencyMeasurer
from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement


MEASURER_ORDER: tuple[str, ...] = (
    "shots",
    "motion",
    "appearance",
    "saliency",
    "audio",
    "metadata",
    "keyframe",
)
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

    The runner composes the individual deterministic measurers in a fixed order,
    abstains (skips) measurers that fail, and assigns stable measurement identifiers
    of the form ``meas_<type>_<index>`` per measurement kind.
    """

    def __init__(self, artifacts_dir: str | None = None) -> None:
        """Configure the runner.

        Args:
            artifacts_dir: Optional default artifacts workdir forwarded to measurers.
        """
        self.artifacts_dir = artifacts_dir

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
            Exception: Re-raises probe/decoding failures so the caller can abstain.
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        artifacts_dir = str(ctx.get("artifacts_dir") or self.artifacts_dir or tempfile.mkdtemp(prefix="vei_measurements_"))
        ctx["artifacts_dir"] = artifacts_dir
        ingest = ctx.get("ingest")
        video_id = _video_id_from_path(video_path)
        if ingest is not None and hasattr(ingest, "video_id"):
            video_id = str(ingest.video_id)

        factories = {
            "shots": lambda: CutMeasurer().measure(video_path, ctx),
            "motion": lambda: MotionMeasurer().measure(video_path, ctx),
            "appearance": lambda: AppearanceMeasurer().measure(video_path, ctx),
            "saliency": lambda: SaliencyMeasurer().measure(video_path, ctx),
            "audio": lambda: AudioMeasurer().measure(video_path, ctx),
            "metadata": lambda: MetadataMeasurer().measure(video_path, ctx),
            "keyframe": lambda: KeyframeMeasurer(artifacts_dir=artifacts_dir).measure(video_path, ctx),
        }

        measurements: list[Measurement] = []
        counters: dict[str, int] = {}
        for kind in MEASURER_ORDER:
            try:
                results = factories[kind]()
            except Exception:
                continue
            for measurement in results:
                counters[kind] = counters.get(kind, 0) + 1
                measurement.measurement_id = f"meas_{kind}_{counters[kind]:03d}"
                measurement.video_id = video_id
                measurement.confidence = Confidence(score=1.0, rationale="deterministic/exact")
                measurement.exact = True
                measurements.append(measurement)
        return measurements


__all__ = [
    "DeterministicMeasurementRunner",
    "MEASURER_ORDER",
    "_MEASUREMENT_ID_PATTERN",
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
