"""Deterministic container and stream metadata measurement."""

from __future__ import annotations

from typing import Any

from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


METADATA_VERSION = "1.0.0"


class MetadataMeasurer:
    """Deterministic container/stream metadata measurer via ffprobe.

    All values are read directly from the source container through ffprobe; no
    content interpretation is performed.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the metadata measurer.

        Args:
            params: Optional overrides; currently unused but kept for interface symmetry.
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic container/stream metadata measurements.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying configuration overrides.

        Returns:
            A single ``metadata`` measurement covering the full source duration.

        Raises:
            Exception: Re-raises probe failures so the runner can abstain.
        """
        del context
        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        value: dict[str, Any] = {
            "codec": str(probe.get("video_codec") or ""),
            "width": int(probe.get("width") or 0),
            "height": int(probe.get("height") or 0),
            "fps": float(probe.get("fps") or 0.0),
            "audio_codec": probe.get("audio_codec"),
            "has_audio": bool(probe.get("has_audio")),
            "duration_seconds": duration_seconds,
            "tool_version": probe.get("tool_version"),
        }
        return [
            Measurement(
                measurement_id="meas_metadata_001",
                video_id="",
                type="metadata",
                start=0.0,
                end=float(duration_seconds),
                value=value,
                confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                provenance=DeterministicProvenance(
                    type="deterministic",
                    algorithm="ffprobe",
                    version=str(probe.get("tool_version") or "1.0"),
                    params={"detail": "stream"},
                ),
                exact=True,
            )
        ]
