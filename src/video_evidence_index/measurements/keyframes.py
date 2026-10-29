"""Deterministic keyframe measurement."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from video_evidence_index.measurements.cuts import CutMeasurer, events_from_measurements, shot_boundaries_from_events
from video_evidence_index.measurements.saliency import SaliencyMeasurer
from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


KEYFRAME_VERSION = "1.0.0"


def _video_id_for(path: str) -> str:
    """Derive a schema-compliant video identifier from a file stem.

    Args:
        path: Local video file path.

    Returns:
        A video id matching ``^[A-Za-z0-9][A-Za-z0-9._-]*$``.
    """
    stem = str(path).rsplit("/", 1)[-1].rsplit(".", 1)[0]
    cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in stem)
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"video_{cleaned}"
    return cleaned


class KeyframeMeasurer:
    """Deterministic keyframe measurer saving frames per shot and per salient event.

    Keyframe images are written under the artifacts workdir and referenced by
    timestamp-grounded paths recorded in the emitted measurements.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        boundaries: list[tuple[float, float]] | None = None,
        salient_timestamps: list[float] | None = None,
    ) -> None:
        """Configure the keyframe measurer.

        Args:
            params: Optional overrides; currently unused but kept for interface symmetry.
            artifacts_dir: Optional workdir for saved keyframe images.
            boundaries: Optional precomputed shot boundaries ``(start, end)`` windows.
            salient_timestamps: Optional precomputed salient event timestamps to keyframe.
        """
        self.params = dict(params or {})
        self.artifacts_dir = artifacts_dir
        self.boundaries = boundaries
        self.salient_timestamps = salient_timestamps

    def measure(
        self,
        video_path: str,
        context: dict[str, Any] | None = None,
        boundaries: list[tuple[float, float]] | None = None,
        salient_timestamps: list[float] | None = None,
    ) -> list[Measurement]:
        """Return deterministic keyframe measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.
            boundaries: Optional precomputed shot boundaries ``(start, end)`` windows.
            salient_timestamps: Optional precomputed salient event timestamps to keyframe.

        Returns:
            A list of ``keyframe`` measurements referencing saved keyframe images.

        Raises:
            Exception: Re-raises extraction failures so the runner can abstain.
        """
        artifacts = str((context or {}).get("artifacts_dir") or self.artifacts_dir or tempfile.mkdtemp(prefix="vei_keyframes_"))
        keyframe_root = Path(artifacts) / "keyframes"
        keyframe_root.mkdir(parents=True, exist_ok=True)
        video_id = _video_id_for(video_path)
        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)

        measurements: list[Measurement] = []
        if duration_seconds > 0.0 and width > 0 and height > 0:
            resolved_boundaries = boundaries if boundaries is not None else self._shot_boundaries(video_path, context, duration_seconds)
            for index, (start, end) in enumerate(resolved_boundaries, start=1):
                shot_id = f"shot_{index:03d}"
                timestamp = float((start + end) / 2.0)
                frame_bytes = media.extract_keyframe(video_path, timestamp)
                shot_dir = keyframe_root / video_id / shot_id
                shot_dir.mkdir(parents=True, exist_ok=True)
                (shot_dir / f"{timestamp:.3f}.jpg").write_bytes(frame_bytes)
                measurements.append(
                    Measurement(
                        measurement_id=f"meas_keyframe_{len(measurements) + 1:03d}",
                        video_id=video_id,
                        type="keyframe",
                        start=timestamp,
                        end=timestamp,
                        value={
                            "ref": f"keyframes/{video_id}/{shot_id}/{timestamp:.3f}.jpg",
                            "shot_id": shot_id,
                            "timestamp_seconds": timestamp,
                        },
                        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                        provenance=DeterministicProvenance(
                            type="deterministic",
                            algorithm="ffmpeg",
                            version="1.0.0",
                            params={"timestamp_seconds": timestamp},
                        ),
                        exact=True,
                    )
                )
            salient_source = salient_timestamps if salient_timestamps is not None else [
                float(saliency.start) for saliency in SaliencyMeasurer().measure(video_path, context)
            ]
            for timestamp in salient_source:
                frame_bytes = media.extract_keyframe(video_path, float(timestamp))
                salient_dir = keyframe_root / video_id / "salient"
                salient_dir.mkdir(parents=True, exist_ok=True)
                (salient_dir / f"{float(timestamp):.3f}.jpg").write_bytes(frame_bytes)
                measurements.append(
                    Measurement(
                        measurement_id=f"meas_keyframe_{len(measurements) + 1:03d}",
                        video_id=video_id,
                        type="keyframe",
                        start=float(timestamp),
                        end=float(timestamp),
                        value={
                            "ref": f"keyframes/{video_id}/salient/{float(timestamp):.3f}.jpg",
                            "event": "salient",
                            "timestamp_seconds": float(timestamp),
                        },
                        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                        provenance=DeterministicProvenance(
                            type="deterministic",
                            algorithm="ffmpeg",
                            version="1.0.0",
                            params={"timestamp_seconds": float(timestamp)},
                        ),
                        exact=True,
                    )
                )
        return measurements

    def _shot_boundaries(self, video_path: str, context: dict[str, Any] | None, duration_seconds: float) -> list[tuple[float, float]]:
        """Derive shot boundaries from deterministic cut events.

        Args:
            video_path: Local video path.
            context: Optional pipeline context.
            duration_seconds: Source duration in seconds.

        Returns:
            A list of ``(start, end)`` shot windows; falls back to a single window when
            no cut events are available.
        """
        boundaries = [(0.0, float(duration_seconds))]
        try:
            cut_measurements = CutMeasurer().measure(video_path, context)
            events = events_from_measurements(cut_measurements)
            if events:
                boundaries = shot_boundaries_from_events(events, float(duration_seconds))
        except Exception:
            boundaries = [(0.0, float(duration_seconds))]
        return boundaries
