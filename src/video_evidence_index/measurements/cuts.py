"""Deterministic shot and cut measurement (non-ML)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


DEFAULT_FRAME_DIFF_THRESHOLD = 38.0
DEFAULT_FADE_WINDOW_SECONDS = 0.5
DEFAULT_FADE_ENERGY_THRESHOLD = 3.0
DEFAULT_MIN_EVENT_GAP_SECONDS = 0.25
DEFAULT_BLACK_LUMA_THRESHOLD = 16.0
MEASUREMENT_VERSION = "1.0.0"


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB frame to a single-channel grayscale array.

    Args:
        frame: Frame array of shape ``(height, width, 3)`` with uint8 values.

    Returns:
        The grayscale ``(height, width)`` uint8 array.
    """
    if frame is None or frame.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def _mean_abs_diff(first: np.ndarray, second: np.ndarray) -> float:
    """Compute the mean absolute pixel difference between two frames.

    Args:
        first: First frame array.
        second: Second frame array.

    Returns:
        The mean absolute difference in 0-255 intensity units.
    """
    if first.size == 0 or second.size == 0 or first.shape != second.shape:
        return 0.0
    return float(np.mean(np.abs(first.astype(np.float32) - second.astype(np.float32))))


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


def events_from_measurements(measurements: list[Measurement]) -> list[dict[str, Any]]:
    """Collect shot boundary events from a list of deterministic measurements.

    Args:
        measurements: Deterministic measurements; ``shots`` measurements carrying a
            ``kind`` of ``cut``, ``fade`` or ``dissolve`` are treated as boundary events.

    Returns:
        A sorted list of shot boundary event dictionaries.
    """
    events: list[dict[str, Any]] = []
    for measurement in measurements:
        if str(measurement.type) != "shots":
            continue
        kind = str(measurement.value.get("kind") or "")
        if kind not in {"cut", "fade", "dissolve"}:
            continue
        events.append(
            {
                "kind": kind,
                "start": float(measurement.start),
                "end": float(measurement.end),
            }
        )
    return sorted(events, key=lambda event: (float(event["start"]), float(event["end"])))


def shot_boundaries_from_events(
    events: list[dict[str, Any]],
    duration_seconds: float,
) -> list[tuple[float, float]]:
    """Derive shot windows (start, end) from sorted shot boundary events.

    Args:
        events: Sorted shot boundary events with ``kind`` and ``start``/``end``.
        duration_seconds: Total source duration in seconds.

    Returns:
        A list of ``(start, end)`` shot windows covering the source timeline.
    """
    starts = {0.0}
    for event in events:
        start = float(event.get("start") or 0.0)
        if start > 0.0 and start < float(duration_seconds):
            starts.add(start)
    ordered = sorted(starts)
    boundaries = [ordered[0]]
    for start in ordered[1:]:
        if start - boundaries[-1] >= 1e-6:
            boundaries.append(start)
    windows: list[tuple[float, float]] = []
    for index, start in enumerate(boundaries):
        end = boundaries[index + 1] if index + 1 < len(boundaries) else float(duration_seconds)
        windows.append((float(start), float(min(end, float(duration_seconds)))))
    return windows


class CutMeasurer:
    """Deterministic shot/cut measurer using frame differences and PySceneDetect signals.

    The primary boundary detector compares consecutive decoded frames with a
    configurable mean pixel-difference threshold. A secondary PySceneDetect
    content-detection pass is merged into the event stream when available; both are
    non-ML detectors. Fades and dissolves are detected from gradual luma changes over
    sliding windows.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the cut detector.

        Args:
            params: Optional overrides for thresholds (``frame_diff_threshold``,
                ``fade_window_seconds``, ``fade_energy_threshold``, ``min_event_gap_seconds``).
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic cut/fade/dissolve measurements with exact boundaries.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying configuration overrides.

        Returns:
            A list of ``shots`` measurements; hard cuts map to boundary events while
            fades/dissolves map to gradual-transition events.

        Raises:
            Exception: Re-raises probe/decoding failures so the runner can abstain.
        """
        merged: dict[str, Any] = dict(self.params)
        if context is not None:
            merged.update(context.get("measurement_params") or {})
        frame_diff_threshold = float(merged.get("frame_diff_threshold", DEFAULT_FRAME_DIFF_THRESHOLD))
        fade_window_seconds = float(merged.get("fade_window_seconds", DEFAULT_FADE_WINDOW_SECONDS))
        fade_energy_threshold = float(merged.get("fade_energy_threshold", DEFAULT_FADE_ENERGY_THRESHOLD))
        min_event_gap_seconds = float(merged.get("min_event_gap_seconds", DEFAULT_MIN_EVENT_GAP_SECONDS))

        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)

        events: list[dict[str, Any]] = []
        if duration_seconds > 0.0 and width > 0 and height > 0:
            frame_iter = media.iter_video_frames(video_path, width, height, fps, frame_interval=1)
            pairs: list[tuple[float, float, np.ndarray, np.ndarray]] = []
            previous = next(frame_iter, None)
            while previous is not None:
                timestamp, frame = previous
                gray = _to_gray(frame)
                current = next(frame_iter, None)
                if current is None:
                    break
                next_timestamp, next_frame = current
                next_gray = _to_gray(next_frame)
                pairs.append((timestamp, next_timestamp, gray, next_gray))
                previous = current
            for start_time, end_time, from_gray, to_gray in pairs:
                difference = _mean_abs_diff(from_gray, to_gray)
                if difference > frame_diff_threshold:
                    events.append({"kind": "cut", "start": end_time, "end": end_time})

            if fade_window_seconds > 0.0 and pairs:
                frames_per_window = max(2, int(round(fade_window_seconds * fps))) if fps > 0.0 else 5
                windows: list[list[tuple[float, float, np.ndarray, np.ndarray]]] = []
                current_window: list[tuple[float, float, np.ndarray, np.ndarray]] = [pairs[0]]
                for pair in pairs[1:]:
                    if len(current_window) >= frames_per_window:
                        windows.append(current_window)
                        current_window = [pair]
                    else:
                        current_window.append(pair)
                if current_window:
                    windows.append(current_window)
                for window_pairs in windows:
                    diffs = [_mean_abs_diff(from_gray, to_gray) for _, _, from_gray, to_gray in window_pairs]
                    window_max = max(diffs) if diffs else 0.0
                    window_mean = sum(diffs) / len(diffs) if diffs else 0.0
                    if window_mean > fade_energy_threshold and window_max < frame_diff_threshold:
                        first_frame = window_pairs[0][0]
                        last_frame = window_pairs[-1][1]
                        before_gray = window_pairs[0][2]
                        after_gray = window_pairs[-1][3]
                        before_luma = float(before_gray.mean()) if before_gray.size else 0.0
                        after_luma = float(after_gray.mean()) if after_gray.size else 0.0
                        kind = "dissolve" if before_luma > DEFAULT_BLACK_LUMA_THRESHOLD and after_luma > DEFAULT_BLACK_LUMA_THRESHOLD else "fade"
                        events.append({"kind": kind, "start": first_frame, "end": last_frame})

        for event in self._pyscenedetect_cuts(video_path, min_event_gap_seconds):
            if all(abs(float(event["start"]) - float(existing["start"])) >= min_event_gap_seconds for existing in events):
                events.append(event)

        events = sorted(events, key=lambda event: (float(event["start"]), float(event["end"])))
        unique_events: list[dict[str, Any]] = []
        for event in events:
            if unique_events and abs(float(event["start"]) - float(unique_events[-1]["start"])) < min_event_gap_seconds:
                continue
            unique_events.append(event)

        measurements: list[Measurement] = []
        for index, event in enumerate(unique_events, start=1):
            kind = str(event["kind"])
            start = float(event["start"])
            end = float(event["end"])
            if kind == "cut":
                value: dict[str, Any] = {
                    "kind": "cut",
                    "cut_id": f"cut_{index:03d}",
                    "start": start,
                    "end": end,
                }
                algorithm = "opencv_histogram"
            else:
                value = {
                    "kind": kind,
                    "fade_id": f"fade_{index:03d}",
                    "start": start,
                    "end": end,
                }
                algorithm = "opencv_luma_window"
            measurements.append(
                Measurement(
                    measurement_id=f"meas_shots_{index:03d}",
                    video_id=_video_id_for(video_path),
                    type="shots",
                    start=start,
                    end=end,
                    value=value,
                    confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                    provenance=DeterministicProvenance(
                        type="deterministic",
                        algorithm=algorithm,
                        version=MEASUREMENT_VERSION,
                        params={
                            "frame_diff_threshold": frame_diff_threshold,
                            "fade_window_seconds": fade_window_seconds,
                            "fade_energy_threshold": fade_energy_threshold,
                        },
                    ),
                    exact=True,
                )
            )
        return measurements

    def _pyscenedetect_cuts(self, video_path: str, min_event_gap_seconds: float) -> list[dict[str, Any]]:
        """Return additional cut events from the PySceneDetect content detector.

        Args:
            video_path: Local filesystem path to the source video.
            min_event_gap_seconds: Minimum separation between merged events.

        Returns:
            A list of additional cut events; empty when PySceneDetect is unavailable or fails.
        """
        try:
            from scenedetect import detect as sd_detect  # type: ignore[import-not-found]
            from scenedetect.detection import ContentDetector  # type: ignore[import-not-found]
        except Exception:
            return []
        try:
            detected = list(sd_detect(video_path, ContentDetector()))
        except Exception:
            return []
        events: list[dict[str, Any]] = []
        for scene in detected:
            start = float(getattr(scene, "start_time", 0.0) or 0.0)
            if start <= 0.0:
                continue
            if any(abs(start - float(event["start"])) < min_event_gap_seconds for event in events):
                continue
            events.append({"kind": "cut", "start": start, "end": start})
        return events
