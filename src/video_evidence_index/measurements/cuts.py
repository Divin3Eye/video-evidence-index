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
MONO_BLEND_TOLERANCE = 1.0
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


def hard_cut_events(
    pairs: list[tuple[float, float, np.ndarray, np.ndarray]],
    frame_diff_threshold: float,
) -> list[dict[str, Any]]:
    """Return hard cut events from consecutive frame pairs exceeding the diff threshold.

    Args:
        pairs: Consecutive frame pairs as ``(start_time, end_time, from_frame, to_frame)``.
        frame_diff_threshold: Mean pixel difference above which a transition is a hard cut.

    Returns:
        A list of hard cut events keyed by the start of the transitioned frame.
    """
    events: list[dict[str, Any]] = []
    for start_time, end_time, from_frame, to_frame in pairs:
        if _mean_abs_diff(from_frame, to_frame) > frame_diff_threshold:
            events.append({"kind": "cut", "start": float(end_time), "end": float(end_time)})
    return events


def _dissolve_event_from_diffs(
    diffs: list[float],
    first_frame: float,
    last_frame: float,
    before_luma: float,
    after_luma: float,
    fade_energy_threshold: float,
    frame_diff_threshold: float,
    min_blend_frames: int,
) -> dict[str, Any] | None:
    """Return a dissolve/fade event from cheap per-pair diff and luma scalars.

    A transition qualifies only when the window spans several frames, the mean pixel
    difference stays above the fade energy threshold, never reaches the hard-cut diff
    threshold, and the diffs blend monotonically (no abrupt re-entry).

    Args:
        diffs: Mean absolute frame differences for the consecutive pairs in the window.
        first_frame: Start timestamp of the transition window in seconds.
        last_frame: End timestamp of the transition window in seconds.
        before_luma: Mean luma of the frame preceding the transition.
        after_luma: Mean luma of the frame following the transition.
        fade_energy_threshold: Mean diff above which a transition is gradual.
        frame_diff_threshold: Mean diff at or above which a transition is a hard cut.
        min_blend_frames: Minimum number of frames a dissolve window must span.

    Returns:
        The dissolve/fade event dictionary, or ``None`` when the window is not gradual.
    """
    if len(diffs) < min_blend_frames:
        return None
    window_max = max(diffs) if diffs else 0.0
    window_mean = float(sum(diffs) / len(diffs)) if diffs else 0.0
    if window_mean <= fade_energy_threshold or window_max >= frame_diff_threshold:
        return None
    for previous_value, current_value in zip(diffs, diffs[1:]):
        if current_value < previous_value - MONO_BLEND_TOLERANCE:
            return None
    kind = "dissolve" if before_luma > DEFAULT_BLACK_LUMA_THRESHOLD and after_luma > DEFAULT_BLACK_LUMA_THRESHOLD else "fade"
    return {"kind": kind, "start": float(first_frame), "end": float(last_frame)}


def dissolve_event_from_window(
    window_pairs: list[tuple[float, float, np.ndarray, np.ndarray]],
    fade_energy_threshold: float,
    frame_diff_threshold: float,
    min_blend_frames: int = 3,
) -> dict[str, Any] | None:
    """Return a dissolve/fade event when a window shows a sustained monotonic blend.

    A transition qualifies only when the window spans several frames, the mean pixel
    difference stays above the fade energy threshold, never reaches the hard-cut diff
    threshold, and the diffs blend monotonically (no abrupt re-entry).

    Args:
        window_pairs: Consecutive frame pairs inside the sliding window.
        fade_energy_threshold: Mean diff above which a transition is gradual.
        frame_diff_threshold: Mean diff at or above which a transition is a hard cut.
        min_blend_frames: Minimum number of frames a dissolve window must span.

    Returns:
        The dissolve/fade event dictionary, or ``None`` when the window is not gradual.
    """
    if len(window_pairs) < min_blend_frames:
        return None
    diffs = [_mean_abs_diff(from_frame, to_frame) for _, _, from_frame, to_frame in window_pairs]
    first_frame = float(window_pairs[0][0])
    last_frame = float(window_pairs[-1][1])
    before_gray = _to_gray(window_pairs[0][2])
    after_gray = _to_gray(window_pairs[-1][3])
    before_luma = float(before_gray.mean()) if before_gray.size else 0.0
    after_luma = float(after_gray.mean()) if after_gray.size else 0.0
    return _dissolve_event_from_diffs(diffs, first_frame, last_frame, before_luma, after_luma, fade_energy_threshold, frame_diff_threshold, min_blend_frames)


def dissolve_event_from_luma_series(
    window: list[tuple[float, float, float, float, float]],
    fade_energy_threshold: float,
    frame_diff_threshold: float,
    min_blend_frames: int = 3,
) -> dict[str, Any] | None:
    """Return a dissolve/fade event from cheap scalar transition-window entries.

    Each window entry is a ``(start_time, end_time, diff, from_luma, to_luma)`` tuple
    carrying the consecutive pair timestamps, the mean pixel difference and the mean
    luma of both frames; full frames are never retained.

    Args:
        window: Consecutive transition pairs as ``(start_time, end_time, diff, from_luma, to_luma)`` tuples.
        fade_energy_threshold: Mean diff above which a transition is gradual.
        frame_diff_threshold: Mean diff at or above which a transition is a hard cut.
        min_blend_frames: Minimum number of frames a dissolve window must span.

    Returns:
        The dissolve/fade event dictionary, or ``None`` when the window is not gradual.
    """
    if len(window) < min_blend_frames:
        return None
    diffs = [float(entry[2]) for entry in window]
    return _dissolve_event_from_diffs(
        diffs,
        float(window[0][0]),
        float(window[-1][1]),
        float(window[0][3]),
        float(window[-1][4]),
        fade_energy_threshold,
        frame_diff_threshold,
        min_blend_frames,
    )


def merge_shot_events(
    events: list[dict[str, Any]],
    min_event_gap_seconds: float,
) -> list[dict[str, Any]]:
    """Sort shot events by start time and merge near-duplicate boundaries.

    Args:
        events: Shot boundary events with ``kind`` and ``start``/``end`` fields.
        min_event_gap_seconds: Minimum separation kept between merged events.

    Returns:
        A sorted list of unique shot events.
    """
    ordered = sorted(events, key=lambda event: (float(event["start"]), float(event["end"])))
    unique: list[dict[str, Any]] = []
    for event in ordered:
        if unique and abs(float(event["start"]) - float(unique[-1]["start"])) < min_event_gap_seconds:
            continue
        unique.append(event)
    return unique


def build_shot_measurements(
    events: list[dict[str, Any]],
    video_id: str,
    min_event_gap_seconds: float,
    params: dict[str, Any],
) -> list[Measurement]:
    """Build shot boundary measurements from sorted shot events.

    Args:
        events: Shot boundary events with ``kind`` and ``start``/``end`` fields.
        video_id: Identifier of the video the events belong to.
        min_event_gap_seconds: Minimum separation between merged events.
        params: Deterministic detector parameters forwarded to provenance.

    Returns:
        The deterministic shot measurements for hard cuts and gradual transitions.
    """
    unique_events = merge_shot_events(events, min_event_gap_seconds)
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
                video_id=video_id,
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
                        "frame_diff_threshold": float(params.get("frame_diff_threshold") or DEFAULT_FRAME_DIFF_THRESHOLD),
                        "fade_window_seconds": float(params.get("fade_window_seconds") or DEFAULT_FADE_WINDOW_SECONDS),
                        "fade_energy_threshold": float(params.get("fade_energy_threshold") or DEFAULT_FADE_ENERGY_THRESHOLD),
                    },
                ),
                exact=True,
            )
        )
    return measurements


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
                current = next(frame_iter, None)
                if current is None:
                    break
                next_timestamp, next_frame = current
                pairs.append((timestamp, next_timestamp, frame, next_frame))
                previous = current
            events.extend(hard_cut_events(pairs, frame_diff_threshold))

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
                    event = dissolve_event_from_window(window_pairs, fade_energy_threshold, frame_diff_threshold)
                    if event is not None:
                        events.append(event)

        for event in self._pyscenedetect_cuts(video_path, min_event_gap_seconds):
            if all(abs(float(event["start"]) - float(existing["start"])) >= min_event_gap_seconds for existing in events):
                events.append(event)

        measurements = build_shot_measurements(
            events,
            _video_id_for(video_path),
            min_event_gap_seconds,
            {
                "frame_diff_threshold": frame_diff_threshold,
                "fade_window_seconds": fade_window_seconds,
                "fade_energy_threshold": fade_energy_threshold,
            },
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
