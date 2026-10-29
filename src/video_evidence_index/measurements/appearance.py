"""Deterministic appearance measurement (non-ML)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from video_evidence_index.measurements.cuts import CutMeasurer, events_from_measurements, shot_boundaries_from_events
from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


DEFAULT_FRAME_INTERVAL = 1
DEFAULT_BLACK_LUMA_THRESHOLD = 16.0
DEFAULT_FROZEN_DIFF_THRESHOLD = 1.0
DEFAULT_DOMINANT_COLOR_LEVELS = 4
APPEARANCE_VERSION = "1.0.0"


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
    return frame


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


def _dominant_color_hex(frame: np.ndarray, levels: int) -> str:
    """Compute the dominant quantized color as an ``#rrggbb`` hex string.

    Args:
        frame: Frame array of shape ``(height, width, 3)`` with uint8 values.
        levels: Number of quantization levels per channel.

    Returns:
        The dominant color as an ``#rrggbb`` hex string.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] < 3:
        return "#000000"
    step = max(1, 256 // levels)
    quantized = (frame // step).astype(np.int32)
    codes = quantized[:, :, 0] * (levels * levels) + quantized[:, :, 1] * levels + quantized[:, :, 2]
    counts = np.bincount(codes.ravel(), minlength=levels * levels * levels)
    best_code = int(np.argmax(counts))
    red = int(best_code // (levels * levels))
    green = int((best_code // levels) % levels)
    blue = int(best_code % levels)
    return f"#{min(255, red * step):02x}{min(255, green * step):02x}{min(255, blue * step):02x}"


def appearance_measurement_from_sample(
    video_id: str,
    sample: dict[str, Any],
    measurement_index: int,
    params: dict[str, Any],
) -> Measurement:
    """Build a deterministic appearance measurement from a sampled frame.

    Args:
        video_id: Identifier of the video the sample belongs to.
        sample: Sample dictionary with ``start``, ``end`` and appearance stat fields.
        measurement_index: One-based appearance measurement index for the stable id.
        params: Deterministic appearance parameters forwarded to provenance.

    Returns:
        The deterministic appearance measurement for the sampled frame.
    """
    return Measurement(
        measurement_id=f"meas_appearance_{measurement_index:03d}",
        video_id=video_id,
        type="appearance",
        start=float(sample["start"]),
        end=float(sample["end"]),
        value={
            "brightness_mean": sample["brightness_mean"],
            "contrast": sample["contrast"],
            "saturation_mean": sample["saturation_mean"],
            "sharpness_laplacian_variance": sample["sharpness_laplacian_variance"],
            "dominant_color": sample["dominant_color"],
            "black_frame": bool(sample["black_frame"]),
            "frozen_frame": bool(sample["frozen_frame"]),
            "frame_index": int(sample["frame_index"]),
        },
        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
        provenance=DeterministicProvenance(
            type="deterministic",
            algorithm="opencv_appearance",
            version=APPEARANCE_VERSION,
            params=params,
        ),
        exact=True,
    )


class AppearanceMeasurer:
    """Deterministic appearance measurer (non-ML).

    Samples frames (configurable interval), computes color/brightness/contrast/
    saturation statistics, dominant colors, sharpness via Laplacian variance, black
    frame flags and frozen frame flags, plus per-shot aggregates.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the appearance measurer.

        Args:
            params: Optional overrides for ``frame_interval``, ``black_luma_threshold``
                and ``frozen_diff_threshold``.
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic appearance measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying configuration overrides.

        Returns:
            A list of ``appearance`` measurements: one per sampled frame plus one
            aggregate per detected shot window.

        Raises:
            Exception: Re-raises probe/decoding failures so the runner can abstain.
        """
        merged: dict[str, Any] = dict(self.params)
        if context is not None:
            merged.update(context.get("measurement_params") or {})
        frame_interval = int(merged.get("frame_interval", DEFAULT_FRAME_INTERVAL))
        black_threshold = float(merged.get("black_luma_threshold", DEFAULT_BLACK_LUMA_THRESHOLD))
        frozen_threshold = float(merged.get("frozen_diff_threshold", DEFAULT_FROZEN_DIFF_THRESHOLD))
        color_levels = int(merged.get("dominant_color_levels", DEFAULT_DOMINANT_COLOR_LEVELS))

        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)
        frame_duration = 1.0 / fps if fps > 0.0 else (1.0 / 25.0)

        if duration_seconds <= 0.0 or width <= 0 or height <= 0:
            return []

        frames_iter = media.iter_video_frames(video_path, width, height, fps, frame_interval=frame_interval)
        samples: list[dict[str, Any]] = []
        previous_gray: np.ndarray | None = None
        sample_index = 0
        current_frame = next(frames_iter, None)
        while current_frame is not None:
            timestamp, frame = current_frame
            gray = _to_gray(frame)
            luma_mean = float(np.mean(gray)) if gray.size else 0.0
            luma_std = float(np.std(gray)) if gray.size else 0.0
            saturation_mean = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[:, :, 1])) / 255.0 if frame.size else 0.0
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0
            difference = _mean_abs_diff(previous_gray, gray) if previous_gray is not None and previous_gray.shape == gray.shape else 0.0
            frozen = previous_gray is not None and difference < frozen_threshold
            black = luma_mean < black_threshold
            samples.append(
                {
                    "start": float(timestamp),
                    "end": float(min(timestamp + frame_duration, duration_seconds)),
                    "brightness_mean": luma_mean,
                    "contrast": luma_std,
                    "saturation_mean": saturation_mean,
                    "sharpness_laplacian_variance": sharpness,
                    "dominant_color": _dominant_color_hex(frame, color_levels),
                    "black_frame": black,
                    "frozen_frame": frozen,
                    "frame_index": sample_index,
                }
            )
            previous_gray = gray
            sample_index += 1
            current_frame = next(frames_iter, None)

        cut_measurements = CutMeasurer().measure(video_path, context)
        events = events_from_measurements(cut_measurements)
        boundaries = shot_boundaries_from_events(events, duration_seconds) if events else [(0.0, duration_seconds)]

        measurements: list[Measurement] = []
        for sample in samples:
            measurements.append(
                appearance_measurement_from_sample(
                    video_id="",
                    sample=sample,
                    measurement_index=len(measurements) + 1,
                    params={"frame_interval": frame_interval, "black_luma_threshold": black_threshold},
                )
            )

        for shot_start, shot_end in boundaries:
            shot_samples = [sample for sample in samples if shot_start - 1e-6 <= sample["start"] < shot_end]
            if not shot_samples:
                continue
            measurements.append(
                Measurement(
                    measurement_id=f"meas_appearance_{len(measurements) + 1:03d}",
                    video_id="",
                    type="appearance",
                    start=float(shot_start),
                    end=float(shot_end),
                    value={
                        "brightness_mean": float(np.mean([sample["brightness_mean"] for sample in shot_samples])),
                        "contrast": float(np.mean([sample["contrast"] for sample in shot_samples])),
                        "saturation_mean": float(np.mean([sample["saturation_mean"] for sample in shot_samples])),
                        "sharpness_laplacian_variance": float(
                            np.mean([sample["sharpness_laplacian_variance"] for sample in shot_samples])
                        ),
                        "dominant_colors": sorted({sample["dominant_color"] for sample in shot_samples}),
                        "black_frame": any(bool(sample["black_frame"]) for sample in shot_samples),
                        "frozen_frame": any(bool(sample["frozen_frame"]) for sample in shot_samples),
                        "frames_sampled": len(shot_samples),
                    },
                    confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                    provenance=DeterministicProvenance(
                        type="deterministic",
                        algorithm="opencv_appearance",
                        version=APPEARANCE_VERSION,
                        params={"frame_interval": frame_interval, "aggregate": "per_shot"},
                    ),
                    exact=True,
                )
            )
        return measurements
