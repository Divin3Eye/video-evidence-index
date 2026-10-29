"""Deterministic visual saliency measurement (non-ML, spectral residual)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


DEFAULT_FRAME_INTERVAL = 1
DEFAULT_SALIENCY_THRESHOLD = 0.25
DEFAULT_MIN_REGION_PIXELS = 4
SPECTRAL_RESIDUAL_VERSION = "1.0.0"


def _spectral_residual(gray: np.ndarray) -> np.ndarray:
    """Compute the spectral residual saliency map for a frame.

    The spectral residual is the normalized spectral magnitude (divided by its
    maximum) transformed back to spatial domain; no learning or ML is involved.

    Args:
        gray: Grayscale frame array of shape ``(height, width)`` with uint8 values.

    Returns:
        A float32 saliency map normalized to ``[0, 1]``.
    """
    if gray is None or gray.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    spectrum = np.abs(np.fft.rfft2(gray.astype(np.float32) / 255.0))
    residual = spectrum / (float(np.max(spectrum)) + 1e-8)
    saliency = np.abs(np.fft.irfft2(residual, s=gray.shape))
    peak = float(np.max(saliency)) if saliency.size else 0.0
    if peak > 0.0:
        saliency = saliency / peak
    return saliency.astype(np.float32)


def _standout_regions(saliency_map: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    """Compute standout saliency regions as bounding boxes via connected components.

    Args:
        saliency_map: Float saliency map normalized to ``[0, 1]``.
        threshold: Relative saliency threshold above which pixels are salient.

    Returns:
        A list of standout region dictionaries with ``x``, ``y``, ``width``, ``height``
        and ``score`` fields.
    """
    if saliency_map.size == 0:
        return []
    peak = float(np.max(saliency_map))
    mask = (saliency_map > (threshold * peak)) if peak > 0.0 else saliency_map > 0.0
    if not mask.any():
        return []
    mask_uint8 = mask.astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    regions: list[dict[str, Any]] = []
    for index in range(1, count):
        x = int(stats[index][0])
        y = int(stats[index][1])
        width = int(stats[index][2])
        height = int(stats[index][3])
        area = int(stats[index][4])
        if area < DEFAULT_MIN_REGION_PIXELS:
            continue
        region_mask = (labels == index).astype(np.uint8)
        score = float(np.mean(saliency_map[region_mask == 1])) if area > 0 else 0.0
        regions.append(
            {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "score": score,
            }
        )
    return regions


class SaliencyMeasurer:
    """Deterministic visual saliency measurer using OpenCV spectral residual.

    No ML model is involved: the spectral residual is computed from FFT magnitudes.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the saliency measurer.

        Args:
            params: Optional overrides for ``frame_interval`` and ``saliency_threshold``.
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic saliency measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying configuration overrides.

        Returns:
            A list of ``saliency`` measurements for frames with standout regions.

        Raises:
            Exception: Re-raises probe/decoding failures so the runner can abstain.
        """
        merged: dict[str, Any] = dict(self.params)
        if context is not None:
            merged.update(context.get("measurement_params") or {})
        frame_interval = int(merged.get("frame_interval", DEFAULT_FRAME_INTERVAL))
        saliency_threshold = float(merged.get("saliency_threshold", DEFAULT_SALIENCY_THRESHOLD))

        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)
        frame_duration = 1.0 / fps if fps > 0.0 else (1.0 / 25.0)

        if duration_seconds <= 0.0 or width <= 0 or height <= 0:
            return []

        frames_iter = media.iter_video_frames(video_path, width, height, fps, frame_interval=frame_interval)
        measurements: list[Measurement] = []
        current_frame = next(frames_iter, None)
        while current_frame is not None:
            timestamp, frame = current_frame
            gray = frame[:, :, 0] * 0.299 + frame[:, :, 1] * 0.587 + frame[:, :, 2] * 0.114
            luma_mean = float(np.mean(gray)) if gray.size else 0.0
            luma_std = float(np.std(gray)) if gray.size else 0.0
            saliency_map = _spectral_residual(gray) if luma_std >= 1.0 else np.zeros((0, 0), dtype=np.float32)
            max_saliency = float(np.max(saliency_map)) if saliency_map.size else 0.0
            mean_saliency = float(np.mean(saliency_map)) if saliency_map.size else 0.0
            regions = _standout_regions(saliency_map, saliency_threshold) if max_saliency > 0.0 else []
            if regions:
                measurements.append(
                    Measurement(
                        measurement_id=f"meas_saliency_{len(measurements) + 1:03d}",
                        video_id="",
                        type="saliency",
                        start=float(timestamp),
                        end=float(min(timestamp + frame_duration, duration_seconds)),
                        value={
                            "saliency": max_saliency,
                            "mean_saliency": mean_saliency,
                            "standout_regions": regions,
                        },
                        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                        provenance=DeterministicProvenance(
                            type="deterministic",
                            algorithm="opencv_spectral_residual",
                            version=SPECTRAL_RESIDUAL_VERSION,
                            params={"method": "spectral_residual", "saliency_threshold": saliency_threshold},
                        ),
                        exact=True,
                    )
                )
            current_frame = next(frames_iter, None)
        return measurements
