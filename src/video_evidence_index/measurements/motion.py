"""Deterministic motion measurement (non-ML) via OpenCV optical flow."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


DEFAULT_WINDOW_SECONDS = 1.0
DEFAULT_STATIC_THRESHOLD = 0.05
FLOW_PYRAMIDS = 2
FLOW_WINSIZE = 15
FLOW_ITERATIONS = 2
FLOW_MAX_WIDTH = 320
FLOW_POLY_N = 6
FLOW_POLY_SIGMA = 2.0
FLOW_FLAGS = 0
FROZEN_FLOW_EPSILON = 0.25
NEGLIGIBLE_FLOW_EPSILON = 1e-6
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
    return frame


def _flow_gray(gray: np.ndarray, max_width: int = FLOW_MAX_WIDTH) -> np.ndarray:
    """Resize a grayscale frame to a bounded width for fast optical flow computation.

    Args:
        gray: Grayscale frame array of shape ``(height, width)`` with uint8 values.
        max_width: Maximum frame width in pixels; wider frames are downscaled.

    Returns:
        The grayscale frame, resized when wider than ``max_width``.
    """
    if gray is None or gray.size == 0:
        return gray
    height = int(gray.shape[0])
    width = int(gray.shape[1])
    if width > max_width:
        scale = max_width / width
        new_height = max(2, int(round(height * scale)))
        return cv2.resize(gray, (max_width, new_height), interpolation=cv2.INTER_LINEAR)
    return gray


def _compute_flow(from_gray: np.ndarray, to_gray: np.ndarray) -> np.ndarray:
    """Compute dense Farneback optical flow between two grayscale frames.

    Args:
        from_gray: Reference grayscale frame.
        to_gray: Target grayscale frame.

    Returns:
        The ``(height, width, 2)`` float32 flow array.
    """
    from_gray = _flow_gray(from_gray)
    to_gray = _flow_gray(to_gray)
    flow = np.zeros((from_gray.shape[0], from_gray.shape[1], 2), dtype=np.float32)
    cv2.calcOpticalFlowFarneback(
        from_gray,
        to_gray,
        flow,
        pyr_scale=0,
        levels=FLOW_PYRAMIDS,
        winsize=FLOW_WINSIZE,
        iterations=FLOW_ITERATIONS,
        poly_n=FLOW_POLY_N,
        poly_sigma=FLOW_POLY_SIGMA,
        flags=FLOW_FLAGS,
    )
    return flow


def _mean_magnitude(flow: np.ndarray) -> float:
    """Compute the mean optical flow magnitude in pixels.

    Args:
        flow: The ``(height, width, 2)`` float32 flow array.

    Returns:
        The mean flow magnitude across all pixels.
    """
    magnitudes = np.linalg.norm(flow, axis=2)
    return float(np.mean(magnitudes)) if magnitudes.size else 0.0


def flow_magnitude_between(from_gray: np.ndarray, to_gray: np.ndarray) -> float:
    """Compute the mean optical flow magnitude between two grayscale frames.

    Args:
        from_gray: Reference grayscale frame.
        to_gray: Target grayscale frame.

    Returns:
        The mean flow magnitude in pixels; ``0.0`` for degenerate frame pairs.
    """
    if from_gray is None or to_gray is None or from_gray.size == 0 or to_gray.size == 0 or from_gray.shape != to_gray.shape:
        return 0.0
    return _mean_magnitude(_compute_flow(from_gray, to_gray))


def frame_is_frozen(
    from_gray: np.ndarray | None,
    to_gray: np.ndarray | None,
    diff: float,
    frozen_diff_threshold: float,
    flow_epsilon: float = FROZEN_FLOW_EPSILON,
) -> bool:
    """Return whether a frame pair counts as frozen.

    A frame pair is frozen only when the pixel difference stays below ``frozen_diff_threshold``
    and the residual optical flow is negligible. Slow global zoom (Ken Burns) yields small pixel
    differences but detectable radial flow, so it is not flagged as frozen.

    Args:
        from_gray: Reference grayscale frame.
        to_gray: Target grayscale frame.
        diff: Mean absolute pixel difference between the frames.
        frozen_diff_threshold: Pixel difference below which frames are considered static.
        flow_epsilon: Maximum mean optical flow magnitude treated as residual motion.

    Returns:
        True when the frame pair is frozen; False when content moved or changed.
    """
    if from_gray is None or to_gray is None or from_gray.size == 0 or to_gray.size == 0 or from_gray.shape != to_gray.shape:
        return True
    if diff >= frozen_diff_threshold:
        return False
    return flow_magnitude_between(from_gray, to_gray) <= flow_epsilon


def _classify_camera_movement(
    from_gray: np.ndarray,
    to_gray: np.ndarray,
    mean_magnitude: float,
    static_threshold: float,
) -> str:
    """Classify camera movement from a dense optical flow field.

    Heuristics (deterministic, no ML):

    - near-zero mean motion below ``static_threshold`` -> ``static``;
    - radial flow expansion/contraction (outer-region magnitude above inner-region
      magnitude) -> ``zoom``;
    - dominant mean flow direction -> ``pan`` (horizontal) or ``tilt`` (vertical).

    Args:
        from_gray: Reference grayscale frame.
        to_gray: Target grayscale frame.
        mean_magnitude: Mean flow magnitude of the frame pair.
        static_threshold: Mean magnitude below which motion counts as static.

    Returns:
        The camera movement label (``static``, ``pan``, ``tilt``, ``zoom`` or ``unknown``).
    """
    flow = _compute_flow(from_gray, to_gray)
    magnitudes = np.linalg.norm(flow, axis=2)
    height, width = magnitudes.shape
    center_x = width / 2.0
    center_y = height / 2.0
    max_distance = float(np.sqrt(center_x**2 + center_y**2))
    if max_distance > 0.0:
        ys, xs = np.mgrid[0:height, 0:width]
        distance = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2)
        inner_mask = distance <= 0.5 * max_distance
        outer_mask = distance >= 0.75 * max_distance
        inner_mean = float(np.mean(magnitudes[inner_mask])) if inner_mask.any() else 0.0
        outer_mean = float(np.mean(magnitudes[outer_mask])) if outer_mask.any() else 0.0
        if outer_mean > inner_mean * 1.2 and mean_magnitude > NEGLIGIBLE_FLOW_EPSILON:
            return "zoom"
    if mean_magnitude < static_threshold:
        return "static"
    mean_x = float(np.mean(flow[:, :, 0]))
    mean_y = float(np.mean(flow[:, :, 1]))
    if abs(mean_x) > abs(mean_y):
        return "pan"
    if abs(mean_y) > abs(mean_x):
        return "tilt"
    return "unknown"


class MotionMeasurer:
    """Deterministic motion measurer using OpenCV Farneback optical flow.

    Motion energy is the mean flow magnitude across consecutive sampled frames inside
    each time window; camera movement is classified as ``static``, ``pan``, ``tilt``,
    ``zoom`` or ``unknown`` from deterministic flow-field heuristics.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the motion measurer.

        Args:
            params: Optional overrides for ``window_seconds`` and ``static_threshold``.
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic motion measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying configuration overrides.

        Returns:
            A list of ``motion`` measurements, one per sampled time window.

        Raises:
            Exception: Re-raises probe/decoding failures so the runner can abstain.
        """
        merged: dict[str, Any] = dict(self.params)
        if context is not None:
            merged.update(context.get("measurement_params") or {})
        window_seconds = float(merged.get("window_seconds", DEFAULT_WINDOW_SECONDS))
        static_threshold = float(merged.get("static_threshold", DEFAULT_STATIC_THRESHOLD))

        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)

        measurements: list[Measurement] = []
        if duration_seconds <= 0.0 or width <= 0 or height <= 0:
            return measurements

        frames_iter = media.iter_video_frames(video_path, width, height, fps, frame_interval=1)
        window_start = 0.0
        window_frames: list[tuple[float, np.ndarray]] = []
        current_frame = next(frames_iter, None)
        while True:
            if current_frame is None:
                break
            timestamp, frame = current_frame
            gray = _to_gray(frame)
            if window_frames and timestamp >= window_start + window_seconds - 1e-9:
                window_counter = len(measurements) + 1
                measurements.append(
                    self._measure_window(window_start, window_frames, static_threshold, window_seconds, window_counter)
                )
                window_start = min(window_start + window_seconds, duration_seconds)
                window_frames = []
            window_frames.append((timestamp, gray))
            current_frame = next(frames_iter, None)
        if window_frames and window_frames[0][0] < duration_seconds:
            window_counter = len(measurements) + 1
            measurements.append(
                self._measure_window(window_start, window_frames, static_threshold, window_seconds, window_counter)
            )
        return measurements

    def _measure_window(
        self,
        window_start: float,
        window_frames: list[tuple[float, np.ndarray]],
        static_threshold: float,
        window_seconds: float,
        window_index: int = 1,
    ) -> Measurement:
        """Compute motion energy and camera movement for one window.

        Args:
            window_start: Window start timestamp in seconds.
            window_frames: Frames within the window as ``(timestamp, gray)`` pairs.
            static_threshold: Mean magnitude below which motion counts as static.
            window_seconds: Window duration in seconds.
            window_index: One-based index of the window used for the stable measurement id.

        Returns:
            The deterministic motion measurement for the window.
        """
        end = min(window_start + window_seconds, float(window_frames[-1][0]) + (1.0 / 25.0))
        magnitudes: list[float] = []
        first_gray: np.ndarray | None = None
        previous_gray: np.ndarray | None = None
        for _timestamp, gray in window_frames:
            if previous_gray is None:
                first_gray = gray
            else:
                flow = _compute_flow(first_gray, gray)
                magnitudes.append(_mean_magnitude(flow))
            previous_gray = gray
            first_gray = gray
        motion_energy = sum(magnitudes) / len(magnitudes) if magnitudes else 0.0
        movement = (
            _classify_camera_movement(window_frames[0][1], window_frames[1][1], motion_energy, static_threshold)
            if len(window_frames) > 1
            else "static"
        )
        return Measurement(
            measurement_id=f"meas_motion_{window_index:03d}",
            video_id="",
            type="motion",
            start=float(window_start),
            end=float(end),
            value={
                "motion_energy": motion_energy,
                "camera_movement": [movement],
                "mean_flow_magnitude": motion_energy,
                "window_seconds": window_seconds,
            },
            confidence=Confidence(score=1.0, rationale="deterministic/exact"),
            provenance=DeterministicProvenance(
                type="deterministic",
                algorithm="opencv_optical_flow",
                version=f"opencv-{cv2.__version__}",
                params={"flow_algorithm": "farneback", "window_seconds": window_seconds},
            ),
            exact=True,
        )
