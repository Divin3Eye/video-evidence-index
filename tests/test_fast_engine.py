"""Fast engine, frame source and detector helper tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from video_evidence_index.measurements.cuts import (
    DEFAULT_FADE_ENERGY_THRESHOLD,
    DEFAULT_FRAME_DIFF_THRESHOLD,
    dissolve_event_from_window,
)
from video_evidence_index.measurements.engine import FastMeasurementEngine
from video_evidence_index.measurements.frame_source import FrameSource
from video_evidence_index.measurements.motion import (
    _classify_camera_movement,
    _compute_flow,
    _mean_magnitude,
    frame_is_frozen,
)


CUTS_RECIPE: list[str] = [
    "-y",
    "-f",
    "lavfi",
    "-i",
    "color=c=red:s=320x240:r=24:d=2",
    "-f",
    "lavfi",
    "-i",
    "color=c=green:s=320x240:r=24:d=2",
    "-f",
    "lavfi",
    "-i",
    "color=c=blue:s=320x240:r=24:d=2",
    "-f",
    "lavfi",
    "-i",
    "color=c=yellow:s=320x240:r=24:d=2",
    "-filter_complex",
    "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
    "-map",
    "[v]",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
]


@pytest.fixture
def cuts_video(tmp_path: Path) -> Path:
    """Generate a color-switch video with four hard cuts via ffmpeg."""
    output_path = tmp_path / "cuts.mp4"
    import subprocess

    completed = subprocess.run(
        ["ffmpeg", *CUTS_RECIPE, str(output_path)],
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, f"ffmpeg fixture generation failed: {completed.stderr.strip()}"
    return output_path


def _solid_frame(value: int, size: tuple[int, int]) -> np.ndarray:
    """Build a solid-color RGB frame.

    Args:
        value: Grayscale intensity value.
        size: ``(height, width)`` frame dimensions.

    Returns:
        The ``(height, width, 3)`` uint8 RGB frame filled with ``value``.
    """
    return np.full((size[0], size[1], 3), int(value), dtype=np.uint8)


def _blend_frames(first: np.ndarray, second: np.ndarray, steps: int) -> list[np.ndarray]:
    """Blend two frames linearly across ``steps`` frames.

    Args:
        first: Starting frame.
        second: Ending frame.
        steps: Number of blended frames including the endpoints.

    Returns:
        The blended frame list.
    """
    frames = []
    for index in range(steps):
        weight = index / (steps - 1) if steps > 1 else 0.0
        blended = first.astype(np.float32) * (1.0 - weight) + second.astype(np.float32) * weight
        frames.append(blended.astype(np.uint8))
    return frames


def _pairs(frames: list[np.ndarray]) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """Build consecutive frame pairs with unit spacing.

    Args:
        frames: Ordered list of frames.

    Returns:
        A list of ``(start, end, from_frame, to_frame)`` pairs.
    """
    pairs = []
    for index in range(1, len(frames)):
        pairs.append((float(index - 1), float(index), frames[index - 1], frames[index]))
    return pairs


def test_frame_source_yields_timestamped_downscaled_frames(cuts_video: Path) -> None:
    """FrameSource must yield full-rate frames with original or downscaled dims."""
    with FrameSource(cuts_video, 320, 240, 24.0, analysis_width=480, frame_interval=1) as source:
        frames = list(source.frames())
    assert len(frames) > 0
    for timestamp, frame in frames:
        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8
        assert timestamp >= 0.0
    with FrameSource(cuts_video, 320, 240, 24.0, analysis_width=160, frame_interval=2) as source:
        downscaled = list(source.frames())
    assert downscaled
    for _timestamp, frame in downscaled:
        assert frame.shape == (120, 160, 3)
    assert len(downscaled) < len(frames)


def test_engine_emits_hard_cuts_for_color_switches(cuts_video: Path) -> None:
    """The fast engine must surface hard cuts for the synthetic color-switch fixture."""
    measurements = FastMeasurementEngine().measure(str(cuts_video))
    cuts = [measurement for measurement in measurements if measurement.type == "shots" and measurement.value.get("kind") == "cut"]
    assert len(cuts) == 3
    detected_starts = sorted(float(measurement.start) for measurement in cuts)
    for expected_start in (2.0, 4.0, 6.0):
        assert any(abs(start - expected_start) <= 0.15 for start in detected_starts), f"Expected cut near {expected_start}s; got {detected_starts}"


def test_dissolve_detected_for_gradual_blend() -> None:
    """A sustained monotonic crossfade must be reported as a dissolve."""
    red = _solid_frame(76, (64, 64))
    blue = _solid_frame(29, (64, 64))
    frames = _blend_frames(red, blue, steps=6)
    event = dissolve_event_from_window(_pairs(frames), fade_energy_threshold=DEFAULT_FADE_ENERGY_THRESHOLD, frame_diff_threshold=100.0)
    assert event is not None
    assert event["kind"] == "dissolve"


def test_hard_cut_is_not_a_dissolve() -> None:
    """An abrupt frame switch must not be reported as a gradual dissolve."""
    red = _solid_frame(76, (64, 64))
    blue = _solid_frame(29, (64, 64))
    frames = [red, red, blue]
    event = dissolve_event_from_window(_pairs(frames), fade_energy_threshold=DEFAULT_FADE_ENERGY_THRESHOLD, frame_diff_threshold=100.0)
    assert event is None


def test_dissolve_requires_monotonic_blend() -> None:
    """A blend window whose diffs regress must not emit a dissolve."""
    first = _solid_frame(100, (64, 64))
    second = _solid_frame(112, (64, 64))
    third = _solid_frame(104, (64, 64))
    fourth = _solid_frame(102, (64, 64))
    event = dissolve_event_from_window(_pairs([first, second, third, fourth]), fade_energy_threshold=DEFAULT_FADE_ENERGY_THRESHOLD, frame_diff_threshold=100.0)
    assert event is None


def _gray(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB frame to grayscale.

    Args:
        frame: Frame array of shape ``(height, width, 3)``.

    Returns:
        The grayscale ``(height, width)`` uint8 array.
    """
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def test_camera_classification_zoom_vs_pan_vs_static() -> None:
    """Zoom (radial flow divergence) and static frames classify distinctly from panning motion."""
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[16:48, 16:48] = (200, 200, 200)
    base_gray = _gray(base)

    big = np.zeros((96, 96, 3), dtype=np.uint8)
    big[24:72, 24:72] = (190, 190, 190)
    zoomed = cv2.resize(big[16:80, 16:80].copy(), (128, 128), interpolation=cv2.INTER_LINEAR)[32:96, 32:96]
    zoomed_movement = _classify_camera_movement(_gray(big[16:80, 16:80].copy()), _gray(zoomed), 0.7, static_threshold=0.05)
    assert zoomed_movement == "zoom"

    static_movement = _classify_camera_movement(base_gray, base_gray, 0.0, static_threshold=0.05)
    assert static_movement == "static"

    shifted = np.hstack([base[:, 8:, :], base[:, :8, :]])
    shifted_gray = _gray(shifted)
    pan_magnitude = _mean_magnitude(_compute_flow(base_gray, shifted_gray))
    pan_flow = _compute_flow(base_gray, shifted_gray)
    pan_direction = float(np.mean(np.abs(pan_flow[:, :, 0]))) > float(np.mean(np.abs(pan_flow[:, :, 1])))
    assert pan_magnitude > 0.0
    assert pan_direction


def test_frozen_frame_not_flagged_for_zoom_pair() -> None:
    """A slow zoom must not be flagged as frozen when residual flow is non-negligible."""
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[16:48, 16:48] = (200, 200, 200)
    base_gray = _gray(base)
    zoomed = cv2.resize(base, (128, 128), interpolation=cv2.INTER_LINEAR)[32:96, 32:96]

    assert frame_is_frozen(from_gray=base_gray, to_gray=_gray(zoomed), diff=0.0, frozen_diff_threshold=1.0) is False
    assert frame_is_frozen(from_gray=base_gray, to_gray=base_gray, diff=0.0, frozen_diff_threshold=1.0) is True
