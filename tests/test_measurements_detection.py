"""Detection tests for the deterministic measurement layer via ffmpeg fixtures."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from video_evidence_index.measurements.appearance import AppearanceMeasurer
from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.cuts import CutMeasurer
from video_evidence_index.measurements.motion import MotionMeasurer

CUTS_RECIPE: list[str] = [
    "-y",
    "-f", "lavfi",
    "-i", "color=c=red:s=320x240:r=24:d=2",
    "-f", "lavfi",
    "-i", "color=c=green:s=320x240:r=24:d=2",
    "-f", "lavfi",
    "-i", "color=c=blue:s=320x240:r=24:d=2",
    "-f", "lavfi",
    "-i", "color=c=yellow:s=320x240:r=24:d=2",
    "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
    "-map", "[v]",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
]

SILENCE_TONE_RECIPE: list[str] = [
    "-y",
    "-f", "lavfi",
    "-i", "color=c=gray:s=320x240:r=24:d=6",
    "-f", "lavfi",
    "-i", "anullsrc=r=44100:cl=mono:d=2",
    "-f", "lavfi",
    "-i", "sine=frequency=880:sample_rate=44100:duration=4",
    "-filter_complex", "[1:a][2:a]concat=n=2:v=0:a=1[a]",
    "-map", "0:v",
    "-map", "[a]",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac",
    "-shortest",
]

BLACK_RECIPE: list[str] = [
    "-y",
    "-f", "lavfi",
    "-i", "color=c=blue:s=320x240:r=24:d=2",
    "-f", "lavfi",
    "-i", "color=c=black:s=320x240:r=24:d=1",
    "-f", "lavfi",
    "-i", "color=c=blue:s=320x240:r=24:d=2",
    "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
    "-map", "[v]",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
]

STATIC_RECIPE: list[str] = [
    "-y",
    "-f", "lavfi",
    "-i", "color=c=red:s=320x240:r=24:d=4",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
]

MOVING_RECIPE: list[str] = [
    "-y",
    "-f", "lavfi",
    "-i", "testsrc=size=320x240:rate=24",
    "-t", "4",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
]


def _generate_fixture(tmp_path: Path, filename: str, recipe: list[str]) -> Path:
    """Render a synthetic video with the given ffmpeg lavfi recipe.

    Args:
        tmp_path: Directory the fixture video is written into.
        filename: Destination file name for the generated video.
        recipe: ffmpeg argument list (without the leading ``ffmpeg`` binary).

    Returns:
        The path of the generated video file.

    Raises:
        AssertionError: When ffmpeg fails to render the fixture.
    """
    output_path = tmp_path / filename
    completed = subprocess.run(
        ["ffmpeg", *recipe, str(output_path)],
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, f"ffmpeg fixture generation failed: {completed.stderr.strip()}"
    return output_path


@pytest.fixture
def cuts_video(tmp_path: Path) -> Path:
    """Generate an 8s hard-cut color-switch video via ffmpeg."""
    return _generate_fixture(tmp_path, "cuts.mp4", CUTS_RECIPE)


@pytest.fixture
def silence_tone_video(tmp_path: Path) -> Path:
    """Generate a 6s video with silence followed by an 880Hz tone via ffmpeg."""
    return _generate_fixture(tmp_path, "silence_tone.mp4", SILENCE_TONE_RECIPE)


@pytest.fixture
def black_video(tmp_path: Path) -> Path:
    """Generate a 5s video with a black middle segment via ffmpeg."""
    return _generate_fixture(tmp_path, "black.mp4", BLACK_RECIPE)


@pytest.fixture
def static_video(tmp_path: Path) -> Path:
    """Generate a 4s static color video via ffmpeg."""
    return _generate_fixture(tmp_path, "static.mp4", STATIC_RECIPE)


@pytest.fixture
def moving_video(tmp_path: Path) -> Path:
    """Generate a 4s moving testsrc video via ffmpeg."""
    return _generate_fixture(tmp_path, "moving.mp4", MOVING_RECIPE)


def test_cuts_hard_color_switches(cuts_video: Path) -> None:
    """Hard color switches in the concat fixture must be reported as cuts near 2/4/6s."""
    measurements = CutMeasurer().measure(str(cuts_video))
    cut_measurements = [
        measurement
        for measurement in measurements
        if measurement.type == "shots" and measurement.value.get("kind") == "cut"
    ]
    assert len(cut_measurements) == 3
    detected_starts = sorted(float(measurement.start) for measurement in cut_measurements)
    for expected_start in (2.0, 4.0, 6.0):
        assert any(abs(start - expected_start) <= 0.15 for start in detected_starts), (
            f"Expected a cut near {expected_start}s; got {detected_starts}"
        )


def test_motion_static_vs_pan(static_video: Path, moving_video: Path) -> None:
    """A static video must report lower mean motion energy than a moving video."""
    static_measurements = MotionMeasurer().measure(str(static_video))
    moving_measurements = MotionMeasurer().measure(str(moving_video))
    static_energies = [float(measurement.value["motion_energy"]) for measurement in static_measurements]
    moving_energies = [float(measurement.value["motion_energy"]) for measurement in moving_measurements]
    assert static_energies
    assert moving_energies
    static_mean_energy = sum(static_energies) / len(static_energies)
    moving_mean_energy = sum(moving_energies) / len(moving_energies)
    assert static_mean_energy < moving_mean_energy


def test_silence_and_tone(silence_tone_video: Path) -> None:
    """The silence+tone fixture must yield silence overlapping [0,2] and louder late windows."""
    measurements = AudioMeasurer().measure(str(silence_tone_video))
    full_clip = next(
        measurement for measurement in measurements if measurement.type == "audio" and "silence_segments" in measurement.value
    )
    silence_segments = list(full_clip.value["silence_segments"])
    assert any(float(segment["start"]) < 2.0 and float(segment["end"]) > 0.0 for segment in silence_segments)

    rms_pairs = [
        (float(measurement.start), float(measurement.value.get("loudness_rms") or 0.0))
        for measurement in measurements
        if measurement.type == "audio"
    ]
    early_rms = [rms for start, rms in rms_pairs if start < 2.0]
    late_rms = [rms for start, rms in rms_pairs if start >= 2.0]
    assert early_rms
    assert late_rms
    mean_early_rms = sum(early_rms) / len(early_rms)
    mean_late_rms = sum(late_rms) / len(late_rms)
    assert mean_late_rms > mean_early_rms


def test_black_frames(black_video: Path) -> None:
    """The black-segment fixture must flag black frames with starts inside [1.9,3.1]."""
    measurements = AppearanceMeasurer().measure(str(black_video))
    black_frames = [
        measurement
        for measurement in measurements
        if measurement.type == "appearance" and bool(measurement.value.get("black_frame"))
    ]
    assert black_frames
    starts = [float(measurement.start) for measurement in black_frames]
    assert any(1.9 <= start <= 3.1 for start in starts)
