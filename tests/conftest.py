"""Shared fixtures for the video evidence index test suite."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def generate_test_video(path: Path, duration_seconds: int = 10) -> Path:
    """Generate a short testsrc + sine test video with ffmpeg.

    Speech synthesis via ``espeak`` is not required; the sine tone keeps the
    generated fixture self-contained and fast.

    Args:
        path: Destination video path.
        duration_seconds: Duration of the generated video.

    Returns:
        The generated video path.

    Raises:
        RuntimeError: If ffmpeg fails to generate the video.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=24:duration={duration_seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_seconds}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to generate test video: {completed.stderr.strip()}")
    return path


@pytest.fixture
def generated_video(tmp_path: Path) -> Path:
    """Generate a ~10s test video (testsrc + sine) via ffmpeg."""
    return generate_test_video(tmp_path / "test_video.mp4")
