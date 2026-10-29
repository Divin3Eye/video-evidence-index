"""Unit tests for the deterministic post-render verifier."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from video_evidence_index.edit import verify_render


def _write_music(path: Path, seconds: float = 10.0, sample_rate: int = 22050) -> Path:
    """Write a loud sine-wave WAV used as a music bed fixture.

    Args:
        path: Destination WAV path.
        seconds: Duration in seconds.
        sample_rate: Sample rate in Hz.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for index in range(int(seconds * sample_rate)):
            time_value = index / sample_rate
            sample = int(0.8 * 32767 * math.sin(2.0 * math.pi * 440.0 * time_value))
            frames.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(frames))
    return path


def _render_music_segment(music_path: Path, out_path: Path, offset: float = 2.0) -> Path:
    """Render a short MP4 whose audio is ``music_path`` starting at ``offset``.

    Args:
        music_path: Source music WAV path.
        out_path: Destination MP4 path.
        offset: Music start offset in seconds.

    Returns:
        The rendered MP4 path.

    Raises:
        RuntimeError: If ffmpeg fails.
    """
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=30:duration=4",
        "-ss",
        f"{offset:.3f}",
        "-i",
        str(music_path),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {completed.stderr.strip()}")
    return out_path


def _synthetic_plan(
    video_path: Path,
    music_path: Path,
    *,
    speed: float = 1.0,
) -> dict[str, Any]:
    """Build a synthetic montage plan with one impact and a music bed.

    Args:
        video_path: Video asset path.
        music_path: Music asset path.
        speed: Video layer speed.

    Returns:
        A VCE plan dictionary.
    """
    return {
        "schema_version": "0.1.0",
        "output": {
            "width": 320,
            "height": 180,
            "fps": 30.0,
            "duration_seconds": 4.0,
        },
        "assets": [
            {"id": "clip", "path": str(video_path), "kind": "video"},
            {"id": "music", "path": str(music_path), "kind": "audio"},
        ],
        "layers": [
            {
                "id": "hit",
                "type": "video",
                "asset_id": "clip",
                "in": 0.0,
                "out": 4.0,
                "source_in": 2.0,
                "source_out": 6.0,
                "speed": speed,
                "z_order": 1,
            },
            {
                "id": "music_bed",
                "type": "audio",
                "asset_id": "music",
                "in": 0.0,
                "out": 4.0,
                "source_in": 2.0,
                "source_out": 6.0,
                "speed": 1.0,
                "volume": 0.8,
                "z_order": 2,
            },
        ],
    }


def test_verify_render_reports_audio_beat_and_impact_metrics(tmp_path: Path) -> None:
    music = _write_music(tmp_path / "music.wav")
    render = _render_music_segment(music, tmp_path / "render.mp4")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(_synthetic_plan(render, music)),
        encoding="utf-8",
    )

    report = verify_render(
        plan_path,
        render,
        events=[{"t": 2.5, "kind": "gunshot_impact", "score": 0.9}],
        beats=[index * 0.5 for index in range(9)],
    )

    assert report["passed"] is True
    assert report["metrics"]["music_corr"] > 0.5
    assert report["metrics"]["loudness_mean_db"] > -18.0
    assert report["metrics"]["kill_beat_err_ms"] == pytest.approx(0.0)
    assert report["metrics"]["impact_coverage"] == 1
    assert report["metrics"]["max_speed_on_impact"] == pytest.approx(1.0)
    report_path = Path(report["report"])
    assert report_path.exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["passed"] is True
    assert saved["metrics"]["music_corr"] > 0.5


def test_verify_render_fails_on_excessive_speed_over_impact(tmp_path: Path) -> None:
    music = _write_music(tmp_path / "music.wav")
    render = _render_music_segment(music, tmp_path / "render.mp4")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(_synthetic_plan(render, music, speed=2.6)),
        encoding="utf-8",
    )

    report = verify_render(
        plan_path,
        render,
        events=[{"t": 2.5, "kind": "gunshot_impact", "score": 0.9}],
        beats=[index * 0.5 for index in range(9)],
    )

    assert report["passed"] is False
    assert report["metrics"]["max_speed_on_impact"] == pytest.approx(2.6)
    assert report["checks"]["max_speed_on_impact"] is False
