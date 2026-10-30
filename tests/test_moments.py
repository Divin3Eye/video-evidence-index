"""Tests for generic deterministic key-moment and arc measurement."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from video_evidence_index.measurements.moments import (
    MOMENT_FUSION_WEIGHTS,
    MomentMeasurer,
    detect_key_moments,
    merge_moments_into_arcs,
)

REAL_CLIP = Path("/workspace/vei-test/clip01/clip01.mp4")


def _gaussian_series(grid: np.ndarray, center: float, width: float, peak: float) -> np.ndarray:
    """Build a normalized Gaussian bump at ``center`` seconds."""
    return peak * np.exp(-0.5 * ((grid - center) / width) ** 2)


def _fused(
    motion: np.ndarray,
    onset: np.ndarray,
    energy: np.ndarray,
    visual: np.ndarray,
    cuts: np.ndarray,
) -> np.ndarray:
    """Fuse synthetic modality arrays with the production weights."""
    return np.clip(
        MOMENT_FUSION_WEIGHTS["motion"] * motion
        + MOMENT_FUSION_WEIGHTS["audio_transient"] * onset
        + MOMENT_FUSION_WEIGHTS["audio_energy"] * energy
        + MOMENT_FUSION_WEIGHTS["visual_change"] * visual
        + MOMENT_FUSION_WEIGHTS["scene_cut"] * cuts,
        0.0,
        1.0,
    )


def test_detect_key_moments_fuses_motion_visual_and_audio() -> None:
    grid = np.arange(0.0, 12.0, 0.05)
    motion = _gaussian_series(grid, 5.0, 0.35, 0.9)
    visual = _gaussian_series(grid, 5.0, 0.25, 0.6)
    onset = _gaussian_series(grid, 5.0, 0.12, 0.8)
    energy = _gaussian_series(grid, 5.0, 0.35, 0.5)
    cuts = np.zeros_like(grid)
    noise = _gaussian_series(grid, 1.0, 0.08, 0.9)
    signals = {
        "motion": motion,
        "visual_change": visual,
        "audio_transient": np.maximum(onset, noise),
        "audio_energy": energy,
        "scene_cut": cuts,
    }
    moments = detect_key_moments(
        grid,
        _fused(motion, np.maximum(onset, noise), energy, visual, cuts),
        signals,
        {"moment_min_relative_peak": 0.4},
    )
    assert moments
    strongest = max(moments, key=lambda moment: float(moment["score"]))
    assert abs(float(strongest["payoff"]) - 5.0) <= 0.15
    assert float(strongest["setup_start"]) < float(strongest["payoff"])
    assert float(strongest["reaction_end"]) > float(strongest["payoff"])


def test_detect_key_moments_drops_audio_only_peak() -> None:
    grid = np.arange(0.0, 8.0, 0.05)
    zeros = np.zeros_like(grid)
    onset = _gaussian_series(grid, 2.0, 0.06, 1.0)
    energy = _gaussian_series(grid, 2.0, 0.15, 1.0)
    moments = detect_key_moments(
        grid,
        _fused(zeros, onset, energy, zeros, zeros),
        {
            "motion": zeros,
            "visual_change": zeros,
            "audio_transient": onset,
            "audio_energy": energy,
            "scene_cut": zeros,
        },
    )
    assert moments == []


def test_merge_moments_into_arcs_merges_close_payoffs_but_keeps_times() -> None:
    moments = [
        {"setup_start": 4.4, "payoff": 5.0, "reaction_end": 5.4, "score": 0.6},
        {"setup_start": 6.0, "payoff": 6.5, "reaction_end": 7.0, "score": 0.9},
        {"setup_start": 10.0, "payoff": 10.5, "reaction_end": 10.9, "score": 0.7},
    ]
    arcs = merge_moments_into_arcs(moments, merge_payoff_seconds=2.5)
    assert len(arcs) == 2
    assert arcs[0]["payoffs"] == [5.0, 6.5]
    assert arcs[0]["moment_count"] == 2
    assert arcs[0]["setup_start"] == 4.4
    assert arcs[0]["reaction_end"] == 7.0
    assert arcs[1]["payoffs"] == [10.5]


def _render_fixture(tmp_path: Path) -> Path:
    output = tmp_path / "motion_audio.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=8",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(between(t\\,3.8\\,4.6)\\,0.8*sin(2*PI*880*t)\\,0):s=44100:d=8",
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
            str(output),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return output


def test_moment_measurer_emits_exact_moment_and_arc_measurements(tmp_path: Path) -> None:
    video = _render_fixture(tmp_path)
    measurements = MomentMeasurer().measure(str(video))
    moments = [measurement for measurement in measurements if measurement.type == "moment"]
    arcs = [measurement for measurement in measurements if measurement.type == "arc"]
    assert moments
    assert arcs
    assert any(3.5 <= float(moment.value["payoff"]) <= 5.0 for moment in moments)
    for measurement in measurements:
        assert measurement.exact is True
        assert measurement.confidence.score == 1.0
        assert measurement.provenance.type == "deterministic"
        assert measurement.provenance.algorithm == "multimodal_moment_fusion"
        assert float(measurement.start) <= float(measurement.end)


def test_real_clip_smoke_if_available() -> None:
    if not REAL_CLIP.exists():
        return
    measurements = MomentMeasurer().measure(str(REAL_CLIP))
    assert measurements
    assert {measurement.type for measurement in measurements} <= {"moment", "arc"}
    for measurement in measurements:
        assert measurement.confidence.score == 1.0
