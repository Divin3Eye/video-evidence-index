"""Tests for deterministic impact/event detection and fusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from video_evidence_index.edit import condense_index
from video_evidence_index.measurements.events import (
    EventMeasurer,
    fuse_event_candidates,
    pick_peak_indices,
)

GOLDEN_PATH = Path(__file__).parent / "golden" / "clip01_events.json"


def test_pick_peak_indices_respects_refractory_and_min_score() -> None:
    """Peak picking keeps local maxima, drops weak peaks and enforces the refractory gap."""
    times = np.asarray([0.0, 0.05, 0.2, 0.5], dtype=np.float64)
    scores = np.asarray([0.2, 0.9, 0.5, 0.95], dtype=np.float64)
    picked = pick_peak_indices(times, scores, refractory_seconds=0.1, min_score=0.5)
    assert picked == [1, 3]
    close_times = np.asarray([0.0, 0.05, 0.08, 0.12], dtype=np.float64)
    close_scores = np.asarray([0.2, 0.9, 0.5, 0.95], dtype=np.float64)
    assert pick_peak_indices(close_times, close_scores, refractory_seconds=0.1) == [3]
    weak = pick_peak_indices(times, scores, refractory_seconds=0.1, min_score=0.96)
    assert weak == []


def test_fuse_event_candidates_boosts_audio_hud_and_motion_agreement() -> None:
    """Agreement across audio, HUD and motion support increases the fused score."""
    audio = [
        {
            "kind": "gunshot_impact",
            "time": 1.0,
            "score": 0.5,
            "source": "audio",
            "evidence_id": "meas_audio_onset_001000",
        }
    ]
    visual = [
        {
            "kind": "kill_feed",
            "time": 1.05,
            "score": 0.6,
            "source": "hud",
            "evidence_id": "meas_hud_killfeed_001050",
        }
    ]
    motion = [{"start": 0.9, "end": 1.1, "motion_energy": 2.0}]
    events = fuse_event_candidates(audio, visual, motion, cluster_seconds=0.15)
    assert len(events) == 1
    event = events[0]
    assert event["kind"] == "gunshot_impact"
    assert event["sources"] == {"audio": True, "hud": True, "motion": True}
    assert event["score"] > 0.6
    evidence_ids = set(event["evidence_ids"])
    assert {"meas_audio_onset_001000", "meas_hud_killfeed_001050"} <= evidence_ids
    assert any(evidence_id.startswith("meas_motion_window_") for evidence_id in evidence_ids)


def test_fuse_event_candidates_drops_early_and_caps_hud_only_kill_feeds() -> None:
    """HUD-only kill feeds must not poison early selection or outrank fused impacts."""
    visual = [
        {
            "kind": "kill_feed",
            "time": 0.258,
            "score": 1.0,
            "source": "hud",
            "evidence_id": "meas_hud_killfeed_000258",
        },
        {
            "kind": "kill_feed",
            "time": 2.0,
            "score": 1.0,
            "source": "hud",
            "evidence_id": "meas_hud_killfeed_002000",
        },
    ]
    events = fuse_event_candidates([], visual, hud_only_early_seconds=1.0)
    assert [event["time"] for event in events] == [2.0]
    assert events[0]["sources"]["hud"] is True
    assert events[0]["sources"]["audio"] is False
    assert events[0]["score"] == 0.5


def test_fuse_event_candidates_prefers_ace_banner_and_uses_banner_time() -> None:
    """A banner candidate takes precedence and keeps its own cut-aligned timestamp."""
    audio = [
        {
            "kind": "gunshot_impact",
            "time": 2.0,
            "score": 0.9,
            "source": "audio",
            "evidence_id": "meas_audio_onset_002000",
        }
    ]
    visual = [
        {
            "kind": "ace_banner",
            "time": 2.02,
            "score": 0.8,
            "source": "hud",
            "evidence_id": "meas_hud_banner_002020",
        }
    ]
    events = fuse_event_candidates(audio, visual, cluster_seconds=0.15)
    assert len(events) == 1
    assert events[0]["kind"] == "ace_banner"
    assert events[0]["time"] == pytest.approx(2.02)


def test_fuse_event_candidates_never_creates_motion_only_events() -> None:
    """Motion support alone must not fabricate an impact event."""
    motion = [{"start": 0.0, "end": 1.0, "motion_energy": 9.0}]
    assert fuse_event_candidates([], [], motion) == []


def _load_golden() -> dict[str, Any]:
    """Load the clip01 golden event windows.

    Returns:
        The parsed golden event document.
    """
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _matching_events(
    events: list[dict[str, Any]],
    window: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return events whose timestamp and kind fall inside a golden window.

    Args:
        events: Event dictionaries with ``time``/``t`` and ``kind``.
        window: Golden window with ``start``, ``end`` and ``kinds``.

    Returns:
        The matching events.
    """
    start = float(window["start"])
    end = float(window["end"])
    kinds = {str(kind) for kind in window["kinds"]}
    matches: list[dict[str, Any]] = []
    for event in events:
        timestamp = float(event.get("time", event.get("t", -1.0)))
        if start <= timestamp <= end and str(event.get("kind")) in kinds:
            matches.append(event)
    return matches


@pytest.mark.skipif(
    not Path(str(_load_golden()["video"])).is_file(),
    reason="clip01 fixture is not available in this environment",
)
def test_clip01_golden_event_windows() -> None:
    """The detector must emit matching events for every clip01 golden window."""
    golden = _load_golden()
    measurements = EventMeasurer().measure(str(golden["video"]))
    events = [
        {
            "time": measurement.start,
            "kind": str(measurement.value.get("kind")),
            "score": float(measurement.value.get("score") or 0.0),
        }
        for measurement in measurements
        if measurement.type == "event"
    ]
    for window in golden["windows"]:
        assert _matching_events(events, window), f"missing event for window {window}"


@pytest.mark.skipif(
    not Path(str(_load_golden()["video"])).is_file(),
    reason="clip01 fixture is not available in this environment",
)
def test_clip01_golden_windows_survive_condense_index() -> None:
    """The top impact events exposed by ``condense_index`` must cover the golden windows."""
    golden = _load_golden()
    measurements = EventMeasurer().measure(str(golden["video"]))
    index = {
        "schema_version": "2.0.0",
        "videos": [
            {
                "video_id": str(golden["video_id"]),
                "duration_seconds": max((measurement.end for measurement in measurements), default=0.0),
                "measurements": [
                    measurement.model_dump(mode="json") for measurement in measurements
                ],
            }
        ],
    }
    evidence = condense_index(index)
    impact_events = list(evidence["impact_events"])
    for window in golden["windows"]:
        assert _matching_events(impact_events, window), f"missing condensed event for window {window}"
