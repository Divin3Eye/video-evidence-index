"""End-to-end pipeline tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

from video_evidence_index.models.base import VideoIndex
from video_evidence_index.pipeline.orchestrator import EndToEndOrchestrator
from video_evidence_index.schema import validate_index
from video_evidence_index.storage import LocalIndexStore


def test_e2e_pipeline_produces_valid_index(generated_video: Path, tmp_path: Path) -> None:
    """The full pipeline on a generated video must produce a schema-valid index."""
    orchestrator = EndToEndOrchestrator()
    context = orchestrator.run(str(generated_video), context={"out_dir": str(tmp_path), "interpret_enabled": False})

    assert context["status"] == "ready"
    assert context["index_valid"] is True

    index = context["index"]
    assert isinstance(index, VideoIndex)
    assert index.schema_version == "2.0.0"
    assert index.videos[0].measurements

    errors = validate_index(index.model_dump(mode="json", exclude_none=True))
    assert errors == []

    stored = LocalIndexStore().load_index(index.videos[0].video_id, tmp_path)
    assert stored is not None


def test_process_persists_hud_event_measurements(tmp_path: Path) -> None:
    """The normal process pipeline must emit and store deterministic event measurements."""
    video = tmp_path / "hud_event.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=640x360:r=24:d=4",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-vf",
            "drawbox=x=450:y=20:w=80:h=50:color=white@1:t=fill:enable='between(t,2,2.083)'",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    out_dir = tmp_path / "out"
    context = EndToEndOrchestrator().run(
        str(video),
        context={"out_dir": str(out_dir), "interpret_enabled": False},
    )
    assert context["status"] == "ready"
    index = context["index"]
    assert isinstance(index, VideoIndex)
    events = [
        measurement
        for video_index in index.videos
        for measurement in video_index.measurements
        if measurement.type == "event"
    ]
    assert events
    assert any(abs(event.start - 2.0) <= 0.15 for event in events)
    assert any(str(event.value.get("kind")) == "kill_feed" for event in events)

    stored = LocalIndexStore().load_index(index.videos[0].video_id, out_dir)
    assert stored is not None
    stored_events = [
        measurement
        for video_index in stored["videos"]
        for measurement in video_index["measurements"]
        if measurement["type"] == "event"
    ]
    assert stored_events
    assert any(abs(float(event["start"]) - 2.0) <= 0.15 for event in stored_events)
    assert any(event["value"]["kind"] == "kill_feed" for event in stored_events)
