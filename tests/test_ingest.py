"""Ingest stage tests."""

from pathlib import Path

from video_evidence_index.errors import IngestError
from video_evidence_index.pipeline.stages.ingest import IngestStage


def test_ingest_on_generated_video(generated_video: Path) -> None:
    """The ingest stage must probe a generated test video successfully."""
    context = IngestStage().run({"video_path": str(generated_video)})
    ingest = context["ingest"]
    assert ingest.duration_seconds > 0.0
    assert ingest.duration_seconds <= 10.0
    assert ingest.width > 0
    assert ingest.height > 0
    assert ingest.fps > 0.0
    assert ingest.codec == "h264"
    assert ingest.audio_present is True
    assert Path(ingest.path).is_file()


def test_ingest_missing_file_fails_clearly(tmp_path: Path) -> None:
    """Ingest must fail clearly for a non-existent video path."""
    try:
        IngestStage().run({"video_path": str(tmp_path / "missing_video.mp4")})
    except IngestError:
        return
    raise AssertionError("IngestStage should raise IngestError for a missing video file.")
