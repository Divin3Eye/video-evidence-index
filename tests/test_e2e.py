"""End-to-end pipeline tests."""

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
