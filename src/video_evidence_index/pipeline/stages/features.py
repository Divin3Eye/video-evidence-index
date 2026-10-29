"""Feature extraction stage: scenes, ASR, diarization and vision."""

from __future__ import annotations

from typing import Any

from video_evidence_index.errors import FeatureError
from video_evidence_index.models.base import Confidence, FrameAnalysis, Provenance
from video_evidence_index.pipeline.context import (
    FeatureResult,
    IngestResult,
    SceneCandidate,
)
from video_evidence_index.pipeline.stages.base import Stage
from video_evidence_index.providers import (
    create_asr_provider,
    create_diarization_provider,
    create_vision_provider,
)
from video_evidence_index.providers.base import ProviderUnavailableError
from video_evidence_index.utils import media

FALLBACK_SCENE_DURATION_SECONDS = 5.0
SCENE_ID_FORMAT = "scn_{index:03d}"


def _format_seconds(seconds: float) -> str:
    """Format seconds with one decimal for human-readable fallback summaries.

    Args:
        seconds: Elapsed seconds value.

    Returns:
        The formatted timestamp string.
    """
    return f"{seconds:.1f}"


def _scene_bounds(scene: Any) -> tuple[float, float]:
    """Read start/end times from a detected scene object.

    Args:
        scene: Scene object exposing ``start_time``/``end_time`` or ``start``/``end``.

    Returns:
        Tuple of ``(start_seconds, end_seconds)``.
    """
    start = float(getattr(scene, "start_time", None) or getattr(scene, "start", 0.0) or 0.0)
    end = float(getattr(scene, "end_time", None) or getattr(scene, "end", 0.0) or 0.0)
    return start, end


def _fallback_scenes(duration_seconds: float, video_id: str) -> list[SceneCandidate]:
    """Build deterministic fixed-length scenes when no scene detector is available.

    Args:
        duration_seconds: Duration of the source video.
        video_id: Video identifier the scenes belong to.

    Returns:
        A list of fallback scenes covering the source timeline in fixed-length chunks.
    """
    scenes: list[SceneCandidate] = []
    start = 0.0
    index = 0
    while start < duration_seconds - 1e-6:
        end = min(start + FALLBACK_SCENE_DURATION_SECONDS, duration_seconds)
        scene_id = SCENE_ID_FORMAT.format(index=index)
        scenes.append(
            SceneCandidate(
                scene_id=scene_id,
                video_id=video_id,
                start=start,
                end=end,
                summary=(
                    f"Fallback fixed-length scene covering {_format_seconds(start)} to "
                    f"{_format_seconds(end)}; content analysis unavailable."
                ),
                keyframes=[f"keyframes/{video_id}/{scene_id}/{start:.3f}.jpg"],
                confidence=Confidence(score=0.5, rationale="Fallback fixed-length segmentation; content analysis unavailable."),
                provenance=Provenance(model="fallback_scene_detector", version="1.0", stage="scene_detection"),
            )
        )
        start = end
        index += 1
    return scenes


def detect_scenes(video_path: str, duration_seconds: float, video_id: str) -> list[SceneCandidate]:
    """Detect scenes via PySceneDetect or the documented fixed-length fallback.

    Args:
        video_path: Path to the source video.
        duration_seconds: Duration of the source video.
        video_id: Video identifier for scene ids.

    Returns:
        List of scene candidates with start/end times and provenance.

    Raises:
        FeatureError: If PySceneDetect is installed but detection fails.
    """
    try:
        from scenedetect import detect as sd_detect  # type: ignore[import-not-found]
        from scenedetect.detection import ContentDetector  # type: ignore[import-not-found]
    except ImportError:
        return _fallback_scenes(duration_seconds, video_id)
    try:
        detected = list(sd_detect(video_path, ContentDetector()))
    except Exception as exc:  # pragma: no cover - defensive
        raise FeatureError(f"PySceneDetect scene detection failed: {exc}") from exc
    scenes: list[SceneCandidate] = []
    for index, scene in enumerate(detected):
        start, end = _scene_bounds(scene)
        scene_id = SCENE_ID_FORMAT.format(index=index)
        scenes.append(
            SceneCandidate(
                scene_id=scene_id,
                video_id=video_id,
                start=start,
                end=end,
                summary=f"Detected scene {scene_id} covering {_format_seconds(start)} to {_format_seconds(end)}.",
                keyframes=[f"keyframes/{video_id}/{scene_id}/{start:.3f}.jpg"],
                confidence=Confidence(score=0.9, rationale="Scene detection completed."),
                provenance=Provenance(model="pyscenedetect", version="0.6.1", stage="scene_detection"),
            )
        )
    if not scenes:
        return _fallback_scenes(duration_seconds, video_id)
    return scenes


class FeatureExtractionStage(Stage):
    """Extract frame-level features and audio evidence via swappable providers."""

    def name(self) -> str:
        """Return the feature extraction stage identifier."""
        return "features"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Run scene detection, ASR, diarization and vision over the ingested video.

        Args:
            context: Pipeline context with a completed ``ingest`` result.

        Returns:
            The updated pipeline context with a ``features`` result.

        Raises:
            FeatureError: If required context is missing or feature work fails.
        """
        ingest = context.get("ingest")
        if not isinstance(ingest, IngestResult):
            raise FeatureError("FeatureExtractionStage requires a completed ingest result in context['ingest'].")
        video_path = str(ingest.path)
        audio_path = str(ingest.audio_path) if ingest.audio_path else video_path
        scenes = detect_scenes(video_path, float(ingest.duration_seconds), ingest.video_id)

        asr_provider = create_asr_provider()
        transcript = asr_provider.transcribe(audio_path)
        diarization_provider = create_diarization_provider()
        diarization_provider.diarize(audio_path)
        vision_provider = create_vision_provider()
        vision_frames: list[FrameAnalysis] = []
        for scene in scenes:
            frame_bytes = media.extract_keyframe(video_path, scene.start)
            try:
                frame = vision_provider.analyze_frame(frame_bytes)
            except ProviderUnavailableError:
                vision_provider = create_vision_provider(name="stub")
                frame = vision_provider.analyze_frame(frame_bytes)
            if frame.provenance is None:
                frame.provenance = Provenance(model="vision", version="1.0", stage="vision")
            vision_frames.append(frame)

        context["features"] = FeatureResult(
            scenes=scenes,
            transcript_segments=list(transcript.segments),
            vision_frames=vision_frames,
            audio_path=audio_path,
        )
        return context
