"""Fusion stage: align multimodal features into grounded index moments."""

from __future__ import annotations

from typing import Any

from video_evidence_index.errors import FusionError
from video_evidence_index.measurements.cuts import events_from_measurements, shot_boundaries_from_events
from video_evidence_index.models.base import (
    Confidence,
    FrameAnalysis,
    Measurement,
    Moment,
    Provenance,
    Scene,
    SpeechSegment,
    TranscriptSegment,
    Video,
    VideoIndex,
    VisualDescription,
)
from video_evidence_index.pipeline.context import FeatureResult, IngestResult, MeasurementResult
from video_evidence_index.pipeline.stages.base import Stage


SCENE_ID_FORMAT = "scn_{index:03d}"


def _transcript_segment_from_speech(speech: SpeechSegment) -> TranscriptSegment:
    """Map a provider speech segment onto the strict transcript segment schema.

    Args:
        speech: Provider-agnostic speech segment.

    Returns:
        A schema-shaped transcript segment.
    """
    return TranscriptSegment(
        start=float(speech.start),
        end=float(speech.end),
        speaker=str(speech.speaker or "SPEAKER_00"),
        text=str(speech.transcript or ""),
        words=[],
    )


def _visual_description(frame: FrameAnalysis | None) -> VisualDescription:
    """Build a visual description, abstaining when no grounded vision is available.

    Args:
        frame: The vision frame analysis for the moment, if any.

    Returns:
        A visual description; abstains with ``visual analysis unavailable`` when the
        vision evidence is missing or came from the low-confidence stub.
    """
    if frame is not None and frame.confidence > 0.0 and frame.provenance is not None and frame.provenance.model != "stub":
        return VisualDescription(
            description=frame.description,
            actions=list(frame.metadata.get("actions") or []),
            people=list(frame.metadata.get("people") or []),
            objects=list(frame.metadata.get("objects") or []),
            camera=str(frame.metadata.get("camera") or "unknown"),
            on_screen_text=list(frame.metadata.get("on_screen_text") or []),
        )
    return VisualDescription(
        description="visual analysis unavailable",
        actions=[],
        people=[],
        objects=[],
        camera="unknown",
        on_screen_text=[],
    )


def _scenes_from_measurement_events(
    events: list[dict[str, Any]],
    duration_seconds: float,
    video_id: str,
) -> list[Scene]:
    """Build deterministic scenes from shot boundary measurement events.

    Args:
        events: Sorted shot boundary events derived from deterministic measurements.
        duration_seconds: Source video duration in seconds.
        video_id: Identifier of the video the scenes belong to.

    Returns:
        A list of scenes derived from the measurement cut events; empty when no events
        are available so callers can fall back to detector candidates.
    """
    if not events:
        return []
    boundaries = shot_boundaries_from_events(events, duration_seconds)
    scenes: list[Scene] = []
    for index, (start, end) in enumerate(boundaries):
        scene_id = SCENE_ID_FORMAT.format(index=index)
        scenes.append(
            Scene(
                scene_id=scene_id,
                video_id=video_id,
                start=float(start),
                end=float(end),
                summary=f"Detected shot {scene_id} covering {start:.1f}s to {end:.1f}s.",
                moments=[],
                entities=[],
                narrative_beats=[],
                style_fingerprint=None,
                confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                provenance={"model": "video_evidence_index", "version": "2.0.0", "stage": "measurements"},
            )
        )
    return scenes


class FusionStage(Stage):
    """Fuse frame-level and audio evidence into candidate grounded moments."""

    def name(self) -> str:
        """Return the fusion stage identifier."""
        return "fusion"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Build the hierarchical video evidence index from ingest and feature results.

        Args:
            context: Pipeline context with ``ingest`` and ``features`` results.

        Returns:
            The updated pipeline context with the produced ``index``.

        Raises:
            FusionError: If required context results are missing.
        """
        ingest = context.get("ingest")
        features = context.get("features")
        if not isinstance(ingest, IngestResult):
            raise FusionError("FusionStage requires an ingest result in context['ingest'].")
        if not isinstance(features, FeatureResult):
            raise FusionError("FusionStage requires feature results in context['features'].")

        video_id = ingest.video_id
        measurements: list[Measurement] = []
        events: list[dict[str, Any]] = []
        measurement_result = context.get("measurements")
        if isinstance(measurement_result, MeasurementResult):
            measurements = list(measurement_result.measurements)
            events = events_from_measurements(measurements)

        scenes: list[Scene] = []
        if events:
            scenes = _scenes_from_measurement_events(events, float(ingest.duration_seconds), video_id)
        if not scenes:
            scenes = [
                Scene(
                    scene_id=candidate.scene_id,
                    video_id=video_id,
                    start=candidate.start,
                    end=candidate.end,
                    summary=candidate.summary,
                    moments=[],
                    entities=[],
                    narrative_beats=[],
                    style_fingerprint=None,
                    confidence=candidate.confidence,
                    provenance=candidate.provenance,
                )
                for candidate in features.scenes
            ]

        frames_by_scene: dict[str, FrameAnalysis] = {}
        for candidate, frame in zip(features.scenes, features.vision_frames):
            frames_by_scene[candidate.scene_id] = frame

        moments_by_scene: dict[str, list[Moment]] = {scene.scene_id: [] for scene in scenes}
        for speech in features.transcript_segments:
            segment = _transcript_segment_from_speech(speech)
            scene = next((item for item in scenes if item.start - 1e-6 <= segment.start < item.end), None)
            if scene is None:
                continue
            keyframe_ref = f"keyframes/{video_id}/{scene.scene_id}/{segment.start:.3f}.jpg"
            moments_by_scene[scene.scene_id].append(
                Moment(
                    moment_id=f"mnt_{scene.scene_id}_{segment.start:.3f}",
                    video_id=video_id,
                    scene_id=scene.scene_id,
                    start=segment.start,
                    end=segment.end,
                    transcript=segment,
                    visual=_visual_description(frames_by_scene.get(scene.scene_id)),
                    keyframes=[keyframe_ref],
                    embedding_ids=[],
                    confidence=Confidence(
                        score=0.0,
                        rationale="Moment assembled from available transcript evidence; awaiting grounded multimodal confirmation.",
                    ),
                    provenance=Provenance(model="pipeline", version="1.0", stage="fusion"),
                )
            )
        for scene in scenes:
            scene.moments = moments_by_scene.get(scene.scene_id, [])

        video = Video(
            video_id=video_id,
            uri=str(ingest.path),
            sha256=ingest.sha256,
            duration_seconds=ingest.duration_seconds,
            confidence=Confidence(score=float(ingest.probe_confidence), rationale="Source probe completed successfully."),
            provenance=Provenance(model="ffmpeg", version=ingest.tool_version, stage="ingest"),
            scenes=scenes,
            measurements=measurements,
            interpretations=[],
        )
        context["index"] = VideoIndex(schema_version="2.0.0", videos=[video])
        return context
