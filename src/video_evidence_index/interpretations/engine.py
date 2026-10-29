"""AI interpretation execution engine above the deterministic measurement layer."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from video_evidence_index.interpretations.cache import InterpretationCache
from video_evidence_index.interpretations.grounding import (
    DOWNGRADED,
    REJECTED,
    GroundingValidator,
)
from video_evidence_index.models import (
    Confidence,
    FrameAnalysis,
    GroundingStats,
    Interpretation,
    Measurement,
    Provenance,
)
from video_evidence_index.providers import (
    ASRProvider,
    create_asr_provider,
    create_text_provider,
    create_vision_provider,
)
from video_evidence_index.utils import media
from video_evidence_index.utils.jsonutil import (
    VISUAL_PROMPT_VERSION,
    build_video_level_prompt,
    parse_video_level_content,
    visual_abstention_content,
)

INTERPRETATION_STAGE_VERSION = "1.0.0"
MAX_FRAMES_PER_SHOT = 2
EPSILON_SECONDS = 1e-6


@dataclass
class _ShotFrameJob:
    """One grounded vision call: frame content plus the shot window it belongs to."""

    timestamp: float
    frame_bytes: bytes
    frame_hash: str
    shot_start: float
    shot_end: float
    keyframe_measurement_ids: list[str]
    shot_measurement_ids: list[str]


@dataclass
class _ShotFrameOutcome:
    """Result of a single cached-or-live frame interpretation job."""

    job: _ShotFrameJob
    content: dict[str, Any] | None


class InterpretationEngine:
    """Execute the AI interpretation layer over deterministic measurements.

    The engine runs per-shot visual interpretations through a swappable vision provider,
    transcript interpretations through a swappable ASR provider, and a video-level
    narrative pass through a swappable text provider. Every interpretation is validated
    against the deterministic measurement layer before it is accepted.
    """

    def __init__(
        self,
        vision_provider: Any = None,
        text_provider: Any = None,
        cache: InterpretationCache | None = None,
        max_workers: int = 2,
        max_frames_per_shot: int = MAX_FRAMES_PER_SHOT,
        backoff_seconds: float = 2.0,
    ) -> None:
        """Configure the interpretation engine.

        Args:
            vision_provider: Optional vision provider override; defaults to the OpenCode CLI provider.
            text_provider: Optional text provider override; defaults to the OpenCode CLI provider.
            cache: Optional interpretation cache override.
            max_workers: Thread pool size for parallel vision calls.
            max_frames_per_shot: Maximum frames analysed per shot.
            backoff_seconds: Base backoff seconds for retries.
        """
        self.vision_provider = vision_provider if vision_provider is not None else create_vision_provider()
        self.text_provider = text_provider if text_provider is not None else create_text_provider()
        self.cache = cache if cache is not None else InterpretationCache()
        self.max_workers = max(1, int(max_workers))
        self.max_frames_per_shot = max(1, int(max_frames_per_shot))
        self.backoff_seconds = float(backoff_seconds)

    def interpret_video(
        self,
        video_path: str,
        ingest: Any,
        measurements: list[Measurement],
        features: Any = None,
    ) -> tuple[list[Interpretation], GroundingStats]:
        """Run all interpretation passes for one grounded source video.

        Args:
            video_path: Local filesystem path of the source video.
            ingest: Completed ingest result carrying video id, duration and hash.
            measurements: Deterministic measurements grounded as truth.
            features: Optional feature result with scene candidates and transcripts.

        Returns:
            The accepted interpretations plus aggregated grounding stats.
        """
        video_id = str(getattr(ingest, "video_id", "") or "")
        duration_seconds = float(getattr(ingest, "duration_seconds", 0.0) or 0.0)
        video_sha256 = str(getattr(ingest, "sha256", "") or "")
        validator = GroundingValidator(duration_seconds=duration_seconds)
        stats = GroundingStats()
        resolved = list(measurements or [])
        interpretations: list[Interpretation] = []

        for outcome in self._run_frame_jobs(video_path, ingest, resolved, video_sha256, features):
            content = outcome.content
            if content is None:
                stats.abstentions += 1
                continue
            grounded_ids = list(
                dict.fromkeys(
                    list(outcome.job.shot_measurement_ids or [])
                    + list(outcome.job.keyframe_measurement_ids or [])
                )
            )
            candidate = self._visual_candidate(
                video_id=video_id,
                content=content,
                confidence=float(content.get("confidence") or 0.0),
                start=float(outcome.job.shot_start),
                end=float(outcome.job.shot_end),
                measurement_ids=grounded_ids,
                vision_provider=self.vision_provider,
            )
            emitted = self._emit_grounded(validator, stats, candidate, resolved)
            if emitted is not None:
                interpretations.append(emitted)

        transcript_interpretations = self._transcript_interpretations(ingest, resolved, stats, validator)
        interpretations.extend(transcript_interpretations)
        interpretations.extend(
            self._video_level_interpretations(
                ingest, resolved, stats, validator, video_id, visual_interpretations=list(interpretations)
            )
        )
        return interpretations, stats

    # ------------------------------------------------------------------ vision

    def _run_frame_jobs(
        self,
        video_path: str,
        ingest: Any,
        measurements: list[Measurement],
        video_sha256: str,
        features: Any,
    ) -> list[_ShotFrameOutcome]:
        """Run cached or live vision calls for every shot frame, in parallel.

        Args:
            video_path: Local filesystem path of the source video.
            ingest: Completed ingest result.
            measurements: Deterministic measurements grounded as truth.
            video_sha256: Lowercase hex SHA-256 of the source video.
            features: Optional feature result.

        Returns:
            One outcome per frame job; content is ``None`` when the call abstained.
        """
        jobs = self._build_shot_frame_jobs(video_path, ingest, measurements, video_sha256, features)
        outcomes: list[_ShotFrameOutcome] = []
        if not jobs:
            return outcomes
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for job, content in executor.map(self._run_frame_job, jobs, [video_sha256] * len(jobs)):
                outcomes.append(_ShotFrameOutcome(job=job, content=content))
        return outcomes

    def _run_frame_job(self, job: _ShotFrameJob, video_sha256: str = "") -> tuple[_ShotFrameJob, dict[str, Any] | None]:
        """Resolve one frame interpretation from cache or a live vision call.

        Args:
            job: Frame job description.
            video_sha256: Lowercase hex SHA-256 of the source video.

        Returns:
            The frame job and its content, or content ``None`` on abstention.
        """
        content: dict[str, Any] | None = None
        if video_sha256:
            cached = self.cache.lookup(InterpretationCache.key(video_sha256, job.frame_hash, VISUAL_PROMPT_VERSION, str(self.vision_provider.model)))
            content = self._coerce_cached_content(cached)
        if content is None:
            content = self._analyze_frame(job)
        return job, content

    def _analyze_frame(self, job: _ShotFrameJob) -> dict[str, Any] | None:
        """Call the vision provider and parse strict visual JSON, retrying once.

        Args:
            job: Frame job description.

        Returns:
            The normalized visual content, or ``None`` when parsing fails after retry.
        """
        last_error: Exception | None = None
        for attempt in (0, 1):
            try:
                frame: FrameAnalysis = self.vision_provider.analyze_frame(job.frame_bytes)
            except Exception as exc:  # noqa: BLE001 - provider failures abstains
                last_error = exc
                if attempt == 0:
                    time.sleep(self.backoff_seconds * (2**attempt))
                    continue
                return None
            content = self._content_from_frame(frame)
            if content is not None:
                return content
            if attempt == 0:
                time.sleep(self.backoff_seconds)
        return None

    def _content_from_frame(self, frame: FrameAnalysis) -> dict[str, Any] | None:
        """Normalize a frame analysis into strict visual content.

        Args:
            frame: Frame analysis produced by the vision provider.

        Returns:
            The normalized visual content dictionary, or ``None`` when confidence is invalid.
        """
        metadata: dict[str, Any] = dict(frame.metadata or {})
        confidence = float(metadata.get("confidence") or frame.confidence or 0.0)
        if confidence < 0.0 or confidence > 1.0:
            return None
        content = {
            "actions": [str(value) for value in (metadata.get("actions") or [])],
            "people": [str(value) for value in (metadata.get("people") or [])],
            "objects": [str(value) for value in (metadata.get("objects") or [])],
            "on_screen_text": [str(value) for value in (metadata.get("on_screen_text") or [])],
            "camera": str(metadata.get("camera") or "unknown"),
            "shot_summary": str(metadata.get("shot_summary") or frame.description or ""),
            "confidence": confidence,
        }
        if not content["shot_summary"]:
            content["shot_summary"] = visual_abstention_content()["shot_summary"]
        return content

    def _coerce_cached_content(self, cached: dict[str, Any] | None) -> dict[str, Any] | None:
        """Validate a cached interpretation payload before reuse.

        Args:
            cached: Cached content dictionary.

        Returns:
            The cached content when strictly valid, otherwise ``None``.
        """
        if cached is None:
            return None
        required = ("actions", "people", "objects", "on_screen_text", "camera", "shot_summary", "confidence")
        if any(key not in cached for key in required):
            return None
        confidence = float(cached.get("confidence") or 0.0)
        if confidence < 0.0 or confidence > 1.0:
            return None
        return dict(cached)

    def _build_shot_frame_jobs(
        self,
        video_path: str,
        ingest: Any,
        measurements: list[Measurement],
        video_sha256: str,
        features: Any,
    ) -> list[_ShotFrameJob]:
        """Build one or two grounded frame jobs per detected shot window.

        Args:
            video_path: Local filesystem path of the source video.
            ingest: Completed ingest result.
            measurements: Deterministic measurements grounded as truth.
            video_sha256: Lowercase hex SHA-256 of the source video.
            features: Optional feature result.

        Returns:
            The ordered frame jobs for the shot windows.
        """
        del video_sha256
        duration_seconds = float(getattr(ingest, "duration_seconds", 0.0) or 0.0)
        boundaries = self._shot_boundaries(ingest, measurements, features, duration_seconds)
        salient = self._salient_timestamps(measurements)
        # Length tiers: cap total vision frames for short videos (clip01 has many dissolve FPs).
        if duration_seconds <= 40.0:
            max_total_frames = 14
        elif duration_seconds <= 120.0:
            max_total_frames = 24
        else:
            max_total_frames = 40
        if len(boundaries) > max_total_frames:
            # Sample shots evenly across the timeline (1 mid-frame each).
            step = len(boundaries) / float(max_total_frames)
            sampled = []
            for i in range(max_total_frames):
                idx = min(len(boundaries) - 1, int(i * step))
                if not sampled or sampled[-1] != idx:
                    sampled.append(idx)
            boundaries = [boundaries[i] for i in sampled]
        jobs: list[_ShotFrameJob] = []
        for start, end in boundaries:
            mid = (float(start) + float(end)) / 2.0
            timestamps: list[float] = [float(mid)]
            for salient_timestamp in salient:
                if len(timestamps) >= self.max_frames_per_shot:
                    break
                if float(start) - EPSILON_SECONDS <= salient_timestamp <= float(end) and all(
                    abs(salient_timestamp - existing) > EPSILON_SECONDS for existing in timestamps
                ):
                    timestamps.append(float(salient_timestamp))
            keyframe_ids = self._keyframe_measurement_ids(measurements, float(start), float(end), float(mid))
            shot_ids = self._shot_measurement_ids(measurements, float(start), float(end))
            for frame_index, timestamp in enumerate(timestamps):
                frame_bytes = media.extract_keyframe(str(ingest.path), float(timestamp))
                frame_hash = hashlib.sha256(frame_bytes).hexdigest()
                jobs.append(
                    _ShotFrameJob(
                        timestamp=float(timestamp),
                        frame_bytes=frame_bytes,
                        frame_hash=frame_hash,
                        shot_start=float(start),
                        shot_end=float(end),
                        keyframe_measurement_ids=list(keyframe_ids),
                        shot_measurement_ids=list(shot_ids),
                    )
                )
        return jobs

    def _shot_boundaries(
        self,
        ingest: Any,
        measurements: list[Measurement],
        features: Any,
        duration_seconds: float,
    ) -> list[tuple[float, float]]:
        """Return ordered shot windows for the source video.

        Args:
            ingest: Completed ingest result.
            measurements: Deterministic measurements grounded as truth.
            features: Optional feature result.
            duration_seconds: Source video duration in seconds.

        Returns:
            A list of ``(start, end)`` shot windows; falls back to feature scenes or one full window.
        """
        events = self._shot_events(measurements)
        if events:
            from video_evidence_index.measurements.cuts import shot_boundaries_from_events

            boundaries = shot_boundaries_from_events(events, duration_seconds)
            if boundaries:
                return boundaries
        if features is not None and getattr(features, "scenes", None):
            return [(float(scene.start), float(scene.end)) for scene in features.scenes if float(scene.end) > 0.0]
        return [(0.0, float(duration_seconds))]

    def _shot_events(self, measurements: list[Measurement]) -> list[dict[str, Any]]:
        """Collect deterministic shot boundary events.

        Args:
            measurements: Deterministic measurements grounded as truth.

        Returns:
            Sorted shot boundary events.
        """
        from video_evidence_index.measurements.cuts import events_from_measurements

        return events_from_measurements(list(measurements or []))

    def _salient_timestamps(self, measurements: list[Measurement]) -> list[float]:
        """Return salient frame timestamps ranked by saliency strength.

        Args:
            measurements: Deterministic measurements grounded as truth.

        Returns:
            Sorted salient timestamps within the measured duration.
        """
        saliency = [
            measurement
            for measurement in measurements or []
            if str(measurement.type) == "saliency" and float((measurement.value or {}).get("saliency") or 0.0) > 0.0
        ]
        ranked = sorted(saliency, key=lambda measurement: float((measurement.value or {}).get("saliency") or 0.0), reverse=True)
        timestamps: list[float] = []
        for measurement in ranked:
            timestamp = float(measurement.start)
            if all(abs(timestamp - existing) > EPSILON_SECONDS for existing in timestamps):
                timestamps.append(timestamp)
        return sorted(timestamps)

    def _keyframe_measurement_ids(self, measurements: list[Measurement], start: float, end: float, mid: float) -> list[str]:
        """Return keyframe measurement ids covering the shot window.

        Args:
            measurements: Deterministic measurements grounded as truth.
            start: Shot window start in seconds.
            end: Shot window end in seconds.
            mid: Shot window midpoint in seconds.

        Returns:
            The keyframe measurement ids overlapping the shot window.
        """
        overlapping = [
            str(measurement.measurement_id)
            for measurement in measurements
            if str(measurement.type) == "keyframe"
            and float(measurement.start) <= mid + EPSILON_SECONDS
            and float(measurement.end) >= mid - EPSILON_SECONDS
        ]
        if overlapping:
            return overlapping
        fallback = [
            str(measurement.measurement_id)
            for measurement in measurements
            if str(measurement.type) == "shots"
            and float(measurement.start) <= mid + EPSILON_SECONDS
            and float(measurement.end) >= mid - EPSILON_SECONDS
        ]
        return fallback

    def _shot_measurement_ids(self, measurements: list[Measurement], start: float, end: float) -> list[str]:
        """Return measurement ids overlapping a shot window.

        Args:
            measurements: Deterministic measurements grounded as truth.
            start: Shot window start in seconds.
            end: Shot window end in seconds.

        Returns:
            The measurement ids overlapping the window, sorted by start time.
        """
        overlapping = [
            str(measurement.measurement_id)
            for measurement in sorted(
                [m for m in (measurements or []) if float(m.start) <= end + EPSILON_SECONDS and float(m.end) >= start - EPSILON_SECONDS],
                key=lambda measurement: float(measurement.start),
            )
        ]
        return overlapping or [str(measurement.measurement_id) for measurement in (measurements or [])[:1]]

    # ---------------------------------------------------------------- transcripts

    def _transcript_interpretations(
        self,
        ingest: Any,
        measurements: list[Measurement],
        stats: GroundingStats,
        validator: GroundingValidator,
    ) -> list[Interpretation]:
        """Build transcript interpretations from grounded ASR segments.

        Args:
            ingest: Completed ingest result carrying the audio path.
            measurements: Deterministic measurements grounded as truth.
            stats: Grounding statistics accumulator.
            validator: Grounding validator.

        Returns:
            The accepted transcript interpretations.
        """
        interpretations: list[Interpretation] = []
        asr_provider: ASRProvider = create_asr_provider()
        transcript = asr_provider.transcribe(str(getattr(ingest, "audio_path", None) or ingest.path))
        counter = 0
        for segment in transcript.segments:
            text = str(getattr(segment, "transcript", "") or "").strip()
            if not text:
                stats.abstentions += 1
                continue
            measurement_ids = self._audio_measurement_ids(measurements, float(getattr(segment, "start", 0.0) or 0.0))
            if not measurement_ids:
                stats.abstentions += 1
                continue
            candidate = Interpretation(
                interpretation_id=f"interp_transcript_{counter:03d}",
                video_id=str(getattr(ingest, "video_id", "") or ""),
                type="transcript",
                measurement_ids=list(measurement_ids),
                content={
                    "text": text,
                    "start": float(getattr(segment, "start", 0.0) or 0.0),
                    "end": float(getattr(segment, "end", 0.0) or 0.0),
                    "speaker": str(getattr(segment, "speaker", None) or "SPEAKER_00"),
                },
                start=float(getattr(segment, "start", 0.0) or 0.0),
                end=float(getattr(segment, "end", 0.0) or 0.0),
                confidence=Confidence(score=0.6, rationale="ai_asr_transcript"),
                provenance={"model": str(self.asr_model_name()), "version": "1.0", "stage": "interpret"},
            )
            emitted = self._emit_grounded(validator, stats, candidate, measurements)
            counter += 1
            if emitted is None:
                continue
            emitted.content = dict(candidate.content)
            interpretations.append(emitted)
        return interpretations

    def asr_model_name(self) -> str:
        """Return the active ASR provider model identifier.

        Returns:
            The ASR model identifier.
        """
        provider = create_asr_provider()
        return str(getattr(provider, "model", "faster_whisper") or "faster_whisper")

    def _audio_measurement_ids(self, measurements: list[Measurement], start: float) -> list[str]:
        """Return audio measurement ids grounding an ASR segment.

        Args:
            measurements: Deterministic measurements grounded as truth.
            start: Segment start in seconds.

        Returns:
            Measurement ids overlapping the segment, preferring the full-clip audio measurement.
        """
        ordered = sorted(measurements or [], key=lambda measurement: float(measurement.start))
        for measurement in ordered:
            if str(measurement.type) != "audio":
                continue
            if float(measurement.start) - EPSILON_SECONDS <= start <= float(measurement.end) + EPSILON_SECONDS:
                return [str(measurement.measurement_id)]
        full_clip = [str(measurement.measurement_id) for measurement in ordered if str(measurement.type) == "audio"]
        return full_clip[:1]

    # ------------------------------------------------------------------- video level

    def _video_level_interpretations(
        self,
        ingest: Any,
        measurements: list[Measurement],
        stats: GroundingStats,
        validator: GroundingValidator,
        video_id: str,
        visual_interpretations: list[Interpretation] | None = None,
    ) -> list[Interpretation]:
        """Run the video-level narrative pass and emit grounded interpretations.

        Args:
            ingest: Completed ingest result.
            measurements: Deterministic measurements grounded as truth.
            stats: Grounding statistics accumulator.
            validator: Grounding validator.
            video_id: Identifier of the source video.

        Returns:
            The accepted video-level interpretations.
        """
        duration_seconds = float(getattr(ingest, "duration_seconds", 0.0) or 0.0)
        summaries: list[str] = []
        for interpretation in list(visual_interpretations or []):
            if str(getattr(interpretation, "type", "")) != "visual":
                continue
            content = dict(getattr(interpretation, "content", None) or {})
            summary = str(content.get("shot_summary") or "").strip()
            if not summary:
                continue
            start = float(getattr(interpretation, "start", 0.0) or 0.0)
            end = float(getattr(interpretation, "end", 0.0) or 0.0)
            summaries.append(f"{start:.1f}s-{end:.1f}s: {summary}")
        if not summaries:
            boundaries = self._shot_boundaries(ingest, measurements, None, duration_seconds)
            for start, end in boundaries:
                summaries.append(f"shot window {float(start):.1f}s to {float(end):.1f}s")
        prompt = build_video_level_prompt(summaries)
        content: dict[str, Any] | None = None
        for attempt in (0, 1):
            try:
                text = self.text_provider.complete(prompt)
            except Exception:  # noqa: BLE001 - text backend failures abstain
                text = None
            if text is not None:
                content = parse_video_level_content(text)
            if content is not None:
                break
            if attempt == 0:
                time.sleep(self.backoff_seconds)
        if content is None:
            stats.abstentions += 1
            return []
        shot_measurement_ids = self._shot_measurement_ids(measurements, 0.0, max(duration_seconds, 0.0))
        emitted: list[Interpretation] = []
        summary_candidate = Interpretation(
            interpretation_id="interp_summary_001",
            video_id=video_id,
            type="summary",
            measurement_ids=list(shot_measurement_ids),
            content={"scene_summaries": list(content.get("scene_summaries") or []), "entities": list(content.get("entities") or [])},
            start=0.0,
            end=float(duration_seconds),
            confidence=Confidence(score=float(content.get("confidence") or 0.0), rationale="ai_text_model"),
            provenance={"model": str(self.text_provider.model), "version": "1.0", "stage": "interpret"},
        )
        summary_decision_interpretation = summary_candidate
        accepted_summary = self._emit_grounded(validator, stats, summary_decision_interpretation, measurements)
        if accepted_summary is not None:
            emitted.append(accepted_summary)
        for index, beat in enumerate(content.get("narrative_beats") or []):
            beat_content = {"narrative_beats": [dict(beat)]}
            beat_candidate = Interpretation(
                interpretation_id=f"interp_narrative_{index + 1:03d}",
                video_id=video_id,
                type="narrative",
                measurement_ids=list(shot_measurement_ids),
                content=beat_content,
                start=float(beat.get("start") or 0.0),
                end=float(beat.get("end") or 0.0),
                confidence=Confidence(score=float(content.get("confidence") or 0.0), rationale="ai_text_model"),
                provenance={"model": str(self.text_provider.model), "version": "1.0", "stage": "interpret"},
            )
            accepted_beat = self._emit_grounded(validator, stats, beat_candidate, measurements)
            if accepted_beat is not None:
                emitted.append(accepted_beat)
        style_candidate = Interpretation(
            interpretation_id="interp_style_001",
            video_id=video_id,
            type="style",
            measurement_ids=list(shot_measurement_ids),
            content={
                "genre": str(content.get("genre") or ""),
                "style_fingerprint": {
                    "pacing": str((content.get("style_fingerprint") or {}).get("pacing") or ""),
                    "palette": str((content.get("style_fingerprint") or {}).get("palette") or ""),
                    "camera_style": str((content.get("style_fingerprint") or {}).get("camera_style") or ""),
                },
            },
            start=0.0,
            end=float(duration_seconds),
            confidence=Confidence(score=float(content.get("confidence") or 0.0), rationale="ai_text_model"),
            provenance={"model": str(self.text_provider.model), "version": "1.0", "stage": "interpret"},
        )
        accepted_style = self._emit_grounded(validator, stats, style_candidate, measurements)
        if accepted_style is not None:
            emitted.append(accepted_style)
        return emitted

    # ------------------------------------------------------------------ helpers

    def _visual_candidate(
        self,
        video_id: str,
        content: dict[str, Any],
        confidence: float,
        start: float,
        end: float,
        measurement_ids: list[str],
        vision_provider: Any,
    ) -> Interpretation:
        """Build a visual interpretation candidate from normalized frame content.

        Args:
            video_id: Identifier of the source video.
            content: Normalized strict visual content.
            confidence: Grounded confidence score.
            start: Claimed shot start in seconds.
            end: Claimed shot end in seconds.
            measurement_ids: Deterministic measurement ids the interpretation is grounded on.
            vision_provider: Active vision provider.

        Returns:
            The visual interpretation candidate.
        """
        return Interpretation(
            interpretation_id="interp_visual_pending",
            video_id=video_id,
            type="visual",
            measurement_ids=[str(value) for value in measurement_ids if str(value)],
            content=dict(content),
            start=float(start),
            end=float(end),
            confidence=Confidence(score=float(confidence or 0.0), rationale="ai_opencode_cli" if float(confidence or 0.0) > 0.0 else "ai_abstain"),
            provenance={"model": str(getattr(vision_provider, "model", "opencode") or "opencode"), "version": str(getattr(vision_provider, "model_version", INTERPRETATION_STAGE_VERSION) or INTERPRETATION_STAGE_VERSION), "stage": "interpret"},
        )

    def _emit_grounded(
        self,
        validator: GroundingValidator,
        stats: GroundingStats,
        candidate: Interpretation,
        measurements: list[Measurement],
    ) -> Interpretation | None:
        """Ground ``candidate`` and return the emitted interpretation.

        Args:
            validator: Grounding validator.
            stats: Grounding statistics accumulator.
            candidate: Interpretation candidate to ground.
            measurements: Deterministic measurements grounded as truth.

        Returns:
            The emitted interpretation, or ``None`` when rejected.
        """
        decision = validator.validate(candidate, measurements)
        if decision.status == REJECTED:
            stats.rejected += 1
            return None
        if decision.status == DOWNGRADED:
            stats.downgraded += 1
            candidate.content = dict(decision.content or {})
            candidate.confidence = Confidence(score=float(decision.confidence or 0.0), rationale=str(candidate.confidence.rationale or "ai_abstain"))
        stats.accepted += 1
        return candidate


__all__ = [
    "EPSILON_SECONDS",
    "INTERPRETATION_STAGE_VERSION",
    "MAX_FRAMES_PER_SHOT",
    "InterpretationEngine",
]
