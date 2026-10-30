"""Fast deterministic measurement engine using a single media decode pass."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from video_evidence_index.errors import MeasurementError
from video_evidence_index.measurements.appearance import (
    DEFAULT_BLACK_LUMA_THRESHOLD,
    DEFAULT_DOMINANT_COLOR_LEVELS,
    DEFAULT_FROZEN_DIFF_THRESHOLD,
    _dominant_color_hex,
    appearance_measurement_from_sample,
)
from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.cuts import (
    DEFAULT_FADE_ENERGY_THRESHOLD,
    DEFAULT_FADE_WINDOW_SECONDS,
    DEFAULT_FRAME_DIFF_THRESHOLD,
    DEFAULT_MIN_EVENT_GAP_SECONDS,
    _mean_abs_diff,
    build_shot_measurements,
    dissolve_event_from_luma_series,
    shot_boundaries_from_events,
)
from video_evidence_index.measurements.events import EventMeasurer
from video_evidence_index.measurements.frame_source import FrameSource
from video_evidence_index.measurements.keyframes import KeyframeMeasurer
from video_evidence_index.measurements.moments import MomentMeasurer
from video_evidence_index.measurements.motion import (
    DEFAULT_STATIC_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    _classify_camera_movement,
    _compute_flow,
    _mean_magnitude,
    frame_is_frozen,
)
from video_evidence_index.measurements.saliency import (
    DEFAULT_SALIENCY_THRESHOLD,
    SPECTRAL_RESIDUAL_VERSION,
    _spectral_residual,
    _standout_regions,
)
from video_evidence_index.models.base import (
    Confidence,
    DeterministicProvenance,
    Measurement,
)
from video_evidence_index.utils import media

ENGINE_VERSION = "1.2.0"
DEFAULT_ANALYSIS_WIDTH = 160
DEFAULT_MOTION_FPS = 2.0
DEFAULT_DENSIFY_WINDOW_SECONDS = 0.5
DEFAULT_SALIENCY_EVENT_LIMIT = 8
DEFAULT_FRAME_DURATION_SECONDS = 25.0


class FastMeasurementEngine:
    """Deterministic measurement engine emitting all measurement kinds from one decode pass.

    The engine consumes a :class:`~video_evidence_index.measurements.frame_source.FrameSource`
    (single ffmpeg decode pass with optional downscaling) and emits shot, motion, appearance,
    saliency, audio and keyframe measurements.

    The frame loop keeps a cheap full-frame-rate path (grayscale conversion, mean absolute
    difference, fade window bookkeeping and hard-cut candidate detection) and runs the
    expensive analysis (spectral residual saliency, appearance statistics and optical flow) only
    on the base sampling cadence or inside the densify window around detected cut candidates.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the fast measurement engine.

        Args:
            params: Optional overrides for thresholds, analysis width, motion rate and
                saliency limits.
        """
        self.params = dict(params or {})
        self.last_timings: dict[str, float] = {}

    def measure(
        self, video_path: str, context: dict[str, Any] | None = None
    ) -> list[Measurement]:
        """Return deterministic measurements for ``video_path`` from a single decode pass.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.

        Returns:
            Deterministic measurements with exact timestamps and confidence 1.0.

        Raises:
            MeasurementError: If probing the source video fails.
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        merged: dict[str, Any] = dict(self.params)
        merged.update(ctx.get("measurement_params") or {})
        started = time.perf_counter()
        probe = self._probe(video_path, ctx)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        fps = float(probe.get("fps") or 0.0)
        video_id = self._video_id(video_path, ctx)

        with ThreadPoolExecutor(max_workers=1) as executor:
            audio_future = executor.submit(self._measure_audio, video_path, ctx)
            frame_signals = self._collect_frame_signals(video_path, ctx, merged, video_id, width, height, fps, duration_seconds)
            audio_measurements, audio_seconds = audio_future.result()

        measurements: list[Measurement] = []
        measurements.extend(frame_signals.get("shots_measurements") or [])
        measurements.extend(frame_signals.get("motion_measurements") or [])
        measurements.extend(frame_signals.get("appearance_measurements") or [])
        measurements.extend(frame_signals.get("saliency_measurements") or [])
        measurements.extend(audio_measurements)
        event_measurements, event_seconds = self._measure_events(
            video_path,
            ctx,
            frame_signals.get("motion_measurements") or [],
        )
        measurements.extend(event_measurements)
        moment_measurements, moment_seconds = self._measure_moments(
            video_path,
            ctx,
            frame_signals.get("motion_measurements") or [],
        )
        measurements.extend(moment_measurements)
        measurements.append(self._metadata_measurement(probe, video_id))
        measurements.extend(frame_signals.get("keyframe_measurements") or [])

        timings = {
            "engine_total_s": time.perf_counter() - started,
            "probe_s": float(frame_signals.get("probe_s") or 0.0),
            "audio_s": audio_seconds,
            "events_s": event_seconds,
            "moments_s": moment_seconds,
            "decode_read_s": float(frame_signals.get("decode_read_s") or 0.0),
            "analyze_cheap_s": float(frame_signals.get("analyze_cheap_s") or 0.0),
            "analyze_heavy_s": float(frame_signals.get("analyze_heavy_s") or 0.0),
            "motion_s": float(frame_signals.get("motion_s") or 0.0),
            "appearance_s": float(frame_signals.get("appearance_s") or 0.0),
            "saliency_s": float(frame_signals.get("saliency_s") or 0.0),
            "keyframe_s": float(frame_signals.get("keyframe_s") or 0.0),
        }
        ctx["measurement_timings"] = dict(timings)
        self.last_timings = dict(timings)
        return measurements

    def _probe(self, video_path: str, context: dict[str, Any]) -> dict[str, Any]:
        """Probe the source video, preferring a completed ingest result over a fresh ffprobe.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying an ingest result.

        Returns:
            Probe details with duration, dimensions, fps and codec fields.

        Raises:
            MeasurementError: If probing the source video fails.
        """
        ingest = context.get("ingest")
        if ingest is not None and hasattr(ingest, "duration_seconds"):
            return {
                "duration_seconds": float(ingest.duration_seconds),
                "width": int(ingest.width),
                "height": int(ingest.height),
                "fps": float(ingest.fps),
                "video_codec": str(ingest.codec or ""),
                "audio_codec": None,
                "has_audio": bool(ingest.audio_present),
                "tool_version": str(ingest.tool_version or "1.0"),
            }
        try:
            return media.probe_video(video_path)
        except Exception as exc:
            raise MeasurementError(f"FastMeasurementEngine probe failed for {video_path}: {exc}") from exc

    @staticmethod
    def _video_id(video_path: str, context: dict[str, Any]) -> str:
        """Derive the schema-compliant video identifier, preferring ingest metadata.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying an ingest result.

        Returns:
            The video identifier string.
        """
        fallback = str(video_path).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in fallback)
        if not cleaned or not cleaned[0].isalnum():
            cleaned = f"video_{cleaned}"
        ingest = context.get("ingest")
        if ingest is not None and hasattr(ingest, "video_id"):
            return str(ingest.video_id)
        return cleaned

    def _metadata_measurement(self, probe: dict[str, Any], video_id: str) -> Measurement:
        """Build the deterministic container metadata measurement.

        Args:
            probe: Probe details for the source video.
            video_id: Identifier of the video the measurement belongs to.

        Returns:
            The deterministic metadata measurement covering the full source duration.
        """
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        return Measurement(
            measurement_id="meas_metadata_001",
            video_id=video_id,
            type="metadata",
            start=0.0,
            end=duration_seconds,
            value={
                "codec": str(probe.get("video_codec") or ""),
                "width": int(probe.get("width") or 0),
                "height": int(probe.get("height") or 0),
                "fps": float(probe.get("fps") or 0.0),
                "audio_codec": probe.get("audio_codec"),
                "has_audio": bool(probe.get("has_audio")),
                "duration_seconds": duration_seconds,
                "tool_version": probe.get("tool_version"),
            },
            confidence=Confidence(score=1.0, rationale="deterministic/exact"),
            provenance=DeterministicProvenance(
                type="deterministic",
                algorithm="ffprobe",
                version=str(probe.get("tool_version") or "1.0"),
                params={"detail": "stream"},
            ),
            exact=True,
        )

    def _measure_audio(self, video_path: str, context: dict[str, Any]) -> tuple[list[Measurement], float]:
        """Run the audio measurer and time it.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts.

        Returns:
            A tuple of audio measurements (possibly empty when audio evidence is unavailable)
            and the elapsed measurement seconds.
        """
        started = time.perf_counter()
        measurements: list[Measurement] = []
        try:
            measurements = list(AudioMeasurer().measure(video_path, context))
        except Exception:  # noqa: BLE001
            measurements = []
        return measurements, time.perf_counter() - started

    def _measure_events(
        self,
        video_path: str,
        context: dict[str, Any],
        motion_measurements: list[Measurement],
    ) -> tuple[list[Measurement], float]:
        """Run the deterministic event measurer with motion support and time it.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.
            motion_measurements: Motion windows used only as supporting evidence.

        Returns:
            A tuple of event measurements (possibly empty when evidence is unavailable)
            and the elapsed measurement seconds.
        """
        started = time.perf_counter()
        event_context: dict[str, Any] = dict(context)
        event_context["motion_measurements"] = list(motion_measurements)
        try:
            measurements = list(EventMeasurer().measure(video_path, event_context))
        except Exception:  # noqa: BLE001
            measurements = []
        return measurements, time.perf_counter() - started

    def _measure_moments(
        self,
        video_path: str,
        context: dict[str, Any],
        motion_measurements: list[Measurement],
    ) -> tuple[list[Measurement], float]:
        """Run generic key-moment/arc detection with motion support and time it.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.
            motion_measurements: Motion windows reused as a generic signal.

        Returns:
            A tuple of moment/arc measurements (possibly empty when evidence is
            unavailable) and the elapsed measurement seconds.
        """
        started = time.perf_counter()
        moment_context: dict[str, Any] = dict(context)
        moment_context["motion_measurements"] = list(motion_measurements)
        try:
            measurements = list(MomentMeasurer().measure(video_path, moment_context))
        except Exception:  # noqa: BLE001
            measurements = []
        return measurements, time.perf_counter() - started

    def _collect_frame_signals(
        self,
        video_path: str,
        context: dict[str, Any],
        merged: dict[str, Any],
        video_id: str,
        width: int,
        height: int,
        fps: float,
        duration_seconds: float,
    ) -> dict[str, Any]:
        """Run the single decode pass that emits frame-derived measurement signals.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.
            merged: Effective measurement parameters after context overrides.
            video_id: Identifier of the video being measured.
            width: Source frame width in pixels.
            height: Source frame height in pixels.
            fps: Source frame rate in frames per second.
            duration_seconds: Source duration in seconds.

        Returns:
            A dictionary of collected events and measurements with elapsed timings.
        """
        frame_diff_threshold = float(merged.get("frame_diff_threshold") or DEFAULT_FRAME_DIFF_THRESHOLD)
        fade_window_seconds = float(merged.get("fade_window_seconds") or DEFAULT_FADE_WINDOW_SECONDS)
        fade_energy_threshold = float(merged.get("fade_energy_threshold") or DEFAULT_FADE_ENERGY_THRESHOLD)
        min_event_gap_seconds = float(merged.get("min_event_gap_seconds") or DEFAULT_MIN_EVENT_GAP_SECONDS)
        motion_window_seconds = float(merged.get("window_seconds") or DEFAULT_WINDOW_SECONDS)
        static_threshold = float(merged.get("static_threshold") or DEFAULT_STATIC_THRESHOLD)
        analysis_width = int(merged.get("analysis_width") or DEFAULT_ANALYSIS_WIDTH)
        motion_fps = float(merged.get("motion_fps") or DEFAULT_MOTION_FPS)
        densify_window_seconds = float(merged.get("densify_window_seconds") or DEFAULT_DENSIFY_WINDOW_SECONDS)
        saliency_threshold = float(merged.get("saliency_threshold") or DEFAULT_SALIENCY_THRESHOLD)
        black_threshold = float(merged.get("black_luma_threshold") or DEFAULT_BLACK_LUMA_THRESHOLD)
        frozen_diff_threshold = float(merged.get("frozen_diff_threshold") or DEFAULT_FROZEN_DIFF_THRESHOLD)
        color_levels = int(merged.get("dominant_color_levels") or DEFAULT_DOMINANT_COLOR_LEVELS)

        frame_duration = 1.0 / fps if fps > 0.0 else 1.0 / DEFAULT_FRAME_DURATION_SECONDS
        frames_per_window = max(2, round(fade_window_seconds * fps)) if fps > 0.0 else 5
        base_interval_seconds = 1.0 / motion_fps if motion_fps > 0.0 else 1.0 / DEFAULT_FRAME_DURATION_SECONDS
        source = FrameSource(video_path, width, height, fps, analysis_width=analysis_width, frame_interval=1)
        events: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        fade_window: list[tuple[float, float, float, float, float]] = []
        motion_window_frames: list[tuple[float, np.ndarray]] = []
        motion_window_start = 0.0
        motion_measurements: list[Measurement] = []
        appearance_measurements: list[Measurement] = []
        saliency_measurements: list[Measurement] = []
        motion_next_sample_time = 0.0
        motion_index = 0
        frame_index = 0
        prev_pair: tuple[float, np.ndarray] | None = None
        prev_gray: np.ndarray | None = None
        prev_luma_mean = 0.0
        next_heavy_sample_time = 0.0
        motion_seconds = 0.0
        appearance_seconds = 0.0
        saliency_seconds = 0.0
        keyframe_seconds = 0.0
        decode_read_seconds = 0.0
        analyze_cheap_seconds = 0.0
        analyze_heavy_seconds = 0.0
        try:
            frames_iter = source.frames()
            current = next(frames_iter, None)
            while current is not None:
                timestamp, frame = current
                phase_started = time.perf_counter()
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 and frame.shape[2] >= 3 else frame
                if gray.size:
                    luma_stats_mean, luma_stats_std = cv2.meanStdDev(gray)
                    luma_mean = float(luma_stats_mean[0, 0])
                    luma_std = float(luma_stats_std[0, 0])
                else:
                    luma_mean = 0.0
                    luma_std = 0.0
                run_heavy = False
                if prev_pair is not None:
                    prev_timestamp, prev_frame = prev_pair
                    difference = _mean_abs_diff(prev_frame, frame)
                    fade_window.append((float(prev_timestamp), float(timestamp), float(difference), float(prev_luma_mean), float(luma_mean)))
                    if len(fade_window) > frames_per_window:
                        fade_window.pop(0)
                    if len(fade_window) == frames_per_window:
                        event = dissolve_event_from_luma_series(fade_window, fade_energy_threshold, frame_diff_threshold)
                        if event is not None:
                            events.append(event)
                    if difference > frame_diff_threshold:
                        candidates.append({"timestamp": float(timestamp), "diff": float(difference)})
                        events.append({"kind": "cut", "start": float(timestamp), "end": float(timestamp)})
                    in_densify = any(abs(float(timestamp) - float(candidate["timestamp"])) <= densify_window_seconds for candidate in candidates)
                    if in_densify or float(timestamp) >= motion_next_sample_time:
                        motion_window_frames.append((float(timestamp), gray))
                        motion_next_sample_time = float(timestamp) + base_interval_seconds
                    run_heavy = in_densify or float(timestamp) >= next_heavy_sample_time
                analyze_cheap_seconds += time.perf_counter() - phase_started

                if run_heavy:
                    phase_started = time.perf_counter()
                    next_heavy_sample_time = float(timestamp) + base_interval_seconds
                    saliency_started = time.perf_counter()
                    saliency_map = _spectral_residual(gray) if luma_std >= 1.0 else np.zeros((0, 0), dtype=np.float32)
                    max_saliency = float(np.max(saliency_map)) if saliency_map.size else 0.0
                    mean_saliency = float(np.mean(saliency_map)) if saliency_map.size else 0.0
                    regions = _standout_regions(saliency_map, saliency_threshold) if max_saliency > 0.0 else []
                    saliency_seconds += time.perf_counter() - saliency_started
                    if regions:
                        saliency_measurements.append(
                            Measurement(
                                measurement_id=f"meas_saliency_{len(saliency_measurements) + 1:03d}",
                                video_id=video_id,
                                type="saliency",
                                start=float(timestamp),
                                end=float(min(float(timestamp) + frame_duration, duration_seconds)),
                                value={
                                    "saliency": max_saliency,
                                    "mean_saliency": mean_saliency,
                                    "standout_regions": regions,
                                },
                                confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                                provenance={
                                    "type": "deterministic",
                                    "algorithm": "opencv_spectral_residual",
                                    "version": SPECTRAL_RESIDUAL_VERSION,
                                    "params": {"method": "spectral_residual", "saliency_threshold": saliency_threshold},
                                },
                                exact=True,
                            )
                        )

                    appearance_started = time.perf_counter()
                    appearance_measurements.append(
                        appearance_measurement_from_sample(
                            video_id=video_id,
                            sample={
                                "start": float(timestamp),
                                "end": float(min(float(timestamp) + frame_duration, duration_seconds)),
                                "brightness_mean": luma_mean,
                                "contrast": luma_std,
                                "saturation_mean": float(np.mean(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[:, :, 1])) / 255.0 if frame.size else 0.0,
                                "sharpness_laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0,
                                "dominant_color": _dominant_color_hex(frame, color_levels),
                                "black_frame": bool(luma_mean < black_threshold),
                                "frozen_frame": bool(prev_gray is not None and frame_is_frozen(prev_gray, gray, difference, frozen_diff_threshold)),
                                "frame_index": frame_index,
                            },
                            measurement_index=len(appearance_measurements) + 1,
                            params={"frame_interval": int(merged.get("frame_interval") or 1), "black_luma_threshold": black_threshold},
                        )
                    )
                    appearance_seconds += time.perf_counter() - appearance_started

                    motion_started = time.perf_counter()
                    if motion_window_frames and float(timestamp) >= motion_window_start + motion_window_seconds - 1e-9:
                        motion_measurements.append(
                            self._motion_measurement(
                                motion_window_start,
                                motion_window_frames,
                                static_threshold,
                                motion_window_seconds,
                                motion_index,
                            )
                        )
                        motion_index += 1
                        motion_window_start = min(motion_window_start + motion_window_seconds, duration_seconds)
                        motion_window_frames = []
                    motion_seconds += time.perf_counter() - motion_started

                    analyze_heavy_seconds += time.perf_counter() - phase_started

                prev_pair = (float(timestamp), frame)
                prev_gray = gray
                prev_luma_mean = float(luma_mean)
                frame_index += 1
                fetch_started = time.perf_counter()
                current = next(frames_iter, None)
                decode_read_seconds += time.perf_counter() - fetch_started
            if motion_window_frames and motion_window_frames[0][0] < duration_seconds:
                motion_measurements.append(
                    self._motion_measurement(motion_window_start, motion_window_frames, static_threshold, motion_window_seconds, motion_index)
                )
        finally:
            source.close()

        shots_measurements = build_shot_measurements(
            events,
            video_id,
            min_event_gap_seconds,
            {
                "frame_diff_threshold": frame_diff_threshold,
                "fade_window_seconds": fade_window_seconds,
                "fade_energy_threshold": fade_energy_threshold,
            },
        )
        boundaries = shot_boundaries_from_events(events, duration_seconds) if events else [(0.0, duration_seconds)]
        salient_timestamps = self._top_salient_timestamps(saliency_measurements, saliency_threshold, DEFAULT_SALIENCY_EVENT_LIMIT)
        keyframe_started = time.perf_counter()
        keyframe_measurements = KeyframeMeasurer(artifacts_dir=str(context.get("artifacts_dir") or "")).measure(
            video_path,
            context,
            boundaries=boundaries,
            salient_timestamps=salient_timestamps,
        )
        keyframe_seconds = time.perf_counter() - keyframe_started

        return {
            "events": events,
            "shots_measurements": shots_measurements,
            "motion_measurements": motion_measurements,
            "appearance_measurements": appearance_measurements,
            "saliency_measurements": saliency_measurements,
            "audio_measurements": [],
            "keyframe_measurements": keyframe_measurements,
            "probe_s": 0.0,
            "decode_read_s": decode_read_seconds,
            "analyze_cheap_s": analyze_cheap_seconds,
            "analyze_heavy_s": analyze_heavy_seconds,
            "cuts_s": 0.0,
            "motion_s": motion_seconds,
            "appearance_s": appearance_seconds,
            "saliency_s": saliency_seconds,
            "keyframe_s": keyframe_seconds,
        }

    def _motion_measurement(
        self,
        window_start: float,
        window_frames: list[tuple[float, np.ndarray]],
        static_threshold: float,
        window_seconds: float,
        window_index: int,
    ) -> Measurement:
        """Compute motion energy and camera movement for one window.

        Args:
            window_start: Window start timestamp in seconds.
            window_frames: Frames within the window as ``(timestamp, gray)`` pairs.
            static_threshold: Mean magnitude below which motion counts as static.
            window_seconds: Window duration in seconds.
            window_index: One-based window index for the stable measurement id.

        Returns:
            The deterministic motion measurement for the window.
        """
        end = min(window_start + window_seconds, float(window_frames[-1][0]) + (1.0 / DEFAULT_FRAME_DURATION_SECONDS))
        magnitudes: list[float] = []
        for index in range(1, len(window_frames)):
            magnitudes.append(_mean_magnitude(_compute_flow(window_frames[index - 1][1], window_frames[index][1])))
        motion_energy = float(sum(magnitudes) / len(magnitudes)) if magnitudes else 0.0
        movement = (
            _classify_camera_movement(window_frames[0][1], window_frames[1][1], motion_energy, static_threshold)
            if len(window_frames) > 1
            else "static"
        )
        return Measurement(
            measurement_id=f"meas_motion_{window_index:03d}",
            video_id="",
            type="motion",
            start=float(window_start),
            end=float(end),
            value={
                "motion_energy": motion_energy,
                "camera_movement": [movement],
                "mean_flow_magnitude": motion_energy,
                "window_seconds": window_seconds,
            },
            confidence=Confidence(score=1.0, rationale="deterministic/exact"),
            provenance=DeterministicProvenance(
                type="deterministic",
                algorithm="opencv_optical_flow",
                version=f"opencv-{cv2.__version__}",
                params={"flow_algorithm": "farneback", "window_seconds": window_seconds},
            ),
            exact=True,
        )

    @staticmethod
    def _top_salient_timestamps(saliency_measurements: list[Measurement], saliency_threshold: float, limit: int) -> list[float]:
        """Pick the top salient event timestamps by saliency peak value.

        Args:
            saliency_measurements: Emitted salient frame measurements.
            saliency_threshold: Relative saliency threshold used for region detection.
            limit: Maximum number of salient events to keyframe.

        Returns:
            A sorted list of salient event timestamps.
        """
        if not saliency_measurements:
            return []
        ranked = sorted(
            saliency_measurements,
            key=lambda measurement: float((measurement.value or {}).get("saliency") or 0.0),
            reverse=True,
        )
        timestamps: list[float] = []
        for measurement in ranked[: max(1, limit)]:
            saliency = float((measurement.value or {}).get("saliency") or 0.0)
            if saliency < saliency_threshold:
                continue
            timestamps.append(float(measurement.start))
        return sorted(timestamps)
