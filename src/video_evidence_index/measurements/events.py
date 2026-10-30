"""Deterministic impact/event detection fusing audio transients and HUD/flash cues.

The event layer is intentionally generic: it does not encode game-specific templates.
Audio transients are detected with librosa onset strength plus a high-frequency energy
gate, while visual candidates come from cheap HUD-region frame differences and
hard-cut-associated luma flashes. Candidates are clustered and scored deterministically;
no language model or probabilistic classifier is involved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import librosa
import numpy as np

from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.cuts import (
    DEFAULT_FRAME_DIFF_THRESHOLD,
    _mean_abs_diff,
)
from video_evidence_index.measurements.frame_source import FrameSource
from video_evidence_index.models.base import (
    Confidence,
    DeterministicProvenance,
    Measurement,
)
from video_evidence_index.utils import media

EVENT_VERSION = "1.0.0"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 256
DEFAULT_N_FFT = 1024
DEFAULT_HIGH_FREQUENCY_HZ = 4000.0
DEFAULT_REFRACTORY_SECONDS = 0.1
DEFAULT_CLUSTER_SECONDS = 0.15
DEFAULT_EVENT_DURATION_SECONDS = 0.05
DEFAULT_AUDIO_MIN_SCORE = 0.45
DEFAULT_VISUAL_ANALYSIS_WIDTH = 320
DEFAULT_HUD_REGION = (0.62, 0.03, 0.99, 0.32)
DEFAULT_CENTRAL_REGION = (0.20, 0.25, 0.80, 0.75)
DEFAULT_HUD_DIFF_THRESHOLD = 5.5
DEFAULT_HUD_REFRACTORY_SECONDS = 0.25
DEFAULT_FLASH_LUMA_DELTA = 25.0
DEFAULT_FLASH_CENTRAL_DIFF = 35.0
DEFAULT_BANNER_CUT_TOLERANCE_SECONDS = 0.25
DEFAULT_MOTION_SUPPORT_THRESHOLD = 0.5
DEFAULT_HUD_ONLY_KILL_FEED_MAX_SCORE = 0.5
DEFAULT_HUD_ONLY_EARLY_SECONDS = 1.0


def _region_bounds(
    region: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert a normalized ``(left, top, right, bottom)`` region to pixel bounds.

    Args:
        region: Normalized region bounds in the ``0..1`` range.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Pixel bounds ``(x0, y0, x1, y1)`` clamped to the frame.
    """
    left, top, right, bottom = region
    x0 = max(0, min(width, round(left * width)))
    y0 = max(0, min(height, round(top * height)))
    x1 = max(x0 + 1, min(width, round(right * width)))
    y1 = max(y0 + 1, min(height, round(bottom * height)))
    return x0, y0, x1, y1


def pick_peak_indices(
    times: np.ndarray,
    scores: np.ndarray,
    refractory_seconds: float,
    min_score: float = 0.0,
) -> list[int]:
    """Pick local maxima with a refractory gap, ranked by score.

    The function is deterministic: candidates must be local maxima at or above
    ``min_score`` and are accepted greedily from highest score to lowest, skipping any
    candidate closer than ``refractory_seconds`` to an already accepted peak.

    Args:
        times: Peak timestamps in seconds, aligned with ``scores``.
        scores: Non-negative candidate scores.
        refractory_seconds: Minimum time gap between accepted peaks in seconds.
        min_score: Minimum score for a candidate to be considered.

    Returns:
        Accepted peak indices sorted by timestamp.
    """
    if times.size == 0 or scores.size == 0:
        return []
    if times.size != scores.size:
        raise ValueError("times and scores must have the same length")
    candidates: list[int] = []
    for index in range(scores.size):
        score = float(scores[index])
        if not np.isfinite(score) or score < min_score:
            continue
        left = float(scores[index - 1]) if index > 0 else -np.inf
        right = float(scores[index + 1]) if index + 1 < scores.size else -np.inf
        if score < left or score < right:
            continue
        if index > 0 and score == left:
            continue
        candidates.append(index)
    candidates.sort(key=lambda item: float(scores[item]), reverse=True)
    accepted: list[int] = []
    for index in candidates:
        timestamp = float(times[index])
        if all(
            abs(timestamp - float(times[other])) >= refractory_seconds
            for other in accepted
        ):
            accepted.append(index)
    return sorted(accepted)


def _audio_candidates(
    samples: np.ndarray,
    sample_rate: float,
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Detect gunshot/impact candidates from audio transients.

    Args:
        samples: Mono audio samples.
        sample_rate: Audio sample rate in Hz.
        params: Effective event parameters.

    Returns:
        Audio candidate dictionaries with ``kind``, ``time``, ``score`` and an evidence id.
    """
    if samples.size == 0 or sample_rate <= 0.0:
        return []
    hop_length = int(params.get("event_hop_length") or DEFAULT_HOP_LENGTH)
    n_fft = int(params.get("event_n_fft") or DEFAULT_N_FFT)
    cutoff_hz = float(params.get("event_high_frequency_hz") or DEFAULT_HIGH_FREQUENCY_HZ)
    refractory = float(params.get("event_refractory_seconds") or DEFAULT_REFRACTORY_SECONDS)
    min_score = float(params.get("event_audio_min_score") or DEFAULT_AUDIO_MIN_SCORE)

    onset_envelope = np.asarray(
        librosa.onset.onset_strength(y=samples, sr=float(sample_rate), hop_length=hop_length),
        dtype=np.float64,
    )
    spectrum = np.abs(librosa.stft(samples, n_fft=n_fft, hop_length=hop_length))
    frequencies = librosa.fft_frequencies(sr=float(sample_rate), n_fft=n_fft)
    high_band = spectrum[frequencies >= cutoff_hz].sum(axis=0)
    total_band = spectrum.sum(axis=0)
    frame_count = min(onset_envelope.size, high_band.size, total_band.size)
    if frame_count == 0:
        return []
    onset_envelope = onset_envelope[:frame_count]
    high_band = np.asarray(high_band[:frame_count], dtype=np.float64)
    total_band = np.asarray(total_band[:frame_count], dtype=np.float64)
    times = np.asarray(
        librosa.frames_to_time(
            np.arange(frame_count),
            sr=float(sample_rate),
            hop_length=hop_length,
            n_fft=n_fft,
        ),
        dtype=np.float64,
    )

    onset_scale = max(float(np.percentile(onset_envelope, 95)), 1e-9)
    high_scale = max(float(np.percentile(high_band, 95)), 1e-9)
    onset_norm = np.clip(onset_envelope / onset_scale, 0.0, 1.0)
    high_norm = np.clip(high_band / high_scale, 0.0, 1.0)
    high_ratio = high_band / (total_band + 1e-9)
    agreement = np.minimum(onset_norm, high_norm)
    scores = np.clip(
        0.65 * onset_norm
        + 0.30 * high_norm
        + 0.05 * np.clip(high_ratio / 0.5, 0.0, 1.0)
        + 0.15 * agreement,
        0.0,
        1.0,
    )

    candidates: list[dict[str, Any]] = []
    for index in pick_peak_indices(times, scores, refractory, min_score):
        timestamp = float(times[index])
        candidates.append(
            {
                "kind": "gunshot_impact",
                "time": timestamp,
                "score": float(scores[index]),
                "source": "audio",
                "evidence_id": f"meas_audio_onset_{round(timestamp * 1000.0):06d}",
                "onset_strength": float(onset_envelope[index]),
                "high_frequency_ratio": float(high_ratio[index]),
            }
        )
    return candidates


def _visual_candidates(
    video_path: str,
    probe: Mapping[str, Any],
    params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Detect HUD/kill-feed and banner/flash candidates from a cheap frame scan.

    Args:
        video_path: Local source video path.
        probe: Probe details for the source video.
        params: Effective event parameters.

    Returns:
        A tuple of visual candidate dictionaries and detected hard-cut timestamps.
    """
    width = int(probe.get("width") or 0)
    height = int(probe.get("height") or 0)
    fps = float(probe.get("fps") or 0.0)
    if width <= 0 or height <= 0 or fps <= 0.0:
        return [], []

    analysis_width = int(params.get("event_analysis_width") or DEFAULT_VISUAL_ANALYSIS_WIDTH)
    frame_diff_threshold = float(params.get("frame_diff_threshold") or DEFAULT_FRAME_DIFF_THRESHOLD)
    hud_threshold = float(params.get("event_hud_diff_threshold") or DEFAULT_HUD_DIFF_THRESHOLD)
    hud_refractory = float(params.get("event_hud_refractory_seconds") or DEFAULT_HUD_REFRACTORY_SECONDS)
    flash_luma_delta = float(params.get("event_flash_luma_delta") or DEFAULT_FLASH_LUMA_DELTA)
    flash_central_diff = float(params.get("event_flash_central_diff") or DEFAULT_FLASH_CENTRAL_DIFF)
    banner_tolerance = float(
        params.get("event_banner_cut_tolerance_seconds") or DEFAULT_BANNER_CUT_TOLERANCE_SECONDS
    )
    hud_region = tuple(params.get("event_hud_region") or DEFAULT_HUD_REGION)
    central_region = tuple(params.get("event_central_region") or DEFAULT_CENTRAL_REGION)

    rows: list[dict[str, float]] = []
    source = FrameSource(video_path, width, height, fps, analysis_width=analysis_width, frame_interval=1)
    previous_gray: np.ndarray | None = None
    previous_luma = 0.0
    try:
        for timestamp, frame in source.frames():
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
            if gray.size == 0:
                continue
            frame_height, frame_width = gray.shape[:2]
            hud_x0, hud_y0, hud_x1, hud_y1 = _region_bounds(hud_region, frame_width, frame_height)
            center_x0, center_y0, center_x1, center_y1 = _region_bounds(
                central_region, frame_width, frame_height
            )
            hud = gray[hud_y0:hud_y1, hud_x0:hud_x1]
            center = gray[center_y0:center_y1, center_x0:center_x1]
            luma_mean = float(np.mean(gray))
            if previous_gray is not None:
                diff = _mean_abs_diff(previous_gray, gray)
                hud_diff = _mean_abs_diff(previous_gray[hud_y0:hud_y1, hud_x0:hud_x1], hud)
                center_diff = _mean_abs_diff(
                    previous_gray[center_y0:center_y1, center_x0:center_x1], center
                )
                rows.append(
                    {
                        "time": float(timestamp),
                        "diff": float(diff),
                        "hud_diff": float(hud_diff),
                        "center_diff": float(center_diff),
                        "luma_delta": float(luma_mean - previous_luma),
                        "center_bright_fraction": float(np.mean(center >= 200.0)),
                    }
                )
            previous_gray = gray
            previous_luma = luma_mean
    finally:
        source.close()

    if not rows:
        return [], []

    times = np.asarray([row["time"] for row in rows], dtype=np.float64)
    hud_diffs = np.asarray([row["hud_diff"] for row in rows], dtype=np.float64)
    cut_times = sorted(
        float(row["time"])
        for row in rows
        if float(row["diff"]) > frame_diff_threshold
    )

    candidates: list[dict[str, Any]] = []
    for index in pick_peak_indices(times, hud_diffs, hud_refractory, hud_threshold):
        timestamp = float(times[index])
        if any(abs(timestamp - cut) <= banner_tolerance for cut in cut_times):
            continue
        score = min(1.0, float(hud_diffs[index]) / max(hud_threshold * 3.0, 1e-9))
        candidates.append(
            {
                "kind": "kill_feed",
                "time": timestamp,
                "score": score,
                "source": "hud",
                "evidence_id": f"meas_hud_killfeed_{round(timestamp * 1000.0):06d}",
            }
        )

    for row in rows:
        timestamp = float(row["time"])
        near_cut = any(abs(timestamp - cut) <= banner_tolerance for cut in cut_times)
        if not near_cut:
            continue
        luma_delta = float(row["luma_delta"])
        center_diff = float(row["center_diff"])
        if luma_delta < flash_luma_delta and center_diff < flash_central_diff:
            continue
        score = min(
            1.0,
            (
                max(0.0, luma_delta) / max(flash_luma_delta, 1e-9)
                + center_diff / max(flash_central_diff, 1e-9)
                + float(row["diff"]) / max(frame_diff_threshold * 2.0, 1e-9)
            )
            / 3.0,
        )
        candidates.append(
            {
                "kind": "ace_banner",
                "time": timestamp,
                "score": score,
                "source": "hud",
                "evidence_id": f"meas_hud_banner_{round(timestamp * 1000.0):06d}",
            }
        )

    return candidates, cut_times


def _motion_windows(context: Mapping[str, Any]) -> list[dict[str, float]]:
    """Normalize motion measurements or dictionaries from the pipeline context.

    Args:
        context: Pipeline context that may carry ``motion_measurements``.

    Returns:
        Motion window dictionaries with ``start``, ``end`` and ``motion_energy``.
    """
    raw = context.get("motion_measurements")
    windows: list[dict[str, float]] = []
    if not isinstance(raw, Sequence):
        return windows
    for item in raw:
        if isinstance(item, Measurement):
            value = item.value or {}
            windows.append(
                {
                    "start": float(item.start),
                    "end": float(item.end),
                    "motion_energy": float(value.get("motion_energy") or 0.0),
                }
            )
        elif isinstance(item, Mapping):
            start = item.get("start")
            end = item.get("end")
            value_mapping = item.get("value")
            energy = (
                value_mapping.get("motion_energy")
                if isinstance(value_mapping, Mapping)
                else item.get("motion_energy")
            )
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                windows.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "motion_energy": float(energy or 0.0),
                    }
                )
    return windows


def fuse_event_candidates(
    audio_candidates: Sequence[Mapping[str, Any]],
    visual_candidates: Sequence[Mapping[str, Any]],
    motion_windows: Sequence[Mapping[str, Any]] | None = None,
    cluster_seconds: float = DEFAULT_CLUSTER_SECONDS,
    motion_support_threshold: float = DEFAULT_MOTION_SUPPORT_THRESHOLD,
    hud_only_kill_feed_max_score: float = DEFAULT_HUD_ONLY_KILL_FEED_MAX_SCORE,
    hud_only_early_seconds: float = DEFAULT_HUD_ONLY_EARLY_SECONDS,
) -> list[dict[str, Any]]:
    """Cluster and fuse audio/visual event candidates into scored events.

    Candidates are clustered by proximity to the first candidate in the cluster. Audio
    and HUD evidence increase the fused score, motion only acts as support, and banner
    candidates take precedence over kill-feed/impact kinds inside a cluster.

    Args:
        audio_candidates: Audio candidate dictionaries.
        visual_candidates: Visual candidate dictionaries.
        motion_windows: Optional motion windows used only as supporting evidence.
        cluster_seconds: Maximum distance from the cluster anchor in seconds.
        motion_support_threshold: Minimum motion energy that counts as support.
        hud_only_kill_feed_max_score: Score cap for HUD-only kill feeds. Audio+HUD
            fusion is required for high-confidence kill feeds.
        hud_only_early_seconds: HUD-only kill feeds before this timestamp are dropped
            because early HUD changes are usually scoreboard/UI noise.

    Returns:
        Fused event dictionaries sorted by time, each with ``kind``, ``time``,
        ``score``, ``sources`` and ``evidence_ids``.
    """
    combined = [dict(candidate) for candidate in (*audio_candidates, *visual_candidates)]
    combined.sort(key=lambda candidate: float(candidate.get("time") or 0.0))
    windows = list(motion_windows or [])

    clusters: list[dict[str, Any]] = []
    for candidate in combined:
        timestamp = float(candidate.get("time") or 0.0)
        if clusters and timestamp - float(clusters[-1]["anchor"]) <= cluster_seconds:
            clusters[-1]["candidates"].append(candidate)
        else:
            clusters.append({"anchor": timestamp, "candidates": [candidate]})

    events: list[dict[str, Any]] = []
    for cluster in clusters:
        candidates: list[dict[str, Any]] = cluster["candidates"]
        sources = {
            "audio": any(candidate.get("source") == "audio" for candidate in candidates),
            "hud": any(candidate.get("source") == "hud" for candidate in candidates),
            "motion": False,
        }
        kinds = {str(candidate.get("kind") or "") for candidate in candidates}
        if "ace_banner" in kinds:
            kind = "ace_banner"
        elif "kill_feed" in kinds and "gunshot_impact" in kinds:
            kind = "gunshot_impact"
        elif "kill_feed" in kinds:
            kind = "kill_feed"
        elif "gunshot_impact" in kinds:
            kind = "gunshot_impact"
        else:
            kind = "generic_impact"

        banner_times = [
            float(candidate["time"])
            for candidate in candidates
            if candidate.get("kind") == "ace_banner"
        ]
        if banner_times:
            timestamp = min(banner_times)
        else:
            weights = [max(float(candidate.get("score") or 0.0), 1e-6) for candidate in candidates]
            timestamp = sum(
                float(candidate.get("time") or 0.0) * weight
                for candidate, weight in zip(candidates, weights)
            ) / sum(weights)

        score = max(float(candidate.get("score") or 0.0) for candidate in candidates)
        modality_count = int(sources["audio"]) + int(sources["hud"])
        if modality_count > 1:
            score = min(1.0, score + 0.12 * (modality_count - 1))

        overlapping = [
            window
            for window in windows
            if float(window.get("start") or 0.0) <= timestamp <= float(window.get("end") or 0.0)
        ]
        if overlapping and max(float(window.get("motion_energy") or 0.0) for window in overlapping) >= motion_support_threshold:
            sources["motion"] = True
            score = min(1.0, score + 0.08)

        evidence_ids: list[str] = []
        for candidate in candidates:
            evidence_id = str(candidate.get("evidence_id") or "")
            if evidence_id and evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)
        if sources["motion"]:
            evidence_ids.append(f"meas_motion_window_{round(timestamp * 1000.0):06d}")

        if kind == "kill_feed" and not sources["audio"]:
            if timestamp < float(hud_only_early_seconds) - 1e-9:
                continue
            score = min(score, float(hud_only_kill_feed_max_score))

        events.append(
            {
                "kind": kind,
                "time": round(float(timestamp), 6),
                "score": round(float(score), 6),
                "sources": sources,
                "evidence_ids": evidence_ids,
            }
        )
    return sorted(events, key=lambda event: float(event["time"]))


class EventMeasurer:
    """Deterministic impact/kill event measurer.

    The measurer extracts audio transients, scans cheap HUD/flash frame cues, fuses the
    candidates, and emits ``event`` measurements with exact timestamps and confidence
    1.0. It never fabricates events: when audio or frames are unavailable the
    corresponding candidate source is simply absent.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the event measurer.

        Args:
            params: Optional overrides for event thresholds and analysis cadence.
        """
        self.params = dict(params or {})

    def measure(
        self, video_path: str, context: dict[str, Any] | None = None
    ) -> list[Measurement]:
        """Return deterministic event measurements for ``video_path``.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts, measurement
                parameters and motion measurements.

        Returns:
            Event measurements with exact timestamps and confidence 1.0.
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        merged: dict[str, Any] = dict(self.params)
        merged.update(ctx.get("measurement_params") or {})
        probe = self._probe(video_path, ctx)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        cluster_seconds = float(merged.get("event_cluster_seconds") or DEFAULT_CLUSTER_SECONDS)
        event_duration = float(
            merged.get("event_duration_seconds") or DEFAULT_EVENT_DURATION_SECONDS
        )

        audio_candidates: list[dict[str, Any]] = []
        try:
            audio_path = AudioMeasurer()._resolve_audio_path(video_path, ctx)
            samples, sample_rate = librosa.load(audio_path, sr=DEFAULT_SAMPLE_RATE, mono=True)
            audio_candidates = _audio_candidates(
                np.asarray(samples, dtype=np.float32),
                float(sample_rate),
                merged,
            )
        except Exception:  # noqa: BLE001
            audio_candidates = []

        try:
            visual_candidates, _cut_times = _visual_candidates(video_path, probe, merged)
        except Exception:  # noqa: BLE001
            visual_candidates = []

        events = fuse_event_candidates(
            audio_candidates,
            visual_candidates,
            _motion_windows(ctx),
            cluster_seconds=cluster_seconds,
            motion_support_threshold=float(
                merged.get("event_motion_support_threshold") or DEFAULT_MOTION_SUPPORT_THRESHOLD
            ),
            hud_only_kill_feed_max_score=float(
                merged.get("event_hud_only_kill_feed_max_score")
                or DEFAULT_HUD_ONLY_KILL_FEED_MAX_SCORE
            ),
            hud_only_early_seconds=float(
                merged.get("event_hud_only_early_seconds") or DEFAULT_HUD_ONLY_EARLY_SECONDS
            ),
        )

        measurements: list[Measurement] = []
        for index, event in enumerate(events, start=1):
            start = float(event["time"])
            end = min(start + event_duration, duration_seconds) if duration_seconds > 0.0 else start + event_duration
            end = max(start, end)
            measurements.append(
                Measurement(
                    measurement_id=f"meas_event_{index:03d}",
                    video_id="",
                    type="event",
                    start=start,
                    end=end,
                    value={
                        "kind": str(event["kind"]),
                        "score": float(event["score"]),
                        "confidence": 1.0,
                        "evidence_ids": list(event["evidence_ids"]),
                        "sources": dict(event["sources"]),
                    },
                    confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                    provenance=DeterministicProvenance(
                        type="deterministic",
                        algorithm="librosa_opencv_event_fusion",
                        version=EVENT_VERSION,
                        params={
                            "high_frequency_hz": float(
                                merged.get("event_high_frequency_hz") or DEFAULT_HIGH_FREQUENCY_HZ
                            ),
                            "refractory_seconds": float(
                                merged.get("event_refractory_seconds") or DEFAULT_REFRACTORY_SECONDS
                            ),
                            "cluster_seconds": cluster_seconds,
                        },
                    ),
                    exact=True,
                )
            )
        return measurements

    @staticmethod
    def _probe(video_path: str, context: Mapping[str, Any]) -> dict[str, Any]:
        """Probe the source video, preferring an ingest result when available.

        Args:
            video_path: Local source video path.
            context: Pipeline context that may carry an ingest result.

        Returns:
            Probe details with duration, dimensions and fps fields.
        """
        ingest = context.get("ingest")
        if ingest is not None and hasattr(ingest, "duration_seconds"):
            return {
                "duration_seconds": float(ingest.duration_seconds),
                "width": int(ingest.width),
                "height": int(ingest.height),
                "fps": float(ingest.fps),
            }
        return media.probe_video(video_path)



__all__ = [
    "DEFAULT_CLUSTER_SECONDS",
    "DEFAULT_EVENT_DURATION_SECONDS",
    "DEFAULT_HUD_DIFF_THRESHOLD",
    "DEFAULT_HUD_ONLY_EARLY_SECONDS",
    "DEFAULT_HUD_ONLY_KILL_FEED_MAX_SCORE",
    "DEFAULT_HUD_REGION",
    "DEFAULT_REFRACTORY_SECONDS",
    "EVENT_VERSION",
    "EventMeasurer",
    "fuse_event_candidates",
    "pick_peak_indices",
]
