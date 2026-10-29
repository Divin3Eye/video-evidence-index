"""Deterministic audio measurement (non-ML heuristics)."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from video_evidence_index.models.base import Confidence, DeterministicProvenance, Measurement
from video_evidence_index.utils import media


DEFAULT_WINDOW_SECONDS = 1.0
DEFAULT_SILENCE_RMS_THRESHOLD = 0.005
AUDIO_VERSION = "1.0.0"
EBUR128_LUFS_PATTERN = re.compile(r"\bI:\s*(-?[\d.]+)\s*LUFS")


def _ebur128_loudness_lufs(audio_path: str) -> float | None:
    """Measure integrated EBU R128 loudness via the ffmpeg ``ebur128`` filter.

    Args:
        audio_path: Path to the audio file to measure.

    Returns:
        The integrated loudness in LUFS, or ``None`` when the filter is unavailable or
        the measurement fails; the RMS fallback is then used.
    """
    if not media.ffmpeg_filter_available("ebur128"):
        return None
    completed = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(audio_path), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        return None
    values: list[float] = []
    for line in (completed.stderr or "").splitlines():
        match = EBUR128_LUFS_PATTERN.search(line)
        if match is None:
            continue
        try:
            values.append(float(match.group(1)))
        except ValueError:
            continue
    if not values:
        return None
    return float(values[-1])


def _silence_segments(
    rms_values: np.ndarray,
    times: np.ndarray,
    frame_duration: float,
    silence_threshold: float,
) -> list[dict[str, Any]]:
    """Derive silence segments from per-frame RMS values.

    Args:
        rms_values: Per-frame RMS values.
        times: Per-frame start timestamps in seconds.
        frame_duration: Duration of a single analysis frame in seconds.
        silence_threshold: RMS below which a frame counts as silent.

    Returns:
        A list of silence segment dictionaries with ``start``, ``end`` and
        ``duration_seconds``.
    """
    segments: list[dict[str, Any]] = []
    start: float | None = None
    for index, value in enumerate(rms_values):
        silent = float(value) < silence_threshold
        if silent and start is None:
            start = float(times[index])
        elif not silent and start is not None:
            end = float(times[index])
            segments.append(
                {
                    "start": float(start),
                    "end": end,
                    "duration_seconds": float(end - start),
                }
            )
            start = None
    if start is not None and rms_values.size > 0:
        end = float(times[-1]) + frame_duration
        segments.append(
            {
                "start": float(start),
                "end": end,
                "duration_seconds": float(end - start),
            }
        )
    return segments


def _speech_music_ratio(y: np.ndarray, sr: float) -> float:
    """Compute a deterministic low-band vs high-band energy ratio (speech/music heuristic).

    Args:
        y: Mono audio samples as float32.
        sr: Sample rate in Hz.

    Returns:
        The ratio of low-band (roughly speech) energy to total energy; higher values
        indicate more speech-like content. Purely a spectral energy heuristic.
    """
    if y.size == 0:
        return 0.0
    spectrum = np.abs(np.fft.rfft(y))
    frequencies = np.fft.rfftfreq(y.size, d=1.0 / sr)
    low_energy = float(np.sum(spectrum[(frequencies >= 0.0) & (frequencies < 4000.0)] ** 2))
    high_energy = float(np.sum(spectrum[(frequencies >= 4000.0) & (frequencies < float(sr) / 2.0)] ** 2))
    total = low_energy + high_energy
    if total <= 0.0:
        return 0.0
    return low_energy / total


class AudioMeasurer:
    """Deterministic audio measurer using RMS/EBU loudness, silence, onsets and beats.

    All computations are deterministic signal statistics; no ML models are used.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the audio measurer.

        Args:
            params: Optional overrides for ``window_seconds`` and ``silence_rms_threshold``.
        """
        self.params = dict(params or {})

    def measure(self, video_path: str, context: dict[str, Any] | None = None) -> list[Measurement]:
        """Return deterministic audio measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying artifacts and configuration.

        Returns:
            A list of ``audio`` measurements: one full-clip measurement plus one
            measurement per loudness window.

        Raises:
            Exception: Re-raises audio loading failures so the runner can abstain.
        """
        merged: dict[str, Any] = dict(self.params)
        if context is not None:
            merged.update(context.get("measurement_params") or {})
        window_seconds = float(merged.get("window_seconds", DEFAULT_WINDOW_SECONDS))
        silence_threshold = float(merged.get("silence_rms_threshold", DEFAULT_SILENCE_RMS_THRESHOLD))

        probe = media.probe_video(video_path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        audio_path = self._resolve_audio_path(video_path, context)
        y, sr = librosa.load(audio_path, sr=22050)
        y = np.asarray(y, dtype=np.float32)
        frame_length = 1024
        hop_length = 512
        rms = np.asarray(librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0], dtype=np.float64)
        times = np.asarray(librosa.frames_to_time(np.arange(rms.shape[0]), sr=float(sr), hop_length=hop_length, n_fft=frame_length))
        frame_duration = float(frame_length) / float(sr)
        segments = _silence_segments(rms, times, frame_duration, silence_threshold)

        overall_rms = float(np.mean(rms)) if rms.size else 0.0
        ebur128_lufs = _ebur128_loudness_lufs(audio_path)
        onset_envelope = librosa.onset.onset_detect(y=y, sr=float(sr), hop_length=512, backtrack=False)
        onset_times = np.asarray(onset_envelope, dtype=np.float64) / float(sr) if onset_envelope is not None else np.asarray([], dtype=np.float64)
        tempo_value = librosa.beat.beat_track(y=y, sr=float(sr))[0] if y.size > 0 else 0.0
        tempo_bpm = float(np.asarray(tempo_value).reshape(-1)[0]) if np.asarray(tempo_value).size else 0.0
        speech_music = _speech_music_ratio(y, float(sr))

        measurements: list[Measurement] = []
        if duration_seconds > 0.0:
            measurements.append(
                Measurement(
                    measurement_id="meas_audio_001",
                    video_id="",
                    type="audio",
                    start=0.0,
                    end=float(duration_seconds),
                    value={
                        "loudness_rms": overall_rms,
                        "ebur128_loudness_lufs": ebur128_lufs,
                        "silence_segments": segments,
                        "silence_segment_count": len(segments),
                        "silence_ratio": float(sum(segment["duration_seconds"] for segment in segments) / duration_seconds) if duration_seconds > 0.0 else 0.0,
                        "onset_count": int(np.sum((onset_times >= 0.0) & (onset_times < float(duration_seconds)))),
                        "tempo_bpm": tempo_bpm,
                        "speech_music_ratio": speech_music,
                    },
                    confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                    provenance=DeterministicProvenance(
                        type="deterministic",
                        algorithm="librosa",
                        version="1.0.0",
                        params={"task": "onset", "window_seconds": window_seconds},
                    ),
                    exact=True,
                )
            )

        window_start = 0.0
        while window_start < duration_seconds - 1e-9:
            window_end = min(window_start + window_seconds, duration_seconds)
            frame_indices = [
                index
                for index, time_value in enumerate(times)
                if window_start - 1e-9 <= float(time_value) < window_end
            ]
            window_rms = float(np.mean(rms[frame_indices])) if frame_indices else float(overall_rms)
            silent_seconds = float(
                np.sum(rms[frame_indices] < silence_threshold)
                * frame_duration
            ) if frame_indices else 0.0
            window_onsets = int(np.sum((onset_times >= window_start - 1e-9) & (onset_times < window_end - 1e-9)))
            measurements.append(
                Measurement(
                    measurement_id=f"meas_audio_{len(measurements) + 1:03d}",
                    video_id="",
                    type="audio",
                    start=float(window_start),
                    end=float(window_end),
                    value={
                        "loudness_rms": window_rms,
                        "ebur128_loudness_lufs": ebur128_lufs,
                        "silence": bool(window_rms < silence_threshold),
                        "silence_seconds": silent_seconds,
                        "onset_count": window_onsets,
                        "tempo_bpm": tempo_bpm,
                    },
                    confidence=Confidence(score=1.0, rationale="deterministic/exact"),
                    provenance=DeterministicProvenance(
                        type="deterministic",
                        algorithm="librosa",
                        version="1.0.0",
                        params={"task": "onset", "window_seconds": window_seconds},
                    ),
                    exact=True,
                )
            )
            window_start = window_end
        return measurements

    def _resolve_audio_path(self, video_path: str, context: dict[str, Any] | None) -> str:
        """Resolve the audio analysis path (extracted WAV or context artifact).

        Args:
            video_path: Source video path.
            context: Optional pipeline context.

        Returns:
            Path to the audio file used for signal measurements.

        Raises:
            Exception: Re-raises extraction failures so the runner can abstain.
        """
        artifacts_dir = str((context or {}).get("artifacts_dir") or "")
        candidate = Path(artifacts_dir) / f"{Path(video_path).stem}_audio.wav" if artifacts_dir else None
        if candidate is not None and candidate.is_file():
            return str(candidate)
        audio_context = (context or {}).get("audio_path")
        if audio_context and Path(str(audio_context)).is_file():
            return str(audio_context)
        output_path = str(Path(tempfile.mkdtemp(prefix="vei_audio_")) / f"{Path(video_path).stem}_audio.wav")
        media.extract_audio_wav(video_path, output_path)
        return output_path
