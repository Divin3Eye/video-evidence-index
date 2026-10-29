"""FFmpeg/ffprobe helpers for media probing, hashing and extraction."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from video_evidence_index.errors import IngestError

DEFAULT_VIDEO_FPS = 25.0


def _run_command(command: list[str], binary: bool = False) -> subprocess.CompletedProcess[Any]:
    """Run an ffmpeg/ffprobe command and capture its output.

    Args:
        command: The subprocess command to execute.
        binary: When true, capture binary output instead of text.

    Returns:
        The completed process; the caller checks the return code.

    Raises:
        IngestError: If the command could not be started.
    """
    if binary:
        return subprocess.run(command, capture_output=True, check=False)
    return subprocess.run(command, capture_output=True, check=False, text=True)


def _ffmpeg_version() -> str:
    """Return the installed ffmpeg version string.

    Returns:
        The ffmpeg version identifier (e.g. ``7.1.5``).

    Raises:
        IngestError: If the version could not be determined.
    """
    completed = _run_command(["ffmpeg", "-version"])
    if completed.returncode != 0:
        raise IngestError(f"ffmpeg -version failed: {completed.stderr.strip()}")
    first_line = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
    tokens = first_line.split()
    version = next((token for token in tokens if token[0].isdigit()), "unknown")
    return version


def _parse_fps(value: Any) -> float:
    """Parse an ffmpeg frame-rate string such as ``24/1`` into a float.

    Args:
        value: The raw frame-rate string.

    Returns:
        The frame rate in frames per second; ``0.0`` when unavailable.
    """
    text = str(value or "")
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        try:
            denominator_value = float(denominator)
            if denominator_value > 0:
                return float(numerator) / denominator_value
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def probe_video(path: str | Path) -> dict[str, Any]:
    """Probe duration, dimensions, fps, codec and audio presence via ffprobe.

    Args:
        path: Path to the video file.

    Returns:
        Probe details with keys ``duration_seconds``, ``width``, ``height``, ``fps``,
        ``video_codec``, ``audio_codec``, ``has_audio`` and ``tool_version``.

    Raises:
        IngestError: If ffprobe fails or returns unusable output.
    """
    completed = _run_command(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    )
    if completed.returncode != 0:
        raise IngestError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise IngestError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc

    streams = payload.get("streams") or []
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    duration_seconds = float((payload.get("format") or {}).get("duration") or 0.0)
    return {
        "duration_seconds": duration_seconds,
        "width": int(video_stream.get("width") or 0) if video_stream else 0,
        "height": int(video_stream.get("height") or 0) if video_stream else 0,
        "fps": _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")) if video_stream else 0.0,
        "video_codec": str(video_stream.get("codec_name") or "") if video_stream else "",
        "audio_codec": str(audio_stream.get("codec_name") or "") if audio_stream else None,
        "has_audio": audio_stream is not None,
        "tool_version": _ffmpeg_version(),
    }


def sha256_of(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file.

    Args:
        path: File path to hash.

    Returns:
        The lowercase hex SHA-256 digest of the file contents.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_audio_wav(video_path: str, output_path: str, sample_rate: int = 16000) -> None:
    """Extract a mono 16 kHz PCM WAV audio track from a video.

    Args:
        video_path: Source video path.
        output_path: Destination WAV path.
        sample_rate: Target audio sample rate.

    Raises:
        IngestError: If ffmpeg fails to extract the audio track.
    """
    completed = _run_command(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(output_path),
        ]
    )
    if completed.returncode != 0:
        raise IngestError(f"ffmpeg audio extraction failed for {video_path}: {completed.stderr.strip()}")


def extract_keyframe(video_path: str, timestamp_seconds: float) -> bytes:
    """Extract a single keyframe image at ``timestamp_seconds`` via ffmpeg.

    Args:
        video_path: Source video path.
        timestamp_seconds: Timestamp of the keyframe to extract.

    Returns:
        The encoded keyframe image bytes.

    Raises:
        IngestError: If ffmpeg fails to extract the keyframe.
    """
    completed = _run_command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp_seconds:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2",
            "pipe:1",
        ],
        binary=True,
    )
    if completed.returncode != 0:
        raise IngestError(
            f"ffmpeg keyframe extraction failed at {timestamp_seconds}s for {video_path}: {completed.stderr.strip()}"
        )
    return bytes(completed.stdout)


def _read_exact(stream: Any, size: int) -> bytes:
    """Read exactly ``size`` bytes from a binary stream.

    Args:
        stream: Binary stream providing ``read``.
        size: Number of bytes to read.

    Returns:
        The bytes read; short of the requested size at end of stream.
    """
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(min(remaining, 65536))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def iter_video_frames(
    video_path: str | Path,
    width: int,
    height: int,
    fps: float,
    frame_interval: int = 1,
) -> Iterator[tuple[float, np.ndarray]]:
    """Iterate decoded video frames as RGB numpy arrays via an ffmpeg rawvideo pipe.

    Args:
        video_path: Path to the source video to decode.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frame rate used to compute frame timestamps in seconds.
        frame_interval: Yield only every ``frame_interval``-th frame.

    Yields:
        Tuples of ``(timestamp_seconds, frame)`` where ``frame`` is an
        ``(height, width, 3)`` uint8 RGB array.

    Raises:
        IngestError: If ffmpeg fails to decode the video frames.
    """
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_size = int(width) * int(height) * 3
    index = 0
    try:
        while True:
            data = _read_exact(process.stdout, frame_size)
            if not data:
                break
            frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()
            if index % max(1, int(frame_interval)) == 0:
                yield (index / fps if fps > 0.0 else index * (1.0 / DEFAULT_VIDEO_FPS), frame)
            index += 1
    finally:
        try:
            process.stdout.close()
        except Exception:
            pass
        process.terminate()
        process.wait(timeout=10)


def ffmpeg_filter_available(name: str) -> bool:
    """Check whether a named ffmpeg audio filter is available.

    Args:
        name: Filter name to probe (e.g. ``ebur128``, ``loudnorm``).

    Returns:
        True when the filter is present in the installed ffmpeg build.
    """
    completed = _run_command(["ffmpeg", "-hide_banner", "-filters"])
    return completed.returncode == 0 and name in (completed.stdout or "")
