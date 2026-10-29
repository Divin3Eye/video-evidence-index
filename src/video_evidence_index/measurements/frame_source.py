"""Fast timestamped frame source delivering frames via a single ffmpeg decode pass."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from video_evidence_index.errors import IngestError
from video_evidence_index.utils import media


DEFAULT_ANALYSIS_WIDTH = 480


def _scale_filter(width: int, height: int, analysis_width: int) -> str | None:
    """Build an ffmpeg ``scale`` filter for the analysis resolution.

    Args:
        width: Source frame width in pixels.
        height: Source frame height in pixels.
        analysis_width: Target analysis frame width in pixels; ``None`` keeps full size.

    Returns:
        The ffmpeg filter string, or ``None`` when no scaling is required.
    """
    target_width = int(analysis_width) if analysis_width else int(width)
    if target_width <= 0:
        return None
    if target_width >= int(width):
        return None
    target_height = max(2, int(round(int(height) * target_width / int(width))))
    return f"scale={target_width}:{target_height}"


class FrameSource:
    """Single-decode-pass frame source yielding timestamped frames."""

    def __init__(
        self,
        video_path: str | Path,
        width: int,
        height: int,
        fps: float,
        analysis_width: int | None = None,
        frame_interval: int = 1,
    ) -> None:
        """Configure and open the frame source.

        Args:
            video_path: Path to the source video to decode.
            width: Source frame width in pixels.
            height: Source frame height in pixels.
            fps: Source frame rate used for frame timestamp computation.
            analysis_width: Optional analysis frame width in pixels; ``None`` keeps full size.
            frame_interval: Yield only every ``frame_interval``-th decoded frame.

        Raises:
            IngestError: If the ffmpeg process cannot be started.
        """
        self.video_path = str(video_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.analysis_width = int(analysis_width) if analysis_width else int(width)
        self.frame_interval = max(1, int(frame_interval))
        self._filter = _scale_filter(int(width), int(height), int(self.analysis_width))
        self._process = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                self.video_path,
            ]
            + (["-vf", self._filter] if self._filter else [])
            + ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self._process.stdout is None:
            raise IngestError(f"ffmpeg frame source pipe missing for {self.video_path}")

    @property
    def analysis_dimensions(self) -> tuple[int, int]:
        """Return the ``(width, height)`` of frames delivered by this source."""
        if self._filter:
            height = max(2, int(round(self.height * self.analysis_width / max(1, self.width))))
            return int(self.analysis_width), height
        return self.width, self.height

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        """Iterate decoded frames as ``(timestamp_seconds, frame)`` pairs.

        Yields:
            Tuples of ``(timestamp_seconds, frame)`` where ``frame`` is an RGB array of
            the analysis dimensions with uint8 values.

        Raises:
            IngestError: If ffmpeg fails to decode the video frames.
        """
        process = self._process
        if process is None or process.stdout is None:
            raise IngestError(f"ffmpeg frame source is not open for {self.video_path}")
        width, height = self.analysis_dimensions
        frame_size = int(width) * int(height) * 3
        index = 0
        try:
            while True:
                data = media._read_exact(process.stdout, frame_size)
                if not data:
                    break
                frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()
                if index % self.frame_interval == 0:
                    timestamp = index / self.fps if self.fps > 0.0 else index * (1.0 / media.DEFAULT_VIDEO_FPS)
                    yield (float(timestamp), frame)
                index += 1
        finally:
            try:
                process.stdout.close()
            except Exception:
                pass
            process.terminate()
            process.wait(timeout=10)

    def close(self) -> None:
        """Close the ffmpeg frame source pipe and reap the decoder process."""
        if self._process is None:
            return
        try:
            self._process.stdout.close()
        except Exception:
            pass
        try:
            self._process.terminate()
            self._process.wait(timeout=10)
        except Exception:
            pass
        self._process = None

    def __enter__(self) -> FrameSource:
        """Enter the frame source context."""
        return self

    def __exit__(self, *_exc_info: object) -> None:
        """Close the frame source pipe on context exit."""
        self.close()


def iter_frames(
    video_path: str | Path,
    width: int,
    height: int,
    fps: float,
    analysis_width: int | None = None,
    frame_interval: int = 1,
) -> Iterator[tuple[float, np.ndarray]]:
    """Iterate decoded frames via a single ffmpeg rawvideo pipe.

    Args:
        video_path: Path to the source video to decode.
        width: Source frame width in pixels.
        height: Source frame height in pixels.
        fps: Source frame rate used to compute frame timestamps in seconds.
        analysis_width: Optional analysis frame width in pixels; ``None`` keeps full size.
        frame_interval: Yield only every ``frame_interval``-th frame.

    Yields:
        Tuples of ``(timestamp_seconds, frame)`` where ``frame`` is an RGB array of the
        analysis dimensions with uint8 values.

    Raises:
        IngestError: If ffmpeg fails to decode the video frames.
    """
    with FrameSource(video_path, width, height, fps, analysis_width=analysis_width, frame_interval=frame_interval) as source:
        yield from source.frames()


__all__ = [
    "DEFAULT_ANALYSIS_WIDTH",
    "FrameSource",
    "iter_frames",
]
