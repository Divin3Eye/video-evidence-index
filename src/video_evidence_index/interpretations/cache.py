"""Disk cache for grounded AI interpretations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_INTERPRETATION_CACHE_DIR = ".cache/interpretations"


class InterpretationCache:
    """Content-addressed disk cache for AI interpretation payloads.

    Keys combine the source video hash, frame content hash, prompt version and model so
    identical grounded requests reuse prior interpretations without re-calling the model.
    """

    def __init__(self, cache_dir: str | Path = DEFAULT_INTERPRETATION_CACHE_DIR) -> None:
        """Configure the cache root directory.

        Args:
            cache_dir: Directory used to persist interpretation cache entries.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def lookup(self, key: str) -> dict[str, Any] | None:
        """Return a cached interpretation content by key, if present.

        Args:
            key: Cache key produced by :meth:`key`.

        Returns:
            The cached content dictionary, or ``None`` on miss or decode failure.
        """
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    def store(self, key: str, value: dict[str, Any]) -> None:
        """Persist ``value`` under ``key`` as JSON.

        Args:
            key: Cache key produced by :meth:`key`.
            value: The content payload to persist.
        """
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def key(video_sha256: str, frame_hash: str, prompt_version: str, model: str) -> str:
        """Build the content-addressed cache key for one grounded interpretation.

        Args:
            video_sha256: Lowercase hex SHA-256 of the source video.
            frame_hash: Lowercase hex SHA-256 of the frame bytes.
            prompt_version: Version tag of the interpretation prompt.
            model: Model identifier used for the interpretation.

        Returns:
            The cache key digest.
        """
        payload = f"{video_sha256}|{frame_hash}|{prompt_version}|{model}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_INTERPRETATION_CACHE_DIR",
    "InterpretationCache",
]
