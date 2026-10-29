"""Fast timestamped frame source delivering frames via a single ffmpeg decode pass."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from video_evidence_index.errors import IngestError
from video_evidence_index.utils import media


DEFAULT_ANALYSIS_WIDTH = 480
