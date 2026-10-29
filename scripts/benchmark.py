"""Benchmark the video evidence pipeline with per-stage and measurement timings.

Runs the full pipeline stage sequence over a source video, prints per-stage timings
(ingest/measure/features/fusion/validate/store) plus deterministic measurement sub-timings,
checks expected hard cuts via ``--expect-cuts``, and writes a JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from video_evidence_index.measurements.cuts import events_from_measurements  # noqa: E402
from video_evidence_index.measurements.engine import FastMeasurementEngine  # noqa: E402
from video_evidence_index.pipeline.context import MeasurementResult  # noqa: E402
from video_evidence_index.pipeline.stages.base import Stage  # noqa: E402
from video_evidence_index.pipeline.stages.features import FeatureExtractionStage  # noqa: E402
from video_evidence_index.pipeline.stages.fusion import FusionStage  # noqa: E402
from video_evidence_index.pipeline.stages.ingest import IngestStage  # noqa: E402
from video_evidence_index.pipeline.stages.measure import MeasurementStage  # noqa: E402
from video_evidence_index.pipeline.stages.store import StoreStage  # noqa: E402
from video_evidence_index.pipeline.stages.validate import ValidationStage  # noqa: E402


CUT_TOLERANCE_SECONDS = 0.15


def _stage_registry() -> list[tuple[str, Stage]]:
    """Return the ordered pipeline stage registry used by the benchmark.

    Returns:
        A list of ``(stage_name, stage_instance)`` pairs in execution order.
    """
    return [
        ("ingest", IngestStage()),
        ("measure", MeasurementStage(engine=FastMeasurementEngine())),
        ("features", FeatureExtractionStage()),
        ("fusion", FusionStage()),
        ("validate", ValidationStage()),
        ("store", StoreStage()),
    ]


def run_benchmark(video_path: str, out_dir: str = "indexes") -> dict[str, Any]:
    """Run the full pipeline over ``video_path`` and collect timing evidence.

    Args:
        video_path: Path to the source video.
        out_dir: Root output directory for persisted index documents.

    Returns:
        The benchmark report dictionary with stage timings, measure sub-timings and cut checks.
    """
    context: dict[str, Any] = {
        "video_path": video_path,
        "out_dir": out_dir,
        "artifacts_dir": tempfile.mkdtemp(prefix="vei_benchmark_artifacts_"),
    }
    timings: dict[str, float] = {}
    for stage_name, stage in _stage_registry():
        started = time.perf_counter()
        context = stage.run(context)
        timings[stage_name] = time.perf_counter() - started

    measurements: list[Any] = []
    measurement_result = context.get("measurements")
    if isinstance(measurement_result, MeasurementResult):
        measurements = list(measurement_result.measurements)
    events = events_from_measurements(measurements)
    detected_cuts = sorted(float(event["start"]) for event in events if str(event.get("kind")) == "cut")
    ingest = context.get("ingest")
    duration_seconds = float(getattr(ingest, "duration_seconds", 0.0) or 0.0)

    report: dict[str, Any] = {
        "video_path": video_path,
        "status": str(context.get("status") or "not_ready"),
        "duration_seconds": duration_seconds,
        "stage_timings_seconds": timings,
        "measure_timings_seconds": dict(context.get("measurement_timings") or {}),
        "detected_cut_starts_seconds": detected_cuts,
        "cut_events": events,
    }
    return report


def _parse_expect_cuts(raw: str | None) -> list[float]:
    """Parse a comma-separated list of expected cut timestamps.

    Args:
        raw: Comma-separated cut seconds string; ``None`` yields an empty list.

    Returns:
        A sorted list of expected cut timestamps in seconds.
    """
    if not raw:
        return []
    values: list[float] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return sorted(values)


def check_expected_cuts(detected_cuts: list[float], expected_cuts: list[float], tolerance: float = CUT_TOLERANCE_SECONDS) -> list[float]:
    """Return the expected cuts that were not detected within the tolerance.

    Args:
        detected_cuts: Sorted detected hard cut start timestamps.
        expected_cuts: Expected hard cut start timestamps.
        tolerance: Allowed deviation in seconds for a cut match.

    Returns:
        A list of missing expected cut timestamps.
    """
    return [expected for expected in expected_cuts if not any(abs(detected - expected) <= tolerance for detected in detected_cuts)]


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark on a video and report timings plus cut regressions.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code; ``0`` when no expected cut is missing, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="benchmark",
        description="Benchmark the video evidence pipeline with per-stage timings and cut regressions.",
    )
    parser.add_argument("video_path", help="Path to the source video to benchmark.")
    parser.add_argument("--out", default="/tmp/opencode/vei_benchmark_report.json", help="Path of the JSON benchmark report.")
    parser.add_argument("--out-dir", default="indexes", help="Root output directory for persisted index documents.")
    parser.add_argument("--expect-cuts", default=None, help="Comma-separated expected hard cut start seconds, e.g. 2.5,4.5.")
    args = parser.parse_args(argv)

    report = run_benchmark(args.video_path, out_dir=str(args.out_dir))
    expected_cuts = _parse_expect_cuts(args.expect_cuts)
    missing_cuts = check_expected_cuts(report.get("detected_cut_starts_seconds") or [], expected_cuts)

    output = {
        "video_path": report.get("video_path"),
        "status": report.get("status"),
        "duration_seconds": report.get("duration_seconds"),
        "stage_timings_seconds": report.get("stage_timings_seconds"),
        "measure_timings_seconds": report.get("measure_timings_seconds"),
        "detected_cut_starts_seconds": report.get("detected_cut_starts_seconds"),
        "expected_cuts_seconds": expected_cuts,
        "missing_cuts_seconds": missing_cuts,
        "failures": [f"missing expected cut at {missing:.3f}s" for missing in missing_cuts],
    }
    report_path = Path(args.out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 1 if missing_cuts else 0


if __name__ == "__main__":
    raise SystemExit(main())
