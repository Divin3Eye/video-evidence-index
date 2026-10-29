"""Tests for the deterministic measurement layer interfaces and models."""

import pytest
from pydantic import ValidationError

from video_evidence_index.measurements import MeasurementRunner, StubMeasurementRunner
from video_evidence_index.models import (
    Confidence,
    DeterministicProvenance,
    Interpretation,
    Measurement,
)


def test_measurement_is_deterministic_exact() -> None:
    """Deterministic measurements must use confidence 1.0 with deterministic rationale."""
    measurement = Measurement(
        measurement_id="meas_shots_001",
        video_id="vid_interview_001",
        type="shots",
        start=0.0,
        end=12.5,
        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
        provenance=DeterministicProvenance(
            type="deterministic",
            algorithm="pyscenedetect",
            version="0.6.1",
            params={"threshold": 40.0},
        ),
    )
    assert measurement.confidence.score == 1.0
    assert measurement.confidence.rationale == "deterministic/exact"
    assert measurement.exact is True


def test_measurement_rejects_unknown_type() -> None:
    """Measurement types are restricted to the deterministic set."""
    payload = {
        "measurement_id": "meas_bad_001",
        "video_id": "vid_interview_001",
        "type": "not_a_real_type",
        "start": 0.0,
        "end": 1.0,
        "confidence": {"score": 1.0, "rationale": "deterministic/exact"},
        "provenance": {
            "type": "deterministic",
            "algorithm": "ffmpeg",
            "version": "7.1",
            "params": {},
        },
    }
    with pytest.raises(ValidationError):
        Measurement.model_validate(payload)


def test_interpretation_requires_measurement_refs() -> None:
    """AI interpretations must be grounded on at least one measurement ID."""
    with pytest.raises(ValidationError):
        Interpretation(
            interpretation_id="interp_transcript_001",
            video_id="vid_interview_001",
            type="transcript",
            measurement_ids=[],
            content={"transcript": "We need to review the schedule."},
        )


def test_stub_measurement_runner_abstains() -> None:
    """The stub measurement runner must not fabricate measurements."""
    runner = StubMeasurementRunner()
    assert isinstance(runner, MeasurementRunner)
    with pytest.raises(NotImplementedError):
        runner.measure("video.mp4")
