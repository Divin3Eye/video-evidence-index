"""Unit tests for GroundingValidator."""

from video_evidence_index.interpretations.grounding import ACCEPTED, DOWNGRADED, REJECTED, GroundingValidator
from video_evidence_index.models.base import (
    Confidence,
    DeterministicProvenance,
    Interpretation,
    Measurement,
    Provenance,
)


def _meas(mid: str, mtype: str, start: float, end: float) -> Measurement:
    return Measurement(
        measurement_id=mid,
        video_id="vid_test",
        type=mtype,  # type: ignore[arg-type]
        start=start,
        end=end,
        confidence=Confidence(score=1.0, rationale="deterministic/exact"),
        provenance=DeterministicProvenance(
            type="deterministic",
            algorithm="test",
            version="1.0",
            params={},
        ),
    )


def _interp(
    iid: str,
    itype: str,
    mids: list[str],
    start: float,
    end: float,
    content: dict | None = None,
) -> Interpretation:
    return Interpretation(
        interpretation_id=iid,
        video_id="vid_test",
        type=itype,  # type: ignore[arg-type]
        measurement_ids=mids,
        start=start,
        end=end,
        content=content
        or {
            "shot_summary": "ok",
            "actions": [],
            "people": [],
            "objects": [],
            "on_screen_text": [],
            "camera": "static",
            "confidence": 0.8,
        },
        confidence=Confidence(score=0.8, rationale="test"),
        provenance=Provenance(model="test", version="1.0", stage="interpret"),
    )


def test_reject_missing_measurement_ids() -> None:
    """Empty measurement_ids are schema-forbidden; validator still rejects via model_construct."""
    v = GroundingValidator(duration_seconds=10.0)
    interp = Interpretation.model_construct(
        interpretation_id="i1",
        video_id="vid_test",
        type="visual",
        measurement_ids=[],
        start=0.0,
        end=1.0,
        content={"shot_summary": "x", "actions": [], "people": [], "objects": [], "on_screen_text": [], "camera": "static", "confidence": 0.5},
        confidence=Confidence(score=0.5, rationale="test"),
        provenance=Provenance(model="test", version="1.0", stage="interpret"),
    )
    d = v.validate(interp, [_meas("m1", "shots", 0.0, 1.0)])
    assert d.status == REJECTED


def test_reject_unresolved_measurement_ids() -> None:
    v = GroundingValidator(duration_seconds=10.0)
    d = v.validate(_interp("i1", "visual", ["missing"], 0.0, 1.0), [_meas("m1", "shots", 0.0, 1.0)])
    assert d.status == REJECTED


def test_accept_grounded_visual() -> None:
    v = GroundingValidator(duration_seconds=10.0)
    m = _meas("m1", "shots", 0.0, 2.0)
    d = v.validate(_interp("i1", "visual", ["m1"], 0.0, 2.0), [m])
    assert d.status == ACCEPTED


def test_downgrade_out_of_bounds() -> None:
    v = GroundingValidator(duration_seconds=5.0)
    m = _meas("m1", "shots", 0.0, 2.0)
    d = v.validate(_interp("i1", "visual", ["m1"], 0.0, 9.0), [m])
    assert d.status == DOWNGRADED


def test_downgrade_transition_claim_without_shot_ref() -> None:
    """Claiming a cut while only referencing a keyframe should downgrade."""
    v = GroundingValidator(duration_seconds=10.0)
    m = _meas("k1", "keyframe", 1.0, 1.0)
    content = {
        "shot_summary": "hard cut to new scene",
        "actions": ["cut"],
        "people": [],
        "objects": [],
        "on_screen_text": [],
        "camera": "cut",
        "confidence": 0.9,
    }
    d = v.validate(_interp("i1", "visual", ["k1"], 1.0, 1.0, content), [m])
    assert d.status == DOWNGRADED
    assert d.reason == "no_grounded_shot_boundary"
