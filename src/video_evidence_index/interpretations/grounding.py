"""Grounding validation for AI interpretations against deterministic measurements."""

from __future__ import annotations

from typing import Any

from video_evidence_index.models.base import GroundingDecision, Interpretation, Measurement
from video_evidence_index.utils.jsonutil import content_claims_transition, visual_abstention_content, video_level_abstention_content

ACCEPTED = "accepted"
DOWNGRADED = "downgraded"
REJECTED = "rejected"

EPSILON_SECONDS = 1e-6
GROUNDING_TYPES = frozenset({"visual", "narrative", "summary", "style"})


class GroundingValidator:
    """Validate AI interpretations against the deterministic measurement layer.

    The validator rejects interpretations that lack resolvable measurement references,
    downgrades interpretations that carry timestamps outside the source video duration
    or that claim transitions without a nearby grounded shot measurement, and accepts the
    rest. Abstentions are expressed through low-confidence content, never invented facts.
    """

    def __init__(self, duration_seconds: float = 0.0) -> None:
        """Configure the validator.

        Args:
            duration_seconds: Duration of the source video the interpretations refer to.
        """
        self.duration_seconds = float(duration_seconds or 0.0)

    def validate(self, interpretation: Interpretation, measurements: list[Measurement]) -> GroundingDecision:
        """Ground ``interpretation`` on ``measurements`` and return the decision.

        Args:
            interpretation: The AI interpretation candidate to validate.
            measurements: Deterministic measurements available as ground truth.

        Returns:
            The grounding decision with status accepted, downgraded or rejected.
        """
        start = float(interpretation.start) if interpretation.start is not None else 0.0
        end = float(interpretation.end) if interpretation.end is not None else start
        decision = GroundingDecision(
            status=ACCEPTED,
            interpretation_id=interpretation.interpretation_id,
            measurement_ids=list(interpretation.measurement_ids or []),
            content=dict(interpretation.content or {}),
            confidence=float(interpretation.confidence.score) if interpretation.confidence is not None else None,
            start=start,
            end=end,
        )
        requested_ids = [str(value) for value in interpretation.measurement_ids or []]
        known_ids = {str(measurement.measurement_id) for measurement in measurements}
        resolved_ids = [value for value in requested_ids if value in known_ids]
        if not resolved_ids or len(resolved_ids) != len(set(requested_ids)):
            decision.status = REJECTED
            decision.reason = "missing_or_unresolved_measurement_refs"
            decision.content = self._abstain_content(interpretation)
            decision.confidence = 0.0
            return decision
        decision.measurement_ids = resolved_ids

        out_of_bounds = end > self.duration_seconds + EPSILON_SECONDS or start < -EPSILON_SECONDS or end < start - EPSILON_SECONDS
        if out_of_bounds:
            decision.status = DOWNGRADED
            decision.reason = "timestamp_out_of_bounds"
            decision.content = self._abstain_content(interpretation)
            decision.confidence = 0.0
            return decision

        if interpretation.type in GROUNDING_TYPES or content_claims_transition(interpretation.content):
            if not self._has_grounded_window(resolved_ids, measurements, start, end):
                decision.status = DOWNGRADED
                decision.reason = "no_grounded_shot_boundary"
                decision.content = self._abstain_content(interpretation)
                decision.confidence = 0.0
        return decision

    def _has_grounded_window(
        self,
        measurement_ids: list[str],
        measurements: list[Measurement],
        start: float,
        end: float,
    ) -> bool:
        """Return whether the referenced measurements ground a shot window near the claim.

        Args:
            measurement_ids: Resolved measurement ids the interpretation is grounded on.
            measurements: All deterministic measurements for the source video.
            start: Claimed interpretation start in seconds.
            end: Claimed interpretation end in seconds.

        Returns:
            True when a referenced shot boundary measurement or a shot window overlaps the claim.
        """
        shot_ids = {
            str(measurement.measurement_id)
            for measurement in measurements
            if str(measurement.type) == "shots"
        }
        if any(value in shot_ids for value in measurement_ids):
            return True
        windows = [
            (float(measurement.start), float(measurement.end))
            for measurement in measurements
            if str(measurement.type) == "shots"
        ]
        return any(shot_start <= end + EPSILON_SECONDS and shot_end >= start - EPSILON_SECONDS for shot_start, shot_end in windows)

    def _abstain_content(self, interpretation: Interpretation) -> dict[str, object]:
        """Return abstention content matching the interpretation kind.

        Args:
            interpretation: The interpretation being abstained for.

        Returns:
            The low-confidence abstention content for the interpretation type.
        """
        if str(interpretation.type) == "visual":
            return visual_abstention_content()
        if str(interpretation.type) in {"summary", "narrative", "style"}:
            return video_level_abstention_content()
        return dict(interpretation.content or {})


__all__ = [
    "ACCEPTED",
    "DOWNGRADED",
    "EPSILON_SECONDS",
    "GROUNDING_TYPES",
    "REJECTED",
    "GroundingValidator",
]
