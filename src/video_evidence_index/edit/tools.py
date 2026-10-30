"""Host-executed tools for the tool-calling VCE edit-planning agent.

Every tool reads deterministic VEI/song evidence or mutates an in-memory edit plan and
validates editing grammar before accepting an action. Invalid actions return an
``error`` string so the model can repair one action at a time. No tool invents
timestamps: all source times come from the supplied index or music analysis.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from video_evidence_index.edit.planner import (
    MAX_SPEED_ON_IMPACT,
    validate_plan_structure,
)
from video_evidence_index.edit.song import (
    song_energy_between,
    song_next_kick_after,
)
from video_evidence_index.edit.verify import (
    _cut_times,
    _impact_coverage,
    _impact_details,
    _kill_events,
    _nearest_beat_error_ms,
    _normalize_events,
    verify_render,
)

KILL_EVENT_KINDS = {"gunshot_impact", "kill_feed", "generic_impact"}
IMPACT_EVENT_KINDS = KILL_EVENT_KINDS | {"ace_banner"}
OPENING_MAX_SPEED = 1.0
OPENING_PREFERRED_SPEED = 0.9
FLASH_MAX_SECONDS = 0.15
FLASH_MAX_OPACITY = 0.7
FLASH_Z_ORDER = 100
VIDEO_Z_ORDER = 10
MUSIC_Z_ORDER = 0
MUSIC_DEFAULT_VOLUME = 0.55
DEFAULT_LIMIT = 50


class ToolError(RuntimeError):
    """Raised when a tool call is invalid and should be returned to the model."""


def _number(value: Any, name: str) -> float:
    """Return ``value`` as a finite float or raise a tool error.

    Args:
        value: Candidate numeric value.
        name: Argument name used in the error message.

    Returns:
        The finite float value.

    Raises:
        ToolError: If the value is not a finite number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ToolError(f"{name} must be finite")
    return number


def _nearest(values: Sequence[float], target: float) -> float | None:
    """Return the value closest to ``target``.

    Args:
        values: Candidate values.
        target: Target value.

    Returns:
        The closest value, or ``None`` when ``values`` is empty.
    """
    if not values:
        return None
    return min(values, key=lambda value: abs(float(value) - float(target)))


def _mapped_timeline_time(
    layer: Mapping[str, Any],
    source_timestamp: float,
) -> float | None:
    """Map a source timestamp through a video layer to timeline time.

    Args:
        layer: Video layer with source_in/speed/in fields.
        source_timestamp: Source timestamp in seconds.

    Returns:
        The timeline timestamp, or ``None`` when the timestamp is outside the layer.
    """
    try:
        source_in = float(layer["source_in"])
        source_out = float(layer["source_out"])
        speed = float(layer.get("speed") or 1.0)
        timeline_in = float(layer.get("in") or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    if speed <= 0.0 or source_timestamp < source_in - 1e-6 or source_timestamp > source_out + 1e-6:
        return None
    return timeline_in + (float(source_timestamp) - source_in) / speed


class EditToolbox:
    """Deterministic host tools backing the tool-calling edit-planning agent."""

    def __init__(
        self,
        evidence: Mapping[str, Any],
        music: Mapping[str, Any],
        *,
        video_path: str | Path,
        music_path: str | Path,
        duration: float,
    ) -> None:
        """Configure a toolbox over condensed evidence and music analysis.

        Args:
            evidence: Condensed VEI evidence (the only source of impact timestamps).
            music: Music analysis from :func:`video_evidence_index.edit.planner.analyze_music`.
            video_path: Source video path.
            music_path: Music path.
            duration: Requested edit duration in seconds.
        """
        self.evidence = dict(evidence)
        self.music = dict(music)
        self.video_path = Path(video_path)
        self.music_path = Path(music_path)
        self.duration = float(duration)
        size = dict(self.evidence.get("size") or {})
        self.width = int(size.get("width") or 1920)
        self.height = int(size.get("height") or 1080)
        self.fps = float(self.evidence.get("fps") or 30.0)
        if self.fps <= 0.0:
            self.fps = 30.0
        self.frame_seconds = 1.0 / self.fps
        self.source_duration = float(self.evidence.get("duration_seconds") or 0.0)
        self.video_asset_id = self._video_asset_id()
        self.events = _normalize_events(self.evidence.get("impact_events") or [])
        self.beats = [
            float(value)
            for value in self.music.get("beats") or []
            if isinstance(value, (int, float))
        ]
        window = self.music.get("window")
        self.window: dict[str, Any] = dict(window) if isinstance(window, Mapping) else {}
        song = self.music.get("song")
        self.song: dict[str, Any] = dict(song) if isinstance(song, Mapping) else {}
        self.layers: list[dict[str, Any]] = []
        self.last_render_path: str | None = None

    def _video_asset_id(self) -> str:
        """Return a schema-safe video asset id.

        Returns:
            The evidence video_id when usable, otherwise a sanitized file stem.
        """
        raw = str(self.evidence.get("video_id") or self.video_path.stem or "clip")
        cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in raw)
        return cleaned or "clip"

    @property
    def kill_events(self) -> list[dict[str, Any]]:
        """Return kill/impact events excluding aftermath banners.

        Returns:
            Kill event records sorted by descending score then time.
        """
        kills = [event for event in self.events if str(event.get("kind")) in KILL_EVENT_KINDS]
        kills.sort(key=lambda event: (-float(event.get("score") or 0.0), float(event.get("t") or 0.0)))
        return kills

    @property
    def video_layers(self) -> list[dict[str, Any]]:
        """Return plan video layers.

        Returns:
            Video layer dictionaries.
        """
        return [layer for layer in self.layers if str(layer.get("type")) == "video"]

    def dispatch(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Execute one named tool call and return a JSON-serializable result.

        Args:
            name: Tool name emitted by the model.
            args: Tool arguments.

        Returns:
            A result dictionary. Invalid tool calls return an ``error`` key instead of
            raising, so the model can fix the action.
        """
        arguments = dict(args or {})
        tools: dict[str, Callable[..., dict[str, Any]]] = {
            "get_kill_events": self.get_kill_events,
            "get_impact_events": self.get_impact_events,
            "get_beats": self.get_beats,
            "next_beat": self.next_beat,
            "get_motion": self.get_motion,
            "get_song_sections": self.get_song_sections,
            "next_kick_after": self.next_kick_after,
            "get_energy": self.get_energy,
            "add_cut": self.add_cut,
            "add_speed_ramp": self.add_speed_ramp,
            "add_zoom_punch": self.add_zoom_punch,
            "add_shake": self.add_shake,
            "add_flash": self.add_flash,
            "set_music_window": self.set_music_window,
            "render_preview": self.render_preview,
            "verify": self.verify,
            "finalize": self.finalize,
        }
        tool = tools.get(name)
        if tool is None:
            return {
                "error": f"unknown tool {name!r}",
                "available_tools": sorted(tools),
            }
        try:
            return tool(**arguments)
        except ToolError as exc:
            return {"error": str(exc), "tool": name}
        except TypeError as exc:
            return {"error": f"invalid arguments for {name}: {exc}", "tool": name}

    def get_kill_events(self, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
        """Return deterministic kill/impact events, excluding ACE banners.

        Args:
            limit: Maximum number of events to return.

        Returns:
            Event records sorted by descending score then time.
        """
        return {
            "events": self.kill_events[: max(1, int(limit))],
            "count": len(self.kill_events),
        }

    def get_impact_events(self, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
        """Return all deterministic impact events including ACE banners.

        Args:
            limit: Maximum number of events to return.

        Returns:
            Event records sorted by descending score then time.
        """
        events = sorted(
            self.events,
            key=lambda event: (-float(event.get("score") or 0.0), float(event.get("t") or 0.0)),
        )
        return {"events": events[: max(1, int(limit))], "count": len(events)}

    def get_beats(self) -> dict[str, Any]:
        """Return the selected music window and timeline-relative beat grid.

        Returns:
            Music window, tempo and beat arrays.
        """
        return {
            "window": dict(self.window),
            "tempo_bpm": self.music.get("tempo_bpm"),
            "alternate_tempo_bpm": self.music.get("alternate_tempo_bpm"),
            "beats": list(self.beats),
            "subdivision_beats": list(self.music.get("subdivision_beats") or []),
        }

    def next_beat(self, t: float, include_current: bool = True) -> dict[str, Any]:
        """Return the next timeline-relative beat at or after ``t``.

        Args:
            t: Timeline timestamp in seconds.
            include_current: Whether an exactly matching beat is accepted.

        Returns:
            The next beat timestamp and its offset from ``t``.
        """
        timestamp = _number(t, "t")
        tolerance = 1e-9 if include_current else 1e-6
        for beat in self.beats:
            if beat >= timestamp - tolerance:
                return {"t": round(float(beat), 6), "delta": round(float(beat) - timestamp, 6)}
        return {"t": None, "error": "no beat at or after t"}

    def get_motion(self, t0: float, t1: float) -> dict[str, Any]:
        """Return deterministic motion windows overlapping ``[t0, t1]``.

        Args:
            t0: Source start timestamp in seconds.
            t1: Source end timestamp in seconds.

        Returns:
            Motion windows sorted by descending motion energy.
        """
        start = _number(t0, "t0")
        end = _number(t1, "t1")
        if end < start:
            raise ToolError("t1 must be greater than or equal to t0")
        windows = [
            dict(window)
            for window in self.evidence.get("top_motion_windows") or []
            if isinstance(window, Mapping)
            and float(window.get("end") or 0.0) >= start - 1e-9
            and float(window.get("start") or 0.0) <= end + 1e-9
        ]
        windows.sort(key=lambda window: -float(window.get("motion_energy") or 0.0))
        return {"windows": windows, "count": len(windows)}

    def get_song_sections(self) -> dict[str, Any]:
        """Return deterministic song sections with window-relative boundaries.

        Returns:
            Absolute sections and a window-relative projection when available.
        """
        sections = [
            dict(section)
            for section in self.song.get("sections") or []
            if isinstance(section, Mapping)
        ]
        if not sections:
            return {"sections": [], "error": "song analysis unavailable"}
        window_start = float(self.window.get("start") or 0.0)
        relative = [
            {
                **section,
                "window_start": round(float(section.get("start") or 0.0) - window_start, 6),
                "window_end": round(float(section.get("end") or 0.0) - window_start, 6),
            }
            for section in sections
        ]
        return {"sections": relative, "absolute_sections": sections, "window": dict(self.window)}

    def next_kick_after(self, t: float, relative: bool = False) -> dict[str, Any]:
        """Return the next kick onset at or after a song or timeline timestamp.

        Args:
            t: Timestamp in seconds.
            relative: When true, ``t`` is timeline-relative and the result includes both.

        Returns:
            The next kick time in absolute song seconds (and relative timeline seconds).
        """
        timestamp = _number(t, "t")
        window_start = float(self.window.get("start") or 0.0)
        absolute = timestamp + window_start if relative else timestamp
        kick = song_next_kick_after(self.song, absolute)
        if kick is None:
            return {"t": None, "error": "no kick onset at or after t"}
        return {
            "t": kick,
            "absolute_t": kick,
            "relative_t": round(float(kick) - window_start, 6),
            "input_relative": bool(relative),
        }

    def get_energy(self, t0: float, t1: float, relative: bool = False) -> dict[str, Any]:
        """Return the deterministic energy summary over a song time range.

        Args:
            t0: Range start in seconds.
            t1: Range end in seconds.
            relative: When true, times are timeline-relative to the music window start.

        Returns:
            Mean/max/min RMS and matching energy-curve points.
        """
        start = _number(t0, "t0")
        end = _number(t1, "t1")
        if end < start:
            raise ToolError("t1 must be greater than or equal to t0")
        window_start = float(self.window.get("start") or 0.0)
        if relative:
            start += window_start
            end += window_start
        if not self.song.get("energy_curve"):
            return {"error": "song energy analysis unavailable", "start": start, "end": end}
        return song_energy_between(self.song, start, end)

    def add_cut(
        self,
        src_in: float,
        src_out: float,
        at: float,
        speed: float | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Add a source video cut to the edit plan and enforce the editing grammar.

        Args:
            src_in: Source start timestamp in seconds.
            src_out: Source end timestamp in seconds.
            at: Timeline start timestamp in seconds.
            speed: Optional playback speed; defaults to 0.9 for the opening clip and
                1.0 otherwise.
            name: Optional human-readable layer name.

        Returns:
            The added layer, or an ``error`` describing the grammar violation.
        """
        source_in = _number(src_in, "src_in")
        source_out = _number(src_out, "src_out")
        timeline_in = _number(at, "at")
        if source_in < 0.0 or timeline_in < 0.0:
            raise ToolError("src_in and at must be non-negative")
        if source_out <= source_in:
            raise ToolError("src_out must be greater than src_in")
        if self.source_duration > 0.0 and source_out > self.source_duration + self.frame_seconds:
            raise ToolError(
                f"src_out {source_out:.3f}s exceeds source duration {self.source_duration:.3f}s"
            )

        existing = self.video_layers
        earliest_in = min((float(layer.get("in") or 0.0) for layer in existing), default=math.inf)
        is_opening = not existing or timeline_in <= earliest_in + 1e-9
        speed_value = (
            _number(speed, "speed")
            if speed is not None
            else (OPENING_PREFERRED_SPEED if is_opening else 1.0)
        )
        if speed_value <= 0.0:
            raise ToolError("speed must be positive")
        if is_opening and speed_value > OPENING_MAX_SPEED + 1e-9:
            raise ToolError(
                f"opening clip speed {speed_value:.3f} must be <= {OPENING_MAX_SPEED:.1f}; "
                "prefer 0.85-1.0 and slow into the first impact"
            )

        overlapping_events = [
            event
            for event in self.events
            if source_in - 1e-6 <= float(event["t"]) <= source_out + 1e-6
        ]
        if overlapping_events and speed_value > MAX_SPEED_ON_IMPACT + 1e-9:
            event = min(overlapping_events, key=lambda item: abs(float(item["t"]) - source_in))
            raise ToolError(
                f"speed {speed_value:.3f} exceeds {MAX_SPEED_ON_IMPACT:.1f} on "
                f"{event['kind']} at {event['t']}s"
            )

        overlapping_kills = [
            event
            for event in self.kill_events
            if source_in - 1e-6 <= float(event["t"]) <= source_out + 1e-6
        ]
        if overlapping_kills:
            self._require_kill_on_beat(overlapping_kills[0], source_in, timeline_in, speed_value)
        elif not self.beats:
            raise ToolError("beat grid unavailable; cannot place cuts deterministically")

        timeline_duration = (source_out - source_in) / speed_value
        if timeline_in + timeline_duration > self.duration + self.frame_seconds:
            raise ToolError(
                f"cut would end at {timeline_in + timeline_duration:.3f}s, beyond the "
                f"{self.duration:.3f}s target duration"
            )
        layer_id = f"video_{len(existing) + 1:03d}"
        layer: dict[str, Any] = {
            "id": layer_id,
            "name": name or f"Cut {layer_id}",
            "type": "video",
            "asset_id": self.video_asset_id,
            "in": round(timeline_in, 6),
            "out": round(timeline_in + timeline_duration, 6),
            "z_order": VIDEO_Z_ORDER,
            "source_in": round(source_in, 6),
            "source_out": round(source_out, 6),
            "speed": round(speed_value, 6),
        }
        self.layers.append(layer)
        self.layers.sort(key=lambda item: (int(item.get("z_order") or 0), float(item.get("in") or 0.0)))
        return {"ok": True, "layer": dict(layer), "opening_clip": is_opening}

    def _require_kill_on_beat(
        self,
        event: Mapping[str, Any],
        source_in: float,
        timeline_in: float,
        speed: float,
    ) -> None:
        """Validate that a kill event lands within one frame of a beat.

        Args:
            event: Kill event with a source ``t``.
            source_in: Source start of the candidate cut.
            timeline_in: Timeline start of the candidate cut.
            speed: Playback speed of the candidate cut.

        Raises:
            ToolError: If the event is off-grid, with the backward trim suggestion.
        """
        if not self.beats:
            raise ToolError("beat grid unavailable; cannot sync kill to a beat")
        event_time = float(event["t"])
        timeline_time = timeline_in + (event_time - source_in) / speed
        beat = _nearest(self.beats, timeline_time)
        assert beat is not None
        error = abs(float(beat) - timeline_time)
        if error > self.frame_seconds + 1e-6:
            suggested_in = event_time - (float(beat) - timeline_in) * speed
            raise ToolError(
                f"{event['kind']} at {event_time:.3f}s maps to timeline {timeline_time:.3f}s, "
                f"{error * 1000.0:.1f}ms from beat {beat:.3f}s. Trim backward from the "
                f"impact: set src_in≈{suggested_in:.3f}s (or move at to a beat) so the hit "
                "frame lands within one frame of a beat."
            )

    def _find_layer(self, t: float, layer_id: str | None = None) -> dict[str, Any]:
        """Return the video layer containing timeline timestamp ``t``.

        Args:
            t: Timeline timestamp in seconds.
            layer_id: Optional explicit layer id.

        Returns:
            The matching video layer.

        Raises:
            ToolError: If no matching layer exists.
        """
        for layer in self.video_layers:
            if layer_id is not None and str(layer.get("id")) != layer_id:
                continue
            if float(layer.get("in") or 0.0) - 1e-6 <= t <= float(layer.get("out") or 0.0) + 1e-6:
                return layer
        target = f" {layer_id!r}" if layer_id else ""
        raise ToolError(f"no video layer{target} covers timeline t={t:.3f}s")

    def _nearest_event_timeline(self, t: float) -> tuple[dict[str, Any], float] | None:
        """Return the event whose mapped timeline is nearest to ``t``.

        Args:
            t: Timeline timestamp in seconds.

        Returns:
            A tuple of the event and its mapped timeline, or ``None``.
        """
        best: tuple[dict[str, Any], float] | None = None
        for event in self.events:
            for layer in self.video_layers:
                mapped = _mapped_timeline_time(layer, float(event["t"]))
                if mapped is None:
                    continue
                if best is None or abs(mapped - t) < abs(best[1] - t):
                    best = (event, mapped)
        return best

    def add_speed_ramp(
        self,
        t: float,
        layer_id: str | None = None,
        approach: float = 1.1,
        slow: float = 0.5,
        recover: float = 1.0,
        approach_seconds: float = 0.2,
        slow_seconds: float = 0.15,
    ) -> dict[str, Any]:
        """Add a speed ramp around an impact on the covering video layer.

        Args:
            t: Timeline impact timestamp in seconds.
            layer_id: Optional explicit layer id.
            approach: Speed before the impact.
            slow: Speed at the impact.
            recover: Speed after the impact.
            approach_seconds: Ramp-in duration in seconds.
            slow_seconds: Slow-motion duration in seconds.

        Returns:
            The updated speed keyframes, or a grammar error.
        """
        timestamp = _number(t, "t")
        layer = self._find_layer(timestamp, layer_id)
        values = {
            "approach": _number(approach, "approach"),
            "slow": _number(slow, "slow"),
            "recover": _number(recover, "recover"),
        }
        if any(value <= 0.0 for value in values.values()):
            raise ToolError("speed ramp values must be positive")
        opening = layer is min(self.video_layers, key=lambda item: float(item.get("in") or 0.0))
        if opening and max(values.values()) > OPENING_MAX_SPEED + 1e-9:
            raise ToolError(
                "opening clip speed ramp must not exceed 1.0; use a slight slow-mo "
                "(for example approach 1.0 -> 0.85 -> 1.0) into the first impact"
            )
        source_in = float(layer["source_in"])
        source_out = float(layer["source_out"])
        contains_impact = any(
            source_in - 1e-6 <= float(event["t"]) <= source_out + 1e-6
            for event in self.events
        )
        if contains_impact and max(values.values()) > MAX_SPEED_ON_IMPACT + 1e-9:
            raise ToolError(
                f"speed ramp maximum {max(values.values()):.3f} exceeds "
                f"{MAX_SPEED_ON_IMPACT:.1f} over an impact"
            )
        layer_in = float(layer.get("in") or 0.0)
        layer_out = float(layer.get("out") or 0.0)
        local = timestamp - layer_in
        local_end = max(0.0, layer_out - layer_in)
        approach_at = max(0.0, local - abs(_number(approach_seconds, "approach_seconds")))
        slow_end = min(local_end, local + abs(_number(slow_seconds, "slow_seconds")))
        recover_at = min(local_end, slow_end + 0.1)
        keyframes: list[dict[str, Any]] = [
            {"t": round(approach_at, 6), "v": round(values["approach"], 6), "easing": "ease_in"},
            {"t": round(local, 6), "v": round(values["slow"], 6), "easing": "ease_out"},
            {"t": round(slow_end, 6), "v": round(values["slow"], 6), "easing": "linear"},
            {"t": round(recover_at, 6), "v": round(values["recover"], 6), "easing": "ease_out"},
        ]
        merged: dict[float, dict[str, Any]] = {
            float(keyframe["t"]): keyframe for keyframe in keyframes
        }
        layer.setdefault("keyframes", {})["speed"] = [merged[key] for key in sorted(merged)]
        return {"ok": True, "layer_id": layer.get("id"), "speed_keyframes": layer["keyframes"]["speed"]}

    def _require_impact_near(self, t: float) -> tuple[dict[str, Any], float]:
        """Return the nearest impact event when it is within one frame of ``t``.

        Args:
            t: Timeline timestamp in seconds.

        Returns:
            The event and mapped timeline timestamp.

        Raises:
            ToolError: If no impact is close enough.
        """
        nearest = self._nearest_event_timeline(t)
        if nearest is None:
            raise ToolError("no mapped impact event found in the current cuts")
        event, mapped = nearest
        if abs(mapped - t) > self.frame_seconds + 1e-6:
            raise ToolError(
                f"t={t:.3f}s is {abs(mapped - t) * 1000.0:.1f}ms from the nearest impact "
                f"({event['kind']} at timeline {mapped:.3f}s); place effects on an impact"
            )
        return event, mapped

    def add_zoom_punch(
        self,
        t: float,
        amount: float = 1.05,
        duration: float = 0.25,
        layer_id: str | None = None,
    ) -> dict[str, Any]:
        """Add a short scale pulse on an impact.

        Args:
            t: Timeline impact timestamp in seconds.
            amount: Peak scale multiplier.
            duration: Pulse duration in seconds.
            layer_id: Optional explicit layer id.

        Returns:
            The updated transform keyframes, or a grammar error.
        """
        timestamp = _number(t, "t")
        peak = _number(amount, "amount")
        if peak < 1.0 or peak > 1.15:
            raise ToolError("zoom punch amount must be between 1.0 and 1.15")
        self._require_impact_near(timestamp)
        layer = self._find_layer(timestamp, layer_id)
        layer_in = float(layer.get("in") or 0.0)
        local = max(0.0, timestamp - layer_in)
        pulse_end = min(float(layer.get("out") or 0.0) - layer_in, local + max(0.05, _number(duration, "duration")))
        keyframes = layer.setdefault("keyframes", {})
        for channel in ("transform.scale_x", "transform.scale_y"):
            keyframes[channel] = [
                {"t": round(local, 6), "v": 1.0, "easing": "ease_out"},
                {"t": round(min(pulse_end, local + 0.08), 6), "v": round(peak, 6), "easing": "ease_out"},
                {"t": round(pulse_end, 6), "v": 1.0, "easing": "ease_out"},
            ]
        return {"ok": True, "layer_id": layer.get("id"), "zoom_punch": peak}

    def add_shake(
        self,
        t: float,
        amplitude: float = 2.0,
        duration: float = 0.25,
        layer_id: str | None = None,
    ) -> dict[str, Any]:
        """Add a short deterministic transform shake on an impact.

        Args:
            t: Timeline impact timestamp in seconds.
            amplitude: Peak x/y offset in pixels.
            duration: Shake duration in seconds.
            layer_id: Optional explicit layer id.

        Returns:
            The updated transform keyframes, or a grammar error.
        """
        timestamp = _number(t, "t")
        peak = abs(_number(amplitude, "amplitude"))
        if peak > 8.0:
            raise ToolError("shake amplitude must be <= 8 pixels")
        self._require_impact_near(timestamp)
        layer = self._find_layer(timestamp, layer_id)
        layer_in = float(layer.get("in") or 0.0)
        local = max(0.0, timestamp - layer_in)
        shake_end = min(float(layer.get("out") or 0.0) - layer_in, local + max(0.05, _number(duration, "duration")))
        keyframes = layer.setdefault("keyframes", {})
        keyframes["transform.x"] = [
            {"t": round(local, 6), "v": 0.0, "easing": "ease_out"},
            {"t": round(min(shake_end, local + 0.04), 6), "v": round(peak, 6), "easing": "ease_out"},
            {"t": round(min(shake_end, local + 0.08), 6), "v": round(-peak, 6), "easing": "ease_out"},
            {"t": round(shake_end, 6), "v": 0.0, "easing": "ease_out"},
        ]
        keyframes["transform.y"] = [
            {"t": round(local, 6), "v": 0.0, "easing": "ease_out"},
            {"t": round(min(shake_end, local + 0.04), 6), "v": round(-peak / 2.0, 6), "easing": "ease_out"},
            {"t": round(min(shake_end, local + 0.08), 6), "v": round(peak / 2.0, 6), "easing": "ease_out"},
            {"t": round(shake_end, 6), "v": 0.0, "easing": "ease_out"},
        ]
        return {"ok": True, "layer_id": layer.get("id"), "shake": peak}

    def add_flash(
        self,
        t: float,
        duration: float | None = None,
        opacity: float = 0.55,
    ) -> dict[str, Any]:
        """Add a short flash that never covers a kill frame.

        Args:
            t: Timeline impact/drop timestamp in seconds.
            duration: Flash duration in seconds; defaults to two frames.
            opacity: Peak flash opacity.

        Returns:
            The added solid layer, or a grammar error.
        """
        timestamp = _number(t, "t")
        flash_duration = (
            _number(duration, "duration") if duration is not None else 2.0 * self.frame_seconds
        )
        if flash_duration <= 0.0 or flash_duration > FLASH_MAX_SECONDS + 1e-9:
            raise ToolError(f"flash duration must be > 0 and <= {FLASH_MAX_SECONDS:.2f}s")
        peak = _number(opacity, "opacity")
        if peak <= 0.0 or peak > FLASH_MAX_OPACITY + 1e-9:
            raise ToolError(f"flash opacity must be > 0 and <= {FLASH_MAX_OPACITY:.2f}")
        flash_end = timestamp + flash_duration
        kill_timeline_times: list[float] = []
        for event in self.kill_events:
            for video_layer in self.video_layers:
                mapped = _mapped_timeline_time(video_layer, float(event["t"]))
                if mapped is not None:
                    kill_timeline_times.append(mapped)
        covering = [
            value
            for value in kill_timeline_times
            if timestamp - 1e-6 <= value < flash_end - 1e-6
        ]
        if covering:
            raise ToolError(
                f"flash [{timestamp:.3f}, {flash_end:.3f}) would cover a kill frame at "
                f"{min(covering):.3f}s; move the flash to a drop/beat after the kill"
            )
        try:
            self._require_impact_near(timestamp)
        except ToolError:
            drop_start = self._drop_timeline_start()
            if drop_start is None or abs(drop_start - timestamp) > self.frame_seconds + 1e-6:
                raise ToolError(
                    "flash must be placed on an impact or the selected drop start, "
                    "and must not cover a kill frame"
                )
        flash_id = f"flash_{sum(1 for layer in self.layers if str(layer.get('type')) == 'solid') + 1:03d}"
        layer: dict[str, Any] = {
            "id": flash_id,
            "type": "solid",
            "color": "#FFFFFF",
            "in": round(timestamp, 6),
            "out": round(flash_end, 6),
            "z_order": FLASH_Z_ORDER,
            "blend_mode": "screen",
            "opacity": round(peak, 6),
            "keyframes": {
                "opacity": [
                    {"t": 0.0, "v": round(peak, 6), "easing": "ease_out"},
                    {"t": round(flash_duration * 0.5, 6), "v": round(peak * 0.4, 6), "easing": "ease_out"},
                    {"t": round(flash_duration, 6), "v": 0.0, "easing": "ease_out"},
                ]
            },
        }
        self.layers.append(layer)
        return {"ok": True, "layer": dict(layer)}

    def _drop_timeline_start(self) -> float | None:
        """Return the selected drop start mapped to timeline time.

        Returns:
            The timeline timestamp, or ``None`` when unavailable.
        """
        sections = self.song.get("sections")
        if not isinstance(sections, Sequence):
            return None
        window_start = float(self.window.get("start") or 0.0)
        for section in sections:
            if isinstance(section, Mapping) and str(section.get("kind")) == "drop":
                return float(section.get("start") or 0.0) - window_start
        return None

    def set_music_window(
        self,
        start: float | None = None,
        end: float | None = None,
        volume: float = MUSIC_DEFAULT_VOLUME,
    ) -> dict[str, Any]:
        """Set the music bed source window from the deterministic analysis window.

        Args:
            start: Optional source start; must match the analysis window start.
            end: Optional source end; defaults to the analysis window end.
            volume: Music bed volume in ``0..1``.

        Returns:
            The music layer and window, or a grammar error.
        """
        window_start = self.window.get("start")
        window_end = self.window.get("end")
        if window_start is None or window_end is None:
            raise ToolError("music analysis window unavailable")
        requested_start = (
            _number(start, "start") if start is not None else float(window_start)
        )
        if abs(requested_start - float(window_start)) > max(self.frame_seconds, 0.05):
            raise ToolError(
                f"music source_in must come from the analysis window start "
                f"{float(window_start):.3f}s, not {requested_start:.3f}s"
            )
        requested_start = float(window_start)
        requested_end = _number(end, "end") if end is not None else float(window_end)
        if requested_end <= requested_start:
            raise ToolError("music window end must be greater than start")
        requested_end = min(requested_end, float(window_end))
        if requested_end <= requested_start:
            raise ToolError("music window has no usable duration")
        gain = _number(volume, "volume")
        if gain < 0.0 or gain > 1.0:
            raise ToolError("music volume must be between 0 and 1")
        timeline_out = min(self.duration, requested_end - requested_start)
        layer = next(
            (
                item
                for item in self.layers
                if str(item.get("type")) == "audio" and str(item.get("id")) == "music_bed"
            ),
            None,
        )
        if layer is None:
            layer = {
                "id": "music_bed",
                "name": "Music bed",
                "type": "audio",
                "asset_id": "music",
                "in": 0.0,
                "out": timeline_out,
                "z_order": MUSIC_Z_ORDER,
                "source_in": requested_start,
                "source_out": requested_end,
                "speed": 1.0,
                "volume": gain,
            }
            self.layers.append(layer)
        else:
            layer.update(
                {
                    "out": timeline_out,
                    "source_in": requested_start,
                    "source_out": requested_end,
                    "volume": gain,
                }
            )
        return {"ok": True, "layer": dict(layer), "window": dict(self.window)}

    def _ensure_music_layer(self) -> None:
        """Create the music bed layer from the analysis window when absent."""
        if any(str(layer.get("type")) == "audio" and str(layer.get("id")) == "music_bed" for layer in self.layers):
            return
        if self.window.get("start") is None or self.window.get("end") is None:
            return
        self.set_music_window()

    def render_preview(self, render_path: str | None = None) -> dict[str, Any]:
        """Validate the current plan; expensive rendering is intentionally stubbed.

        Args:
            render_path: Optional destination path recorded for a later real render.

        Returns:
            A structural validation result and a render stub marker.
        """
        self.last_render_path = str(render_path) if render_path else None
        plan = self.build_plan()
        errors = validate_plan_structure(plan, self.evidence, self.music)
        return {
            "rendered": False,
            "reason": "render_preview is a host stub in this environment",
            "plan_valid": not errors,
            "structural_errors": errors,
            "render_path": self.last_render_path,
        }

    def verify(self, render_path: str | None = None) -> dict[str, Any]:
        """Run deterministic plan metrics, or full verification for a real render.

        Args:
            render_path: Optional rendered MP4 path; when present, ``verify_render`` runs.

        Returns:
            A verifier-style report for the in-memory plan or the rendered file.
        """
        self._ensure_music_layer()
        plan = self.build_plan()
        beats = self.beats
        events = list(self.events)
        if render_path and Path(render_path).is_file():
            with tempfile.TemporaryDirectory(prefix="vei_agent_plan_") as temp_dir:
                plan_path = Path(temp_dir) / "plan.json"
                plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
                return verify_render(plan_path, render_path, events=events, beats=beats)
        structural_errors = validate_plan_structure(plan, self.evidence, self.music)
        cuts = _cut_times(plan)
        cut_errors = [
            error
            for error in (_nearest_beat_error_ms(cut, beats) for cut in cuts)
            if error is not None
        ]
        max_speed, kill_details = _impact_details(plan, events, beats)
        coverage = _impact_coverage(plan, _kill_events(events), 3)
        kill_errors = [
            float(detail["beat_err_ms"])
            for detail in kill_details
            if detail.get("beat_err_ms") is not None
        ]
        return {
            "passed": not structural_errors,
            "structural_errors": structural_errors,
            "metrics": {
                "cut_beat_err_ms": round(sum(cut_errors) / len(cut_errors), 3) if cut_errors else None,
                "kill_beat_err_ms": (
                    round(sum(kill_errors) / len(kill_errors), 3) if kill_errors else None
                ),
                "max_speed_on_impact": round(max_speed, 6) if max_speed is not None else None,
                "impact_coverage": coverage["count"],
                "impact_coverage_total": coverage["total"],
            },
            "details": {"kills": kill_details, "cuts": cuts},
        }

    def finalize(self) -> dict[str, Any]:
        """Return the accumulated edit plan for the agent loop.

        Returns:
            The current plan object.
        """
        return {"ok": True, "plan": self.build_plan()}

    def build_plan(self) -> dict[str, Any]:
        """Assemble the accumulated layers into a VCE edit plan.

        Returns:
            A schema-shaped plan with video/music assets and deterministic output settings.
        """
        self._ensure_music_layer()
        assets = [
            {
                "id": self.video_asset_id,
                "path": str(self.video_path.resolve()),
                "kind": "video",
            }
        ]
        if any(str(layer.get("asset_id")) == "music" for layer in self.layers):
            assets.append(
                {
                    "id": "music",
                    "path": str(self.music_path.resolve()),
                    "kind": "audio",
                }
            )
        return {
            "schema_version": "0.1.0",
            "output": {
                "width": self.width,
                "height": self.height,
                "fps": round(self.fps, 6),
                "duration_seconds": round(self.duration, 6),
                "pixel_format": "yuv420p",
                "background": "#000000",
            },
            "assets": assets,
            "layers": sorted(
                (dict(layer) for layer in self.layers),
                key=lambda layer: (int(layer.get("z_order") or 0), float(layer.get("in") or 0.0)),
            ),
            "vei": {"video_id": self.video_asset_id},
        }


__all__ = [
    "DEFAULT_LIMIT",
    "FLASH_MAX_OPACITY",
    "FLASH_MAX_SECONDS",
    "KILL_EVENT_KINDS",
    "OPENING_MAX_SPEED",
    "OPENING_PREFERRED_SPEED",
    "EditToolbox",
    "ToolError",
]
