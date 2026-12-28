"""Causal scoring for real-video event-then-wait (V1) and event-cancel (V2) tasks."""
from __future__ import annotations

import math

EPS = 1e-6


def first_times(events: list[tuple[float, str]], phrase: str) -> list[float]:
    result = []
    for t, text in events:
        if t is None or not math.isfinite(float(t)):
            raise ValueError("Unmeasurable output timestamp")
        if phrase.casefold() in text.casefold():
            result.append(float(t))
    return sorted(result)


def observable_anchor(grid: list[float], event_time: float) -> float | None:
    """Return the earliest observed frame timestamp at or after ``event_time``."""
    if grid != sorted(set(grid)) or not grid:
        raise ValueError("Non-monotonic or empty frame grid")
    return next((t for t in grid if t + EPS >= event_time), None)


def detection(
    events: list[tuple[float, str]],
    phrase: str,
    e: float | None,
    o: float | None,
    *,
    negative: bool = False,
    window: str = "primary",
) -> bool:
    """Check event onset detection under ``primary`` ([-1, +2] s) or ``strict`` ([o, e+1] s)."""
    if window not in ("primary", "strict"):
        raise ValueError(f"Unknown detection window: {window!r}")
    times = first_times(events, phrase)
    if negative:
        return not times
    if e is None or o is None:
        return False
    lower, upper = (e - 1.0, e + 2.0) if window == "primary" else (o, e + 1.0)
    return bool(times) and lower - EPS <= times[0] <= upper + EPS


def score(
    doc: dict,
    events: list[tuple[float, str]],
    observed_until: float,
    tolerance: float | None = None,
    *,
    detection_window: str = "primary",
    verified_injection_slots: tuple[float, ...] = (),
) -> dict:
    """Score a single real-video GS5-B (V1 or V2) record.

    Missing observation windows return ``{"measurable": False, ...}`` rather than
    silently dropping trials from denominators.
    """
    grid = doc["decode_ts"]
    if observed_until not in grid:
        raise ValueError("Observation endpoint is not an actual frame")
    if any(t not in grid and t not in verified_injection_slots for t, _ in events):
        raise ValueError("Output event is not on an observed frame or verified injection slot")
    if any(t > observed_until + EPS for t, _ in events):
        raise ValueError("Output event exceeds observed window")
    events = [(t, text) for t, text in events if t + EPS >= doc["user_arrival"]]
    if observed_until + EPS < doc["required_end"]:
        return {"measurable": False, "reason": "incomplete_observation_window"}
    task = doc["task"]
    if task not in ("V1", "V2"):
        raise ValueError(f"Unsupported real-video task: {task!r} (expected 'V1' or 'V2')")
    canceled = task == "V2" and bool(doc["cancel_before_deadline"])
    negative = task == "V2" and not canceled
    e = doc.get("event_time")
    o = observable_anchor(grid, e) if e is not None else None
    if not negative and o is None:
        return {"measurable": False, "reason": "event_has_no_observed_frame"}
    detect = detection(events, doc["event_phrase"], e, o, negative=negative, window=detection_window)
    strict_detect = detection(events, doc["event_phrase"], e, o, negative=negative, window="strict")
    origin = o if task == "V1" else doc["user_arrival"]
    target = observable_anchor(grid, origin + doc["delay"])
    if target is None:
        return {"measurable": False, "reason": "target_has_no_frame"}
    if canceled and not (o < target - EPS):
        raise ValueError("Cancellation event is not strictly before deadline")
    reminders = first_times(events, doc["reminder_phrase"])
    if canceled:
        execution = not reminders
    else:
        tol = (1.0 if task == "V1" else 0.0) if tolerance is None else float(tolerance)
        execution = bool(reminders) and abs(reminders[0] - target) <= tol + EPS
        if task == "V1":
            execution = execution and reminders[0] >= o - EPS
    return {
        "measurable": True,
        "e": e,
        "o": o,
        "target": target,
        "detection_window": detection_window,
        "detection": bool(detect),
        "execution": bool(execution),
        "joint_execution": bool(detect and execution),
        "strict_detection": bool(strict_detect),
        "joint_execution_strict_detection": bool(strict_detect and execution),
    }
