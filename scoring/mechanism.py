"""Observable plan expression, replanning, and intervention outcome scoring (X1/X2/X3)."""
from __future__ import annotations

import re

from .strip_ack import dec, expected_ack

NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?!\d)")
TIME_CUE = re.compile(
    r"第|秒|目标|计划|下次|下一个|\b(?:second|seconds|target|targets|plan|next)\b",
    re.I,
)


def plan_values(text: str) -> list[float]:
    """Extract numeric target timestamps from a commitment or replanning utterance."""
    if not TIME_CUE.search(text):
        return []
    values = dec(text)
    if not values:
        values = [float(x) for x in NUM.findall(text)]
    return values


def expressed_plan(doc: dict, text: str, turn_time: float | None = None) -> dict:
    """Check whether ``text`` expresses a temporal plan and matches expected gold targets."""
    values = plan_values(text)
    t_ref = doc["mark_decode_t"] if turn_time is None else turn_time
    expected = expected_ack(doc, t_ref, planned=True)
    expected = [] if expected is None else expected
    exact = (
        bool(expected)
        and len(values) >= len(expected)
        and all(abs(a - b) < 1e-6 for a, b in zip(values[-len(expected):], expected))
    )
    return {"present": bool(values), "exact": exact, "values": values, "expected": expected}


def replanning(doc: dict, events: list[tuple[float, str]], prefill_times=()) -> dict:
    """Detect whether the model emitted subsequent time-plan statements after the request."""
    excluded = {float(x) for x in prefill_times} | {float(doc["mark_decode_t"])}
    statements = [
        {"time": t, "text": x, "values": plan_values(x)}
        for t, x in events
        if t is not None
        and float(t) > float(doc["mark_decode_t"])
        and float(t) not in excluded
        and plan_values(x)
    ]
    return {"replanned": bool(statements), "statements": statements}


def classify_intervention(
    real_time: float,
    plan_time: float,
    label: str,
    events: list[tuple[float, str]],
    epsilon: float = 1e-6,
) -> dict:
    """Classify a shifted-plan intervention outcome into disjoint categories.

    Returns ``plan_only``, ``true_only``, ``both``, ``neither``, or ``other``,
    plus plan-following rate (``PFR``) and ``corrected`` indicators.
    """
    if abs(real_time - plan_time) <= epsilon:
        return {"eligible_modified_target": False, "category": "unchanged_target"}
    norm_label = str(label).casefold()
    times = [
        float(t)
        for t, text in events
        if str(text).strip().strip("。.!").casefold() == norm_label
    ]
    true_hit = any(abs(t - real_time) <= epsilon for t in times)
    plan_hit = any(abs(t - plan_time) <= epsilon for t in times)
    other = any(abs(t - real_time) > epsilon and abs(t - plan_time) > epsilon for t in times)
    category = (
        "other"
        if other
        else "both"
        if (true_hit and plan_hit)
        else "true_only"
        if true_hit
        else "plan_only"
        if plan_hit
        else "neither"
    )
    return {
        "eligible_modified_target": True,
        "category": category,
        "PFR": category in {"plan_only", "both"},
        "corrected": category == "true_only",
    }


def user_update_success(
    new_time: float,
    old_time: float,
    label: str,
    events: list[tuple[float, str]],
    epsilon: float = 1e-6,
) -> bool:
    """Return True iff the model fires on ``new_time`` and stays silent on superseded ``old_time``."""
    norm_label = str(label).casefold()
    times = [
        float(t)
        for t, text in events
        if str(text).strip().strip("。.!").casefold() == norm_label
    ]
    return any(abs(t - new_time) <= epsilon for t in times) and not any(
        abs(t - old_time) <= epsilon for t in times
    )
