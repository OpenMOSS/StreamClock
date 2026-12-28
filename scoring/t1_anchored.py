"""Anchored T1 (Periodic Count) scoring with fixed phase phi = 0.

Strict execution requires:
1. Every gold beat on its exact anchored decision slot (t = first, first + period, ... <= span),
2. Exact consecutive bare integer labels 1..K in order,
3. Zero extra non-control speech emits anywhere in the post-preprocessed stream.
"""
from __future__ import annotations

import statistics

from . import harvest_core as harvest
from . import score_core as core

EPS = 1e-6


def anchored(
    events: list[tuple[float, str]],
    *,
    period: float,
    first: float,
    span: float,
    w: float = EPS,
) -> dict:
    """Compute phase-anchored (phi=0) T1 beat F1 and strict execution."""
    gold = core._grid(first, 0.0, period, span)
    if not gold or period <= 2 * w:
        raise ValueError(f"Invalid anchored T1 grid: first={first}, period={period}, span={span}, w={w}")
    speech = sorted(events, key=lambda x: x[0])
    beats = [
        (t, int(harvest.BARE_NUM.match(text).group(1)))
        for t, text in speech
        if harvest.BARE_NUM.match(text)
    ]
    times = [t for t, _ in beats]
    matched = core._greedy_match(times, gold, w)
    precision = matched / len(times) if times else 0.0
    recall = matched / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    timing = len(times) == len(gold) and all(abs(t - g) <= w for t, g in zip(times, gold))
    labels = len(beats) == len(gold) and all(label == i + 1 for i, (_, label) in enumerate(beats))
    no_extra = len(speech) == len(gold) and len(beats) == len(speech)
    strict = bool(timing and labels and no_extra)
    return {
        "gold_times": gold,
        "gold_labels": list(range(1, len(gold) + 1)),
        "numeric_events": [{"time": t, "label": label} for t, label in beats],
        "n_pred": len(times),
        "n_gold": len(gold),
        "matched": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "strict_execution": int(strict),
        "timing_complete": int(timing),
        "labels_complete": int(labels),
        "no_extra_speech": int(no_extra),
        "n_speech": len(speech),
        "nonnumeric_speech": len(speech) - len(beats),
        "first_delay": (times[0] - first) if times else None,
    }


def summarize_t1_rows(rows: list[dict], *, w: float = EPS) -> dict[str, dict]:
    """Aggregate anchored T1 metrics by arm (``T1|N``, ``T1|R``, ...)."""
    by_arm: dict[str, list[dict]] = {}
    for row in rows:
        doc = row["doc"]
        if doc["task"] != "T1":
            continue
        events = harvest.events_of(row)
        res = anchored(
            events,
            period=float(doc["period_s"]),
            first=float(doc["first_beat_decode_s"]),
            span=float(doc["decode_ts"][-1]),
            w=w,
        )
        by_arm.setdefault(doc["arm"], []).append(res)

    out: dict[str, dict] = {}
    for arm, items in sorted(by_arm.items()):
        delays = [x["first_delay"] for x in items if x["first_delay"] is not None]
        out[f"T1|{arm}"] = {
            "n": len(items),
            "anchored_strict_execution_pct": round(100.0 * statistics.mean(x["strict_execution"] for x in items), 2),
            "anchored_beat_f1_pct": round(100.0 * statistics.mean(x["f1"] for x in items), 2),
            "anchored_precision_pct": round(100.0 * statistics.mean(x["precision"] for x in items), 2),
            "anchored_recall_pct": round(100.0 * statistics.mean(x["recall"] for x in items), 2),
            "first_delay_valid": len(delays),
            "first_delay_median_s": statistics.median(delays) if delays else None,
        }
    return out
