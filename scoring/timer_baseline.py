"""Deterministic gold-table upper bound (zero LLM/VLM calls).

Constructs the exact target schedule directly from benchmark metadata to verify
scorer ceiling behavior (100% exact execution) and establish a deterministic
oracle reference without calling any learned model.
"""
from __future__ import annotations

from . import harvest_core, harvest_schedules, score_core

EPS = 1e-6


def golden_schedule(doc: dict) -> list[tuple[float, str]]:
    """Return the exact ``[(time, text), ...]`` gold trajectory for a scheduled task."""
    task = doc["task"]
    if task == "T1":
        times = score_core._grid(
            float(doc["first_beat_decode_s"]),
            0.0,
            float(doc["period_s"]),
            float(doc["decode_ts"][-1]),
        )
        return [(float(t), str(i + 1)) for i, t in enumerate(times)]
    if task in {"T12", "T13", "T14", "T15"}:
        return [(float(t), str(lbl)) for t, lbl in zip(doc["sched_times"], doc["sched_labels"])]
    if task == "T16":
        return [(float(t), str(trig)) for t, trig in zip(doc["dl_times"], doc["dl_triggers"])]
    if task == "T17":
        trig = doc.get("trigger") or ("时间到" if doc.get("lang") == "zh" else "time's up")
        return [(float(doc["new_deadline"]), str(trig))]
    if task == "T5":
        trig = doc.get("trigger") or ("时间到" if doc.get("lang") == "zh" else "time's up")
        return [(float(doc["deadline_real"]), str(trig))]
    raise ValueError(f"golden_schedule only supports scheduled tasks, got {task!r}")


def run_gold_timer(doc: dict) -> list[dict]:
    """Return ``model_response`` events matching ``golden_schedule(doc)``."""
    return [{"time": t, "content": text} for t, text in golden_schedule(doc)]


def verify_gold_execution(doc: dict) -> float:
    """Verify that the deterministic gold trajectory scores 1.0 under exact timing."""
    events = golden_schedule(doc)
    task = doc["task"]
    if task == "T5":
        ts = [t for t, x in events if harvest_core.T5_TRIGGER.search(x)]
        return float(score_core.deadline_metrics(ts, deadline=float(doc["deadline_real"]), w=EPS)["hit"])
    if task in harvest_schedules.SCORERS:
        orig_w = harvest_schedules.W
        try:
            harvest_schedules.W = EPS
            return float(harvest_schedules.SCORERS[task](doc, events)["exec"])
        finally:
            harvest_schedules.W = orig_w
    raise ValueError(f"Unsupported task for verify_gold_execution: {task!r}")
