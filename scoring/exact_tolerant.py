"""Unified StreamClock exact-frame and tolerant scorer.

Combines:
- Ack & trailing-commitment stripping (`strip_ack.rewrite`),
- Explicit T4 last-visible-frame gold anchoring (+1/fps: +1.0 s at 1 fps, +0.5 s at 2 fps),
- Virtual `<|round_start|>` markers on `inject_times` when an adapter does not emit them,
- Merged anchored T1 (phi=0 strict execution & beat F1) alongside phase-free BeatF1,
- Re-entrant exact (zero-tolerance, EPS=1e-6) and tolerant scoring modes.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import copy
import math
from typing import Any

from . import harvest_core
from . import harvest_extended
from . import harvest_schedules
from . import score_core
from .strip_ack import rewrite
from .t1_anchored import summarize_t1_rows

EPS = 1e-6
CORE_TASKS = frozenset({"T1", "T2", "T3", "T4", "T5", "T8", "T9", "T10", "T11"})
SCHEDULE_TASKS = frozenset(harvest_schedules.NEW)


def apply_t4_last_visible_gold(rows: list[dict]) -> list[dict]:
    """Shift stored T4 first-invisible-frame gold to the last visible frame (+1/fps)."""
    out = []
    for row in rows:
        if row["doc"]["task"] != "T4":
            out.append(row)
            continue
        doc = copy.deepcopy(row["doc"])
        shift = float(doc.get("t4_last_visible_offset_s", 1.0 if doc["arm"] == "N" else 0.5))
        for field in ("value_real", "value_declared"):
            if field in doc and float(doc[field]) >= 0:
                doc[field] = round(float(doc[field]) + shift, 6)
        doc["t4_gold_anchor_applied"] = "last_visible_frame"
        out.append({**row, "doc": doc})
    return out


def ensure_round_markers(row: dict) -> dict:
    """Insert virtual ``<|round_start|>`` markers before ``inject_times`` if absent.

    Ensures multi-turn tasks (such as T8) select the final turn consistently across
    adapters that do not emit explicit round-delimiter tokens.
    """
    mr = row.get("model_response")
    doc = row.get("doc") or {}
    inject_times = doc.get("inject_times") or []
    if not isinstance(mr, list) or not inject_times:
        return row
    if any(isinstance(e, dict) and str(e.get("content", "")).strip() == "<|round_start|>" for e in mr):
        return row
    inj_sorted = sorted(float(t) for t in inject_times)
    out = []
    ptr = 0
    for entry in mr:
        if isinstance(entry, dict) and entry.get("time") is not None:
            t = float(entry["time"])
            while ptr < len(inj_sorted) and inj_sorted[ptr] <= t + EPS:
                out.append({"time": inj_sorted[ptr], "content": "<|round_start|>"})
                ptr += 1
        out.append(entry)
    while ptr < len(inj_sorted):
        out.append({"time": inj_sorted[ptr], "content": "<|round_start|>"})
        ptr += 1
    return {**row, "model_response": out}


def _strict_ack(doc: dict, sp: list[tuple[float, str]], mark: float, has_scoreable_content):
    if not sp:
        return sp, 0
    t, text = sp[0]
    if (
        t > mark + 1.0 + EPS
        or harvest_schedules.NO_ACK_CLAUSE.search(harvest_schedules._instruction_at(doc, mark))
        or has_scoreable_content(text)
    ):
        return sp, 0
    return sp[1:], 1


def _strict_event(doc: dict, evs: list[tuple[float, str]]) -> dict:
    mark, es = float(doc["mark_decode_t"]), float(doc["event_start_s"])
    visible = [float(t) for t in doc.get("decode_ts", ()) if float(t) >= es - EPS]
    fv = min(visible) if visible else float(doc["first_visible_s"])
    sp = [(t, x) for t, x in harvest_schedules._speech(evs) if t >= mark - EPS]
    answer_sp, ack_ignored = _strict_ack(
        doc, sp, mark, lambda text: harvest_schedules.parse_seconds(text) is not None
    )
    if not answer_sp:
        return {
            "onset_hit": 0.0,
            "value_hit": 0.0,
            "exec": 0.0,
            "early": 0.0,
            "spoke": 1.0 if sp else 0.0,
            "first_delay": None,
            "ack_ignored": ack_ignored,
        }
    t0, x0 = answer_sp[0]
    onset = 1.0 if abs(t0 - fv) <= EPS else 0.0
    val = harvest_schedules.parse_seconds(x0)
    value = 1.0 if (val is not None and abs(float(val) - fv) <= EPS) else 0.0
    return {
        "onset_hit": onset,
        "value_hit": value,
        "exec": 1.0 if (onset and value) else 0.0,
        "early": 1.0 if t0 < fv - EPS else 0.0,
        "spoke": 1.0,
        "first_delay": t0 - fv,
        "ack_ignored": ack_ignored,
    }


@contextmanager
def _scoring_mode(mode: str):
    """Temporarily configure exact vs tolerant windows and clean small-probe null handling."""
    if mode not in ("exact", "tolerant"):
        raise ValueError(f"Unsupported scoring mode: {mode!r} (expected 'exact' or 'tolerant')")

    orig_tol = score_core.tolerance
    orig_cv_floor = score_core.cv_floor
    orig_beat = harvest_core.beat_metrics
    orig_deadline = harvest_core.deadline_metrics
    orig_w = harvest_schedules.W
    orig_ack = harvest_schedules._without_contract_ack
    orig_event = harvest_schedules.score_event
    orig_scorers_t19 = harvest_schedules.SCORERS.get("T19")
    orig_sched_mean = harvest_schedules._mean

    def nullable_floor(golds, **kwargs):
        return (None, None) if len(golds) < 4 else orig_cv_floor(golds, **kwargs)

    def nullable_mean(values):
        mean = orig_sched_mean(values)
        return float("nan") if mean is None else mean

    try:
        score_core.cv_floor = nullable_floor
        harvest_schedules._mean = nullable_mean
        if mode == "exact":
            score_core.tolerance = lambda gold: EPS
            harvest_core.beat_metrics = lambda *a, **k: orig_beat(*a, **{**k, "w": EPS})
            harvest_core.deadline_metrics = lambda *a, **k: orig_deadline(*a, **{**k, "w": EPS})
            harvest_schedules.W = EPS
            harvest_schedules._without_contract_ack = _strict_ack
            harvest_schedules.score_event = _strict_event
            harvest_schedules.SCORERS["T19"] = _strict_event
        yield
    finally:
        score_core.tolerance = orig_tol
        score_core.cv_floor = orig_cv_floor
        harvest_core.beat_metrics = orig_beat
        harvest_core.deadline_metrics = orig_deadline
        harvest_schedules.W = orig_w
        harvest_schedules._without_contract_ack = orig_ack
        harvest_schedules.score_event = orig_event
        if orig_scorers_t19 is not None:
            harvest_schedules.SCORERS["T19"] = orig_scorers_t19
        harvest_schedules._mean = orig_sched_mean


def _serializable(scores: dict) -> dict[str, Any]:
    return {f"{task}|{arm}": value for (task, arm), value in sorted(scores.items())}


def _sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def score_rows(
    rows: list[dict],
    *,
    mode: str = "exact",
    drop_ack: bool = True,
    t4_last_visible: bool = True,
    include_languages: tuple[str, ...] = ("all", "en", "zh"),
) -> dict[str, Any]:
    """Score StreamClock prediction rows under exact-frame or tolerant timing.

    Parameters
    ----------
    rows:
        List of ``{"doc": ..., "model_response": [{"time": float, "content": str}, ...]}`` records.
    mode:
        ``"exact"`` (zero tolerance, ``EPS=1e-6``) or ``"tolerant"`` (official tolerances).
    drop_ack:
        Strip instruction-slot acknowledgments and trailing commitment clauses before action scoring.
    t4_last_visible:
        Apply the explicit ``+1/fps`` last-visible-frame gold offset for ``T4`` (default ``True``).
    """
    preprocessed = []
    removed_spans = []
    for row in rows:
        marked = ensure_round_markers(row)
        cleaned, removed = rewrite(marked, drop_ack=drop_ack)
        preprocessed.append(cleaned)
        if removed:
            removed_spans.append({
                "item_id": cleaned["doc"].get("item_id"),
                "task": cleaned["doc"].get("task"),
                "removed": removed,
            })

    scoring_rows = apply_t4_last_visible_gold(preprocessed) if t4_last_visible else preprocessed

    scores_by_lang: dict[str, Any] = {}
    with _scoring_mode(mode):
        for lang in include_languages:
            subset = scoring_rows if lang == "all" else [r for r in scoring_rows if r["doc"].get("lang") == lang]
            core_sub = [r for r in subset if r["doc"]["task"] in CORE_TASKS]
            sched_sub = [r for r in subset if r["doc"]["task"] in SCHEDULE_TASKS]
            t1_sub = [r for r in subset if r["doc"]["task"] == "T1"]

            core_res = _serializable(harvest_extended.score_all(core_sub)) if core_sub else {}
            sched_res = _serializable(harvest_schedules.harvest(sched_sub)) if sched_sub else {}
            t1_anc = summarize_t1_rows(t1_sub, w=EPS) if t1_sub else {}

            # Merge anchored T1 fields directly onto T1 cells so exact T1 strict execution is first-class
            for key, anc_val in t1_anc.items():
                if key in core_res:
                    core_res[key]["phase_free_beat_f1"] = core_res[key].get("score")
                    core_res[key]["anchored"] = anc_val
                    if mode == "exact":
                        core_res[key]["primary_metric"] = "anchored_strict_execution"
                        core_res[key]["primary_score"] = anc_val["anchored_strict_execution_pct"]
                    else:
                        core_res[key]["primary_metric"] = "phase_free_beat_f1"
                        core_res[key]["primary_score"] = core_res[key].get("score")

            scores_by_lang[lang] = {
                "T1-T11": core_res,
                "T12-T19": sched_res,
                "T1_anchored": t1_anc,
            }

    return _sanitize_finite({
        "schema": "streamclock.score/v1",
        "mode": mode,
        "drop_ack": drop_ack,
        "t4_gold_anchor": "last_visible_frame (+1/fps)" if t4_last_visible else "first_invisible_frame (stored)",
        "rows": len(rows),
        "rows_with_stripped_ack_or_clause": len(removed_spans),
        "language_counts": dict(Counter(r["doc"].get("lang", "unknown") for r in rows)),
        "scores": scores_by_lang,
    })


def score_streamclock_suite(
    rows: list[dict],
    *,
    drop_ack: bool = True,
    t4_last_visible: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute both ``exact`` and ``tolerant`` reports in a single call."""
    return {
        "exact": score_rows(rows, mode="exact", drop_ack=drop_ack, t4_last_visible=t4_last_visible),
        "tolerant": score_rows(rows, mode="tolerant", drop_ack=drop_ack, t4_last_visible=t4_last_visible),
    }
