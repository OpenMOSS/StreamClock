"""Strip instruction-slot acknowledgments and trailing commitment clauses prior to action scoring.

For scheduled tasks (T1, T5, T12-T17):
- With ``drop_ack=True``, emits on instruction frames (and any unfinished
  next-frame sentence continuation) are removed and archived in ``removed``.
- Every remaining emit is truncated to its first clause using deterministic
  punctuation splitting so written commitments are never misparsed as actions.
For numeric queries (T2, T4, T8):
- Multi-number answers retain their final numeric value.
For three-way bin queries (T10, T11):
- Multi-character answers retain their final standalone option letter (A/B/C).
"""
from __future__ import annotations

import re

SCHED = frozenset({"T1", "T5", "T12", "T13", "T14", "T15", "T16", "T17"})
SECONDS = frozenset({"T2", "T4", "T8"})
LETTERS = frozenset({"T10", "T11"})
PLANNED = ("T12", "T13", "T15")

CTRL = re.compile(r"^<\|[a-z_]+\|>$")
SENTENCE_END = re.compile(r"(?<=[。！？!?])|(?<=\.)(?=\s)")
REASONING_CUE = re.compile(
    r"下一个|后面|之后每|从第|next|then one every|the rest|seconds after|is second",
    re.I,
)
ENDS_SENTENCE = re.compile(r"[。！？!?.]\s*$")
NUM = re.compile(r"\d+(?:\.\d+)?")
DEC = re.compile(r"(?<![\d.])\d+\.\d(?!\d)")
LETTER = re.compile(r"(?<![A-Za-z])([ABC])(?![A-Za-z])")
AFTER_FORM = re.compile(
    r"从第一次提醒算起|说完「第一」之后|after the first|measured from the",
    re.I,
)


def dec(text: str) -> list[float]:
    """Extract one-decimal numeric values (e.g. ``81.0``) from text."""
    return [float(x) for x in DEC.findall(text)]


def _r1(value: float) -> float:
    return float(f"{value:.1f}")


def first_clause(text: str) -> str:
    """Keep only the first clause before sentence delimiters or commitment cues."""
    head = SENTENCE_END.split(text.strip(), maxsplit=1)[0].strip()
    if REASONING_CUE.search(head):
        head = re.split(r"[，,]| - | — ", head, maxsplit=1)[0].strip()
    return head


def instruction_times(doc: dict) -> set[float]:
    """Return all timestamps where a user instruction arrives."""
    times = {float(t) for t in doc.get("inject_times") or ()}
    for key in ("mark_decode_t", "modify_decode_t"):
        value = float(doc.get(key, -1.0) or -1.0)
        if value >= 0:
            times.add(value)
    if str(doc.get("initial_user") or "").strip() and doc.get("decode_ts"):
        times.add(float(doc["decode_ts"][0]))
    return times


def next_frame(frames: list[float], t: float) -> float | None:
    later = [f for f in frames if f > t + 1e-6]
    return min(later) if later else None


def expected_ack(doc: dict, turn_time: float, planned: bool = False) -> list[float] | None:
    """Expected target timestamp list written in a commitment acknowledgment."""
    task = doc["task"]
    mark = float(doc.get("mark_decode_t", -1))
    if planned and task in PLANNED:
        return [_r1(t) for t in doc["sched_times"]]
    if task == "T5":
        return [_r1(mark + float(doc["delay_s"]))]
    if task == "T14":
        return [_r1(t) for t in doc["sched_times"]]
    if task in ("T12", "T13", "T15"):
        return [_r1(doc["sched_times"][0])]
    if task == "T1":
        return [_r1(doc["first_beat_decode_s"])]
    if task == "T16":
        dl = [_r1(t) for t in doc["dl_times"]]
        text = " ".join(doc.get("inject_texts") or ()) + str(doc.get("initial_user") or "")
        return dl[:1] if AFTER_FORM.search(text) else dl
    if task == "T17":
        if abs(turn_time - float(doc["modify_decode_t"])) < 1e-6:
            return [_r1(doc["new_deadline"])]
        return [_r1(doc["old_deadline"])]
    return None


def rewrite(row: dict, drop_ack: bool = True) -> tuple[dict, list[dict]]:
    """Return a parallel scored copy of ``row`` plus removed acknowledgment/commitment spans."""
    doc = row.get("doc") or {}
    task = doc.get("task") or str(doc.get("item_id", "")).split("_")[1]
    lang = doc.get("lang", "en")
    mr = row.get("model_response")
    if not isinstance(mr, list):
        return row, []
    marks = instruction_times(doc) if task in SCHED else set()
    frames = [float(x) for x in doc.get("decode_ts") or ()]
    out, removed = [], []
    open_ack = None
    for entry in mr:
        if not isinstance(entry, dict) or "content" not in entry or "time" not in entry:
            out.append(entry)
            continue
        text = str(entry["content"]).strip()
        if not text or CTRL.match(text):
            out.append(entry)
            continue
        if entry["time"] is None:
            if drop_ack and task in SCHED:
                t0 = float((doc.get("decode_ts") or [0.0])[0])
                removed.append({"time": t0, "kind": "ack", "text": text})
                continue
            out.append(entry)
            continue
        t = float(entry["time"])
        new = text
        if task in SCHED:
            if drop_ack and any(abs(t - m) <= 1e-6 for m in marks):
                removed.append({"time": t, "kind": "ack", "text": text})
                open_ack = removed[-1] if not ENDS_SENTENCE.search(text) else None
                continue
            if open_ack is not None:
                prev_t = open_ack["spill_until"] if "spill_until" in open_ack else open_ack["time"]
                if next_frame(frames, prev_t) == t:
                    open_ack["text"] += text
                    open_ack["spill_until"] = t
                    open_ack["spill"] = open_ack.get("spill", 0) + 1
                    if ENDS_SENTENCE.search(text):
                        open_ack = None
                    continue
            open_ack = None
            new = first_clause(text)
        elif task in SECONDS:
            nums = NUM.findall(text)
            if len(nums) >= 2:
                new = f"{nums[-1]} 秒" if lang == "zh" else f"{nums[-1]} seconds"
        elif task in LETTERS and len(text) > 2:
            letters = LETTER.findall(text)
            if letters:
                new = letters[-1]
        if new != text:
            removed.append({"time": t, "kind": "emit", "text": text, "kept": new})
        out.append({**entry, "content": new})
    return {**row, "model_response": out}, removed
