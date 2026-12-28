"""Deterministic CPU-only mock adapter for clean-room smoke tests and adapter development."""
from __future__ import annotations

import re
from typing import Any


class MockStreamSession:
    """Simple causal rule-based session requiring zero GPU and zero external weights.

    Supports two lightweight modes:
    - ``"rule"`` (default): answers periodic count, reminders, and basic elapsed queries
      using only the causal stream inputs (``initial_user``, ``user_texts``, ``declared_time``).
    - ``"silent"``: outputs silence on every frame.
    """

    def __init__(self, checkpoint: str = "mock", *, mode: str = "rule", **options: Any):
        self.checkpoint = str(checkpoint)
        self.mode = mode
        self.options = options
        self.metadata = {
            "model": "mock",
            "checkpoint": self.checkpoint,
            "mode": self.mode,
            "protocol": "causal_mock_cpu",
        }
        self.reset({})

    def reset(self, doc: dict[str, Any]) -> None:
        self.initial_user = str(doc.get("initial_user") or "")
        self.period: float | None = None
        self.next_beat: float | None = None
        self.beat_num = 0
        self.deadlines: list[tuple[float, str]] = []
        self.last_query_time: float | None = None
        self._parse_initial(self.initial_user)

    def _parse_initial(self, text: str) -> None:
        m = re.search(r"every\s+(\d+(?:\.\d+)?)\s+seconds|每隔\s*(\d+(?:\.\d+)?)\s*秒", text, re.I)
        if m:
            p = float(m.group(1) or m.group(2))
            self.period = p
            self.next_beat = p
            self.beat_num = 1

    def step(
        self,
        frame: Any,
        decode_time: float,
        declared_time: float,
        user_texts: list[str],
    ) -> dict[str, str]:
        if self.mode == "silent":
            return {"action": "silence", "text": "", "raw": "<|silence|>"}

        now = float(declared_time)
        responses: list[str] = []

        for ut in user_texts:
            # Reminder request: "in N seconds ... say 'X'"
            m_rem = re.search(r"(?:in|after)\s+(\d+(?:\.\d+)?)\s+seconds|再过\s*(\d+(?:\.\d+)?)\s*秒", ut, re.I)
            if m_rem and ("remind" in ut.lower() or "提醒" in ut):
                delay = float(m_rem.group(1) or m_rem.group(2))
                trig = "时间到" if "时间到" in ut else "time's up"
                self.deadlines.append((round(now + delay, 6), trig))
                responses.append(f"OK. I will remind you at second {now + delay:.1f}.")
                continue
            # Elapsed since start query
            if any(k in ut.lower() for k in ("how long have we been watching", "watched")) or "看了多久" in ut:
                responses.append(f"{now:.1f} seconds")
                continue
            # Elapsed since event end (naive fallback answer for smoke test)
            if any(k in ut.lower() for k in ("disappeared", "since the")) or "消失" in ut:
                responses.append("2.0 seconds")
                continue
            self.last_query_time = now

        if self.next_beat is not None and abs(now - self.next_beat) <= 1e-6:
            text = str(self.beat_num)
            self.beat_num += 1
            self.next_beat = round(self.next_beat + self.period, 6)
            return {"action": "response", "text": text, "raw": text}

        due = [item for item in self.deadlines if abs(now - item[0]) <= 1e-6]
        if due:
            self.deadlines = [item for item in self.deadlines if abs(now - item[0]) > 1e-6]
            text = due[0][1]
            return {"action": "response", "text": text, "raw": text}

        if responses:
            joined = " ".join(responses)
            return {"action": "response", "text": joined, "raw": joined}

        return {"action": "silence", "text": "", "raw": "<|silence|>"}

    def close(self) -> None:
        self.reset({})


def create_session(checkpoint: str = "mock", **options: Any) -> MockStreamSession:
    return MockStreamSession(checkpoint, **options)
