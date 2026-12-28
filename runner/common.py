"""StreamClock causal frame/user transport. Model sessions never receive future questions or gold fields."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "eval_data/main/streamclock_main_v3n.jsonl"
ADAPTERS_ROOT = Path(__file__).resolve().parent / "adapters"

BUILTIN_ADAPTERS = {
    "mock": "mock",
    "moss_vl_realtime": "moss_vl_realtime",
    "onestreamer": "onestreamer",
    "videochat3": "videochat3",
    "aura": "aura",
    "joyai": "joyai",
}
RESET_FIELDS = ("system", "initial_user", "fps_nominal")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_video_path(video_path: str | Path, media_root: Path | None = None) -> Path:
    p = Path(video_path)
    if p.is_absolute():
        return p
    if media_root is not None:
        return (media_root / p).resolve()
    return (REPO_ROOT / p).resolve()


def load_adapter(name: str):
    """Load a built-in adapter by name or a custom ``module.path`` adapter."""
    key = name.lower()
    if key in BUILTIN_ADAPTERS:
        path = ADAPTERS_ROOT / BUILTIN_ADAPTERS[key] / "adapter.py"
        mod_name = f"streamclock_adapter_{key}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load built-in adapter: {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(name)


def validate_doc(doc: dict) -> None:
    ts, clock = doc["decode_ts"], doc["declared_ts"]
    if not isinstance(ts, list) or not isinstance(clock, list) or not ts or len(ts) != len(clock):
        raise ValueError(f"{doc.get('item_id')}: empty or unequal frame grids")

    def finite_numbers(values):
        return all(
            isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t)
            for t in values
        )

    if not finite_numbers([*ts, *clock]):
        raise ValueError("nonfinite or nonnumeric frame timestamp")
    if ts[0] < 0 or any(a >= b for a, b in zip(ts, ts[1:])):
        raise ValueError("decode_ts must be nonnegative and strictly increasing")
    it, text = doc.get("inject_times", []), doc.get("inject_texts", [])
    if (
        not isinstance(it, list)
        or not isinstance(text, list)
        or len(it) != len(text)
        or not finite_numbers(it)
        or any(t < 0 for t in it)
        or not all(isinstance(t, str) for t in text)
    ):
        raise ValueError("invalid injection arrays")
    if any(a > b for a, b in zip(it, it[1:])):
        raise ValueError("injections must be sorted")
    if it and it[-1] > ts[-1] + 1e-6:
        raise ValueError("injection after last decision")
    for field in ("system", "initial_user"):
        if field in doc and not isinstance(doc[field], str):
            raise ValueError(f"{field} must be a string")


@contextmanager
def shard_lock(shard: Path, *, shared: bool = False):
    """Advisory nonblocking lock held during a writer or a scoring snapshot."""
    shard.mkdir(parents=True, exist_ok=True)
    with (shard / ".writer.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"shard is already being written or scored: {shard}") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def normalize_result(result: dict) -> dict:
    if not isinstance(result, dict):
        raise TypeError("session.step must return a dictionary")
    action = result.get("action")
    if action not in {"response", "silence", "standby", "delegate"}:
        raise ValueError(f"Invalid action: {action!r}")
    if not isinstance(result.get("text"), str) or not isinstance(result.get("raw"), str):
        raise TypeError("session.step text/raw must be strings")
    if action != "response" and result["text"].strip():
        raise ValueError("non-response actions must have empty spoken text")
    reserved = {
        "index", "decode_time", "declared_time", "source_frame_time",
        "user_texts", "wall_seconds",
    }
    if reserved.intersection(result):
        raise ValueError("adapter result cannot override transport audit fields")
    return copy.deepcopy(result)


class VideoFrames:
    """Decode the latest source frame at or before ``timestamp`` causally (PyAV, with OpenCV fallback)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.previous_request = -1.0
        self._backend = None
        try:
            import av

            self._backend = "av"
            self.container = av.open(self.path)
            self.stream = self.container.streams.video[0]
            self.stream.thread_type = "AUTO"
            self.iterator = iter(self.container.decode(self.stream))
            self.current = self.pending = None
            self.current_time = None
            self.eof = False
            self.origin = float((self.stream.start_time or 0) * self.stream.time_base)
        except ImportError:
            import cv2
            from PIL import Image

            self._backend = "cv2"
            self._cv2 = cv2
            self._Image = Image
            self.cap = cv2.VideoCapture(self.path)
            if not self.cap.isOpened():
                raise FileNotFoundError(f"Could not open video: {self.path}")
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 10.0)
            self.frame_idx = -1
            self.current = None
            self.current_time = None
            self.pending = None
            self.pending_time = None
            self.eof = False

    def at(self, timestamp: float):
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("decoder timestamp must be finite and nonnegative")
        if timestamp < self.previous_request:
            raise ValueError("decoder requests must be monotonic")
        self.previous_request = timestamp
        if self._backend == "av":
            return self._at_av(timestamp)
        return self._at_cv2(timestamp)

    def _at_av(self, timestamp: float):
        while True:
            frame = self.pending
            if frame is None:
                if self.eof:
                    break
                try:
                    frame = next(self.iterator)
                except StopIteration:
                    self.eof = True
                    break
            if frame.pts is None:
                raise ValueError("video frame has no presentation timestamp")
            pts = float(frame.pts * frame.time_base) - self.origin
            if not math.isfinite(pts) or (self.current_time is not None and pts < self.current_time):
                raise ValueError("invalid or decreasing source presentation timestamps")
            if pts > timestamp + 1e-6:
                self.pending = frame
                break
            self.pending = None
            self.current, self.current_time = frame, pts
        if self.current is None:
            raise ValueError(f"no causal source frame at t={timestamp}")
        return self.current.to_image(), self.current_time

    def _at_cv2(self, timestamp: float):
        while True:
            if self.pending is not None:
                frame, pts = self.pending, self.pending_time
            else:
                if self.eof:
                    break
                ok, bgr = self.cap.read()
                if not ok:
                    self.eof = True
                    break
                self.frame_idx += 1
                pts = self.frame_idx / self.fps
                rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
                frame = self._Image.fromarray(rgb)
            if pts > timestamp + 1e-6:
                self.pending, self.pending_time = frame, pts
                break
            self.pending = self.pending_time = None
            self.current, self.current_time = frame, pts
        if self.current is None:
            raise ValueError(f"no causal source frame at t={timestamp}")
        return self.current, float(self.current_time)

    def close(self) -> None:
        if self._backend == "av":
            self.container.close()
        elif self._backend == "cv2":
            self.cap.release()


def infer_doc(
    session: Any,
    doc: dict,
    *,
    media_root: Path | None = None,
    max_steps: int | None = None,
    frame_reader=VideoFrames,
) -> dict:
    """Run one StreamClock item causally against ``session`` without leaking future turns or gold."""
    validate_doc(doc)
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    session.reset(copy.deepcopy({k: doc.get(k) for k in RESET_FIELDS}))
    pointer = 0
    events, slots = [], []
    video_file = resolve_video_path(doc["video_path"], media_root=media_root)
    reader = frame_reader(video_file)
    try:
        for index, (dt, ct) in enumerate(zip(doc["decode_ts"], doc["declared_ts"])):
            if max_steps is not None and index >= max_steps:
                break
            users = []
            while pointer < len(doc.get("inject_times", [])) and doc["inject_times"][pointer] <= dt + 1e-6:
                users.append(doc["inject_texts"][pointer])
                pointer += 1
            frame, source_time = reader.at(float(dt))
            if not math.isfinite(source_time) or source_time > float(dt) + 1e-6:
                raise ValueError("frame reader delivered a future or invalid source timestamp")
            start = time.perf_counter()
            result = normalize_result(session.step(frame, float(dt), float(ct), list(users)))
            slots.append({
                "index": index,
                "decode_time": dt,
                "declared_time": ct,
                "source_frame_time": source_time,
                "user_texts": users,
                "wall_seconds": time.perf_counter() - start,
                **result,
            })
            content = result["text"] if result["action"] == "response" else "<|silence|>"
            events.append({"time": float(dt), "content": content})
    finally:
        reader.close()
    complete = len(slots) == len(doc["decode_ts"])
    return {
        "doc": copy.deepcopy(doc),
        "model_response": events,
        "raw_slots": slots,
        "execution": {
            "status": "complete" if complete else "truncated",
            "decisions": len(slots),
            "expected_decisions": len(doc["decode_ts"]),
            "delivered_injections": pointer,
        },
    }


def validate_record(row: dict, doc: dict, *, decisions: int | None = None) -> None:
    """Verify complete raw record or truncated prefix against its source benchmark doc."""
    item_id = doc["item_id"]
    if row.get("doc") != doc:
        raise ValueError(f"raw differs from source benchmark doc: {item_id}")
    total = len(doc["decode_ts"])
    n = total if decisions is None else decisions
    if not isinstance(n, int) or not 1 <= n <= total:
        raise ValueError("invalid decision prefix")
    expected_status = "complete" if n == total else "truncated"
    execution = row.get("execution", {})
    if (
        execution.get("status") != expected_status
        or execution.get("decisions") != n
        or execution.get("expected_decisions") != total
    ):
        raise ValueError(f"truncated or unverified execution: {item_id}")
    events, slots = row.get("model_response", []), row.get("raw_slots", [])
    if not isinstance(events, list) or not isinstance(slots, list) or len(events) != n or len(slots) != n:
        raise ValueError("missing or duplicate decisions/raw slots")
    pointer = 0
    previous_source = -math.inf
    for index, (dt, ct, event, slot) in enumerate(zip(doc["decode_ts"][:n], doc["declared_ts"][:n], events, slots)):
        users = []
        while pointer < len(doc.get("inject_times", [])) and doc["inject_times"][pointer] <= dt + 1e-6:
            users.append(doc["inject_texts"][pointer])
            pointer += 1
        if (
            slot.get("index") != index
            or slot.get("decode_time") != dt
            or slot.get("declared_time") != ct
            or slot.get("user_texts") != users
        ):
            raise ValueError(f"slot clock/index/user arrival differs: {item_id}/{index}")
        source, wall = slot.get("source_frame_time"), slot.get("wall_seconds")
        if (
            not isinstance(source, (int, float))
            or not math.isfinite(source)
            or source > dt + 1e-6
            or source < previous_source
        ):
            raise ValueError("invalid, noncausal, or decreasing source frame timestamp")
        previous_source = source
        if not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall < 0:
            raise ValueError("invalid per-slot inference time")
        normalized = normalize_result({k: slot.get(k) for k in ("action", "text", "raw")})
        expected = normalized["text"] if normalized["action"] == "response" else "<|silence|>"
        if event != {"time": float(dt), "content": expected}:
            raise ValueError("emission timestamp/content differs from audited raw slot")
    if execution.get("delivered_injections") != pointer or (n == total and pointer != len(doc.get("inject_times", []))):
        raise ValueError("user injections were not all delivered")
