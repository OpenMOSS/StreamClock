"""Causal per-frame StreamClock adapter for the native VideoChat3 protocol."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

try:
    from .native_session import SYSTEM, StreamingSession
except ImportError:  # Also supports the runner's file-based module loading.
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "videochat3_native_session", Path(__file__).with_name("native_session.py")
    )
    _native = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_native)
    SYSTEM, StreamingSession = _native.SYSTEM, _native.StreamingSession


def _strip_end_tokens(raw: str) -> str:
    clean = raw.strip()
    while True:
        marker = next((m for m in ("<|im_end|>", "<|endoftext|>") if clean.endswith(m)), None)
        if marker is None:
            return clean
        clean = clean[:-len(marker)].rstrip()


def parse_answer(raw: str) -> dict[str, str]:
    """Keep the raw decision, stripping protocol/end markers only for scoring."""
    clean = _strip_end_tokens(raw)
    tag = re.match(r"^\s*</(Silence|Standby|Response)>\s*", clean)
    if tag:
        action = tag.group(1).lower()
        return {"raw": raw, "action": action,
                "text": clean[tag.end():].strip() if action == "response" else ""}
    # Untagged model text is still an observable response, never silently lost.
    return {"raw": raw, "action": "response" if clean else "silence", "text": clean}


def resize_frame(frame, max_pixels: int):
    """Match the proactive demo's force_resize at factor 28."""
    width, height = frame.size
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError("VideoChat3 frame aspect ratio must be at most 200")
    beta = math.sqrt(height * width / max_pixels)
    h = max(28, math.floor(height / beta / 28) * 28)
    w = max(28, math.floor(width / beta / 28) * 28)
    return frame.convert("RGB").resize((w, h))


class _HFEngine:
    """Official demo inference path, with explicit generation controls."""

    def __init__(self, checkpoint: str, options: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            checkpoint, trust_remote_code=True,
            min_pixels=28 * 28, max_pixels=options["max_pixels"] * 4,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, torch_dtype="auto", device_map=options["device"],
            trust_remote_code=True, attn_implementation=options["attn_implementation"],
        ).eval()
        self.repetition_penalty = options["repetition_penalty"]

    def infer(self, messages, max_tokens=64, **kwargs):
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                temperature=1.0, top_p=1.0, top_k=0,
                repetition_penalty=self.repetition_penalty,
            )
        tokens = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )[0]


class _ArrivalsSession(StreamingSession):
    """Extend native FIFO with timestamped, already-arrived query replay."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arrivals = []
        self.pending = []

    def _append_turn(self, frame, round_idx, **kwargs):
        super()._append_turn(frame, round_idx, **kwargs)
        now = kwargs["time_start"]
        text = next(c for c in self._messages[-1]["content"] if c["type"] == "text")
        # Replay the complete ordered instruction history if any part expired.
        # Replaying only an old request after a retained cancellation could
        # accidentally make the old request look like the latest instruction.
        if any(a["carried"] < self._window_start_round for a in self.arrivals):
            for arrival in self.arrivals:
                text["text"] += (
                    f"\n[Previously received user message at {arrival['stamp']:g}s]\n"
                    + arrival["text"]
                )
                arrival["carried"] = round_idx
        for arrived_text in self.pending:
            self.arrivals.append({"text": arrived_text, "stamp": now, "carried": round_idx})
            text["text"] += f"\n[User message received at {now:g}s]\n{arrived_text}"
        self.pending = []

    def step(self, *args, **kwargs):
        raw = super().step(*args, **kwargs)
        # The official engine strips end markers before storing assistant turns.
        # Preserve raw separately while matching that history representation.
        self._last_answer = _strip_end_tokens(raw)
        return raw


class VideoChat3Adapter:
    def __init__(self, checkpoint: str, **options: Any):
        self.checkpoint = str(checkpoint)
        self.options = {
            "max_new_tokens": int(options.get("max_new_tokens", 64)),
            "repetition_penalty": float(options.get("repetition_penalty", 1.0)),
            "max_rounds": int(options.get("max_rounds", 16)),
            "max_pixels": int(options.get("max_pixels", 224 * 224)),
            "device": options.get("device", "auto"),
            "attn_implementation": options.get("attn_implementation", "sdpa"),
        }
        if min(self.options["max_rounds"], self.options["max_new_tokens"]) <= 0:
            raise ValueError("max_rounds and max_new_tokens must be positive")
        if self.options["max_pixels"] < 28 * 28:
            raise ValueError("max_pixels must be at least 784")
        self.engine = options.get("_engine")  # Explicit fake-engine hook for CPU tests.
        self.session = None
        self.metadata = {
            "model": "VideoChat3", "checkpoint": self.checkpoint,
            "hf_repo": "MCG-NJU/VideoChat3-4B",
            "native_protocol": "Silence/Standby/Response with FIFO and adaptive resolution",
            "decision_schedule": "one decision per provided N/R frame",
            "timestamp_protocol": "point interval of declared_time",
            "query_memory": "native initial question replay plus timestamped arrived query ledger",
            "system_translation": "benchmark silence token converted to native token; native SYSTEM appended",
            **{k: v for k, v in self.options.items()},
        }

    def reset(self, doc: dict):
        if self.engine is None:
            self.engine = _HFEngine(self.checkpoint, self.options)
        benchmark_system = str(doc.get("system") or "").replace("<|silence|>", "</Silence>")
        system = benchmark_system + "\n\n" + SYSTEM if benchmark_system else SYSTEM
        self.session = _ArrivalsSession(
            self.engine, system=system, question=str(doc.get("initial_user") or ""),
            question_time=0, global_question=True,
            max_rounds=self.options["max_rounds"], max_tokens=self.options["max_new_tokens"],
        )
        self.round_idx = 0
        self.standby = False
        self.last_decode_time = None

    def step(self, frame, decode_time: float, declared_time: float, user_texts: list[str]):
        if self.session is None:
            raise RuntimeError("reset(doc) is required before step")
        if not math.isfinite(decode_time) or not math.isfinite(declared_time):
            raise ValueError("frame times must be finite")
        if self.last_decode_time is not None and decode_time < self.last_decode_time:
            raise ValueError("decode_time must not decrease")
        pixels = self.options["max_pixels"] * (4 if self.standby else 1)
        self.session.pending = list(user_texts)
        raw = self.session.step(
            resize_frame(frame, pixels), round_idx=self.round_idx,
            frame_max_pixels=pixels, time_start=float(declared_time),
            time_end=float(declared_time),
        )
        result = parse_answer(raw)
        self.standby = result["action"] == "standby"
        self.round_idx += 1
        self.last_decode_time = decode_time
        return result

    def close(self):
        self.session = None
        self.engine = None


def create_session(checkpoint: str, **options):
    return VideoChat3Adapter(checkpoint, **options)
