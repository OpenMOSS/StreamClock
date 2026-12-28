"""Causal StreamClock session for OneStreamer-4B.

Adapted from MCG-NJU/OneStreamer, commit
3489a4006371a1c1b60f7a053039219e47c0c518 (Apache-2.0).
Changed: frame-grid decisions, point timestamps, incremental user messages,
safe visual-history eviction, dependency-free import, configurable generation.
See NOTICE and provenance.json for the retained upstream components.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

UPSTREAM_COMMIT = "3489a4006371a1c1b60f7a053039219e47c0c518"
DEFAULT_CHECKPOINT = "MCG-NJU/OneStreamer-4B"

# The native shared proactive SDK prompt, not OVO's task-specific event prompt.
SYSTEM = """
You are a helpful assistant specializing in streaming video analysis.
You will receive input frame by frame, each labeled with absolute time intervals
in the exact format <Xs-Ys> (e.g., <0s-1s>). Follow these rules precisely:

1. Use </Silence> when:
   - No relevant event has started, OR
   - The current input is irrelevant to the given question.

2. Use </Standby> when:
   - An event is in progress but has not yet completed, OR
   - The current input is relevant but the question cannot yet be answered.

3. Use </Response> only when:
   - An event has fully concluded, OR
   - The available information is sufficient to fully answer the question.
   Provide a complete description at this point.

Do not provide partial answers or speculate beyond the given information.
Whenever you deliver an answer, begin with </Response>.
"""


def clean_generation(raw: str) -> str:
    clean = str(raw or "").strip()
    while True:
        for tag in ("<|im_end|>", "<|endoftext|>"):
            if clean.endswith(tag):
                clean = clean[:-len(tag)].rstrip()
                break
        else:
            return clean


def parse_output(raw: str) -> dict[str, str]:
    """Control tags only suppress their own payload; retain malformed outputs."""
    raw = str(raw or "")
    clean = clean_generation(raw)
    if clean.startswith("</Response>"):
        return {"text": clean[len("</Response>"):].strip(), "action": "response", "raw": raw}
    for tag, action in (("</Silence>", "silence"), ("</Standby>", "standby")):
        if clean.startswith(tag):
            return {"text": "", "action": action, "raw": raw}
    # An untagged answer is still a model utterance, not silently discarded.
    return {"text": clean, "action": "response" if clean else "silence", "raw": raw}


def resize_frame(frame: Any, factor: int = 32, max_pixels: int = 224 * 224) -> Any:
    """Upstream demo force-resize rule, including original aspect ratio."""
    width, height = frame.size
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError("Invalid frame geometry")
    beta = math.sqrt(height * width / max_pixels)
    height = max(factor, math.floor(height / beta / factor) * factor)
    width = max(factor, math.floor(width / beta / factor) * factor)
    return frame.convert("RGB").resize((width, height))


class TransformersEngine:
    """Native HF generation path, without importing all of VLMEvalKit."""

    def __init__(self, checkpoint: str, *, device: str = "cuda", dtype: str = "bfloat16",
                 attn_implementation: str = "sdpa", max_new_tokens: int = 64,
                 repetition_penalty: float = 1.0, temperature: float = 0.0,
                 top_p: float = 0.8, top_k: int = 20, seed: int = 42,
                 local_files_only: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

        if local_files_only and not (Path(checkpoint) / "config.json").is_file():
            raise FileNotFoundError(f"OneStreamer checkpoint is incomplete: {checkpoint}")
        set_seed(seed)
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=local_files_only)
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, torch_dtype=getattr(torch, dtype), device_map=device,
            attn_implementation=attn_implementation, local_files_only=local_files_only,
        ).eval()
        self.device = next(self.model.parameters()).device
        image_processor = self.processor.image_processor
        self.resize_factor = int(getattr(image_processor, "patch_size", 16)) * int(
            getattr(image_processor, "merge_size", getattr(image_processor, "spatial_merge_size", 2)))
        self.generation = dict(max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                               do_sample=temperature > 0, use_cache=True)
        if temperature > 0:
            self.generation.update(temperature=temperature, top_p=top_p, top_k=top_k)
        pad = self.processor.tokenizer.pad_token_id
        self.generation["pad_token_id"] = pad if pad is not None else self.processor.tokenizer.eos_token_id

    def infer(self, messages: list[dict]) -> str:
        import torch

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self.generation)
        generated = output[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=False)[0]


class OneStreamerSession:
    """Official sliding-dialogue behavior with instruction-safe visual eviction.

    Inference uses retained images and answers each time, exactly as the public
    image-stream SDK. It does not claim PHCM or cross-decision KV reuse.
    """

    def __init__(self, engine: Any, checkpoint: str = DEFAULT_CHECKPOINT, *,
                 max_num_frames: int = 64, max_pixels: int = 224 * 224,
                 system_prompt: str = SYSTEM, generation_metadata: dict | None = None):
        if max_num_frames < 1 or max_pixels < 1:
            raise ValueError("max_num_frames and max_pixels must be positive")
        self.engine = engine
        self.max_num_frames = int(max_num_frames)
        self.max_pixels = int(max_pixels)
        self.system_prompt = str(system_prompt)
        self.metadata = {
            "model": "OneStreamer-4B", "checkpoint": checkpoint,
            "upstream": "https://github.com/MCG-NJU/OneStreamer", "upstream_commit": UPSTREAM_COMMIT,
            "protocol": "native_three_protocol_frame_grid",
            "decision_schedule": "one_decision_per_streamclock_frame", "timestamp_format": "point_interval_declared_time",
            "official_demo_schedule": "4 frames/second; 1 decision/second",
            "memory": "visual_fifo_with_retained_user_instructions", "max_num_frames": self.max_num_frames,
            "max_pixels": self.max_pixels, "cross_decision_kv_cache": False, "phcm": False,
            "system_prompt": self.system_prompt, **(generation_metadata or {}),
        }
        self.reset({})

    @staticmethod
    def _text_message(role: str, text: str) -> dict:
        return {"role": role, "content": [{"type": "text", "text": text}]}

    def reset(self, doc: dict) -> None:
        # Access only public input fields. Gold answers/schedules are not read.
        initial_user = doc.get("initial_user", "")
        if not isinstance(initial_user, str):
            raise TypeError("initial_user must be a string")
        self._prefix = [self._text_message("system", self.system_prompt)] if self.system_prompt else []
        if initial_user:
            self._prefix.append(self._text_message("user", initial_user))
        self._events: list[dict] = []
        self._frames = 0
        self._last_decode: float | None = None
        self._last_declared: float | None = None
        self._turn = 0

    def _trim_visuals(self) -> None:
        # Evict a visual turn and its assistant answer together, retaining all
        # user instructions. Upstream contiguous-message slicing drops added
        # midstream instructions, which is incorrect for StreamClock revisions.
        while self._frames > self.max_num_frames:
            first = next(i for i, e in enumerate(self._events) if e["kind"] == "frame")
            turn = self._events[first]["turn"]
            self._events = [e for e in self._events if not (
                e["turn"] == turn and e["kind"] in ("frame", "answer"))]
            self._frames -= 1

    def step(self, frame: Any, decode_time: float, declared_time: float,
             user_texts: list[str]) -> dict[str, str]:
        decode_time, declared_time = float(decode_time), float(declared_time)
        if not math.isfinite(decode_time) or not math.isfinite(declared_time):
            raise ValueError("Timestamps must be finite")
        if self._last_decode is not None and decode_time <= self._last_decode:
            raise ValueError("decode_time must strictly increase")
        if not isinstance(user_texts, list) or any(not isinstance(t, str) for t in user_texts):
            raise TypeError("user_texts must be a list of strings")
        for text in user_texts:
            self._events.append({"kind": "user", "turn": self._turn,
                                 "message": self._text_message("user", text)})
        resized = resize_frame(frame, getattr(self.engine, "resize_factor", 32), self.max_pixels)
        # A current frame cannot claim the interval's future endpoint. Declared
        # time is the model-visible clock; decode_time is never put in the prompt.
        stamp = f"<{declared_time:.3f}s-{declared_time:.3f}s>"
        self._events.append({"kind": "frame", "turn": self._turn, "message": {
            "role": "user", "content": [{"type": "text", "text": stamp},
                                            {"type": "image", "image": resized}],
        }})
        self._frames += 1
        self._trim_visuals()
        messages = self._prefix + [e["message"] for e in self._events]
        raw = self.engine.infer(messages) or ""
        self._events.append({"kind": "answer", "turn": self._turn,
                             "message": self._text_message("assistant", clean_generation(raw))})
        self._turn += 1
        self._last_decode, self._last_declared = decode_time, declared_time
        return parse_output(raw)

    def close(self) -> None:
        self.reset({})


def create_session(checkpoint: str = DEFAULT_CHECKPOINT, **options: Any) -> OneStreamerSession:
    session_keys = ("max_num_frames", "max_pixels", "system_prompt")
    session_options = {key: options.pop(key) for key in session_keys if key in options}
    generation_metadata = {"max_new_tokens": options.get("max_new_tokens", 64),
                           "repetition_penalty": options.get("repetition_penalty", 1.0),
                           "temperature": options.get("temperature", 0.0),
                           "attn_implementation": options.get("attn_implementation", "sdpa"),
                           "seed": options.get("seed", 42)}
    return OneStreamerSession(TransformersEngine(checkpoint, **options), checkpoint,
                              generation_metadata=generation_metadata, **session_options)
