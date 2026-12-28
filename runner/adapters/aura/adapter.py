"""Causal AURA/Qwen3-VL session for the shared StreamClock runner.

The model chooses whether to speak via its trained <|silent|> token.  Only
the current PIL frame is passed in; temporal padding duplicates that frame.
"""
from __future__ import annotations

import math
from typing import Any

SYSTEM_PROMPT = (
    "You are receiving a live video stream where the final frame is the present moment. "
    "Respond only when a response is needed based on the user's message or the visual context. "
    "Otherwise, output `<|silent|>` to signify silence."
)
SILENT = "<|silent|>"
UPSTREAM_REVISION = "82d78f0f3e0ac61b7a88d065cc59508e3b0d9ad8"


def parse_output(raw: str) -> dict[str, str]:
    # Do not use skip_special_tokens=True: <|silent|> is itself special.
    content = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if content == SILENT or not content:
        return {"text": "", "action": "silence", "raw": raw}
    return {"text": content, "action": "response", "raw": raw}


def _texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return [x for x in value if x]
    raise TypeError("initial_user and user_texts must be a string or list of strings")


class AURASession:
    def __init__(self, checkpoint: str, *, device: str = "cuda", dtype: str = "bfloat16",
                 attn_implementation: str = "sdpa", max_new_tokens: int = 64,
                 repetition_penalty: float = 1.0, max_visual_rounds: int = 30,
                 max_model_len: int = 32768, min_pixels: int = 4096,
                 max_pixels: int = 602112, system_prompt: str | None = None, **options: Any):
        if options:
            raise TypeError(f"Unknown AURA options: {', '.join(sorted(options))}")
        if max_visual_rounds < 1 or max_new_tokens < 1:
            raise ValueError("max_visual_rounds and max_new_tokens must be positive")
        self.checkpoint = checkpoint
        self.device, self.dtype = device, dtype
        self.attn_implementation = attn_implementation
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.max_visual_rounds, self.max_model_len = max_visual_rounds, max_model_len
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.system_prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
        if not isinstance(self.system_prompt, str):
            raise TypeError("system_prompt must be a string")
        self.model = self.processor = None
        self.reset({})

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model": "AURA", "checkpoint": self.checkpoint,
            "upstream": "https://github.com/aurateam2026/AURA",
            "upstream_revision": UPSTREAM_REVISION,
            "engine": "transformers.Qwen3VLForConditionalGeneration",
            "weight_license": "apache-2.0 (Hugging Face model card)",
            "native_control_token": SILENT,
            "official_chunk_seconds": 1.0,
            "decision_policy": "one decision per supplied StreamClock N/R frame",
            "temporal_padding": "current frame duplicated; no future frame",
            "timestamp_policy": "Qwen3-VL native video timestamp from declared_time",
            "context_policy": "all arrived user/actual generated text; recent visual rounds only",
            "max_visual_rounds": self.max_visual_rounds,
            "max_model_len": self.max_model_len,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "attn_implementation": self.attn_implementation,
            "min_pixels": self.min_pixels, "max_pixels": self.max_pixels,
            "sampling": "greedy",
            "system_prompt": self.system_prompt,
            "protocol": "StreamClock frame-grid adaptation of AURA native chat/video protocol",
        }

    def reset(self, doc: dict[str, Any]) -> None:
        # Benchmark system prompts may reference a generic <|silence|> token,
        # whereas AURA uses its native <|silent|> control token.
        # Model-independent task semantics arrive in initial_user/user_texts.
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.pending_initial = _texts(doc.get("initial_user"))
        self.last_decode_time: float | None = None
        self.rounds: list[dict[str, Any]] = []

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("AURA requires transformers>=4.57.1; install AURA/requirements.txt") from exc
        self.processor = AutoProcessor.from_pretrained(self.checkpoint, local_files_only=False)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.checkpoint, torch_dtype=getattr(torch, self.dtype),
            attn_implementation=self.attn_implementation, local_files_only=False,
        ).to(self.device).eval()

    def _append_frame(self, frame: Any, declared_time: float, user_texts: list[str]) -> None:
        # VideoMetadata indices are an absolute declared-clock coordinate. Sampling
        # is disabled: they annotate the two identical supplied tensor frames.
        tick = round(declared_time * 1000)
        current = {"frame": frame.copy().convert("RGB"), "declared_time": declared_time,
                   "video_metadata": {"total_num_frames": max(tick + 1, 2),
                                      "fps": 1000.0, "duration": max(declared_time, 0.002),
                                      "frames_indices": [tick, tick]}}
        content = [{"type": "video", "video": current}]
        for text in self.pending_initial + _texts(user_texts):
            content.append({"type": "text", "text": text})
        self.pending_initial = []
        msg = {"role": "user", "content": content}
        self.messages.append(msg)
        self.rounds.append(msg)
        # Keep old user instructions and model-generated state, remove only heavy
        # visual inputs. Clock text retains the meaning of any earlier answer.
        if len(self.rounds) > self.max_visual_rounds:
            old = self.rounds.pop(0)
            old_clock = old["content"][0]["video"]["declared_time"]
            old["content"] = [{"type": "text", "text": f"<{old_clock:.1f} seconds>"}] + [
                x for x in old["content"] if x["type"] == "text"
            ]

    def _prepare_inputs(self):
        import torch
        import numpy as np
        videos, metadata, template_messages = [], [], []
        for message in self.messages:
            content = message["content"]
            if isinstance(content, list):
                cleaned = []
                for item in content:
                    if item["type"] == "video":
                        data = item["video"]
                        image = torch.from_numpy(np.array(data["frame"], copy=True)).permute(2, 0, 1)
                        videos.append(torch.stack([image, image]))
                        metadata.append(data["video_metadata"])
                        cleaned.append({"type": "video"})
                    else:
                        cleaned.append(item)
                content = cleaned
            template_messages.append({"role": message["role"], "content": content})
        prompt = self.processor.apply_chat_template(template_messages, tokenize=False, add_generation_prompt=True)
        return self.processor(
            text=[prompt], videos=videos, video_metadata=metadata,
            do_sample_frames=False,
            size={"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels},
            return_tensors="pt",
        )

    def step(self, frame: Any, decode_time: float, declared_time: float,
             user_texts: list[str]) -> dict[str, str]:
        if not math.isfinite(decode_time) or not math.isfinite(declared_time) or declared_time < 0:
            raise ValueError("Frame timestamps must be finite and declared_time nonnegative")
        if self.last_decode_time is not None and decode_time <= self.last_decode_time:
            raise ValueError("Frames must arrive in strictly increasing decode_time order")
        self._load()
        self._append_frame(frame, declared_time, user_texts)
        inputs = self._prepare_inputs().to(self.device)
        prompt_len = inputs["input_ids"].shape[-1]
        if prompt_len + self.max_new_tokens > self.max_model_len:
            raise RuntimeError(f"AURA context overflow: {prompt_len}+{self.max_new_tokens}>{self.max_model_len}; "
                               "reduce max_visual_rounds or pixels; no user instructions were silently dropped")
        import torch
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
                repetition_penalty=self.repetition_penalty, use_cache=True,
            )
        raw = self.processor.tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=False)
        result = parse_output(raw)
        content = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        self.messages.append({"role": "assistant", "content": content or SILENT})
        self.last_decode_time = decode_time
        return result

    def close(self) -> None:
        self.model = self.processor = None
        self.reset({})


def create_session(checkpoint: str, **options: Any) -> AURASession:
    return AURASession(checkpoint, **options)
