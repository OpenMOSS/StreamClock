"""Causal public MOSS-VL-Realtime session adapter for StreamClock.

Uses only the public Hugging Face Transformers interface exposed by
``OpenMOSS-Team/MOSS-VL-Realtime`` (``AutoModelForCausalLM`` and ``AutoProcessor``
with ``trust_remote_code=True``, calling ``model.create_realtime_session(...)``).
No internal repositories, private weights, or local paths are required.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

DEFAULT_CHECKPOINT = "OpenMOSS-Team/MOSS-VL-Realtime"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant specializing in real-time video analysis. "
    "The video streams to you frame by frame. At every frame, you decide independently "
    "whether to respond or stay silent — output `<|silence|>` when nothing relevant has happened, "
    "and respond when the visual content warrants it."
)
SILENCE_TOKEN = "<|silence|>"
CONTROL_TOKENS = (
    "<|round_start|>",
    "<|round_end|>",
    "<|silence|>",
    "<|response|>",
    "<|assistant|>",
    "<go>",
    "<|im_end|>",
    "<|endoftext|>",
)


def parse_output(raw: str) -> dict[str, str]:
    """Strip MOSS-VL-Realtime control tokens and classify response vs. silence."""
    cleaned = str(raw or "")
    for tok in CONTROL_TOKENS:
        cleaned = cleaned.replace(tok, "")
    cleaned = cleaned.strip()
    if not cleaned:
        return {"text": "", "action": "silence", "raw": str(raw or "")}
    return {"text": cleaned, "action": "response", "raw": str(raw or "")}


def _texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return [x for x in value if x]
    raise TypeError("initial_user and user_texts must be a string or list of strings")


class MOSSVLRealtimeAdapterSession:
    """Synchronous per-frame StreamClock adapter over ``MossVLRealtimeSession``."""

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        *,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        max_new_tokens: int = 64,
        session_max_new_tokens: int = 8192,
        repetition_penalty: float = 1.0,
        frame_queue_size: int = 256,
        max_tokens_per_turn: int = 86400,
        step_timeout_s: float = 120.0,
        poll_interval_s: float = 0.01,
        system_prompt: str | None = None,
        local_files_only: bool = False,
        session_factory: Callable[..., Any] | None = None,
        **options: Any,
    ) -> None:
        if options:
            raise TypeError(f"Unknown moss_vl_realtime options: {', '.join(sorted(options))}")
        if max_new_tokens < 1 or session_max_new_tokens < 1 or frame_queue_size < 1:
            raise ValueError("Token and queue limits must be positive")
        if step_timeout_s <= 0 or poll_interval_s <= 0:
            raise ValueError("Timeouts and poll intervals must be positive")

        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        self.device_map = device_map
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self.max_new_tokens = int(max_new_tokens)
        self.session_max_new_tokens = max(int(max_new_tokens), int(session_max_new_tokens))
        self.repetition_penalty = float(repetition_penalty)
        self.frame_queue_size = int(frame_queue_size)
        self.max_tokens_per_turn = int(max_tokens_per_turn)
        self.step_timeout_s = float(step_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.system_prompt_override = system_prompt
        self.local_files_only = bool(local_files_only)
        self._session_factory = session_factory

        self.model = None
        self.processor = None
        self._rt_session = None
        self._startup_chunks: list[str] = []
        self._last_decode_time: float | None = None
        self._step_index = 0
        self._active_system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model": "MOSS-VL-Realtime",
            "checkpoint": self.checkpoint,
            "upstream": "https://github.com/OpenMOSS/MOSS-VL",
            "hf_model_card": "https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime",
            "engine": "transformers.AutoModelForCausalLM (trust_remote_code=True)",
            "realtime_api": "model.create_realtime_session",
            "native_control_token": SILENCE_TOKEN,
            "decision_policy": "one causal step per StreamClock frame via push_frame / push_prompt",
            "timestamp_policy": "native MOSS-VL-Realtime frame timestamp from declared_time",
            "sampling": "greedy",
            "session_max_new_tokens": self.session_max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "attn_implementation": self.attn_implementation,
            "dtype": self.dtype,
            "system_prompt": self._active_system_prompt,
        }

    def _load(self) -> None:
        if self._session_factory is not None or self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if self.dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {self.dtype!r} (expected bfloat16, float16, or float32)")

        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint,
            trust_remote_code=True,
            frame_extract_num_threads=1,
            local_files_only=self.local_files_only,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint,
            trust_remote_code=True,
            device_map=self.device_map,
            dtype=dtype_map[self.dtype],
            attn_implementation=self.attn_implementation,
            local_files_only=self.local_files_only,
        ).eval()
        if not callable(getattr(self.model, "create_realtime_session", None)):
            raise RuntimeError(
                f"Checkpoint {self.checkpoint!r} does not expose create_realtime_session; "
                "use OpenMOSS-Team/MOSS-VL-Realtime or a compatible streaming checkpoint."
            )

    def _close_rt_session(self) -> None:
        if self._rt_session is not None:
            try:
                self._rt_session.close(timeout=30.0)
            finally:
                self._rt_session = None

    def _drain_until_silence(self) -> str:
        """Collect streamed chunks from the active realtime session until ``<|silence|>``."""
        assert self._rt_session is not None
        deadline = time.monotonic() + self.step_timeout_s
        chunks: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"MOSS-VL-Realtime did not finish step within {self.step_timeout_s:.1f}s "
                    f"(partial_raw={''.join(chunks)!r})"
                )
            chunk = self._rt_session.poll_output(timeout=min(self.poll_interval_s, remaining))
            if chunk is None:
                if not getattr(self._rt_session, "active", True):
                    # Session finished; drain any trailing queued output before breaking
                    while True:
                        tail = self._rt_session.poll_output(timeout=0.0)
                        if tail is None:
                            break
                        chunks.append(str(tail))
                    break
                continue
            text = str(chunk)
            chunks.append(text)
            if SILENCE_TOKEN in text:
                break
        return "".join(chunks)

    def reset(self, doc: dict[str, Any]) -> None:
        self._close_rt_session()
        self._load()
        self._last_decode_time = None
        self._step_index = 0
        self._startup_chunks = []

        sys_prompt = self.system_prompt_override
        if sys_prompt is None:
            doc_sys = str(doc.get("system") or "").strip()
            sys_prompt = doc_sys or DEFAULT_SYSTEM_PROMPT
        self._active_system_prompt = sys_prompt
        initial_prompt = "\n".join(_texts(doc.get("initial_user")))

        kwargs = dict(
            initial_prompt=initial_prompt,
            system_prompt=sys_prompt,
            frame_queue_size=self.frame_queue_size,
            max_tokens_per_turn=self.max_tokens_per_turn,
            do_sample=False,
            max_new_tokens=self.session_max_new_tokens,
            repetition_penalty=self.repetition_penalty,
        )
        if self._session_factory is not None:
            self._rt_session = self._session_factory(**kwargs)
        else:
            self._rt_session = self.model.create_realtime_session(self.processor, **kwargs)
        self._rt_session.start()

        # Complete the initial prefill cycle before frame 0 arrives so every subsequent
        # push_frame/push_prompt maps deterministically 1-to-1 to a silence terminator.
        startup_raw = self._drain_until_silence()
        if parse_output(startup_raw)["action"] == "response":
            self._startup_chunks.append(startup_raw)

    def step(
        self,
        frame: Any,
        decode_time: float,
        declared_time: float,
        user_texts: list[str],
    ) -> dict[str, str]:
        if not math.isfinite(decode_time) or not math.isfinite(declared_time) or declared_time < 0:
            raise ValueError("Frame timestamps must be finite and declared_time nonnegative")
        if self._last_decode_time is not None and decode_time <= self._last_decode_time:
            raise ValueError("Frames must arrive in strictly increasing decode_time order")
        if self._rt_session is None:
            raise RuntimeError("Session is not initialized; call reset(doc) before step()")

        rgb_frame = frame.copy().convert("RGB") if hasattr(frame, "convert") else frame
        raw_parts: list[str] = []
        if self._step_index == 0 and self._startup_chunks:
            raw_parts.extend(self._startup_chunks)
            self._startup_chunks.clear()

        # Feed the current visual frame first so the model observes the latest frame
        # causally before responding to any user prompt arriving on the same slot.
        self._rt_session.push_frame(rgb_frame, timestamp=float(declared_time), drop_oldest=False)
        raw_parts.append(self._drain_until_silence())

        prompts = _texts(user_texts)
        if prompts:
            self._rt_session.push_prompt("\n".join(prompts))
            raw_parts.append(self._drain_until_silence())

        self._last_decode_time = decode_time
        self._step_index += 1
        return parse_output("".join(raw_parts))

    def close(self) -> None:
        self._close_rt_session()
        self.model = None
        self.processor = None
        self._last_decode_time = None
        self._step_index = 0
        self._startup_chunks = []


def create_session(checkpoint: str = DEFAULT_CHECKPOINT, **options: Any) -> MOSSVLRealtimeAdapterSession:
    return MOSSVLRealtimeAdapterSession(checkpoint=checkpoint, **options)
