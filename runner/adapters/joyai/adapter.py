"""Causal JoyAI frame session; follows FastBench's native JoyAI path.

Heavy dependencies are imported only when the first generation is requested.
The runner owns media decoding and user arrival timing, never this adapter.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any

SILENCE = "</silence>"
RESPONSE = "</response>"
DELEGATION = "</delegation>"
QUERY_HEADER = "[User Query (IMPORTANT — follow this instruction)]"
FASTBENCH_REVISION = "277ab8826d943e62c8b7a9fefc44b229bfe55d2b"
JOY_REVISION = "32add65c0f0f1525d4a9cb2cfdea6a496d34b4d8"

# Official live_adapter.DEFAULT_SYSTEM_PROMPT_NO_DELEGATION. The released
# deployment also has a separate external solver, which this adapter omits.
NATIVE_SYSTEM = """You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following two actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

## Important
There is NO delegation action. NEVER output </delegation> or hand off questions to any background solver."""


def normalize_output(text: str) -> str:
    """FastBench action parsing, preserving multiline StreamClock reasoning/answers."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    for token in ("<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(token, "")
    raw = raw.strip()
    positions = [(raw.find(marker), marker) for marker in (RESPONSE, SILENCE)
                 if marker in raw]
    if positions:
        _, marker = min(positions)
        if marker == SILENCE:
            return SILENCE
        raw = raw.split(marker, 1)[1].strip()
        raw = raw.replace(RESPONSE, "").replace(SILENCE, "").strip()
        # Unlike FastBench's spoken first-line policy, StreamClock's reasoning
        # extraction needs the complete body: the answer may be on line two.
        return RESPONSE + (" " + raw if raw else "")
    return RESPONSE + " " + raw if raw else SILENCE


def parse_output(raw: str) -> dict[str, str]:
    normalized = normalize_output(raw)
    if normalized == SILENCE:
        return {"text": "", "action": "silence", "raw": str(raw)}
    spoken = normalized[len(RESPONSE):].strip()
    # Preserve an unexpected native handoff as a model decision, never call an
    # external solver and never score the delegated question as its answer.
    for marker in (DELEGATION, "<delegation>"):
        if marker in spoken:
            # Mixed speech and handoff cannot be represented as two simultaneous
            # actions in the shared contract. Preserve all of it in raw, with an
            # empty answer: do not turn the handoff/prefix into a scored answer.
            return {"text": "", "action": "delegate", "raw": str(raw)}
    return {"text": spoken, "action": "response" if spoken else "silence",
            "raw": str(raw)}


class JoySession:
    def __init__(self, checkpoint: str, *, max_new_tokens: int = 64,
                 repetition_penalty: float = 1.0, max_history_turns: int = 100,
                 max_pixels: int = 262144, device: str = "cuda",
                 max_input_tokens: int = 32768,
                 attn_implementation: str = "sdpa", dtype: str = "bfloat16",
                 local_files_only: bool = False, backend: Any = None,
                 **options: Any):
        if options:
            raise TypeError(f"Unsupported JoyAI adapter options: {sorted(options)}")
        if max_history_turns < 1 or max_pixels < 1024 or max_new_tokens < 1:
            raise ValueError("history turns, pixel budget and token budget must be positive")
        if max_input_tokens <= max_new_tokens:
            raise ValueError("max_input_tokens must reserve room for max_new_tokens")
        self.checkpoint = checkpoint
        self.max_new_tokens = int(max_new_tokens)
        self.repetition_penalty = float(repetition_penalty)
        self.max_history_turns = int(max_history_turns)
        self.max_pixels = int(max_pixels)
        self.max_input_tokens = int(max_input_tokens)
        self.device, self.attn_implementation, self.dtype = device, attn_implementation, dtype
        self.local_files_only = bool(local_files_only)
        self.backend = backend
        self.model = self.processor = self.process_vision_info = None
        self.reset({})

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model": "JoyAI-VL-Interaction", "checkpoint": self.checkpoint,
            "backend": "transformers.Qwen3VLForConditionalGeneration",
            "native_control_tokens": [SILENCE, RESPONSE, DELEGATION],
            "native_system_prompt": "DEFAULT_SYSTEM_PROMPT_NO_DELEGATION",
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "max_pixels": self.max_pixels, "max_history_turns": self.max_history_turns,
            "context_budget_including_generation": self.max_input_tokens,
            "context_overflow_policy": "raise; never truncate user instructions or answers",
            "attn_implementation": self.attn_implementation, "dtype": self.dtype,
            "decision_cadence": "one decision per supplied StreamClock frame (N 1fps/R 2fps)",
            "clock": "declared_time only; decode_time is never exposed to the model",
            "visual_memory": "last max_history_turns frames; evicted query/response text retained",
            "external_summary_model": None, "external_delegate_model": None,
            "persistent_kv_cache": False, "generation_use_cache": True,
            "deviations": ["StreamClock frame cadence replaces FastBench one-second chunk cadence",
                           "no external summary model or background solver",
                           "preserve full multiline response body for StreamClock reasoning extraction",
                           "bounded image history plus verbatim query/response text archive"],
            "upstream": {
                "FastBench": {"repo": "https://github.com/Ashone3/FastBench",
                              "commit": FASTBENCH_REVISION,
                              "files": ["run_stream_eval.py", "hf_openai_server.py"],
                              "functions": ["normalize_native_joyai_output",
                                            "_run_sample_native_joyai", "Qwen3VLEngine.generate"]},
                "JoyAI": {"repo": "https://github.com/jd-opensource/JoyAI-VL-Interaction",
                          "commit": JOY_REVISION,
                          "file": "services/webinfer/live_adapter.py",
                          "functions": ["DEFAULT_SYSTEM_PROMPT_NO_DELEGATION",
                                        "_build_internal_user_message", "normalize_model_output"]},
            },
        }

    def reset(self, doc: dict[str, Any]) -> None:
        # Do not store future inject_texts, gold fields, video paths or clocks.
        self.initial_user = str(doc.get("initial_user") or "").strip()
        self.turns: deque[dict[str, Any]] = deque()
        self.archived_dialogue: list[dict[str, Any]] = []
        self.last_decode_time: float | None = None
        self.step_count = 0

    def _messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": NATIVE_SYSTEM}]
        if self.archived_dialogue:
            # Actual former instructions/responses; this is not an invented VLM
            # summary of discarded frames. Original declared tags stay attached.
            messages.extend(deepcopy(self.archived_dialogue))
        for turn in self.turns:
            messages.append(turn["user"])
            if "assistant" in turn:
                messages.append({"role": "assistant", "content": turn["assistant"]})
        return messages

    def _archive_oldest(self) -> None:
        turn = self.turns.popleft()
        when = turn["declared_time"]
        if turn["query"]:
            self.archived_dialogue.append({"role": "user", "content":
                f"{QUERY_HEADER}\n{turn['query']}\n<{when:g} seconds>"})
        spoken = turn.get("assistant", SILENCE)
        if spoken != SILENCE:
            # If no query message precedes this answer, provide a user text
            # timestamp to keep normal alternating chat roles where possible.
            if not turn["query"]:
                self.archived_dialogue.append({"role": "user", "content": f"<{when:g} seconds>"})
            self.archived_dialogue.append({"role": "assistant", "content": spoken})

    def step(self, frame: Any, decode_time: float, declared_time: float,
             user_texts: list[str]) -> dict[str, str]:
        now = float(decode_time)
        if self.last_decode_time is not None and now <= self.last_decode_time:
            raise ValueError("JoyAI received a non-increasing decode clock")
        # Instructions are delivered only by reset(initial_user) or this step's
        # user_texts. No access to the future injection schedule is needed.
        queries = ([self.initial_user] if self.step_count == 0 and self.initial_user else [])
        queries += [str(text).strip() for text in user_texts if str(text).strip()]
        query = "\n".join(queries)
        while len(self.turns) >= self.max_history_turns:
            self._archive_oldest()
        content = []
        if query:
            content.append({"type": "text", "text": QUERY_HEADER + "\n" + query})
        content.append({"type": "text", "text": f"<{float(declared_time):g} seconds>"})
        content.append({"type": "image", "image": frame.copy(), "max_pixels": self.max_pixels})
        turn = {"user": {"role": "user", "content": content},
                "query": query, "declared_time": float(declared_time)}
        self.turns.append(turn)
        raw = self._generate(self._messages())
        turn["assistant"] = normalize_output(raw)
        self.last_decode_time = now
        self.step_count += 1
        return parse_output(raw)

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        dtype = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                 "float16": torch.float16, "fp16": torch.float16,
                 "float32": torch.float32, "fp32": torch.float32}.get(self.dtype)
        if dtype is None:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint, trust_remote_code=False, local_files_only=self.local_files_only)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.checkpoint, torch_dtype=dtype, device_map=self.device,
            attn_implementation=self.attn_implementation,
            local_files_only=self.local_files_only).eval()
        self.process_vision_info = process_vision_info

    def _check_context(self, input_length: int) -> None:
        model_limit = getattr(getattr(getattr(self.model, "config", None), "text_config", None),
                              "max_position_embeddings", self.max_input_tokens)
        limit = min(self.max_input_tokens, int(model_limit))
        requested = int(input_length) + self.max_new_tokens
        if requested > limit:
            raise RuntimeError(
                f"JoyAI context budget exceeded: {input_length} input tokens + "
                f"{self.max_new_tokens} generation tokens > {limit}. "
                "Adjust max_history_turns/max_pixels or explicitly increase max_input_tokens; "
                "the adapter will not silently truncate instructions or generated answers.")

    def _generate(self, messages: list[dict[str, Any]]) -> str:
        if self.backend is not None:
            return str(self.backend.generate(messages=messages, max_new_tokens=self.max_new_tokens,
                                             repetition_penalty=self.repetition_penalty,
                                             skip_special_tokens=False))
        self._load()
        import torch
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.process_vision_info(messages, image_patch_size=16)
        inputs = self.processor(text=[text], images=images, videos=videos,
                                return_tensors="pt")
        self._check_context(inputs.input_ids.shape[1])
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          repetition_penalty=self.repetition_penalty,
                                          do_sample=False, use_cache=True)
        return self.processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)[0]

    def close(self) -> None:
        self.turns.clear()
        self.archived_dialogue.clear()
        self.model = self.processor = self.process_vision_info = None


def create_session(checkpoint: str, **options: Any) -> JoySession:
    return JoySession(checkpoint, **options)
