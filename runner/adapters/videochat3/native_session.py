"""Native VideoChat3 system prompt and FIFO StreamingSession.

Extracted verbatim (apart from imports) from MCG-NJU/VideoChat3-4B
inference_fast_vc3.py, revision 9f6107bdfee9686dfe493444022f5cf79a1a6acf.
Upstream code/model license: Apache-2.0. See provenance.json and LICENSE.
The video extractor and heavy inference engine are intentionally not included.
"""
from __future__ import annotations
import re
from typing import List, Optional
from PIL import Image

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
""".strip()

_TAG_RE = re.compile(r"^\s*(</Silence>|</Standby>|</Response>)")


class StreamingSession:
    """Stateful per-video session with sliding window."""

    def __init__(
        self,
        engine: VideoChat3StreamEngine,
        system: Optional[str] = SYSTEM,
        question: Optional[str] = None,
        question_time: int = 0,
        max_rounds: int = 32,
        global_question: bool = True,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        debug: bool = False,
    ):
        self.engine = engine
        self.system = system
        self.question = question
        self.question_time = question_time
        self.max_rounds = max_rounds
        self.global_question = global_question
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.debug = debug

        self._messages: List[dict] = []
        self._last_answer: Optional[str] = None
        # Tracks the round_idx of the first user message currently in the window.
        self._window_start_round: int = 0

    def _user_content(
        self,
        frame: Image.Image,
        round_idx: int,
        include_question: bool,
        frame_max_pixels: Optional[int] = None,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
    ) -> List[dict]:
        """Build user message content for a single frame."""
        if time_start is None:
            time_start = float(round_idx)
        if time_end is None:
            time_end = time_start + 1.0
        time_tag = f"<{time_start:g}s-{time_end:g}s>"
        text = time_tag
        if include_question and self.question:
            text = f"{self.question}\n{text}"
        frames = frame if isinstance(frame, (list, tuple)) else [frame]
        content = []
        for one_frame in frames:
            image_item: dict = {"type": "image", "image": one_frame}
            if frame_max_pixels is not None:
                image_item["min_pixels"] = 28 * 28
                image_item["max_pixels"] = frame_max_pixels
            content.append(image_item)
        content.append({"type": "text", "text": text})
        return content

    def _inject_question(self, msg: dict) -> None:
        """Prepend the question into the text part of a user message (in-place)."""
        if not self.question:
            return
        content = msg.get("content", [])
        for i, item in enumerate(content):
            if item.get("type") == "text":
                if self.question not in item.get("text", ""):
                    new_item = dict(item)
                    new_item["text"] = self.question + "\n" + new_item["text"]
                    msg["content"] = list(content)
                    msg["content"][i] = new_item
                break

    @staticmethod
    def _text_only(text: str) -> List[dict]:
        """Wrap plain text as a single-item content list (required by VideoChat3 processor)."""
        return [{"type": "text", "text": text}]

    def _append_turn(
        self,
        frame: Image.Image,
        round_idx: int,
        frame_max_pixels: Optional[int] = None,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
    ) -> None:
        if not self._messages:
            # First frame: include question if global_question or round matches question_time.
            # VideoChat3's processor requires content to always be List[dict], never bare str.
            if self.system:
                self._messages.append(
                    {"role": "system", "content": self._text_only(self.system)}
                )
            include_q = self.global_question or (round_idx == self.question_time)
            self._messages.append(
                {
                    "role": "user",
                    "content": self._user_content(
                        frame, round_idx, include_q, frame_max_pixels,
                        time_start, time_end,
                    ),
                }
            )
            self._window_start_round = round_idx
            return

        # Subsequent frames: append last assistant answer then new user turn.
        if self._last_answer is not None:
            self._messages.append(
                {"role": "assistant", "content": self._text_only(self._last_answer)}
            )

        # FIX 1: do NOT re-inject question on every turn when global_question=True.
        # The question was already placed in the first message; only re-include it
        # if this specific round_idx is question_time.
        include_q = (round_idx == self.question_time)
        self._messages.append(
            {
                "role": "user",
                "content": self._user_content(
                    frame, round_idx, include_q, frame_max_pixels,
                    time_start, time_end,
                ),
            }
        )

        # Sliding window: keep at most max_rounds user turns.
        user_count = sum(1 for m in self._messages if m.get("role") == "user")
        if user_count > self.max_rounds:
            rounds_to_remove = user_count - self.max_rounds
            sys_offset = 1 if self._messages and self._messages[0].get("role") == "system" else 0

            for _ in range(rounds_to_remove):
                # Remove oldest user message.
                if (
                    sys_offset < len(self._messages)
                    and self._messages[sys_offset].get("role") == "user"
                ):
                    del self._messages[sys_offset]
                # Remove the paired assistant message (if present).
                if (
                    sys_offset < len(self._messages)
                    and self._messages[sys_offset].get("role") == "assistant"
                ):
                    del self._messages[sys_offset]

            self._window_start_round += rounds_to_remove

            # FIX 2: Re-inject question into the new first user message if it was
            # lost due to truncation.
            # Mirrors the original Qwen3-VL logic:
            #   include_q_start = global_question OR (question_time == new window start)
            new_first_idx = next(
                (i for i, m in enumerate(self._messages) if m.get("role") == "user"), None
            )
            if new_first_idx is not None:
                include_q_start = self.global_question or (
                    self.question_time == self._window_start_round
                )
                if include_q_start:
                    self._inject_question(self._messages[new_first_idx])

    def step(
        self,
        frame: Image.Image,
        round_idx: int,
        frame_max_pixels: Optional[int] = None,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
    ) -> str:
        """Feed one frame and return the model answer for this round."""
        self._append_turn(
            frame,
            round_idx,
            frame_max_pixels=frame_max_pixels,
            time_start=time_start,
            time_end=time_end,
        )

        if self.debug:
            msgs = self._messages
            user_turns = sum(1 for m in msgs if m.get("role") == "user")
            self.engine._dbg(
                f"\n###### StreamingSession.step round_idx={round_idx} "
                f"question_time={self.question_time} global_question={self.global_question} "
                f"| turns={len(msgs)} user_turns={user_turns} "
                f"window_start={self._window_start_round} ######"
            )

        if round_idx < self.question_time:
            answer = "</Silence>"
            if self.debug:
                self.engine._dbg(
                    f"  [round {round_idx}] short-circuit '</Silence>' "
                    f"(round_idx < question_time={self.question_time})"
                )
        else:
            answer = self.engine.infer(
                self._messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
            )

        self._last_answer = answer
        return answer

    def reset(self) -> None:
        self._messages = []
        self._last_answer = None
        self._window_start_round = 0

