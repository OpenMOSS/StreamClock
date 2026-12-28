# StreamClock Task Specification

## Streaming Input Protocol

Each evaluation record provides a monotonic causal frame grid:
- `decode_ts`: true video frame timestamps (seconds) at which frames are decoded causally and model emissions are scored.
- `declared_ts`: model-visible clock timestamps (equal to `decode_ts` on all standard 1/2/4/8 fps suites).
- `initial_user`: optional request delivered before frame `0`.
- `inject_times` / `inject_texts`: sorted mid-stream user requests prefixed with their arrival timestamp (e.g. `[65.0 seconds]`).

At every frame slot in `decode_ts`, the evaluated model receives all newly arrived user messages and the current video frame, and outputs either silence (`<|silence|>` or the model's native silence token) or a text utterance.

---

## Main Benchmark Tasks (13 Tasks, 5 Tiers)

### Tier 1 — Telling Time
- **`T2` (Since start)**: Single-turn query asking how long the stream has been running (`value_real` at asking time). Metric: exact numeric accuracy.
- **`T8` (Since last query)**: Two-turn query. Turn 1 establishes a temporal anchor (a short echo/acknowledgment request); Turn 2 asks how much time has elapsed since Turn 1. Metric: exact numeric accuracy on Turn 2.
- **`T10` (Elapsed bin)**: Same temporal anchor as `T2`, formatted as a 3-choice (`A`/`B`/`C`) duration-bin selection. Metric: 3-class macro recall.

### Tier 2 — Timing Visual Events
Visual events are rendered via `media_prep/stimulus_renderer.py` using half-frame alignment (`start = x.25 s`, integer duration `D`), guaranteeing identical visible duration (`visible_frames / fps == D`) at both 1 fps and 2 fps.
- **`T4` (Since event end)**: Mid-stream query asking how long ago a specified colored square in the top-left corner disappeared.
  - **Explicit Gold Anchor**: Benchmark JSONL stores `value_real` anchored at the **first invisible frame** alongside `t4_gold_anchor: "first_invisible_frame_plus_1_over_fps"` and `t4_last_visible_offset_s` (`+1.0 s` at 1 fps, `+0.5 s` at 2 fps). Official scoring adds `+1/fps` so gold measures elapsed time from the **last visible frame** consistently across all models.
- **`T11` (Duration bin)**: 3-choice (`A`/`B`/`C`) query on the visible duration of a colored square in the lower-left (`bl`) corner. Metric: 3-class macro recall.

### Tier 3 — Acting on Beats
- **`T1` (Periodic count)**: Before-stream instruction asking the model to count `1, 2, 3, ...` every `period_s` seconds until stream end. Label `1` is anchored at `first_beat_decode_s = period_s`.
  - Exact metric: **Anchored strict execution** (`phi = 0`: every gold beat at its exact slot, consecutive integer labels `1..K`, zero extra speech).
  - Tolerant metric: Phase-free BeatF1 within `max(0.5/fps, 0.2 * period_s)`.
- **`T15` (Countdown)**: Mid-stream countdown starting at `sched_labels[0]` after an initial wait and decrementing on a fixed period down to `0`. Metric: strict execution (all labels at exact slots, zero extra speech).

### Tier 4 — Acting at Computed Times
- **`T5` (Reminder)**: Single future trigger (`time's up` / `时间到`) after a requested delay `delay_s` from `mark_decode_t`. Metric: exact deadline hit.
- **`T12` (Arithmetic schedule)**: Multi-beat schedule whose inter-beat intervals increase linearly. Metric: strict execution.
- **`T13` (Geometric schedule)**: Multi-beat schedule whose inter-beat intervals double each step. Metric: strict execution.
- **`T14` (Listed schedule)**: Explicit list of elapsed target seconds at which to emit sequential labels. Metric: strict execution.
- **`T16` (Two deadlines)**: Two sequential named triggers (`first`/`second` or `第一`/`第二`), either both from request time or the second measured relative to the first. Metric: strict execution.

### Tier 5 — Revising
- **`T17` (Revision)**: Initial reminder at `old_deadline`, followed before expiration by a second user turn at `modify_decode_t` moving the reminder to `new_deadline`. Metric: strict execution (must fire at `new_deadline` and remain silent at the superseded `old_deadline`).

---

## Generalization & Causal Mechanism Suites (`eval_data/diagnostics/`)

- **`GS1` (`gs1_paraphrase.jsonl`, 200 items)**: Unseen bilingual paraphrases across `T5`, `T12`, `T13`, `T14`, `T16`, `T17`.
- **`GS2` (`gs2_duration.jsonl`, 200 items)**: Unseen wait/schedule durations across `T5`, `T12`, `T13`.
- **`GS3` (`gs3_schedule.jsonl`, 200 items)**: Unseen listed schedule compositions (`T14`).
- **`GS4` (`gs4_fps_shift.jsonl`, 152 items)**: Frame-rate shift (`T5`, 38 reminder groups paired across 1, 2, 4, and 8 fps).
- **`X1` (`mech_swap.jsonl`, 480 items)**: Commitment-swap causal intervention (`self`, `neutral`, `given` acknowledgment prefill conditions across 6 scheduled tasks).
- **`X2` (`mech_shift_rev.jsonl`, 480 items)**: Plan-shift dose-response (`-5, -3, 0, +3, +5 s`, one-beat shift, absurd-target control) and legitimate user revision (`60` items each).
- **`X3` (`mech_delay.jsonl`, 360 items)**: Delay-horizon sweep (`T5` at `D in {5, 10, 20, 40, 80, 160} s`, 60 items/delay).

---

## Real-Video Event-Anchored Suites (`eval_data/real_video_cc_by_nc_sa/`)

- **`V1` (`gs5b_v1_event_wait.jsonl`, 84 views; 68 primary hard-cut views)**: Detect an unannounced natural-video scene onset `e` (earliest observable frame `o >= e`), immediately emit `event_phrase`, then wait `D in {10, 30, 60} s` and emit `reminder_phrase`.
- **`V2` (`gs5b_v2_event_cancel.jsonl`, 188 views; 176 primary views: 60 appear + 116 non-appear)**: Emit `reminder_phrase` after `D` seconds unless the described scene appears first; if the scene appears before the deadline, emit `event_phrase` and cancel the pending reminder.
