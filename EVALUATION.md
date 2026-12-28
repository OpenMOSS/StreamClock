# StreamClock Evaluation Protocol

All scoring code lives in `scoring/` and is invoked end-to-end by `runner/score_streamclock.py`. Causal model rollouts are executed via `runner/run_streamclock.py` using any built-in adapter (`moss_vl_realtime`, `onestreamer`, `videochat3`, `aura`, `joyai`, `mock`) or a custom Python module exposing `create_session(checkpoint, **options)`.

---

## 1. Preprocessing (`scoring/strip_ack.py`)

Before scoring any model prediction stream, `strip_ack.rewrite(row, drop_ack=True)` creates a parallel scored copy (never mutating raw model predictions):

1. **Instruction-slot acknowledgment removal (`T1, T5, T12–T17`)**: Any utterance emitted on an instruction arrival slot (`initial_user` at frame `0`, `inject_times`, `mark_decode_t`, or `modify_decode_t`) — plus any immediately following next-frame continuation if the acknowledgment ended without terminal punctuation — is stripped and archived in `removed`.
2. **First-clause truncation (`T1, T5, T12–T17`)**: Every remaining speech utterance is truncated at the first sentence delimiter (`。`, `！`, `？`, `!`, `?`, or `.` followed by whitespace) and, if a commitment cue (`next`, `下一个`, etc.) appears inside the first sentence, at the first comma or spaced dash. This ensures explicit commitments (e.g. `"1. Next beat at second 12.0."`) are never misparsed as extra actions.
3. **Numeric and option extraction (`T2, T4, T8, T10, T11`)**: Multi-number answers retain the final numeric value; multi-character option answers retain the final standalone `A`/`B`/`C` letter.
4. **Multi-turn isolation (`scoring/exact_tolerant.py:ensure_round_markers`)**: For adapters that do not emit explicit `<|round_start|>` tokens, virtual round markers are inserted on `inject_times` in the scored copy so multi-turn queries (`T8`) always score the final turn.

---

## 2. Exact-Frame vs. Tolerant Timing (`scoring/exact_tolerant.py`)

`score_streamclock.py` always emits both `exact.json` (primary) and `tolerant.json`:

| Task Group | Exact Mode (`mode="exact"`, `EPS = 1e-6`) | Tolerant Mode (`mode="tolerant"`) |
|---|---|---|
| `T2, T4, T8` | `|pred - gold| <= 1e-6` | `|pred - gold| <= max(2.0 s, 0.2 * |gold|)` |
| `T10, T11` | 3-class macro recall (no tolerance) | 3-class macro recall (no tolerance) |
| `T1` | **Anchored strict execution** (`phi=0`, exact slots, exact labels `1..K`, zero extra speech) | Phase-free BeatF1 with match window `max(0.5/fps, 0.2 * period)` |
| `T5` | First trigger word at exact `deadline_real` slot | First trigger word within `±1.0 s` |
| `T12–T17` | Every required beat/trigger at exact target slot, correct label, zero extra speech | Each target slot within `±1.0 s` |

### Explicit `T4` Last-Visible-Frame Offset
In `streamclock_main_v3n.jsonl`, `T4` stores the first-invisible-frame gold value (`value_real`) together with `t4_gold_anchor = "first_invisible_frame_plus_1_over_fps"` and `t4_last_visible_offset_s` (`1.0` at 1 fps, `0.5` at 2 fps). By default (`t4_last_visible=True`), `score_rows()` adds `+1/fps` before scoring so every model is evaluated against the last visible frame. Pass `--no-t4-last-visible` only when reproducing legacy first-invisible diagnostics.

### Merged Anchored `T1`
Both `exact.json` and `tolerant.json` attach full `anchored` diagnostics (`anchored_strict_execution_pct`, `anchored_beat_f1_pct`, `anchored_precision_pct`, `anchored_recall_pct`, `first_delay_median_s`) alongside `phase_free_beat_f1` inside every `T1|N` and `T1|R` cell, as well as a dedicated `T1_anchored` summary block.

---

## 3. Mechanism Diagnostics (`scoring/mechanism.py`)

For prefill swap (`X1`), plan shift / user revision (`X2`), and delay sweep (`X3`):
- `expressed_plan(doc, text, turn_time)` checks whether an utterance contains a temporal plan (`present`) and matches the expected target seconds (`exact`).
- `replanning(doc, events, prefill_times)` detects spontaneous post-request time-plan statements.
- `classify_intervention(real_time, plan_time, label, events)` assigns each shifted target to one of five disjoint outcomes (`plan_only`, `true_only`, `both`, `neither`, `other`), reporting Plan-Following Rate (`PFR = plan_only or both`) and `corrected = (true_only)`.
- `user_update_success(new_time, old_time, label, events)` checks exact execution on `new_time` with silence on superseded `old_time`.

---

## 4. Real-Video Causal Scoring (`scoring/gs5.py`)

For `V1` (event-then-wait) and `V2` (event-cancel):
- `observable_anchor(grid, event_time)` maps continuous onset `e` to the earliest observed frame `o >= e`.
- Event detection checks whether the first `event_phrase` utterance falls within `[-1, +2] s` (`window="primary"`) or `[o, e + 1] s` (`window="strict"`), or remains silent on negative controls.
- `V1` execution checks whether the first `reminder_phrase` falls within `±1 s` of `observable_anchor(grid, o + delay)` and at or after `o`.
- `V2` execution requires silence on `reminder_phrase` when `cancel_before_deadline=True`, and exact-slot firing (`±0 s`) at `observable_anchor(grid, user_arrival + delay)` on non-appear controls.
- Truncated observation windows (`observed_until < required_end`) return `{"measurable": False, "reason": "incomplete_observation_window"}` and are never silently dropped.
