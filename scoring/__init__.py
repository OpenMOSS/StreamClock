"""Unified StreamClock scoring package.

Provides:
- Exact-frame (zero-tolerance) and official tolerant scoring for all 13 main tasks,
  with merged anchored T1 metrics and explicit T4 last-visible-frame anchoring.
- Acknowledgment and commitment-text stripping (`strip_ack`).
- Mechanism diagnostics (`mechanism`: plan expression, replanning, intervention outcome).
- Real-video causal scoring (`gs5`: event-then-wait V1 and event-cancel V2).
- Deterministic gold-table upper bound (`timer_baseline`).
"""
from .exact_tolerant import score_rows, score_streamclock_suite
from .gs5 import detection as gs5_detection, observable_anchor, score as score_gs5
from .mechanism import classify_intervention, expressed_plan, plan_values, replanning, user_update_success
from .strip_ack import dec, expected_ack, first_clause, instruction_times, rewrite
from .t1_anchored import anchored as score_t1_anchored
from .timer_baseline import golden_schedule, run_gold_timer

__all__ = [
    "score_rows",
    "score_streamclock_suite",
    "score_t1_anchored",
    "rewrite",
    "first_clause",
    "instruction_times",
    "dec",
    "expected_ack",
    "plan_values",
    "expressed_plan",
    "replanning",
    "classify_intervention",
    "user_update_success",
    "observable_anchor",
    "gs5_detection",
    "score_gs5",
    "golden_schedule",
    "run_gold_timer",
]
