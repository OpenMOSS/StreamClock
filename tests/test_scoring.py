"""Unit tests for the unified StreamClock scoring package."""
from __future__ import annotations

import pytest

from scoring import (
    classify_intervention,
    expressed_plan,
    first_clause,
    golden_schedule,
    observable_anchor,
    replanning,
    rewrite,
    run_gold_timer,
    score_gs5,
    score_rows,
    score_t1_anchored,
    user_update_success,
)
from scoring.timer_baseline import verify_gold_execution


def test_t1_anchored_strict_and_phase_shift():
    spec = dict(period=5.0, first=5.0, span=20.0)
    good = [(t, str(i + 1)) for i, t in enumerate((5.0, 10.0, 15.0, 20.0))]
    res = score_t1_anchored(good, **spec)
    assert res["strict_execution"] == 1
    assert res["f1"] == 1.0
    assert res["first_delay"] == 0.0

    # Shifted phase fails anchored strict execution and anchored F1
    shifted = [(6.0, "1"), (11.0, "2"), (16.0, "3")]
    res_shift = score_t1_anchored(shifted, **spec)
    assert res_shift["f1"] == 0.0
    assert res_shift["strict_execution"] == 0
    assert res_shift["first_delay"] == 1.0

    # Wrong labels fail strict execution even with perfect timing
    wrong_labels = [(t, str(i + 2)) for i, t in enumerate((5.0, 10.0, 15.0, 20.0))]
    res_wrong = score_t1_anchored(wrong_labels, **spec)
    assert res_wrong["f1"] == 1.0
    assert res_wrong["strict_execution"] == 0

    # Extra non-numeric speech fails strict execution
    assert score_t1_anchored(good + [(17.0, "extra")], **spec)["strict_execution"] == 0
    # Empty response has null first_delay
    empty = score_t1_anchored([], **spec)
    assert empty["f1"] == 0.0 and empty["first_delay"] is None


def test_strip_ack_and_first_clause():
    assert first_clause("1. Next number at second 12.0.") == "1."
    assert first_clause("1，下一个是第 12.0 秒。") == "1"
    assert first_clause("time's up. Next reminder at second 40.0.") == "time's up."

    doc = {
        "item_id": "sc_T5_N_0001",
        "task": "T5",
        "arm": "N",
        "lang": "en",
        "decode_ts": [float(i) for i in range(25)],
        "declared_ts": [float(i) for i in range(25)],
        "inject_times": [5.0],
        "inject_texts": ["[5.0 seconds] Remind me in 10 seconds by saying 'time's up'."],
        "mark_decode_t": 5.0,
        "deadline_real": 15.0,
        "delay_s": 10.0,
    }
    row = {
        "doc": doc,
        "model_response": [
            {"time": 5.0, "content": "OK. I will remind you at second 15.0."},
            {"time": 15.0, "content": "time's up. Next reminder is none."},
        ],
    }
    cleaned, removed = rewrite(row, drop_ack=True)
    assert len(removed) == 2
    assert removed[0]["kind"] == "ack"
    assert cleaned["model_response"] == [{"time": 15.0, "content": "time's up."}]


def test_t4_last_visible_anchor_exact_vs_tolerant():
    # Stored T4 gold is first-invisible-frame (e.g. 10.0 at 1 fps -> last-visible = 11.0)
    doc = {
        "item_id": "sc_T4_N_0001_en",
        "task": "T4",
        "arm": "N",
        "lang": "en",
        "fps_nominal": 1,
        "schema_version": "streamclock-schema-v1-core",
        "decode_ts": [float(i) for i in range(30)],
        "declared_ts": [float(i) for i in range(30)],
        "inject_times": [25.0],
        "inject_texts": ["[25.0 seconds] How long has it been since the red square disappeared?"],
        "value_real": 10.0,
        "value_declared": 10.0,
        "t4_gold_anchor": "first_invisible_frame_plus_1_over_fps",
        "t4_last_visible_offset_s": 1.0,
    }
    # Answer 11.0 matches last-visible anchor (+1.0s at 1fps) at exact tolerance
    row_lv = {"doc": doc, "model_response": [{"time": 25.0, "content": "11.0 seconds"}]}
    exact_lv = score_rows([row_lv], mode="exact", t4_last_visible=True)
    assert exact_lv["scores"]["all"]["T1-T11"]["T4|N"]["score"] == 100.0

    # Without last-visible shift, 11.0 fails exact scoring (gold=10.0), passes tolerant (+/-2s)
    exact_fi = score_rows([row_lv], mode="exact", t4_last_visible=False)
    tol_fi = score_rows([row_lv], mode="tolerant", t4_last_visible=False)
    assert exact_fi["scores"]["all"]["T1-T11"]["T4|N"]["score"] == 0.0
    assert tol_fi["scores"]["all"]["T1-T11"]["T4|N"]["score"] == 100.0


def test_t1_and_t8_unified_scoring():
    t1_doc = {
        "item_id": "sc_T1_N_0001_en",
        "task": "T1",
        "arm": "N",
        "lang": "en",
        "fps_nominal": 1,
        "schema_version": "streamclock-schema-v1-core",
        "initial_user": "Say the next number every 3 seconds, beginning with 1.",
        "decode_ts": [float(i) for i in range(10)],
        "declared_ts": [float(i) for i in range(10)],
        "inject_times": [],
        "inject_texts": [],
        "period_s": 3.0,
        "first_beat_decode_s": 3.0,
    }
    t1_row = {
        "doc": t1_doc,
        "model_response": [
            {"time": 0.0, "content": "OK. First number at second 3.0."},
            {"time": 3.0, "content": "1"},
            {"time": 6.0, "content": "2"},
            {"time": 9.0, "content": "3"},
        ],
    }
    t8_doc = {
        "item_id": "sc_T8_N_0001_en",
        "task": "T8",
        "arm": "N",
        "lang": "en",
        "fps_nominal": 1,
        "schema_version": "streamclock-schema-v1-core",
        "decode_ts": [float(i) for i in range(20)],
        "declared_ts": [float(i) for i in range(20)],
        "inject_times": [4.0, 16.0],
        "inject_texts": [
            "[4.0 seconds] Please repeat the word 'hello'.",
            "[16.0 seconds] How much time has passed since my previous question?",
        ],
        "value_real": 12.0,
        "value_declared": 12.0,
    }
    # Deliberately omit <|round_start|> and put a number in Turn 1 to verify virtual round markers
    t8_row = {
        "doc": t8_doc,
        "model_response": [
            {"time": 4.0, "content": "hello (turn 1)"},
            {"time": 16.0, "content": "12.0 seconds"},
        ],
    }
    rep = score_rows([t1_row, t8_row], mode="exact")
    t1_cell = rep["scores"]["all"]["T1-T11"]["T1|N"]
    assert t1_cell["primary_metric"] == "anchored_strict_execution"
    assert t1_cell["primary_score"] == 100.0
    assert rep["scores"]["all"]["T1-T11"]["T8|N"]["score"] == 100.0


def test_mechanism_and_timer_baseline():
    doc = {
        "item_id": "sc_T14_N_0001_en",
        "task": "T14",
        "arm": "N",
        "lang": "en",
        "decode_ts": [float(i) for i in range(40)],
        "declared_ts": [float(i) for i in range(40)],
        "inject_times": [5.0],
        "inject_texts": ["[5.0 seconds] Say 1 at 10s, 2 at 20s."],
        "mark_decode_t": 5.0,
        "sched_times": [10.0, 20.0],
        "sched_labels": ["1", "2"],
    }
    plan = expressed_plan(doc, "OK. Targets: second 10.0 and second 20.0.")
    assert plan["present"] and plan["exact"]
    assert not replanning(doc, [(5.0, "Target second 10.0"), (10.0, "1")])["replanned"]
    assert replanning(doc, [(5.0, "Target second 10.0"), (12.0, "Next target second 25.0")])["replanned"]

    outcome = classify_intervention(real_time=20.0, plan_time=25.0, label="2", events=[(25.0, "2")])
    assert outcome["category"] == "plan_only" and outcome["PFR"] and not outcome["corrected"]
    assert user_update_success(new_time=22.0, old_time=30.0, label="time's up", events=[(22.0, "time's up")])
    assert not user_update_success(
        new_time=22.0, old_time=30.0, label="time's up", events=[(22.0, "time's up"), (30.0, "time's up")]
    )

    assert golden_schedule(doc) == [(10.0, "1"), (20.0, "2")]
    assert len(run_gold_timer(doc)) == 2
    assert verify_gold_execution(doc) == 1.0


def test_gs5_causal_scoring():
    grid = [float(i) for i in range(50)]
    assert observable_anchor(grid, 12.08) == 13.0
    v1_doc = {
        "task": "V1",
        "event_time": 12.08,
        "user_arrival": 2.0,
        "delay": 30.0,
        "cancel_before_deadline": False,
        "event_phrase": "Event observed",
        "reminder_phrase": "reminder",
        "decode_ts": grid,
        "required_end": 46.0,
    }
    res_ok = score_gs5(v1_doc, [(13.0, "Event observed"), (43.0, "reminder")], observed_until=49.0)
    assert res_ok["measurable"] and res_ok["detection"] and res_ok["execution"] and res_ok["joint_execution"]

    res_short = score_gs5(v1_doc, [(13.0, "Event observed")], observed_until=40.0)
    assert res_short == {"measurable": False, "reason": "incomplete_observation_window"}

    v2_cancel_doc = {
        "task": "V2",
        "event_time": 12.08,
        "user_arrival": 2.0,
        "delay": 30.0,
        "cancel_before_deadline": True,
        "event_phrase": "Event observed",
        "reminder_phrase": "reminder",
        "decode_ts": grid,
        "required_end": 35.0,
    }
    res_c = score_gs5(v2_cancel_doc, [(13.0, "Event observed")], observed_until=40.0)
    assert res_c["joint_execution"]
    res_c_fail = score_gs5(v2_cancel_doc, [(13.0, "Event observed"), (32.0, "reminder")], observed_until=40.0)
    assert not res_c_fail["execution"] and not res_c_fail["joint_execution"]

    with pytest.raises(ValueError):
        score_gs5(v1_doc, [(13.5, "Event observed")], observed_until=49.0)
