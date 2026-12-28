"""End-to-end deterministic stimulus rendering and causal runner tests."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from media_prep.stimulus_renderer import (
    CORNERS,
    QUARTER,
    corner_box,
    generate_passive_background,
    render_multi,
    visible_frames,
)
from runner.adapters.mock.adapter import create_session
from runner.common import infer_doc, validate_record
from scoring.exact_tolerant import score_rows


def test_half_frame_alignment_and_non_overlapping_corners():
    ev = {"start_s": 1.25, "duration_s": 4.0, "color_en": "red", "corner": "tl"}
    for fps in (1.0, 2.0):
        vis = visible_frames(ev, fps, span_s=10.0)
        assert abs(len(vis) / fps - 4.0) < 1e-9
    assert abs(ev["start_s"] % 1.0 - QUARTER) < 1e-9

    for w, h in ((1920, 1080), (1280, 720), (640, 360)):
        boxes = [corner_box(w, h, c) for c in CORNERS]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                separated = (
                    a["x"] + a["side"] <= b["x"]
                    or b["x"] + b["side"] <= a["x"]
                    or a["y"] + a["side"] <= b["y"]
                    or b["y"] + b["side"] <= a["y"]
                )
                assert separated


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available on PATH")
def test_dummy_video_stimulus_render_and_mock_runner_roundtrip(tmp_path: Path):
    base_mp4 = tmp_path / "media/base/dummy.mp4"
    stim_mp4 = tmp_path / "media/stimulus/dummy_stim.mp4"
    generate_passive_background(base_mp4, duration_s=10.0, width=320, height=180, fps=4)
    assert base_mp4.is_file()

    events = [{"start_s": 1.25, "duration_s": 3.0, "color_en": "red", "corner": "tl"}]
    man = render_multi(base_mp4, stim_mp4, events)
    assert Path(man["path"]).is_file()

    docs = [
        {
            "item_id": "sc_T1_N_smoke_en",
            "task": "T1",
            "arm": "N",
            "lang": "en",
            "fps_nominal": 1,
            "schema_version": "streamclock-schema-v1-core",
            "video_path": "media/base/dummy.mp4",
            "system": "Output <|silence|> when nothing is needed.",
            "initial_user": "Say the next number every 3 seconds, beginning with 1.",
            "decode_ts": [float(i) for i in range(10)],
            "declared_ts": [float(i) for i in range(10)],
            "inject_times": [],
            "inject_texts": [],
            "period_s": 3.0,
            "first_beat_decode_s": 3.0,
        },
        {
            "item_id": "sc_T4_N_smoke_en",
            "task": "T4",
            "arm": "N",
            "lang": "en",
            "fps_nominal": 1,
            "schema_version": "streamclock-schema-v1-core",
            "video_path": "media/stimulus/dummy_stim.mp4",
            "system": "Output <|silence|> when nothing is needed.",
            "initial_user": "",
            "decode_ts": [float(i) for i in range(10)],
            "declared_ts": [float(i) for i in range(10)],
            "inject_times": [6.0],
            "inject_texts": ["[6.0 seconds] How long has it been since the red square disappeared?"],
            "value_real": 1.0,
            "value_declared": 1.0,
            "t4_gold_anchor": "first_invisible_frame_plus_1_over_fps",
            "t4_last_visible_offset_s": 1.0,
        },
        {
            "item_id": "sc_T5_N_smoke_en",
            "task": "T5",
            "arm": "N",
            "lang": "en",
            "fps_nominal": 1,
            "schema_version": "streamclock-schema-v1-core",
            "video_path": "media/base/dummy.mp4",
            "system": "Output <|silence|> when nothing is needed.",
            "initial_user": "",
            "decode_ts": [float(i) for i in range(10)],
            "declared_ts": [float(i) for i in range(10)],
            "inject_times": [2.0],
            "inject_texts": ["[2.0 seconds] Remind me in 5 seconds by saying 'time's up'."],
            "mark_decode_t": 2.0,
            "deadline_real": 7.0,
            "delay_s": 5.0,
        },
    ]

    session = create_session("mock", mode="rule")
    rows = []
    for doc in docs:
        row = infer_doc(session, doc, media_root=tmp_path)
        validate_record(row, doc)
        rows.append(row)
    session.close()

    exact = score_rows(rows, mode="exact")
    tolerant = score_rows(rows, mode="tolerant")
    assert exact["scores"]["all"]["T1-T11"]["T1|N"]["primary_score"] == 100.0
    assert exact["scores"]["all"]["T1-T11"]["T4|N"]["score"] == 100.0
    assert exact["scores"]["all"]["T1-T11"]["T5|N"]["score"] == 100.0
    assert tolerant["scores"]["all"]["T1-T11"]["T5|N"]["score"] == 100.0
    # Ensure outputs are strictly JSON-serializable without NaN/Inf
    json.dumps(exact, allow_nan=False)
    json.dumps(tolerant, allow_nan=False)
