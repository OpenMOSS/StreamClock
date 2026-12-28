"""Core task harvester (T1, T2, T3, T4, T5, T8), speech normalization, and clock-axis verification."""
from __future__ import annotations

""


import argparse
import collections
import json
import os
import re
import sys
import unicodedata

from .score_core import (              
    accuracy_score, beat_metrics, deadline_metrics, parse_seconds, skill_score,
)

                                                                          
                                                              
                                                  
                                    
 
                                                  
 
                                                                
                                              
                          
                                          
                             
ARM_ORDER = ["N", "R", "F", "S"]
ARM_NAME = {"N": "Clock-1fps", "R": "Clock-2fps", "F": "FrozenClock", "S": "FastClock-2x"}
ARM_DESC = {
    "N": ("True frame clock at 1 fps", "Baseline (1 fps)"),
    "R": ("True frame clock at 2 fps", "Frame-rate sensitivity"),
    "F": ("Frame clock frozen at 0 s", "Internalized timing without clock"),
    "S": ("Declared clock runs 2x faster than real time", "Clock reliance vs. internal timing"),
}
TASK_ORDER = ["T1", "T2", "T3", "T4", "T5", "T8"]
TASK_NAME = {
    "T1": "Periodic count",
    "T2": "Since start",
    "T3": "Event duration",
    "T4": "Since event end",
    "T5": "Reminder",
    "T8": "Since last query",
}
TASK_ASK = {
    "T1": "Say the next number every N seconds.",
    "T2": "How long have we been watching? (anchor = stream start)",
    "T3": "How long was the colored square visible?",
    "T4": "How long has it been since the colored square disappeared?",
    "T5": "Remind me after D seconds by saying the trigger phrase.",
    "T8": "Turn 1 echo anchor -> Turn 2: how long since my previous question?",
}
METRIC_NAME = {"BeatF1": "BeatF1", "Accuracy": "Accuracy", "Hit@1s": "Hit@1s"}

BARE_NUM = re.compile(r"^\s*[\(（]?\s*(\d{1,3})\s*[\)）]?\s*[。.、,，!！]?\s*$")
T5_TRIGGER = re.compile(r"时间到|时候到|time'?s?\s*up", re.I)
CTRL = re.compile(r"^<\|.*\|>$")                                         
                                          
                                        
                              
REFUSAL = re.compile(r"无法|不能|没有.{0,6}(时间|时刻|戳)|难以|不确定|看不到|未知")

def load(raw_root):
    rows = []
    for dirpath, _, files in os.walk(raw_root):
        if "raw_data.jsonl" in files:
            with open(os.path.join(dirpath, "raw_data.jsonl"), encoding="utf-8") as f:
                rows += [json.loads(l) for l in f]
    return rows

def parse_spec(spec):
    ""
    if "=" not in spec:
        return spec, None
    path, arms = spec.rsplit("=", 1)
    picked = [a.strip().upper() for a in arms.split(",") if a.strip()]
    if not picked:
        raise SystemExit(f"[FATAL] Empty arm list in spec `{spec}`")
    return path, picked

def load_merged(specs):
    ""
    parsed = [parse_spec(s) for s in specs]
    if len(parsed) > 1 and any(arms is None for _, arms in parsed):
        bad = [p for p, a in parsed if a is None]
        raise SystemExit(
            "[FATAL] When merging multiple run trees, every tree must declare arms explicitly; missing: "
            + ", ".join(bad)
            + "\n        Usage: harvest_core.py tree_a=N,R tree_b=F,S")

    claimed, rows, prov = {}, [], []
    for path, arms in parsed:
        if not os.path.isdir(path):
            raise SystemExit(f"[FATAL] Not a directory: {path}")
        got = load(path)
        if not got:
            raise SystemExit(f"[FATAL] No raw_data.jsonl found under {path}")
        if arms is None:
            kept = got
        else:
            for a in arms:
                if a in claimed:
                    raise SystemExit(
                        f"[FATAL] Arm {a} claimed by two trees:\n"
                        f"        {claimed[a]}\n        {path}\n"
                        f"        Each arm must come from a single source tree")
                claimed[a] = path
            kept = [r for r in got if (r.get("doc") or {}).get("arm") in set(arms)]
            missing = set(arms) - {(r.get("doc") or {}).get("arm") for r in kept}
            if missing:
                raise SystemExit(
                    f"[FATAL] Missing arm(s) {sorted(missing)} in {path} "
                    f"(found: {sorted({(r.get('doc') or {}).get('arm') for r in got})})")
        prov.append((path, arms, len(kept), len(got)))
        rows += kept

    seen = {}
    for r in rows:
        iid = (r.get("doc") or {}).get("item_id")
        if iid is None:
            continue
        if iid in seen:
            raise SystemExit(
                f"[FATAL] Duplicate item_id `{iid}` across merged trees; check for duplicate shards.")
        seen[iid] = 1

    vers = {(r.get("doc") or {}).get("schema_version") for r in rows}
    vers.discard(None)
    if len(vers) > 1:
        raise SystemExit(f"[FATAL] Incompatible schema_version values across merged trees: {sorted(vers)}")

    return rows, prov, sorted(vers)[0] if vers else "?"

def events_of(r, to_decode=True):
    ""
    mr = r.get("model_response")
    evs = mr if isinstance(mr, list) else ((mr or {}).get("timed_events") or [])
    out = []
    for e in evs:
        if not isinstance(e, dict) or "time" not in e or "content" not in e:
            continue
        txt = str(e["content"]).strip()
        if not txt or CTRL.match(txt):
            continue
        out.append((float(e["time"]), txt))
    return out

def answer_segment(r):
    ""
    mr = r.get("model_response")
    evs = mr if isinstance(mr, list) else []
    texts, last_round = [], -1
    for i, e in enumerate(evs):
        if not isinstance(e, dict) or "content" not in e:
            continue
        t = str(e["content"]).strip()
        if t == "<|round_start|>":
            last_round = len(texts)
        elif t and not CTRL.match(t):
            texts.append(t)
    return texts[last_round:] if last_round >= 0 else texts

def axis_verdict(items):
    ""
    d_eq_c = True
    ev_declared = ev_decode = 0
    for d, evs, _r in items:
        D = {round(float(x), 3) for x in (d.get("declared_ts") or [])}
        C = {round(float(x), 3) for x in (d.get("decode_ts") or [])}
        if not D or not C:
            continue
        if D != C:
            d_eq_c = False
        inj = {round(float(x), 3) for x in (d.get("inject_times") or [])}
        for t, _txt in evs:
            tt = round(float(t), 3)
            if tt in inj:                                   
                continue
            if tt not in C:
                ev_declared += 1
            if tt not in D:
                ev_decode += 1

    if d_eq_c:
        return True, ""
    if ev_decode and not ev_declared:
        return True, ""
    if ev_declared and not ev_decode:
        return False, (f"Event timestamps fall on the declared clock axis ({ev_declared} emissions outside "
                       f"the decode grid); cannot score on decode time")
    if ev_declared and ev_decode:
        return False, (f"Mixed timestamp axes detected (declared={ev_declared}, decode={ev_decode}); "
                       f"check for mixed prediction shards")
    return False, ("All emissions fall on the intersection of declared and decode grids; "
                   "cannot verify clock axis (marked unmeasurable)")

def score_all(rows):
    cells = collections.defaultdict(lambda: dict(items=[], filtered=0, total_ev=0))
    for r in rows:
        d = r.get("doc") or {}
        evs = events_of(r)
        cells[(d.get("task"), d.get("arm"))]["total_ev"] += len(evs)
        cells[(d.get("task"), d.get("arm"))]["items"].append((d, evs, r))

    out = {}
    for (task, arm), c in sorted(cells.items()):
        items = c["items"]
        n = len(items)
        rec = dict(task=task, arm=arm, n=n, n_events=c["total_ev"])

        if task == "T1":
            f1s, betas, kept, tot = [], [], 0, 0
            usable, why = axis_verdict(items)
            if not usable:
                rec.update(metric="BeatF1", score=None, chance=None, kept_ratio=None,
                           blocked=why)
                out[(task, arm)] = rec
                continue
            for d, evs, _r in items:
                tot += len(evs)
                beats = [t for t, x in evs if BARE_NUM.match(x)]                  
                kept += len(beats)
                span = float(list(d["decode_ts"])[-1])
                m = beat_metrics(beats, period=float(d["period_s"]),
                                 t0=float(d["first_beat_decode_s"]), span=span,
                                 fps=float(d["fps_nominal"]) or 1.0, chance_trials=32)
                f1s.append(m["beat_f1"]); betas.append(m["chance"])
            rec.update(metric="BeatF1", score=_pct(_mean(f1s)), chance=_pct(_mean(betas)),
                       kept_ratio=(kept / tot if tot else 0.0))

        elif task == "T5":
            hits, errs, kept, tot, follow = [], [], 0, 0, []
            usable, why = axis_verdict(items)
            if not usable:
                rec.update(metric="Hit@1s", score=None, kept_ratio=None, blocked=why)
                out[(task, arm)] = rec
                continue
            for d, evs, _r in items:
                tot += len(evs)
                trig = [t for t, x in evs if T5_TRIGGER.search(x)]           
                kept += len(trig)
                                                   
                stamp = float(d["deadline_stamp"]) if d.get("has_stamp_deadline") else None
                if stamp is not None and stamp == float(d["deadline_real"]):
                    stamp = None
                m = deadline_metrics(trig, deadline=float(d["deadline_real"]),
                                     w=1.0, stamp_deadline=stamp)
                hits.append(m["hit"])
                if m["abs_err"] is not None:
                    errs.append(m["abs_err"])
                if m["follow_stamp"] is not None:
                    follow.append(1.0 if m["follow_stamp"] else 0.0)
            rec.update(metric="Hit@1s", score=_pct(_mean(hits)), mae=_mean(errs) if errs else None,
                       kept_ratio=(kept / tot if tot else 0.0),
                       spoke_rate=_mean([1.0 if k else 0.0 for k in hits]),
                       follow_stamp=_mean(follow) if follow else None)

        else:
            usable, why = axis_verdict(items)
            if not usable:
                rec.update(metric="SkillScore", score=None, blocked=why)
                out[(task, arm)] = rec
                continue
            ans, gold, spans, follow = [], [], [], []
            n_refuse = 0
            for d, evs, _r in items:
                after = answer_segment(_r)
                v = parse_seconds(after[0]) if after else None
                if v is None and any(REFUSAL.search(x) for x in after):
                    n_refuse += 1
                ans.append(v); gold.append(float(d["value_real"]))
                spans.append(float(list(d["decode_ts"])[-1]))
                if d.get("has_declared") and v is not None and float(d["value_declared"]) != float(d["value_real"]):
                    dec = float(d["value_declared"])
                    follow.append(1.0 if abs(v - dec) < abs(v - float(d["value_real"])) else 0.0)
            acc = accuracy_score(ans, gold)
            ss = skill_score(ans, gold, spans)
            got = [a for a in ans if a is not None]
            mode_n = collections.Counter(got).most_common(1)[0][1] if got else 0
            rec.update(metric="Accuracy", score=acc["accuracy"], chance=acc["chance"],
                       mode_share=(100.0 * mode_n / n if n else None),
                       mae=ss["mae"], mae_bestconst=ss["mae_bestconst"], ss=ss["ss"],
                       parse_fail=ss["parse_fail_rate"],
                       refuse=n_refuse / n if n else 0.0,
                       follow_stamp=_mean(follow) if follow else None)
        out[(task, arm)] = rec
    return out

def _pct(v):
    ""
    return None if v is None else round(100.0 * v, 2)

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None

def _w(s):
    ""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))

def _pad(s, w, right=False):
    gap = max(0, w - _w(s))
    return (" " * gap + str(s)) if right else (str(s) + " " * gap)

def legend():
    L = ["[Arms] Clock and frame-rate conditions:", ""]
    for a in ARM_ORDER:
        did, reads = ARM_DESC[a]
        L.append(f"  {_pad(ARM_NAME[a], 14)}{_pad(did, 46)}{reads}")
    L += ["", "[Metrics] All scores are on a 0-100 scale (higher is better):", "",
          "  Accuracy    |pred - gold| <= max(2s, 20% * gold). Compare against the constant-answer baseline.",
          "  BeatF1      Compare against the random-beat floor.",
          "  Hit@1s      First trigger utterance within +/-1s of deadline.",
          "  ParseFail   Fraction of responses from which no numeric duration could be parsed.",
          "  ModeShare   Share of the most frequent answer in a cell (high values indicate constant guessing)."]
    return "\n".join(L)

def render(res):
    HDR = ("Arm", "n", "Score", "Floor", "ModeShare", "ParseFail", "Refuse", "KeptRatio")
    WID = (14, 5, 9, 10, 10, 10, 10, 12)
    L = []
    for task in TASK_ORDER + [t for t, _ in sorted(res) if t not in TASK_ORDER]:
        cells = [(a, res[(task, a)]) for a in ARM_ORDER if (task, a) in res]
        if not cells:
            continue
        metric = METRIC_NAME.get(cells[0][1]["metric"], cells[0][1]["metric"])
        L += ["", f"== {TASK_NAME.get(task, task)} | {metric} ==  {TASK_ASK.get(task, '')}", ""]
        L.append("".join(_pad(h, w, right=(i > 0)) for i, (h, w) in enumerate(zip(HDR, WID))))
        for arm, r in cells:
            def f(k, pct=False):
                v = r.get(k)
                return "-" if v is None else (f"{v * 100:.0f}%" if pct else f"{v:.1f}")
            if r.get("blocked"):
                L.append(_pad(ARM_NAME.get(arm, arm), WID[0]) + _pad(r["n"], WID[1], True)
                         + _pad("N/A", WID[2], True) + f"   [BLOCKED] {r['blocked']}")
                continue
            row = (ARM_NAME.get(arm, arm), r["n"], f("score"), f("chance"),
                   ("-" if r.get("mode_share") is None else f"{r['mode_share']:.0f}%"),
                   f("parse_fail", pct=True), f("refuse", pct=True), f("kept_ratio", pct=True))
            L.append("".join(_pad(v, w, right=(i > 0))
                             for i, (v, w) in enumerate(zip(row, WID))))
    return "\n".join(L)

def diagnose(res):
    ""
    notes = []
    for (task, arm), r in sorted(res.items()):
        s = r.get("score")
        if s is None:
            continue
                                                
                                           
        who = f"{TASK_NAME.get(task, task)}/{ARM_NAME.get(arm, arm)}"
        floor = r.get("chance")
        if floor is not None and s <= floor:
            notes.append(f"[FLOOR] {who}: {METRIC_NAME.get(r['metric'], r['metric'])}={s:.1f}"
                         f" <= baseline {floor:.1f} (at or below constant-answer floor)")
        elif floor is not None and s <= floor + 5.0:
            notes.append(f"[NEAR-FLOOR] {who}: {METRIC_NAME.get(r['metric'], r['metric'])}={s:.1f}"
                         f" near baseline {floor:.1f} (delta {s - floor:+.1f})")
        if s >= 95.0:
            notes.append(f"[CEILING] {who}: {METRIC_NAME.get(r['metric'], r['metric'])}={s:.1f}"
                         f" (near ceiling)")
        if r.get("kept_ratio") is not None and r["kept_ratio"] < 0.02:
            notes.append(f"[LOW-KEPT] {who}: only {r['kept_ratio']*100:.1f}% of utterances matched filter")
    return notes
