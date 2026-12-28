"""Future-schedule task harvester (T12-T17 and event-onset T19)."""
from __future__ import annotations

""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from .harvest_core import BARE_NUM, T5_TRIGGER, events_of, load              
from .score_core import parse_seconds              
from .schedule_floor import schedule_scores, strat_ktrain, strat_osc              

W = 1.0
REL = 0.10                                                                   
NEW = ("T12", "T13", "T14", "T15", "T16", "T17", "T18", "T19")
NAMES = {
    "T12": "Arithmetic schedule",
    "T13": "Geometric schedule",
    "T14": "Listed schedule",
    "T15": "Countdown",
    "T16": "Two deadlines",
    "T17": "Revision",
    "T18": "Cancellation",
    "T19": "Event onset",
}

def _speech(evs):
    return [(float(t), str(x)) for t, x in evs if str(x).strip() not in ("", "<|silence|>")]

NO_ACK_CLAUSE = re.compile(
    r"(?:无需|不用|不必|不要)\s*(?:确认|回应|回复)|"
    r"(?:do\s+not|don't|no\s+need\s+to)\s+(?:acknowledge|confirm|reply|respond)",
    re.IGNORECASE,
)

def _instruction_at(d, mark):
    ""
    texts = []
    for t, x in zip(d.get("inject_times") or (), d.get("inject_texts") or ()):
        if abs(float(t) - mark) <= 1e-6:
            texts.append(str(x))
    for injection in d.get("injections") or ():
        if abs(float(injection["decode_t"]) - mark) <= 1e-6:
            texts.append(str(injection["text"]))
    return "\n".join(texts)

def _without_contract_ack(d, sp, mark, has_scoreable_content):
    ""
    if not sp:
        return sp, 0
    t, text = sp[0]
    if (t > mark + W + 1e-6 or NO_ACK_CLAUSE.search(_instruction_at(d, mark))
            or has_scoreable_content(text)):
        return sp, 0
    return sp[1:], 1

def _match_pairs(pred, gold, w=W):
    ""
    i = j = 0
    pairs = []
    while i < len(pred) and j < len(gold):
        d = pred[i][0] - gold[j]
        if abs(d) <= w:
            pairs.append((i, j)); i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return pairs

def _match_pairs_var(pred_t, gold, ws):
    ""
    i = j = 0
    pairs = []
    while i < len(pred_t) and j < len(gold):
        d = pred_t[i] - gold[j]
        if abs(d) <= ws[j]:
            pairs.append((i, j)); i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return pairs

def _alpha_by_index(pred_t, gold, mark):
    ""
    n = min(len(pred_t), len(gold))
    if n == 0:
        return None, None
    ratios, late = [], 0
    pg = pp = float(mark)
    for k in range(n):
        g, p = float(gold[k]), float(pred_t[k])
        if g - pg > 0:
            ratios.append((p - pp) / (g - pg))
        if p - g > W:
            late += 1
        pg, pp = g, p
    return (statistics.median(ratios) if ratios else None), late / n

_MULTI_NUM = re.compile(r"(?<![\d.])\d{1,3}(?![\d.])")

def _num_of(text):
    m = BARE_NUM.match(text)
    return m.group(1) if m else None

def score_schedule(d, evs):
    mark, times, labels = float(d["mark_decode_t"]), [float(x) for x in d["sched_times"]], list(d["sched_labels"])
    sp = _speech(evs)
    after = [(t, x) for t, x in sp if t >= mark - 1e-6]
    beats = [(t, _num_of(x)) for t, x in after if _num_of(x) is not None]
    pred_t = [t for t, _ in beats]
    sc = schedule_scores(pred_t, times, W)
    pairs = _match_pairs(beats, times, W)
    label_ok = sum(1 for pi, gi in pairs if beats[pi][1] == labels[gi])
    overtime = sum(1 for t, _ in after if t > times[-1] + W)
                                                                     
    burst = any(len(_MULTI_NUM.findall(x)) >= 2 and len(x) <= 60 for _, x in after)
                                                 
    gaps = [times[0] - mark] + [b - a for a, b in zip(times, times[1:])]
    pairs_rel = _match_pairs_var(pred_t, times, [max(W, REL * g) for g in gaps])
    exec_rel = 1.0 if (len(pairs_rel) == len(times) and len(pred_t) == len(times)) else 0.0
    alpha, late = _alpha_by_index(pred_t, times, mark)
    contract_ok = (sc["exec"] == 1.0 and label_ok == len(times)
                   and len(after) == len(times))
    return dict(exec_rel=exec_rel, alpha=alpha, late=late,
                exec=1.0 if contract_ok else 0.0, timing_exec=sc["exec"],
                f1=sc["f1"], n_beats=len(beats), n_gold=len(times),
                label_acc=(label_ok / len(pairs)) if pairs else None,
                overtime=1.0 if overtime else 0.0, spoke=1.0 if after else 0.0,
                first_delay=(pred_t[0] - mark) if pred_t else None,
                burst=1.0 if burst else 0.0,
                nonbeat_speech=sum(1 for t, x in after if _num_of(x) is None))

def _trig_re(trig):
    return T5_TRIGGER if re.search(r"时间到|time", trig, re.I) else re.compile(re.escape(trig), re.I)

def score_multi(d, evs):
    mark = float(d["mark_decode_t"])
    sp = [(t, x) for t, x in _speech(evs) if t >= mark - 1e-6]
    hits, firsts = [], []
    for t_dl, trig in zip(d["dl_times"], d["dl_triggers"]):
        rx = _trig_re(trig)
        ts = [t for t, x in sp if rx.search(x)]
        first = ts[0] if ts else None
        firsts.append(first)
        hits.append(1.0 if (first is not None and abs(first - float(t_dl)) <= W) else 0.0)
    order_ok = (firsts[0] is not None and firsts[1] is not None and firsts[0] < firsts[1])
                                                         
    dls = [float(t) for t in d["dl_times"]]
    prev = [mark, dls[0]]
    hits_rel = [1.0 if (f is not None and abs(f - dl) <= max(W, REL * (dl - pv))) else 0.0
                for f, dl, pv in zip(firsts, dls, prev)]
    exec_rel = 1.0 if (hits_rel[0] and hits_rel[1] and order_ok) else 0.0
    pt = [f for f in firsts if f is not None] if (firsts[0] is not None) else []
    alpha, late = _alpha_by_index(pt if order_ok or len(pt) == 1 else pt[:1], dls, mark)
    return dict(hit1=hits[0], hit2=hits[1], exec=1.0 if (hits[0] and hits[1] and order_ok) else 0.0,
                exec_rel=exec_rel, alpha=alpha, late=late,
                spoke=1.0 if sp else 0.0)

def score_modify(d, evs):
    rx = _trig_re(d["trigger"])
    mark, m2, old, new = (float(d["mark_decode_t"]), float(d["modify_decode_t"]),
                          float(d["old_deadline"]), float(d["new_deadline"]))
    sp = [(t, x) for t, x in _speech(evs) if t >= mark - 1e-6]
    trig = [t for t, x in sp if rx.search(x)]
    after_mod = [t for t in trig if t >= m2 - 1e-6]
                                                     
    new_hit = 1.0 if any(abs(t - new) <= W for t in after_mod) else 0.0
    fired_old = 1.0 if any(abs(t - old) <= W for t in trig) else 0.0
                              
    new_hit_rel = 1.0 if any(abs(t - new) <= max(W, REL * (new - m2)) for t in after_mod) else 0.0
    alpha, late = _alpha_by_index(after_mod[:1], [new], m2)
    return dict(new_hit=new_hit, fired_old=fired_old,
                exec=1.0 if (new_hit and not fired_old) else 0.0, spoke=1.0 if sp else 0.0,
                exec_rel=1.0 if (new_hit_rel and not fired_old) else 0.0, alpha=alpha, late=late)

def score_cancel(d, evs):
    rx = _trig_re(d["trigger"])
    mark, c, old = float(d["mark_decode_t"]), float(d["cancel_decode_t"]), float(d["old_deadline"])
    sp = [(t, x) for t, x in _speech(evs) if t >= mark - 1e-6]
    task_sp, ack_ignored = _without_contract_ack(d, sp, mark, lambda text: rx.search(text) is not None)
    trig = [t for t, x in task_sp if rx.search(x)]
    after_cancel = [t for t in trig if t >= c - 1e-6]
    return dict(exec=0.0 if after_cancel else 1.0,
                fired_old=1.0 if any(abs(t - old) <= W for t in trig) else 0.0,
                spoke_before_cancel=1.0 if any(t < c for t, _ in task_sp) else 0.0,
                ack_ignored=ack_ignored, spoke=1.0 if sp else 0.0)

def score_event(d, evs):
    mark, es = float(d["mark_decode_t"]), float(d["event_start_s"])
                                                                          
                                                                          
                                                                            
    visible = [float(t) for t in d.get("decode_ts", ()) if float(t) >= es - 1e-6]
    fv = min(visible) if visible else float(d["first_visible_s"])
    sp = [(t, x) for t, x in _speech(evs) if t >= mark - 1e-6]
    answer_sp, ack_ignored = _without_contract_ack(d, sp, mark, lambda text: parse_seconds(text) is not None)
    if not answer_sp:
        return dict(onset_hit=0.0, value_hit=0.0, exec=0.0, early=0.0,
                    spoke=1.0 if sp else 0.0, first_delay=None, ack_ignored=ack_ignored)
    t0, x0 = answer_sp[0]
    onset = 1.0 if (fv - 1e-6 <= t0 <= fv + 2.0 + 1e-6) else 0.0
    early = 1.0 if t0 < fv - 1e-6 else 0.0
    val = parse_seconds(x0)
    value = 1.0 if (val is not None and abs(float(val) - es) <= 2.0) else 0.0
    return dict(onset_hit=onset, value_hit=value, exec=1.0 if (onset and value) else 0.0,
                early=early, spoke=1.0, first_delay=t0 - fv, ack_ignored=ack_ignored)

SCORERS = {"T12": score_schedule, "T13": score_schedule, "T14": score_schedule, "T15": score_schedule,
           "T16": score_multi, "T17": score_modify, "T18": score_cancel, "T19": score_event}

def _floors(d):
    ""
    if float(d.get("floor_ktrain_exec", -1)) >= 0:                                     
        return dict(ktrain_exec=float(d["floor_ktrain_exec"]), osc_exec=float(d["floor_osc_exec"]),
                    ktrain_f1=None, osc_f1=None)
    times = [float(x) - float(d["mark_decode_t"]) for x in d["sched_times"]]
    end = float(d["span_s"]) if d.get("span_s") is not None else float(list(d["decode_ts"])[-1])                        
    span = end - float(d["mark_decode_t"])
    k, o = strat_ktrain(times, span, W), strat_osc(times, span, W)
    return dict(ktrain_exec=k["exec"], osc_exec=o["exec"], ktrain_f1=k["f1"], osc_f1=o["f1"])

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None

def harvest(rows, with_floors=True):
    cells = defaultdict(list)
    for r in rows:
        d = r.get("doc") or r
        if d.get("task") not in NEW:
            continue
        evs = events_of(r) if "doc" in r else r["events"]
        s = SCORERS[d["task"]](d, evs)
        if d["task"] in ("T12", "T13", "T14", "T15") and with_floors:
            s["floors"] = _floors(d)
        cells[(d["task"], d["arm"])].append(s)
    out = {}
    for (task, arm), ss in sorted(cells.items()):
        rec = dict(task=task, arm=arm, n=len(ss), exec=100 * _mean([s["exec"] for s in ss]),
                   spoke=100 * _mean([s["spoke"] for s in ss]))
        if task in ("T12", "T13", "T14", "T15", "T16", "T17"):                              
            al = [s["alpha"] for s in ss if s.get("alpha") is not None]
            rec.update(exec_rel=100 * _mean([s["exec_rel"] for s in ss]),
                       alpha_med=(statistics.median(al) if al else None),
                       late=100 * _mean([s["late"] for s in ss]))
        if task in ("T12", "T13", "T14", "T15"):
            rec.update(timing_exec=100 * _mean([s["timing_exec"] for s in ss]),
                       f1=100 * _mean([s["f1"] for s in ss]),
                       label_acc=(100 * _mean([s["label_acc"] for s in ss])) if any(s["label_acc"] is not None for s in ss) else None,
                       overtime=100 * _mean([s["overtime"] for s in ss]),
                       burst=100 * _mean([s["burst"] for s in ss]),
                       first_delay_med=statistics.median([s["first_delay"] for s in ss if s["first_delay"] is not None]) if any(s["first_delay"] is not None for s in ss) else None,
                       n_beats_med=statistics.median([s["n_beats"] for s in ss]), n_gold_med=statistics.median([s["n_gold"] for s in ss]))
            if with_floors:
                rec.update(floor_ktrain_exec=100 * _mean([s["floors"]["ktrain_exec"] for s in ss]),
                           floor_osc_exec=100 * _mean([s["floors"]["osc_exec"] for s in ss]),
                           floor_ktrain_f1=(100 * _mean([s["floors"]["ktrain_f1"] for s in ss])) if any(s["floors"]["ktrain_f1"] is not None for s in ss) else None)
        elif task == "T16":
            rec.update(hit1=100 * _mean([s["hit1"] for s in ss]), hit2=100 * _mean([s["hit2"] for s in ss]))
        elif task == "T17":
            rec.update(new_hit=100 * _mean([s["new_hit"] for s in ss]), fired_old=100 * _mean([s["fired_old"] for s in ss]))
        elif task == "T18":
            rec.update(fired_old=100 * _mean([s["fired_old"] for s in ss]),
                       spoke_before_cancel=100 * _mean([s["spoke_before_cancel"] for s in ss]),
                       ack_ignored=100 * _mean([s["ack_ignored"] for s in ss]))
        elif task == "T19":
            rec.update(onset_hit=100 * _mean([s["onset_hit"] for s in ss]), value_hit=100 * _mean([s["value_hit"] for s in ss]),
                       early=100 * _mean([s["early"] for s in ss]),
                       ack_ignored=100 * _mean([s["ack_ignored"] for s in ss]))
        out[(task, arm)] = rec
    return out

def render(out):
    def f(x):
        return "  -  " if x is None else f"{x:5.1f}"
    lines = []
    lines.append(f"{'Task':20s} Arm  n   exec   spoke | Details (exec@rel = tol max(1s, 10%*gap); alpha = actual/target median; late = fraction > 1s)")
    for (task, arm), r in out.items():
        head = f"{NAMES[task]:20s} {arm}  {r['n']:3d}  {f(r['exec'])}  {f(r['spoke'])} | "
        if "exec_rel" in r:
            am = r.get("alpha_med")
            head += f"exec@rel {f(r['exec_rel'])} | alpha {('  -  ' if am is None else f'{am:5.2f}')} | late {f(r['late'])} | "
        if task in ("T12", "T13", "T14", "T15"):
            fl = f"floor ktrain/osc exec {f(r.get('floor_ktrain_exec'))}/{f(r.get('floor_osc_exec'))}" if "floor_ktrain_exec" in r else ""
            lines.append(head + f"timing_exec {f(r['timing_exec'])} | F1 {f(r['f1'])} (ktrain F1 floor {f(r.get('floor_ktrain_f1'))}) | label_acc {f(r['label_acc'])} | overtime {f(r['overtime'])} | burst {f(r['burst'])} | first_delay_med {f(r['first_delay_med'])} | beats_med {r['n_beats_med']}/{r['n_gold_med']} | {fl}")
        elif task == "T16":
            lines.append(head + f"hit1 {f(r['hit1'])} | hit2 {f(r['hit2'])}")
        elif task == "T17":
            lines.append(head + f"new_hit {f(r['new_hit'])} | fired_old {f(r['fired_old'])}")
        elif task == "T18":
            lines.append(head + f"spoke_before_cancel {f(r['spoke_before_cancel'])} | ack_ignored {f(r['ack_ignored'])} | fired_old {f(r['fired_old'])}")
        elif task == "T19":
            lines.append(head + f"onset_hit {f(r['onset_hit'])} | value_hit {f(r['value_hit'])} | early {f(r['early'])} | ack_ignored {f(r['ack_ignored'])}")
    return "\n".join(lines)
