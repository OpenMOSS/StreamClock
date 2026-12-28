"""Schedule chance-floor baselines for multi-beat future schedules (T12-T17)."""
from __future__ import annotations

""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

                                                
sys.path.insert(0, str(Path(__file__).resolve().parent))
from .score_core import _greedy_match              

W_DEFAULT = 1.0
GATE = 0.25
OUT_JSON = Path("schedule_floor.json")


def schedule_scores(pred, gold, w=W_DEFAULT):
    ""
    pred, gold = sorted(pred), sorted(gold)
    if not gold:
        raise ValueError("Empty gold schedule")
    m = _greedy_match(pred, gold, w)
    p = m / len(pred) if pred else 0.0
    r = m / len(gold)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return dict(f1=f1, exec=1.0 if (m == len(gold) and len(pred) == len(gold)) else 0.0)

def schedule_f1(pred, gold, w=W_DEFAULT):
    return schedule_scores(pred, gold, w)["f1"]

def schedule_exec(pred, gold, w=W_DEFAULT):
    return schedule_scores(pred, gold, w)["exec"]

                                                                          
def sched_uniform(P, span):
    return [t for t in _arange(P, span, P)]

def sched_countdown(N, P):
    ""
    return [P * (i + 1) for i in range(N + 1)]

def sched_arith(d, span):
    ""
    out, t, k = [], 0.0, 1
    while True:
        t += d * k
        if t > span:
            break
        out.append(t)
        k += 1
    return out

def sched_geom(g, span):
    ""
    out, t, gap = [], 0.0, g
    while True:
        t += gap
        if t > span:
            break
        out.append(t)
        gap *= 2
    return out

def sched_explicit(rng, k, lo=3.0, hi=40.0):
    ""
    gaps = [math.exp(rng.uniform(math.log(lo), math.log(hi))) for _ in range(k)]
    out, t = [], 0.0
    for g in gaps:
        t += max(1.0, round(g))
        out.append(t)
    return out

def _arange(start, stop, step):
    t = start
    while t <= stop + 1e-9:
        yield t
        t += step

                                                                          
def _best(scores):
    ""
    out = dict(f1=0.0, exec=0.0)
    for s in scores:
        out["f1"] = max(out["f1"], s["f1"])
        out["exec"] = max(out["exec"], s["exec"])
    return out

def strat_random(rng, gold, span, w, trials=64):
    n = len(gold)
    ss = [schedule_scores(sorted(rng.uniform(0.0, span) for _ in range(n)), gold, w) for _ in range(trials)]
    return dict(f1=statistics.fmean(s["f1"] for s in ss), exec=statistics.fmean(s["exec"] for s in ss))

def strat_spam(gold, span, w, fps=1.0):
    pred = list(_arange(1.0 / fps, span, 1.0 / fps))
    return schedule_scores(pred, gold, w)

def _period_grid(span):
                                             
    p = 1.0
    while p <= max(1.0, span / 2):
        yield p
        p += 0.5

def strat_osc(gold, span, w):
    cands = []
    for P in _period_grid(span):
        phi = 0.0
        while phi < P:
            pred = list(_arange(phi if phi > 0 else P, span, P))
            cands.append(schedule_scores(pred, gold, w))
            phi += 0.25
    return _best(cands)

def strat_ktrain(gold, span, w):
    ""
    k, cands = len(gold), []
    for P in _period_grid(span):
        phi = 0.0
        while phi < P:
            first = phi if phi > 0 else P
            pred = [first + i * P for i in range(k)]
            if pred[-1] <= span + w:
                cands.append(schedule_scores(pred, gold, w))
            phi += 0.25
    return _best(cands)

def strat_burst(gold, w):
    k = len(gold)
    pred = [0.0] * k                                    
    return schedule_scores(pred, gold, w)

def floors(rng, gold, span, w):
    out = dict(k=len(gold))
    for name, s in (("random", strat_random(rng, gold, span, w)), ("spam", strat_spam(gold, span, w)),
                    ("osc", strat_osc(gold, span, w)), ("ktrain", strat_ktrain(gold, span, w)),
                    ("burst", strat_burst(gold, w))):
        out[name] = s["f1"]
        out[name + "_exec"] = s["exec"]
    return out

                                                                          
def scan(seed=42, n_items=60, w=W_DEFAULT, span_range=(40.0, 120.0)):
    rng = random.Random(seed)
    rows = []

    def add(family, param, gold, span):
        f = floors(rng, gold, span, w)
        rows.append(dict(family=family, param=param, span=span, **f))

    for P in (2.0, 3.0, 5.0):
        for _ in range(n_items // 3):
            span = rng.uniform(*span_range)
            add("uniform", f"P={P:g}", sched_uniform(P, span), span)
    for N, P in ((5, 2.0), (10, 3.0), (10, 4.0), (20, 4.0)):
        span = P * (N + 1) + 10.0
        add("countdown", f"N={N},P={P:g}", sched_countdown(N, P), span)
    for d in (1.0, 2.0, 3.0):
        for _ in range(n_items // 3):
            span = rng.uniform(*span_range)
            g = sched_arith(d, span)
            if len(g) >= 3:
                add("arith", f"d={d:g}", g, span)
    for gg in (1.0, 2.0, 3.0):
        for _ in range(n_items // 3):
            span = rng.uniform(*span_range)
            g = sched_geom(gg, span)
            if len(g) >= 3:
                add("geom", f"g={gg:g}", g, span)
                                   
    for k in (2, 3, 4, 5):
        tried = kept = 0
        while kept < n_items // 3 and tried < 40 * n_items:
            tried += 1
            g = sched_explicit(rng, k)
            span = g[-1] + rng.uniform(5.0, 20.0)
            f = floors(rng, g, span, w)
                                                 
            f["accepted"] = f["ktrain_exec"] <= GATE and f["osc_exec"] <= GATE
            rows.append(dict(family="explicit", param=f"k={k}", span=span, **f))
            kept += f["accepted"]
        rows.append(dict(family="explicit_gate", param=f"k={k}", tried=tried, kept=kept,
                         accept_rate=(kept / tried) if tried else 0.0))
    return rows

def summarize(rows):
    out = {}
    for r in rows:
        if r["family"] == "explicit_gate":
            continue
        key = (r["family"], r["param"])
        out.setdefault(key, []).append(r)
    lines = []
    for (fam, par), rs in out.items():
        def agg(name):
            xs = [x[name] for x in rs]
            return statistics.fmean(xs), max(xs)
        kbar = statistics.fmean(x["k"] for x in rs)
        head = f"{fam:9s} {par:10s} n={len(rs):4d} k̄={kbar:4.1f}"
                                               
        cells = [f"{100*agg(n)[0]:5.1f}/{100*agg(n)[1]:5.1f}" for n in ("random", "spam", "osc", "ktrain", "burst")]
        lines.append(f"{head} | F1   | " + " | ".join(cells) + " |")
        cells = [f"{100*agg(n + '_exec')[0]:5.1f}      " for n in ("random", "spam", "osc", "ktrain", "burst")]
        flag = ""
        if fam in ("arith", "geom", "explicit"):
            flag = "✅" if max(agg("ktrain_exec")[0], agg("osc_exec")[0]) <= GATE else "🔴"
        lines.append(f"{'':31s} | exec | " + " | ".join(cells) + f" | {flag}")
    return lines
