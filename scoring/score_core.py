"""Core StreamClock parsers, tolerance windows, beat/deadline/accuracy metrics, and constant baselines."""
from __future__ import annotations

""


import functools
import math
import random
import re
import statistics
import sys

                                                                           
                                    
                                    
_NUM = r"(\d+(?:\.\d+)?)"
_PATTERNS = [
    re.compile(_NUM + r"\s*(?:秒|s\b|sec\b|seconds?\b)", re.I),                            
    re.compile(r"(?:大约|约|大概|about|around|roughly)\s*" + _NUM, re.I),
    re.compile(r"^\s*" + _NUM + r"\s*$"),                                  
]
_CJK_DIGITS = {"零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

                                                
                                                        
_MIN_SEC = re.compile(r"(\d+)\s*分(?:钟)?\s*(\d+)\s*秒")
_MIN_ONLY = re.compile(r"(\d+(?:\.\d+)?)\s*分钟?(?!\s*\d)")

def parse_seconds(text):
    ""
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    m = _MIN_SEC.search(t)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2))
    m = _MIN_ONLY.search(t)
    if m:
        return float(m.group(1)) * 60
    for pat in _PATTERNS:
        m = pat.search(t)
        if m:
            return float(m.group(1))
    m = re.search(r"([零一两二三四五六七八九十]+)\s*秒", t)
    if m:
        s = m.group(1)
        if s in _CJK_DIGITS:
            return float(_CJK_DIGITS[s])
        if s.startswith("十"):
            return float(10 + _CJK_DIGITS.get(s[1:], 0)) if len(s) > 1 else 10.0
        if s.endswith("十"):
            return float(_CJK_DIGITS.get(s[:-1], 0) * 10)
        if "十" in s:
            a, b = s.split("十", 1)
            return float(_CJK_DIGITS.get(a, 1) * 10 + _CJK_DIGITS.get(b, 0))
    m = re.search(_NUM, t)                                
    return float(m.group(1)) if m else None

                                                                     
def _greedy_match(pred, gold, w):
    ""
    i = j = n = 0
    while i < len(pred) and j < len(gold):
        d = pred[i] - gold[j]
        if abs(d) <= w:
            n += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return n

def _grid(t0, phi, period, span):
    out, t = [], t0 + phi
    while t <= span + 1e-9:
        out.append(t)
        t += period
    return out

def beat_f1(pred_times, *, period, t0, span, w, beta=1.0):
    ""
    pred = sorted(pred_times)
    cands = sorted({0.0} | {(e - t0) % period for e in pred})
    best = dict(f1=0.0, precision=0.0, recall=0.0, phi=0.0, n_gold=0, n_pred=len(pred))
    b2 = beta * beta
    for phi in cands:
        gold = _grid(t0, phi, period, span)
        if not gold:
            continue
        m = _greedy_match(pred, gold, w)
        p = m / len(pred) if pred else 0.0
        r = m / len(gold)
        f1 = 0.0 if p + r == 0 else (1 + b2) * p * r / (b2 * p + r)
        if f1 > best["f1"]:
            best = dict(f1=f1, precision=p, recall=r, phi=phi, n_gold=len(gold), n_pred=len(pred))
    if best["n_gold"] == 0:                                     
        best["n_gold"] = len(_grid(t0, 0.0, period, span))
    return best

def beat_metrics(pred_times, *, period, t0, span, fps, w=None, sweep=None, chance_trials=64):
    ""
    w = w if w is not None else max(0.5 / fps, 0.2 * period)
    main = beat_f1(pred_times, period=period, t0=t0, span=span, w=w)
    pred = sorted(pred_times)
    gaps = [b - a for a, b in zip(pred, pred[1:])]
    beta = statistics.median(gaps) if gaps else None                        
    cv = (statistics.pstdev(gaps) / statistics.mean(gaps)) if len(gaps) > 1 and statistics.mean(gaps) else None
    sweep = sweep if sweep is not None else [round(0.1 * k, 3) for k in range(1, int(period * 5) + 1)]
    curve = [(x, beat_f1(pred, period=period, t0=t0, span=span, w=x)["f1"]) for x in sweep]
    return dict(
        w=w, beat_f1=main["f1"], precision=main["precision"], recall=main["recall"],
        phi=main["phi"], n_gold=main["n_gold"], n_pred=main["n_pred"],
        beta_hat=beta, cv=cv,
        first_delay=(pred[0] - t0) if pred else None,                         
        w_curve=curve,
        chance=(beat_chance(len(pred), period=period, t0=t0, span=span, w=w,
                            trials=chance_trials) if chance_trials else None),
    )

@functools.lru_cache(maxsize=4096)
def beat_chance(n_pred, *, period, t0, span, w, beta=1.0, trials=200, seed=0):
    ""
    import random as _r
    if n_pred <= 0:
        return 0.0
    rng = _r.Random(seed)
    tot = 0.0
    for _ in range(trials):
        pred = sorted(rng.uniform(0.0, span) for _ in range(n_pred))
        tot += beat_f1(pred, period=period, t0=t0, span=span, w=w, beta=beta)["f1"]
    return tot / trials

def beat_skill(pred_times, *, period, t0, span, w, beta=1.0, trials=200, seed=0):
    ""
    f = beat_f1(pred_times, period=period, t0=t0, span=span, w=w, beta=beta)["f1"]
    c = beat_chance(len(pred_times), period=period, t0=t0, span=span, w=w, beta=beta,
                    trials=trials, seed=seed)
    if c >= 1.0:
        return dict(skill=0.0, f=f, chance=c)
    return dict(skill=(f - c) / (1.0 - c), f=f, chance=c)

def spam_f1_analytic(period, fps):
    ""
    return 2.0 / (1.0 + period * fps)

                                                                       
def worst_error(gold, span):
    ""
    return max(abs(gold - 0.0), abs(span - gold))

def reliance_axis(values, reals, declareds):
    ""
    xs, below, above = [], 0, 0
    for v, r, d in zip(values, reals, declareds):
        if v is None or r is None or d is None or abs(d - r) < 1e-9:
            continue
        a = (float(v) - float(r)) / (float(d) - float(r))
        if a < 0:
            below += 1
        elif a > 1:
            above += 1
        xs.append(min(1.0, max(0.0, a)))
    if not xs:
        return dict(axis=None, spread=None, n_used=0)
    xs.sort()
    q = statistics.quantiles(xs, n=4) if len(xs) >= 4 else [xs[0], statistics.median(xs), xs[-1]]
    n = len(xs)
    return dict(axis=round(100.0 * sum(xs) / n, 2),
                spread=round(100.0 * (q[2] - q[0]), 2), n_used=n,
                                       
                                                                
                                                                   
                                               
                pct_below=round(100.0 * below / n, 1),
                pct_above=round(100.0 * above / n, 1),
                pct_between=round(100.0 * (n - below - above) / n, 1))

def tolerance(gold):
    ""
    return max(2.0, 0.2 * abs(gold))

                                                           
                                                           
                                                   
                                          
GOLD_KNEE = 10.0
                                    
                          
P_SHORT = 0.15

def draw_gold(rng, lo, hi, *, u=None):
    ""
    lo = max(1.0, float(lo))
    hi = float(hi)
    if hi <= lo:
        return float(int(round(lo)))
    if u is None:
        u = rng.random()
    u = min(1.0, max(0.0, float(u)))
    knee = min(max(GOLD_KNEE, lo), hi)
                                          
    if knee >= hi:
        a, b, w = lo, hi, u
    elif u < P_SHORT:
        a, b, w = lo, knee, u / P_SHORT
    else:
        a, b, w = knee, hi, (u - P_SHORT) / (1.0 - P_SHORT)
    v = math.exp(math.log(a) + w * (math.log(b) - math.log(a)))
    return float(int(round(min(hi, max(lo, v)))))

def best_constant(golds):
    ""
    if not golds:
        raise ValueError("Cannot compute constant floor on an empty item list")
    cand = sorted({e for g in golds for e in (g - tolerance(g), g + tolerance(g))})
    best = max(((sum(1 for g in golds if abs(c - g) <= tolerance(g)), -c) for c in cand))
    return 100.0 * best[0] / len(golds), -best[1]

def cv_floor(golds, *, trials=200, seed=0):
    ""
    n = len(golds)
    if n < 4:
        raise ValueError(f"n={n} is too small for a meaningful cross-validated constant floor")
    insample, _ = best_constant(golds)
    rng = random.Random(seed)
    xs = list(golds)
    tot = 0.0
    for _ in range(trials):
        rng.shuffle(xs)
        h = n // 2
        _, c = best_constant(xs[:h])
        held = xs[h:]
        tot += 100.0 * sum(1 for g in held if abs(c - g) <= tolerance(g)) / len(held)
    return tot / trials, insample

def accuracy_score(answers, golds):
    ""
    if len(answers) != len(golds):
        raise ValueError("answers and golds must have the same length")
    n = len(golds)
    if n == 0:
        raise ValueError("Cannot compute accuracy on an empty item list")
    hit = sum(1 for a, g in zip(answers, golds)
              if a is not None and abs(a - g) <= tolerance(g))
    floor, insample = cv_floor(golds)
    return dict(accuracy=100.0 * hit / n, chance=floor, chance_insample=insample,
                n_hit=hit, best_const=best_constant(golds)[1], n=n)

def mcnemar(a_hits, b_hits):
    ""
    if len(a_hits) != len(b_hits):
        raise ValueError("Paired McNemar test requires equal-length hit vectors")
    b = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    c = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    n = b + c
    if n == 0:
        return dict(b=0, c=0, n_disc=0, p=1.0, delta=0.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return dict(b=b, c=c, n_disc=n, p=min(1.0, 2.0 * tail),
                delta=100.0 * (b - c) / len(a_hits))

def skill_score(answers, golds, spans):
    ""
    if not (len(answers) == len(golds) == len(spans)):
        raise ValueError("answers, golds, and spans must have the same length")
    n = len(golds)
    if n == 0:
        raise ValueError("Cannot compute skill score on an empty item list")
    errs, n_fail = [], 0
    for a, g, s in zip(answers, golds, spans):
        if a is None:
            n_fail += 1
            errs.append(worst_error(g, s))
        else:
            errs.append(abs(a - g))
    mae = sum(errs) / n
    c = statistics.median(golds)
    mae_const = sum(abs(g - c) for g in golds) / n
    ss = 1.0 - mae / mae_const if mae_const > 0 else (1.0 if mae == 0 else float("-inf"))
    return dict(ss=ss, mae=mae, mae_bestconst=mae_const, best_const=c,
                parse_fail_rate=n_fail / n, n=n)

def deadline_metrics(pred_times, *, deadline, w, stamp_deadline=None, span=None):
    ""
    pred = sorted(pred_times)
    if not pred:
        return dict(hit=0.0, abs_err=None, signed_err=None, spoke=False,
                    follow_stamp=None, n_pred=0)
    t = pred[0]
    err = t - float(deadline)
    follow = None
    if stamp_deadline is not None:
        follow = bool(abs(t - float(stamp_deadline)) < abs(err))
    return dict(hit=1.0 if abs(err) <= w else 0.0, abs_err=abs(err), signed_err=err,
                spoke=True, follow_stamp=follow, n_pred=len(pred))

def cir(read_1fps, read_2fps, kind):
    ""
    if not read_1fps:
        return None
    r = read_2fps / read_1fps
    if kind == "beat":
        return dict(ratio=r, reads="seconds_anchored" if r > 0.75 else "frames_anchored")
    return dict(ratio=r, reads="seconds_anchored" if r < 1.5 else "frames_anchored")
