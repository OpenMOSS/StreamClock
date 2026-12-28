"""Extended task harvester (T9, T10, T11) dispatching core tasks to harvest_core."""
from __future__ import annotations

""

import argparse
import collections
import json
import os
import re
import sys

from . import harvest_core
from .harvest_core import (
    CTRL, _mean, _pad, _pct, answer_segment, axis_verdict, events_of, load_merged,
)
from .magnitude_bins import spearman
from .score_core import parse_seconds

ARM_ORDER = ["N", "R", "F", "U"]
ARM_NAME = dict(harvest_core.ARM_NAME, U="FrozenClock-VarFPS")
TASK_ORDER = harvest_core.TASK_ORDER + ["T9", "T10", "T11"]
TASK_NAME = dict(harvest_core.TASK_NAME, T9="Duration comparison", T10="Elapsed bin", T11="Duration bin")
LETTER = re.compile(r"(?<![A-Za-z])([ABCａ-ｃＡ-Ｃabc])(?![A-Za-z])")
_FW = {"ａ": "A", "ｂ": "B", "ｃ": "C", "Ａ": "A", "Ｂ": "B", "Ｃ": "C"}

def answer_rounds(r):
    ""
    mr = r.get("model_response")
    evs = mr if isinstance(mr, list) else []
    rounds, cur = [], []
    for e in evs:
        if not isinstance(e, dict) or "content" not in e:
            continue
        t = str(e["content"]).strip()
        if t == "<|round_start|>":
            rounds.append(cur)
            cur = []
        elif t and not CTRL.match(t):
            cur.append(t)
    rounds.append(cur)
    return rounds                                               

def parse_color(text, options):
    ""
    folded = text.casefold()
    pos = [(folded.find(o.casefold()), o) for o in options if o.casefold() in folded]
    return min(pos)[1] if pos else None

def parse_letter_or_bin(text, edges):
    ""
    m = LETTER.search(text)
    if m:
        return _FW.get(m.group(1), m.group(1).upper()), "letter"
    v = parse_seconds(text)
    if v is not None:
        e1, e2 = edges
        return ("A" if v < e1 else ("B" if v < e2 else "C")), "numeric"
    return None, None

def _score_t9(items):
    n = len(items)
    per_ratio = collections.defaultdict(lambda: [0, 0])
    hit = ctrl_pass = parsed = pick_first_mention = pick_first_appear = 0
    for d, _evs, r in items:
        rounds = answer_rounds(r)
        main = " ".join(rounds[-2]) if len(rounds) >= 3 else ""
        ctrl = " ".join(rounds[-1]) if len(rounds) >= 2 else ""
        opts = [str(x) for x in (d.get("choice_options") or [])]
        ans = parse_color(main, opts) if opts else None
        gold = d.get("choice_value")
        ratio = float(d.get("ratio") or 0)
        per_ratio[ratio][1] += 1
        if ans is not None:
            parsed += 1
            if ans == opts[0]:
                pick_first_mention += 1
            if ans == gold:
                hit += 1
                per_ratio[ratio][0] += 1
        expect = set(d.get("control_expect") or [])
        if expect and all(c.casefold() in ctrl.casefold() for c in expect):
            ctrl_pass += 1
    return dict(metric="ChoiceAccuracy", score=_pct(hit / n) if n else None, chance=50.0,
                parse_fail=(n - parsed) / n if n else None,
                ctrl_pass=ctrl_pass / n if n else None,
                first_mention_share=(pick_first_mention / parsed) if parsed else None,
                by_ratio={f"{k:g}x": (_pct(a / b) if b else None, b)
                          for k, (a, b) in sorted(per_ratio.items())})

def _score_bins(items):
    n = len(items)
    per_bin = collections.defaultdict(lambda: [0, 0])                               
    confusion = collections.Counter()
    parsed = numeric_fallback = 0
    letters = []
    rho_x, rho_y = [], []
    for d, _evs, r in items:
        main = " ".join(answer_segment(r))                                 
        edges = [int(x) for x in (d.get("bin_edges") or [])]
        ans, how = parse_letter_or_bin(main, edges) if len(edges) == 2 else (None, None)
        gold = d.get("choice_value")
        per_bin[gold][1] += 1
        confusion[(gold, ans or "∅")] += 1
        if ans is not None:
            parsed += 1
            letters.append(ans)
            if how == "numeric":
                numeric_fallback += 1
                v = parse_seconds(main)
                if v is not None and d.get("has_value_seconds"):
                    rho_x.append(float(d["value_seconds"])); rho_y.append(float(v))
            if ans == gold:
                per_bin[gold][0] += 1
    if any(t == 0 for _h, t in per_bin.values()) or len(per_bin) < 3:
        macro = None                                                                
    else:
        macro = _pct(sum(h / t for h, t in per_bin.values()) / 3)
    mode = collections.Counter(letters).most_common(1)
    rho = spearman(rho_x, rho_y) if len(rho_x) >= 8 else None
    return dict(metric="MacroRecall", score=macro, chance=100.0 / 3,
                parse_fail=(n - parsed) / n if n else None,
                numeric_fallback=(numeric_fallback / parsed) if parsed else None,
                mode_share=(100.0 * mode[0][1] / n) if mode else None,
                per_bin={k: (_pct(h / t) if t else None, t) for k, (h, t) in sorted(per_bin.items())},
                confusion={f"{g}->{a}": c for (g, a), c in sorted(confusion.items())},
                rho_numeric=(round(rho, 3) if rho is not None else None))

def score_all(rows):
    ""
    new_rows = [r for r in rows if (r.get("doc") or {}).get("task") in ("T9", "T10", "T11")]
    old_rows = [r for r in rows if r not in new_rows]
    out = harvest_core.score_all(old_rows) if old_rows else {}

    cells = collections.defaultdict(list)
    for r in new_rows:
        d = r.get("doc") or {}
        cells[(d.get("task"), d.get("arm"))].append((d, events_of(r), r))
    for (task, arm), items in sorted(cells.items()):
        usable, why = axis_verdict(items)
        rec = dict(task=task, arm=arm, n=len(items),
                   n_events=sum(len(e) for _d, e, _r in items))
        if not usable:
            rec.update(metric="ChoiceAccuracy" if task == "T9" else "MacroRecall",
                       score=None, blocked=why)
        else:
            rec.update(_score_t9(items) if task == "T9" else _score_bins(items))
        out[(task, arm)] = rec
    return out

def render(res):
    body = harvest_core.render({k: v for k, v in res.items() if k[0] not in ("T9", "T10", "T11")})
    L = [body, ""]
    for task in ("T9", "T10", "T11"):
        cells = [(a, res[(task, a)]) for a in ARM_ORDER if (task, a) in res]
        if not cells:
            continue
        L.append(f"== {TASK_NAME[task]} | {cells[0][1]['metric']} == (chance floor "
                 f"{'50' if task == 'T9' else '33.3'})")
        for arm, r in cells:
            if r.get("blocked"):
                L.append(f"  {_pad(ARM_NAME.get(arm, arm), 14)} N/A [BLOCKED] {r['blocked']}")
                continue
            base = (f"  {_pad(ARM_NAME.get(arm, arm), 14)} n={r['n']:<4} "
                    f"score={r['score'] if r['score'] is not None else '-'} "
                    f"parse_fail={_fmtp(r.get('parse_fail'))}")
            if task == "T9":
                curve = " ".join(f"{k}:{v[0] if v[0] is not None else '-'}"
                                 for k, v in (r.get("by_ratio") or {}).items())
                base += (f" ctrl_pass={_fmtp(r.get('ctrl_pass'))} "
                         f"first_mention={_fmtp(r.get('first_mention_share'))} | ratio_curve {curve}")
            else:
                ms = r.get("mode_share")
                base += (f" mode_share={round(ms) if ms is not None else '-'}%"
                         f" numeric_fallback={_fmtp(r.get('numeric_fallback'))}"
                         f" rho_numeric={r.get('rho_numeric') if r.get('rho_numeric') is not None else '-'}")
                base += ("\n" + " " * 18 + "per_bin "
                         + " ".join(f"{k}:{v[0] if v[0] is not None else '-'}(n={v[1]})"
                                    for k, v in (r.get("per_bin") or {}).items()))
            L.append(base)
        L.append("")
    return "\n".join(L)

def _fmtp(v):
    return "—" if v is None else f"{v * 100:.0f}%"
