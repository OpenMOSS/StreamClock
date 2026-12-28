"""Log-magnitude binning and Spearman rank correlation helpers."""
from __future__ import annotations

""


import argparse
import collections
import json
import math
import os
import sys

from . import harvest_core as H                                                        
from .score_core import parse_seconds, tolerance                                 

                                                                          
                                                             
                                                            
BINS = {
    "T2": (15.0, 60.0),
    "T3": (10.0, 40.0),                                  
    "T4": (15.0, 60.0),
    "T8": (15.0, 60.0),
}
BIN_PROVENANCE = "Log-spaced benchmark ground-truth bins (max bin <= 45%, keep >= 70%, n >= 25/bin)"
BUFFER = 1.25
BIN_LABEL = ("S", "M", "L")
NUMERIC_TASKS = ("T2", "T3", "T4", "T8")

def bin_of(v, bounds):
    ""
    if v is None:
        return None
    b1, b2 = bounds
    if v < b1:
        return 0
    if v < b2:
        return 1
    return 2

def in_buffer(gold, bounds, buf=BUFFER):
    ""
    return any(b / buf <= gold <= b * buf for b in bounds)

def macro_recall(pairs):
    ""
    per = collections.defaultdict(lambda: [0, 0])                                    
    for g, p in pairs:
        per[g][1] += 1
        if p is not None and p == g:
            per[g][0] += 1
    if not per:
        return None
    return 100.0 * sum(h / t for h, t in per.values()) / len(per)

def perm_p(pairs, n_perm=20000, seed=42):
    ""
    import random
    obs = macro_recall(pairs)
    if obs is None:
        return None
    golds = [g for g, _ in pairs]
    preds = [p for _, p in pairs]
    rng = random.Random(seed)
    hit = 0
    for _ in range(n_perm):
        rng.shuffle(preds)
        if macro_recall(list(zip(golds, preds))) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (n_perm + 1)

def spearman(xs, ys):
    ""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    n = len(xs)
    if n < 3:
        return None
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0

def spearman_p(xs, ys, n_perm=20000, seed=42):
    ""
    import random
    rho = spearman(xs, ys)
    if rho is None:
        return None, None
    ys = list(ys)
    rng = random.Random(seed)
    hit = 0
    for _ in range(n_perm):
        rng.shuffle(ys)
        if spearman(xs, ys) >= rho - 1e-12:
            hit += 1
    return rho, (hit + 1) / (n_perm + 1)

def sweep_b1(items, task, lo=8, hi=25):
    ""
    b2 = BINS[task][1]
    out = []
    for b1 in [x for x in (8, 10, 12, 14, 15, 18, 20, 25) if lo <= x <= hi]:
        pairs = []
        for d, r in items:
            g = float(d["value_real"])
            if in_buffer(g, (b1, b2)):
                continue
            after = H.answer_segment(r)
            v = parse_seconds(after[0]) if after else None
            pairs.append((bin_of(g, (b1, b2)), bin_of(v, (b1, b2))))
        out.append((b1, macro_recall(pairs)))
    return out

                                                               
                                                    
 
                                             
                                   
 
                                                
                                                                  
                                      
 
                                                 
def _kmeans2(xs, iters=50):
    ""
    v = sorted(math.log(max(x, 0.5)) for x in xs)
    if len(v) < 4 or v[0] == v[-1]:
        return None
    lo, hi = v[0], v[-1]
    c0, c1 = lo + (hi - lo) / 4, hi - (hi - lo) / 4
    for _ in range(iters):
        g0 = [x for x in v if abs(x - c0) <= abs(x - c1)]
        g1 = [x for x in v if abs(x - c0) > abs(x - c1)]
        if not g0 or not g1:
            return None
        n0, n1 = sum(g0) / len(g0), sum(g1) / len(g1)
        if abs(n0 - c0) < 1e-9 and abs(n1 - c1) < 1e-9:
            break
        c0, c1 = n0, n1
    return math.exp((c0 + c1) / 2)

def _best_threshold(pts):
    ""
    if len(pts) < 8:
        return None, None
    cands = sorted({g for g, _ in pts})
    best, best_thr = -1.0, None
    for i in range(len(cands) - 1):
        thr = math.sqrt(cands[i] * cands[i + 1])                       
        tp = sum(1 for g, y in pts if g > thr and y)
        fn = sum(1 for g, y in pts if g <= thr and y)
        tn = sum(1 for g, y in pts if g <= thr and not y)
        fp = sum(1 for g, y in pts if g > thr and not y)
        if (tp + fn) == 0 or (tn + fp) == 0:
            continue
        ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
        if ba > best:
            best, best_thr = ba, thr
    return best_thr, best

def switch_threshold(rows, task, arm, n_boot=2000, seed=42):
    ""
    import random
    ans = []
    for r in rows:
        d = r.get("doc") or {}
        if d.get("task") != task or d.get("arm") != arm:
            continue
        after = H.answer_segment(r)
        v = parse_seconds(after[0]) if after else None
                                                       
                                                              
                                                                   
        if v is not None and v >= 0:
            ans.append((float(d["value_real"]), v))
                                                
                                                 
                                                    
    if len(ans) < 12:
        return dict(task=task, arm=arm, n=len(ans), resp_cut=None, thr=None, ba=None,
                    ci=None, note=f"Only {len(ans)} parsed numeric answers; insufficient to estimate threshold")
    cut = _kmeans2([v for _, v in ans])
    if cut is None:
        import collections as _c
        top = _c.Counter(v for _, v in ans).most_common(1)[0]
        return dict(task=task, arm=arm, n=len(ans), resp_cut=None, thr=None, ba=None,
                    ci=None,
                    note=f"Responses do not split into two clusters (mode {top[0]:g} is {top[1]}/{len(ans)}); no switch threshold")
    pts = [(g, v >= cut) for g, v in ans]
    n_long = sum(1 for _, y in pts if y)
    if n_long < 3 or n_long > len(pts) - 3:
        return dict(task=task, arm=arm, n=len(pts), resp_cut=cut, thr=None,
                    ba=None, ci=None, note="Almost all responses fall in a single cluster; cannot estimate threshold")
    thr, ba = _best_threshold(pts)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        samp = [pts[rng.randrange(len(pts))] for _ in range(len(pts))]
        t, _b = _best_threshold(samp)
        if t:
            boots.append(t)
    boots.sort()
    ci = (boots[int(.025 * len(boots))], boots[int(.975 * len(boots))]) if len(boots) > 40 else None
    return dict(task=task, arm=arm, n=len(pts), resp_cut=cut, thr=thr, ba=ba, ci=ci,
                n_long=n_long, note=None)

def switch_ratio(rows, task, n_boot=4000, seed=42):
    ""
    import random
    byarm = {}
    for arm in ("N", "R"):
        d = {}
        for r in rows:
            doc = r.get("doc") or {}
            if doc.get("task") != task or doc.get("arm") != arm:
                continue
            after = H.answer_segment(r)
            v = parse_seconds(after[0]) if after else None
            if v is not None and v >= 0:                                              
                d[doc["item_id"].rsplit("_", 1)[-1]] = (float(doc["value_real"]), v)
        byarm[arm] = d
    ids = sorted(set(byarm["N"]) & set(byarm["R"]))
    if len(ids) < 12:
        return dict(task=task, n_pair=len(ids), ratio=None, ci=None,
                    note=f"Only {len(ids)} paired parsed items across both arms; insufficient for paired bootstrap")

    def thr_of(arm, sel):
        pts_raw = [byarm[arm][i] for i in sel]
        cut = _kmeans2([v for _, v in pts_raw])
        if cut is None:
            return None
        pts = [(g, v >= cut) for g, v in pts_raw]
        n_long = sum(1 for _, y in pts if y)
        if n_long < 3 or n_long > len(pts) - 3:
            return None
        t, _ = _best_threshold(pts)
        return t

    obs = (thr_of("N", ids), thr_of("R", ids))
    if not all(obs):
        return dict(task=task, n_pair=len(ids), ratio=None, ci=None,
                    note="Cannot estimate switch threshold on paired subset")
    rng = random.Random(seed)
    rs = []
    for _ in range(n_boot):
        sel = [ids[rng.randrange(len(ids))] for _ in range(len(ids))]
        a, b = thr_of("N", sel), thr_of("R", sel)
        if a and b:
            rs.append(b / a)
    rs.sort()
    ci = (rs[int(.025 * len(rs))], rs[int(.975 * len(rs))]) if len(rs) > 100 else None
    return dict(task=task, n_pair=len(ids), thr_n=obs[0], thr_r=obs[1],
                ratio=obs[1] / obs[0], ci=ci,
                frac_below_1=sum(1 for x in rs if x < 1.0) / len(rs) if rs else None)

def render_switch(rows, tasks=("T2", "T8")):
    out = ["Frame-rate dependence of short->long switch threshold (frame-count vs. time-based test)", ""]
    out.append("  Prediction: frame-count proxy => 2fps threshold halves (ratio ~ 0.5); true time => unchanged (ratio ~ 1.0)")
    out.append("")
    out.append(f"  {'Task':<20} {'Arm':<14} {'n':>4} {'RespCut':>9} {'Threshold(s)':>13} {'95%CI':>16} {'BalAcc':>8}")
    out.append("  " + "-" * 90)
    got = {}
    for task in tasks:
        for arm in ("N", "R"):
            r = switch_threshold(rows, task, arm)
            if not r:
                continue
            if r.get("thr"):
                got[(task, arm)] = r
            ci = f"[{r['ci'][0]:.0f}, {r['ci'][1]:.0f}]" if r.get("ci") else "-"
            thr = f"{r['thr']:.1f}" if r.get("thr") else (r.get("note") or "-")
            cutv = f"{r['resp_cut']:.1f}" if r.get("resp_cut") else "-"
            ba = f"{r['ba']:.2f}" if r.get("ba") else "-"
            out.append(f"  {task} {H.TASK_NAME[task]:<17} {arm} {H.ARM_NAME[arm]:<12} {r['n']:>4} "
                       f"{cutv:>9} {thr:>13} {ci:>16} {ba:>8}")
        if not all((task, a) in got for a in ("N", "R")):
            out.append(f"     -> {task}: threshold unavailable for at least one arm; skipped")
            out.append("")
            continue
        rr = switch_ratio(rows, task)
        if rr and rr.get("ratio"):
            ci = rr.get("ci")
            cis = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "-"
            excl_1 = ci and ci[1] < 1.0
            excl_half = ci and (ci[0] > 0.5 or ci[1] < 0.5)
            verdict = ("excludes time-invariant 1.0 (CI upper < 1.0)" if excl_1
                       else "inconclusive (CI includes 1.0)")
            out.append(f"     -> paired bootstrap (n={rr['n_pair']}): ratio = {rr['ratio']:.2f}, 95% CI {cis}")
            out.append(f"        frame-count=0.50 vs time-based=1.00 => {verdict}")
            if excl_1 and not excl_half:
                out.append("        consistent with 0.50 (frame-count scaling)")
            out.append(f"        P(ratio < 1.0) = {rr['frac_below_1'] * 100:.1f}%")
        else:
            out.append(f"     -> paired estimate failed: {(rr or {}).get('note') or 'unknown error'}")
        out.append("")
    return "\n".join(out)

def score_tree(rows):
    ""
    cells = collections.defaultdict(list)
    for r in rows:
        d = r.get("doc") or {}
        if d.get("task") in NUMERIC_TASKS:
            cells[(d["task"], d.get("arm"))].append((d, r))

    out = {}
    for (task, arm), items in sorted(cells.items()):
        bounds = BINS[task]
        rec = dict(task=task, arm=arm, bounds=bounds, n_raw=len(items))

                                                 
        usable, why = H.axis_verdict([(d, H.events_of(r), r) for d, r in items])
        if not usable:
            rec.update(blocked=why, macro=None)
            out[(task, arm)] = rec
            continue

        pairs, n_buf, n_fail, n_refuse = [], 0, 0, 0
        tol_hit, conf = 0, collections.Counter()
        for d, r in items:
            gold = float(d["value_real"])
            if in_buffer(gold, bounds):                                        
                n_buf += 1
                continue
            after = H.answer_segment(r)
            v = parse_seconds(after[0]) if after else None
            if v is None:
                n_fail += 1
                if any(H.REFUSAL.search(x) for x in after):
                    n_refuse += 1
            gb, pb = bin_of(gold, bounds), bin_of(v, bounds)
            pairs.append((gb, pb))
            conf[(gb, pb)] += 1
                                                    
                                                  
            if v is not None and abs(v - gold) <= tolerance(gold):
                tol_hit += 1

        n = len(pairs)
        if n == 0:
            rec.update(blocked="All items fell in buffer band", macro=None)
            out[(task, arm)] = rec
            continue
                                                            
                                                       
                                                         
        gv = [(float(d["value_real"]), parse_seconds(H.answer_segment(r)[0])
               if H.answer_segment(r) else None) for d, r in items
              if not in_buffer(float(d["value_real"]), bounds)]
        gv = [(g, v) for g, v in gv if v is not None]
        rho, rho_p = spearman_p([x[0] for x in gv], [x[1] for x in gv]) if len(gv) >= 12 else (None, None)

        share = collections.Counter(g for g, _ in pairs)
                                          
                                                              
                                                     
                                                          
        parsed = [(g, p) for g, p in pairs if p is not None]
        rec.update(
            n=n, n_buffer=n_buf, keep_ratio=n / len(items),
            macro=macro_recall(pairs),                                            
            micro=100.0 * sum(1 for g, p in pairs if p == g) / n,         
            floor_const=100.0 * max(share.values()) / n,                          
            tol_acc=100.0 * tol_hit / n,                                           
            macro_p=perm_p(pairs),
            sweep=sweep_b1(items, task),
            macro_parsed=macro_recall(parsed) if len(parsed) >= 9 else None,
            n_parsed=len(parsed), rho=rho, rho_p=rho_p, n_rho=len(gv),
            parse_fail=100.0 * n_fail / n, refuse=100.0 * n_refuse / n,
            gold_share=[100.0 * share.get(i, 0) / n for i in range(3)],
            confusion=[[conf.get((g, p), 0) for p in range(3)] +
                       [conf.get((g, None), 0)] for g in range(3)],
        )
        out[(task, arm)] = rec
    return out

def render(res):
    lines = []
    ap = lines.append
    ap("Log-magnitude bin re-scoring (same predictions, alternate scoring rule)")
    ap(f"Bin provenance: {BIN_PROVENANCE} | log buffer +/-{(BUFFER - 1) * 100:.0f}%")
    ap("")
    ap("  MacroRecall = 3-class macro recall (chance floor = 33.3 for any constant predictor)")
    ap("  TolAcc      = max(2s, 20%) accuracy on the same retained subset")
    ap("  SpearmanRho = boundary-free rank correlation; p-values from 20,000 one-sided permutations")
    ap("")
    hdr = (f"  {'Task':<20} {'Arm':<14} {'n':>4} | {'Macro':>7} {'Floor':>6} {'p':>8} "
           f"| {'Rho':>8} {'p':>8} | {'TolAcc':>7} | {'ParseFail':>9}")
    ap(hdr)
    ap("  " + "-" * (len(hdr) - 2))
    for task in NUMERIC_TASKS:
        for arm in H.ARM_ORDER:
            rec = res.get((task, arm))
            if not rec:
                continue
            name = f"{task} {H.TASK_NAME[task]}"
            an = f"{arm} {H.ARM_NAME[arm]}"
            if rec.get("macro") is None:
                ap(f"  {name:<20} {an:<14} {'-':>4} {'-':>5} | {rec.get('blocked', '-')}")
                continue
            mp = rec.get("macro_p")
            ps = ("<0.001" if mp is not None and mp < 0.001 else
                  f"{mp:.3f}" if mp is not None else "-")
            star = "*" if mp is not None and mp < 0.05 else " "
            rho, rp = rec.get("rho"), rec.get("rho_p")
            rs = ("<0.001" if rp is not None and rp < 0.001 else
                  f"{rp:.3f}" if rp is not None else "-")
            rstar = ("*" if rp is not None and rp < 0.05 / 16 else
                     "." if rp is not None and rp < 0.05 else " ")
            ap(f"  {name:<20} {an:<14} {rec['n']:>4} "
               f"| {rec['macro']:>7.1f} {33.3:>6.1f} {ps:>7}{star} "
               f"| {(f'{rho:.3f}' if rho is not None else '-'):>8} {rs:>7}{rstar} "
               f"| {rec['tol_acc']:>7.1f} | {rec['parse_fail']:>8.1f}%")
        ap("")
    return "\n".join(lines)

def render_sweep(res):
    lines = ["Boundary sensitivity: fixed b2, sweeping b1 from 8 to 25", ""]
    cols = (8, 10, 12, 14, 15, 18, 20, 25)
    lines.append("  " + f"{'Cell':<22}" + "".join(f"{b:>7}" for b in cols))
    for task in NUMERIC_TASKS:
        for arm in H.ARM_ORDER:
            rec = res.get((task, arm))
            if not rec or not rec.get("sweep"):
                continue
            d = dict(rec["sweep"])
            lines.append("  " + f"{task}|{arm} {H.ARM_NAME[arm]:<14}" +
                         "".join(f"{d[b]:7.1f}" if d.get(b) is not None else f"{'-':>7}"
                                 for b in cols))
        lines.append("")
    return "\n".join(lines)

def render_confusion(res):
    ""
    lines = ["Bin confusion matrix (rows = gold bin, cols = pred bin, last col = parse fail)", ""]
    for task in NUMERIC_TASKS:
        for arm in H.ARM_ORDER:
            rec = res.get((task, arm))
            if not rec or rec.get("macro") is None:
                continue
            lines.append(f"  {task} {H.TASK_NAME[task]} | {arm} {H.ARM_NAME[arm]}"
                         f"  (bounds {rec['bounds'][0]:.0f}/{rec['bounds'][1]:.0f}s)")
            lines.append(f"      {'':<7}{'PredS':>6}{'PredM':>6}{'PredL':>6}{'Fail':>6}")
            for i, row in enumerate(rec["confusion"]):
                lines.append(f"      Gold {BIN_LABEL[i]:<2}" + "".join(f"{x:>6}" for x in row))
            lines.append("")
    return "\n".join(lines)
