"""analyze_order_generality.py (CPU only): "order and generality" (PREREG_MECHANISM.md twenty-third entry; exploratory).
Part 1: original vs flipped order of the text-only clock prompt (432 keys): minute-slot and whole-time accuracy (paired, cluster bootstrap over (N,H) cells), full swaps S, one-way leaks O, role-binding errors RB
  (minute = (H mod 12) x 5 and != truth). Prediction (models with >= 20 original-order RB errors): role-binding reading = S and RB within 30% of the original counts; recency reading = both drop by more than 50%; else mixed.
Part 2: date task (M 1..12, D 1..28, both orders): swap (DD/MM) rates; prediction: each small model's pooled swap rate > Qwen-7B's (exact paired McNemar on key-order pairs, Holm over 3, p < 0.05).
Validity: V1 re-run original-order replies identical to the earlier text_only replies for >= 95% of the keys; V2 flipped-order parse rate >= 80%; V3 date parse rate >= 90% in each order.
usage: python analysis/analyze_order_generality.py [--dir results/order_generality] [--ref results] [--models qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b] [--out <report.txt>]"""
import argparse
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402
from textnorm import normalize_reply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/order_generality")
ap.add_argument("--ref", default="results")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b")
ap.add_argument("--out", default=None)
args = ap.parse_args()
MODELS = args.models.split(",")
SMALL = [m for m in MODELS if m != "qwen2.5-vl-7b"]
out = []
P = lambda s="": (print(s), out.append(s))
DATE_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")


def wilson(k, n):
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def clock_labels(d):
    S, O, RB, mok, whole, parsed = [], [], [], [], [], []
    for r in d.itertuples():
        h, m = ML.parse_hhmm(str(r.raw_output))
        N, H = int(r.position), int(r.hour)
        truth, leak = (N * 5) % 60, (H % 12) * 5
        if m is None:
            S.append(0); O.append(0); RB.append(0); mok.append(0); whole.append(0); parsed.append(0)
            continue
        hs_H, hs_N = (h % 12 == H % 12), (h % 12 == N % 12)
        ok = m == truth
        s = (not ok) and m == leak and hs_N and not hs_H
        o = (not ok) and m == leak and hs_H
        S.append(int(s)); O.append(int(o)); RB.append(int((not ok) and m == leak)); mok.append(int(ok)); whole.append(int(ok and hs_H)); parsed.append(1)
    d = d.copy()
    d["S"], d["O"], d["RB"], d["minute_ok"], d["whole_ok"], d["parsed"] = S, O, RB, mok, whole, parsed
    return d


def date_labels(d):
    rows = []
    for r in d.itertuples():
        M, D = int(r.month), int(r.day)
        m = DATE_RE.search(normalize_reply(str(r.raw_output)))
        if not m:
            rows.append(("unparsed", 0, 0, 0, 0))
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a == M and b == D:
            lab = "correct"
        elif a == D and b == M and M != D:
            lab = "swap"
        else:
            lab = "other"
        rows.append((lab, int(a == M), int(b == D), 1, int(lab == "swap")))
    d = d.copy()
    d["label"], d["month_slot_ok"], d["day_slot_ok"], d["parsed"], d["swap"] = zip(*rows)
    return d


KEY = ["lead_in_id", "position", "hour"]
P("=== PART 1: ORDER FLIP (text-only clock prompt, 432 keys per order) ===")
valid = {}
cres = {}
for m in MODELS:
    p = os.path.join(ROOT, args.dir, m, "order_flip.csv")
    if not os.path.exists(p):
        P(f"{m}: NOT FOUND ({p})")
        continue
    d = clock_labels(pd.read_csv(p))
    o = d[d.order == "original"].set_index(KEY)
    f = d[d.order == "flipped"].set_index(KEY).loc[o.index]
    # validity
    refp = os.path.join(ROOT, args.ref, m, "conversion_test.csv")
    v1 = float("nan")
    if os.path.exists(refp):
        rc = pd.read_csv(refp)
        rc = rc[(rc.condition == "text_only") & (rc.model == m)].set_index(KEY).loc[o.index]
        v1 = float((o.raw_output.astype(str) == rc.raw_output.astype(str)).mean())
    v2 = float(f.parsed.mean())
    valid[m] = (v1 >= 0.95, v2 >= 0.80)
    P(f"\n{m}: V1 re-run original-order replies identical to the earlier text_only replies: {100 * v1:.1f}% (need >= 95%) -> {'OK' if v1 >= 0.95 else 'FAILED'};  V2 flipped parse rate {100 * v2:.1f}% (need >= 80%) -> {'OK' if v2 >= 0.80 else 'FAILED'}")
    cl = np.array([f"{n}_{h}" for (_, n, h) in o.index])
    rows = []
    for nm, x in (("original", o), ("flipped", f)):
        rows.append({"order": nm, "parsed %": round(100 * x.parsed.mean(), 1), "minute-slot acc %": round(100 * x.minute_ok.mean(), 1), "whole-time acc %": round(100 * x.whole_ok.mean(), 1),
                     "full swaps S": int(x.S.sum()), "one-way leaks O": int(x.O.sum()), "role-binding errors RB": int(x.RB.sum())})
    P(pd.DataFrame(rows).to_string(index=False))
    diffs = {}
    for col, nm in (("minute_ok", "minute-slot accuracy"), ("whole_ok", "whole-time accuracy")):
        v = f[col].values - o[col].values
        mm, lo, hi = ML.cluster_bootstrap_ci(v, cl, n_boot=10000, seed=0)
        diffs[col] = (100 * mm, 100 * lo, 100 * hi)
        P(f"  paired flipped - original, {nm}: {100 * mm:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    cres[m] = {k: (int(o[k].sum()), int(f[k].sum())) for k in ("S", "O", "RB")}
    so, sf = cres[m]["S"]
    ro, rf = cres[m]["RB"]
    if ro >= 20:
        role = abs(sf - so) <= 0.3 * so and abs(rf - ro) <= 0.3 * ro
        rec = sf <= 0.5 * so and rf <= 0.5 * ro
        verdict = "ROLE-BINDING reading (S and RB within 30% of the original counts)" if role else ("RECENCY reading (S and RB dropped by more than 50%)" if rec else "MIXED (neither rule met)")
        P(f"  scored (original RB = {ro} >= 20): S {so} -> {sf} ({100 * sf / max(so, 1):.0f}% of original), RB {ro} -> {rf} ({100 * rf / max(ro, 1):.0f}%), O {cres[m]['O'][0]} -> {cres[m]['O'][1]}  => {verdict}"
          + ("" if all(valid[m]) else "  [VALIDITY FAILED: not interpretable]"))
    else:
        P(f"  NOT scored (original RB = {ro} < 20); descriptive: S {so} -> {sf}, O {cres[m]['O'][0]} -> {cres[m]['O'][1]}, RB {ro} -> {rf}")

P("\n=== PART 2: DATE TASK (M 1..12, D 1..28, 336 keys per order; swap = DD/MM; keys with M = D excluded from swap counts) ===")
dres = {}
for m in MODELS:
    p = os.path.join(ROOT, args.dir, m, "date_task.csv")
    if not os.path.exists(p):
        P(f"{m}: NOT FOUND ({p})")
        continue
    d = date_labels(pd.read_csv(p))
    dres[m] = d
    P(f"\n{m}:")
    rows = []
    for order in ("month_first", "day_first"):
        x = d[d.order == order]
        xs = x[x.month != x.day]
        k = int(xs.swap.sum())
        lo, hi = wilson(k, len(xs))
        rows.append({"order": order, "parsed %": round(100 * x.parsed.mean(), 1), "correct %": round(100 * (x.label == "correct").mean(), 1), "month-slot ok %": round(100 * x.month_slot_ok.mean(), 1),
                     "day-slot ok %": round(100 * x.day_slot_ok.mean(), 1), "swaps (M!=D)": f"{k}/{len(xs)} = {100 * k / len(xs):.1f}% [{100 * lo:.1f},{100 * hi:.1f}]", "other": int((x.label == "other").sum()),
                     "unparsed": int((x.label == "unparsed").sum())})
        P_ok = x.parsed.mean() >= 0.90
        valid.setdefault(m, [True, True])
        if not P_ok:
            P(f"  V3 FAILED for {order}: parse rate {100 * x.parsed.mean():.1f}% < 90%")
    P(pd.DataFrame(rows).to_string(index=False))

P("\nPrediction (date task): each small model's pooled swap rate (both orders, M != D) is higher than Qwen-7B's; exact paired McNemar on key-order pairs, Holm over 3, adjusted p < 0.05.")
if "qwen2.5-vl-7b" in dres:
    ref = dres["qwen2.5-vl-7b"]
    ref = ref[ref.month != ref.day].set_index(["order", "month", "day"])
    ps, names, info = [], [], []
    for m in SMALL:
        if m not in dres:
            continue
        x = dres[m]
        x = x[x.month != x.day].set_index(["order", "month", "day"]).loc[ref.index]
        b = int(((x.swap == 1) & (ref.swap == 0)).sum())      # small model swaps, Qwen-7B does not
        c = int(((x.swap == 0) & (ref.swap == 1)).sum())
        ps.append(mcnemar(b, c)); names.append(m)
        info.append((m, int(x.swap.sum()), int(ref.swap.sum()), len(x), b, c))
    adj = holm(np.array(ps)) if ps else []
    allok = True
    for (m, ks, kr, n, b, c), pa in zip(info, adj):
        ok = ks > kr and pa < 0.05
        allok &= ok
        P(f"  {m}: swap rate {100 * ks / n:.1f}% ({ks}/{n}) vs Qwen-7B {100 * kr / n:.1f}% ({kr}/{n}); small-only {b}, 7B-only {c}; Holm-adjusted exact McNemar p = {pa:.2g} -> {'higher' if ok else 'NOT higher (or not significant)'}")
    P(f"  Date-task prediction: {'SUPPORTED (all three)' if allok and len(info) == 3 else 'NOT supported (see the per-model lines)'}"
      + ("" if all(all(v) for v in valid.values()) else "  [at least one validity check failed: see above]"))
else:
    P("  Qwen-7B date results missing: prediction not evaluable")

outp = args.out or os.path.join(ROOT, args.dir, "order_generality_report.txt")
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
