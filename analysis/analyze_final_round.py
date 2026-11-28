"""analyze_final_round.py (CPU only): the final round (PREREG_MECHANISM.md twenty-ninth entry; exploratory). Evaluates, as written:
  part 1  F1 (clock order x conversion; C' primary, C secondary), validity V1 (re-run A vs the earlier text-only replies, B vs the order-generality flipped replies) and parse rates
  part 2  F2 (money, eggs: RC vs RN / IC / IN), the qualification rule for part 3 (swaps + one-way leaks >= 20 in RC) -> --qualify_json
  part 4  D-1, D-2 (hour-first describe vs the stored minute-first describe), the 60-image reproducibility check, parse rates
Missing files are reported and skipped.
usage: python analysis/analyze_final_round.py [--dir results/final] [--qualify_json <path>] [--out <report>]"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import final_round as F  # noqa: E402
import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/final")
ap.add_argument("--og", default="results/order_generality")
ap.add_argument("--ref", default="results")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b")
ap.add_argument("--qualify_json", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
MODELS = args.models.split(",")
SMALL = [m for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it") if m in MODELS]
out = []
P = lambda s="": (print(s), out.append(s))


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


def read(model, name):
    p = os.path.join(ROOT, args.dir, model, name)
    return pd.read_csv(p) if os.path.exists(p) else None


# ================================================================ part 1
P("=== PART 1: clock order x conversion (432 keys per cell) ===")
f1 = {}
for m in MODELS:
    d = read(m, "final_clock.csv")
    if d is None:
        P(f"{m}: final_clock.csv NOT FOUND")
        continue
    rows = []
    lab = {}
    for r in d.itertuples():
        h, mi = ML.parse_hhmm(str(r.raw_output))
        N, H, M = int(r.position), int(r.hour), int(r.minute_given)
        truth = (N % 12) * 5
        amb = (N % 12 == H % 12) or (H == M)
        parsed = mi is not None
        rb = parsed and (not amb) and mi != truth and mi in ((H % 12) * 5, H)
        src = N if r.cell in ("A", "B") else M
        swap = rb and h is not None and h % 12 == src % 12 and src <= 12
        lab[(r.cell, r.lead_in_id, N, H)] = dict(parsed=parsed, rb=rb, swap=swap, minute_ok=parsed and mi == truth, hour_ok=parsed and h is not None and h % 12 == H % 12,
                                                  whole=parsed and mi == truth and h is not None and h % 12 == H % 12, amb=amb)
    L = pd.DataFrame([{"cell": k[0], "lead": k[1], "N": k[2], "H": k[3], **v} for k, v in lab.items()])
    for c in F.CLOCK_CELLS:
        x = L[L.cell == c]
        rows.append({"cell": c, "n": len(x), "parsed %": round(100 * x.parsed.mean(), 1), "RB": int(x.rb.sum()), "full swaps": int(x.swap.sum()), "minute-slot %": round(100 * x.minute_ok.mean(), 1),
                     "hour-slot %": round(100 * x.hour_ok.mean(), 1), "whole-time %": round(100 * x.whole.mean(), 1)})
    P(f"\n{m}:")
    P(pd.DataFrame(rows).to_string(index=False))
    # V1
    ref = os.path.join(ROOT, args.ref, m, "conversion_test.csv")
    if os.path.exists(ref):
        rc = pd.read_csv(ref)
        rc = rc[(rc.condition == "text_only") & (rc.model == m)].set_index(["lead_in_id", "position", "hour"])
        a = d[d.cell == "A"].set_index(["lead_in_id", "position", "hour"]).loc[rc.index]
        P(f"  V1 A vs earlier text-only replies: {100 * (a.raw_output.astype(str) == rc.raw_output.astype(str)).mean():.1f}% identical (need >= 95%)")
    og = os.path.join(ROOT, args.og, m, "order_flip.csv")
    if os.path.exists(og):
        o = pd.read_csv(og)
        o = o[o.order == "flipped"].set_index(["lead_in_id", "position", "hour"])
        b = d[d.cell == "B"].set_index(["lead_in_id", "position", "hour"]).loc[o.index]
        P(f"  V1 B vs order-generality flipped replies: {100 * (b.raw_output.astype(str) == o.raw_output.astype(str)).mean():.1f}% identical (need >= 95%)")
    low = [r_["cell"] for r_ in rows if r_["parsed %"] < 80]
    P(f"  parse >= 80% in every cell: {'yes' if not low else 'NO: ' + str(low) + ' not interpretable'}")
    rb = {r_["cell"]: r_["RB"] for r_ in rows}
    if m in SMALL:
        if rb["A"] < 20:
            P(f"  F1: not scored (RB(A) = {rb['A']} < 20)")
            continue
        for prim, (cnc, dnc) in (("PRIMARY (C', D')", ("Cp", "Dp")), ("secondary (C, D)", ("C", "D"))):
            inter = rb[cnc] <= 0.5 * rb["A"] and rb["B"] <= 0.5 * rb["A"] and rb[dnc] <= 0.5 * rb["A"]
            order_alone = rb[cnc] >= 0.7 * rb["A"]
            v = "CONVERSION x ORDER INTERACTION" if inter else ("ORDER ALONE" if order_alone else "MIXED")
            P(f"  F1 {prim}: RB A {rb['A']}, B {rb['B']}, {cnc} {rb[cnc]} ({100 * rb[cnc] / rb['A']:.0f}% of A), {dnc} {rb[dnc]} -> {v}")
            f1[(m, prim)] = v

# ================================================================ part 2
P("\n=== PART 2: reorder x conversion outside the clock (288 keys per cell; ambiguous keys excluded from RB) ===")
qual, f2 = {}, {}
for task in F.TASK_T:
    P(f"\n--- {task} ---")
    hold = evaluable = 0
    for m in MODELS:
        d = read(m, f"final_{task}.csv")
        if d is None:
            P(f"{m}: final_{task}.csv NOT FOUND")
            continue
        fac = F.FACTOR[task]
        d["parsed"] = [F.parse_task(task, r.raw_output) for r in d.itertuples()]
        d["label"] = [F.label_task(task, int(r.u), int(r.v), r.cell, p) for r, p in zip(d.itertuples(), d.parsed)]
        d["amb"] = (d.u == d.v) | (d.u == fac * d.v)
        d["rb"] = d.label.isin(["leak", "swap", "rb_other"]) & ~d.amb
        d["sl"] = d.label.isin(["leak", "swap"]) & ~d.amb
        rows = []
        for c in F.TASK_CELLS:
            x = d[d.cell == c]
            rows.append({"cell": c, "parsed %": round(100 * x.parsed.notna().mean(), 1) if hasattr(x.parsed, "notna") else None, "correct %": round(100 * (x.label == "correct").mean(), 1),
                         "RB": int(x.rb.sum()), "swaps": int((x.label == "swap").sum()), "leaks": int((x.label == "leak").sum()), "omissions": int((x.label == "omission").sum()),
                         "other": int((x.label == "other").sum()), "unparsed": int((x.label == "unparsed").sum())})
        P(f"{m}:")
        P(pd.DataFrame(rows).to_string(index=False))
        P("  (the swaps / leaks / omissions / other columns count ALL keys; RB and the F2 numbers exclude the ambiguous keys)")
        low = [f"{r['cell']} {r['parsed %']}%" for r in rows if r["parsed %"] < 80]
        P(f"  parse >= 80% in every cell: {'yes' if not low else 'NO (' + ', '.join(low) + ') -> that cell is not interpretable'}")
        na = d[~d.amb]
        pos = {c: int(sum(p is not None and p[0] == fv for p, fv in zip(na[na.cell == c].parsed, na[na.cell == c].v * (1 if c == "RC" else fac)))) for c in ("RC", "RN")}
        P(f"  descriptive (not pre-registered): slot 1 = the first-mentioned number (N / K in RC, C / E in RN), non-ambiguous keys: RC {pos['RC']}/{int((na.cell == 'RC').sum())}, RN {pos['RN']}/{int((na.cell == 'RN').sum())}")
        rc = d[d.cell == "RC"].set_index(["u", "v"])
        sl = int(rc.sl.sum())
        if m in SMALL:
            evaluable += 1
            qual.setdefault(m, [])
            if sl >= 20:
                qual[m].append(task)
            ps, info = [], []
            for c in ("RN", "IC", "IN"):
                x = d[d.cell == c].set_index(["u", "v"]).loc[rc.index]
                b = int((rc.rb & ~x.rb).sum())
                cc = int((~rc.rb & x.rb).sum())
                ps.append(mcnemar(b, cc))
                info.append((c, int(x.rb.sum()), b, cc))
            adj = holm(np.array(ps))
            ok = int(rc.rb.sum()) >= 20 and all(int(rc.rb.sum()) > n_ and pa < 0.05 for (c, n_, b, cc), pa in zip(info, adj))
            hold += int(ok)
            P(f"  F2 {m}: RB(RC) {int(rc.rb.sum())} (swaps + leaks {sl}); vs " + "; ".join(f"{c} {n_} (RC-only {b}, {c}-only {cc}, Holm p {pa:.2g})" for (c, n_, b, cc), pa in zip(info, adj))
              + f" -> {'holds' if ok else 'does NOT hold'}")
    f2[task] = "SUPPORTED" if hold >= 2 else "NOT supported"
    P(f"  => F2 {task}: {f2[task]} ({hold} of {len(SMALL)} small models)" + ("" if evaluable == len(SMALL) else f"; only {evaluable} of {len(SMALL)} small models have a result file (the others were not run, e.g. skipped by the smoke gate)"))
if f2:
    P(f"F2 overall: {'the failure GENERALISES outside the clock' if any(v == 'SUPPORTED' for v in f2.values()) else 'NOT supported'}" +
      ("" if any(qual.get(m) for m in qual) else "; no small model reaches 20 swaps + leaks in RC in either task (null interpretation of the entry applies)"))
P("qualifying cells for part 3 (blocks): " + json.dumps(qual))
if args.qualify_json:
    json.dump(qual, open(args.qualify_json, "w"), indent=1)

# ================================================================ part 4
P("\n=== PART 4: hour-first describe vs minute-first describe (480 data_positions clocks, paired) ===")
from describe_check import add_tolerant_columns  # noqa: E402


def img_rb(d):
    H, m = d.true_hour.values % 12, d.true_minute.values
    N = np.round(m / 5).astype(int) % 12
    ph, pm = d.pred_hour.values, d.pred_minute.values
    parsed = ~(pd.isna(ph) | pd.isna(pm))
    ph_ = np.where(parsed, np.nan_to_num(ph.astype(float)), -99).astype(int) % 12
    pm_ = np.where(parsed, np.nan_to_num(pm.astype(float)), -99)
    amb = (N == H) | (H == 5 * N) | (5 * H == m) | (H == m)
    rb = parsed & ~amb & (pm_ != m) & ((pm_ == 5 * H) | (pm_ == H))
    return rb, rb & (ph_ == N)


for m in SMALL:
    hf = read(m, "describe_hourfirst.csv")
    mf_p = os.path.join(ROOT, args.ref, m, "describe.csv")
    if hf is None or not os.path.exists(mf_p):
        P(f"{m}: hour-first or minute-first describe file NOT FOUND")
        continue
    mf = pd.read_csv(mf_p)
    rep = read(m, "describe_repro60.csv")
    if rep is not None:
        ref = mf.set_index("filename").loc[rep.filename]
        P(f"{m}: reproducibility, 60 re-run minute-first replies identical to the stored ones: {100 * (rep.raw_answer.astype(str).values == ref.raw_answer.astype(str).values).mean():.1f}% (need >= 95%)")
    hf = hf.set_index("filename").loc[mf.filename].reset_index()
    res = {}
    for nm, d in (("minute-first", mf), ("hour-first", hf)):
        d = d if "said_minute_number_tolerant" in d.columns else add_tolerant_columns(d)
        both = ((d.said_minute_number_tolerant == d.true_minute_number).fillna(False).astype(bool) & d.hour_desc_ok_tolerant.astype(bool))
        rb, sw = img_rb(d)
        nums = (d.said_minute_number_tolerant.notna() & d.said_hour_number_tolerant.notna()).mean()
        final = (~(d.pred_hour.isna() | d.pred_minute.isna())).mean()
        res[nm] = dict(rb=int(rb.sum()), swaps=int(sw.sum()), both=int(both.sum()), wrong_both=int((both & ~d.answer_ok.astype(bool)).sum()), nums=nums, final=final, correct=int(d.answer_ok.sum()),
                       ok=d.answer_ok.astype(bool).values, mhand=float((d.said_minute_number_tolerant == d.true_minute_number).mean()), hhand=float(d.hour_desc_ok_tolerant.astype(bool).mean()))
        P(f"  {m} {nm}: final answer right {res[nm]['correct']}/480; RB {res[nm]['rb']} (swaps {res[nm]['swaps']}); both hands exact {res[nm]['both']}, wrong given both {res[nm]['wrong_both']}; "
          f"parse: both hand numbers {100 * nums:.1f}% (>= 80), final HH:MM {100 * final:.1f}% (>= 90)")
    a, b = res["minute-first"], res["hour-first"]
    if a["rb"] >= 20:
        P(f"  D-1 {m}: RB {a['rb']} -> {b['rb']} ({100 * b['rb'] / a['rb']:.0f}% of minute-first) -> {'SUPPORTED (drop > 50%)' if b['rb'] < 0.5 * a['rb'] else 'NOT supported'}")
    else:
        P(f"  D-1 {m}: not scored (minute-first RB {a['rb']} < 20)")
    if a["both"] >= 20 and b["both"] >= 20:
        ra, rb_ = 100 * a["wrong_both"] / a["both"], 100 * b["wrong_both"] / b["both"]
        P(f"  D-2 {m}: wrong given both {ra:.1f}% -> {rb_:.1f}% ({rb_ - ra:+.1f} points) -> {'SUPPORTED (>= 10 points lower)' if ra - rb_ >= 10 else 'NOT supported'}")
    else:
        P(f"  D-2 {m}: not scored (both-right clocks {a['both']} / {b['both']}, need >= 20 in both)")
    mo, ho = int((a["ok"] & ~b["ok"]).sum()), int((~a["ok"] & b["ok"]).sum())
    P(f"  descriptive (not pre-registered): final answer right {a['correct']} -> {b['correct']} (minute-first only {mo}, hour-first only {ho}, exact McNemar p {mcnemar(mo, ho):.2g}); "
      f"minute hand described right {100 * a['mhand']:.1f}% -> {100 * b['mhand']:.1f}%, hour hand {100 * a['hhand']:.1f}% -> {100 * b['hhand']:.1f}% (tolerant parse)")
outp = args.out or os.path.join(ROOT, args.dir, "final_round_report.txt")
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
