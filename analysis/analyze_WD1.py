"""analyze_WD1.py (CPU only): WD1, the shared-wording test (PREREG_MECHANISM.md fortieth entry; exploratory). Evaluates, as written:
  RB (F1 definition): minute slot (H mod 12) x 5 or H, not the truth (N mod 12) x 5; keys N = H (mod 12) or H = (N mod 12) x 5 excluded (42; 390 scored);
  RB(A) from the stored FIN-1 / FIN-2 cell A (results/final/<model>/final_clock.csv), same definition;
  per small model RB(A'') / RB(A): shared-wording account if <= 30% for >= 2 of 3 small models; not-wording account if >= 50% for >= 2 of 3; otherwise mixed;
  not evaluable: smoke gate failed (no wd1.csv), A'' or B'' parse < 80%, or RB(A) < 20. RB(B'') = order control.
  Descriptive: minute-slot accuracy (over all keys, unparsed = wrong), full swaps (RB and hour = N mod 12), converted minute (minute slot = (N mod 12) x 5) per cell, incl. stored A and B.
usage: python analysis/analyze_WD1.py [--dir results/wd1] [--final results/final] [--out <report>]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/wd1")
ap.add_argument("--final", default="results/final")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b")
ap.add_argument("--out", default=None)
args = ap.parse_args()
MODELS = args.models.split(",")
SMALL = [m for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it") if m in MODELS]
out = []
P = lambda s="": (print(s), out.append(s))


def tab(d):
    o = dict(n=len(d), parsed=0, scored=0, rb=0, swaps=0, minute_ok=0)
    for r in d.itertuples():
        h, mi = ML.parse_hhmm(str(r.raw_output))
        N, H = int(r.position), int(r.hour)
        truth = (N % 12) * 5
        excl = (N % 12 == H % 12) or (H == truth)
        o["parsed"] += mi is not None
        o["minute_ok"] += int(mi is not None and mi == truth)
        if excl:
            continue
        o["scored"] += 1
        if mi is not None and mi != truth and mi in ((H % 12) * 5, H):
            o["rb"] += 1
            o["swaps"] += int(h is not None and h % 12 == N % 12)
    return o


P("=== WD1: shared-wording test (fortieth entry): A'' = cell A with 'the number H' -> 'hour H'; B'' = its hour-first order control; 432 keys per cell, 42 excluded from RB ===")
ratio = {}
for m in MODELS:
    fa = os.path.join(ROOT, args.final, m, "final_clock.csv")
    fw = os.path.join(ROOT, args.dir, m, "wd1.csv")
    P(f"\n{m}:")
    if not os.path.exists(fw):
        P("  wd1.csv NOT FOUND" + (" (smoke gate: see wd1_smoke.csv / wd1_run_config.json)" if os.path.exists(os.path.join(ROOT, args.dir, m, "wd1_smoke.csv")) else "") + " -> not evaluable")
        continue
    W = pd.read_csv(fw)
    A = pd.read_csv(fa) if os.path.exists(fa) else None
    rows = []
    for c, src in (("A (stored)", None), ("B (stored)", None), ("A''", "App"), ("B''", "Bpp")):
        if src is None:
            if A is None:
                continue
            o = tab(A[A.cell == c[0]])
        else:
            o = tab(W[W.cell == src])
        rows.append({"cell": c, "n": o["n"], "parsed %": round(100 * o["parsed"] / o["n"], 1), "scored keys": o["scored"], "RB": o["rb"], "full swaps": o["swaps"],
                     "minute-slot % (= converted minute)": round(100 * o["minute_ok"] / o["n"], 1)})
    P(pd.DataFrame(rows).to_string(index=False))
    R = {r["cell"]: r for r in rows}
    ra = R.get("A (stored)", {}).get("RB")
    low = [c for c in ("A''", "B''") if R[c]["parsed %"] < 80]
    rb_b = R["B''"]["RB"]
    P(f"  parse >= 80% in A'' and B'': {'yes' if not low else 'NO: ' + str(low)}; RB(A) {ra}; order control RB(B'') = {rb_b}")
    if m in SMALL:
        if ra is None or ra < 20:
            P(f"  not evaluable (RB(A) = {ra} < 20 or missing)")
        elif low:
            P("  not evaluable (parse < 80%): counts towards neither account")
        else:
            rb_app = R["A''"]["RB"]
            ratio[m] = rb_app / ra
            cls = "shared-wording side (<= 30%)" if ratio[m] <= 0.3 else ("not-wording side (>= 50%)" if ratio[m] >= 0.5 else "between 30% and 50%")
            P(f"  RB(A'') / RB(A) = {rb_app} / {ra} = {100 * ratio[m]:.0f}% -> {cls}")
n_w = sum(v <= 0.3 for v in ratio.values())
n_n = sum(v >= 0.5 for v in ratio.values())
verdict = "SHARED-WORDING ACCOUNT" if n_w >= 2 else ("NOT-WORDING ACCOUNT" if n_n >= 2 else "MIXED")
P(f"\nVERDICT: {verdict}  (small models <= 30%: {n_w}; >= 50%: {n_n}; scored: {len(ratio)} of {len(SMALL)})")
outp = args.out or os.path.join(ROOT, args.dir, "wd1_report.txt")
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
