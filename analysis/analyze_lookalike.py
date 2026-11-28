"""analyze_lookalike.py (CPU only): the look-alike test (PREREG_MECHANISM.md thirty-second entry; exploratory). Evaluates, as written:
  RB(E), RB(F) (minute slot = H or (H mod 12) x 5 and not the truth; keys with M = H excluded), full swaps (RB and hour slot = M mod 12), parse rates, hour / minute / whole-time accuracy;
  the comparator RB(A) recomputed from the stored FIN-1 / FIN-2 cell A replies with the F1 definition of analyze_final_round.py;
  per small model RB(E) / RB(A); look-alike account if >= 50% for >= 2 of 3 small models, conversion account if <= 30% for >= 2 of 3, otherwise mixed.
Descriptive (not pre-registered): answers whose minute slot is 5 x M (the model converts the given minute anyway).
usage: python analysis/analyze_lookalike.py [--dir results/lookalike] [--final results/final] [--out <report>]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

import lookalike as LA  # noqa: E402
import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/lookalike")
ap.add_argument("--final", default="results/final")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b")
ap.add_argument("--out", default=None)
args = ap.parse_args()
MODELS = args.models.split(",")
SMALL = [m for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it") if m in MODELS]
out = []
P = lambda s="": (print(s), out.append(s))


def rb_A(model):
    """RB of cell A exactly as in analyze_final_round.py part 1 (F1)."""
    p = os.path.join(ROOT, args.final, model, "final_clock.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    n = 0
    for r in d[d.cell == "A"].itertuples():
        h, mi = ML.parse_hhmm(str(r.raw_output))
        N, H, M = int(r.position), int(r.hour), int(r.minute_given)
        truth = (N % 12) * 5
        amb = (N % 12 == H % 12) or (H == M)
        n += int(mi is not None and not amb and mi != truth and mi in ((H % 12) * 5, H))
    return n


def label(d):
    rows = []
    for r in d.itertuples():
        h, mi = ML.parse_hhmm(str(r.raw_output))
        H, M = int(r.hour), int(r.minute_given)
        amb = M == H
        parsed = mi is not None
        rb = parsed and not amb and mi != M and mi in ((H % 12) * 5, H)
        rows.append(dict(cell=r.cell, amb=amb, parsed=parsed, rb=rb, swap=rb and h is not None and h % 12 == M % 12,
                         minute_ok=parsed and mi == M, hour_ok=parsed and h is not None and h % 12 == H % 12, whole=parsed and mi == M and h is not None and h % 12 == H % 12,
                         conv=parsed and not amb and mi == (5 * M) % 60 and mi != M))
    return pd.DataFrame(rows)


P("=== LOOK-ALIKE TEST (thirty-second entry): E = minute first, no conversion, minute 1-12; F = hour first; 432 keys per cell, M = H keys (36) excluded from RB ===")
ratio = {}
for m in MODELS:
    p = os.path.join(ROOT, args.dir, m, "lookalike.csv")
    ra = rb_A(m)
    if not os.path.exists(p):
        P(f"\n{m}: lookalike.csv NOT FOUND" + (" (see lookalike_smoke.csv / lookalike_run_config.json: smoke gate)" if os.path.exists(os.path.join(ROOT, args.dir, m, "lookalike_smoke.csv")) else ""))
        continue
    L = label(pd.read_csv(p))
    rows = []
    for c in LA.LA_CELLS:
        x = L[L.cell == c]
        rows.append({"cell": c, "n": len(x), "parsed %": round(100 * x.parsed.mean(), 1), "RB": int(x.rb.sum()), "full swaps": int(x.swap.sum()),
                     "minute-slot %": round(100 * x.minute_ok.mean(), 1), "hour-slot %": round(100 * x.hour_ok.mean(), 1), "whole-time %": round(100 * x.whole.mean(), 1),
                     "minute = 5M (descr.)": int(x.conv.sum())})
    P(f"\n{m}:")
    P(pd.DataFrame(rows).to_string(index=False))
    R = {r["cell"]: r for r in rows}
    low = [c for c in LA.LA_CELLS if R[c]["parsed %"] < 80]
    P(f"  parse >= 80% in every cell: {'yes' if not low else 'NO: ' + str(low) + ' not interpretable'}")
    P(f"  RB(A) (stored cell A, F1 definition): {ra if ra is not None else 'final_clock.csv NOT FOUND'}; order control RB(F) = {R['F']['RB']}")
    if m in SMALL:
        if ra is None or ra < 20:
            P(f"  not scored (RB(A) = {ra})")
        elif "E" in low:
            P("  not scored (E parse < 80%): counts towards neither account")
        else:
            ratio[m] = R["E"]["RB"] / ra
            cls = "look-alike (>= 50%)" if ratio[m] >= 0.5 else ("conversion (<= 30%)" if ratio[m] <= 0.3 else "between 30% and 50%")
            P(f"  RB(E) / RB(A) = {R['E']['RB']} / {ra} = {100 * ratio[m]:.0f}% -> {cls}")
n_look = sum(v >= 0.5 for v in ratio.values())
n_conv = sum(v <= 0.3 for v in ratio.values())
verdict = "LOOK-ALIKE ACCOUNT" if n_look >= 2 else ("CONVERSION ACCOUNT" if n_conv >= 2 else "MIXED")
P(f"\nVERDICT: {verdict}  (small models with RB(E) >= 50% of RB(A): {n_look}; <= 30%: {n_conv}; scored: {len(ratio)} of {len(SMALL)})")
outp = args.out or os.path.join(ROOT, args.dir, "lookalike_report.txt")
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
