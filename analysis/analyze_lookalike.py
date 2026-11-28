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


def _rb_table(d, src_of, truth_of, amb_of):
    """descriptive helper: rows, parse %, scored keys, RB (minute (H mod 12) x 5 or H, not the truth), full swaps (RB and hour = src mod 12, src <= 12), convert-anyway (minute = 5M mod 60, E/F only)."""
    o = dict(n=len(d), parsed=0, keys=0, rb=0, swaps=0, conv=0)
    for r in d.itertuples():
        h, mi = ML.parse_hhmm(str(r.raw_output))
        H = int(r.hour)
        o["parsed"] += mi is not None
        if amb_of(r):
            continue
        o["keys"] += 1
        if mi is None or mi == truth_of(r):
            continue
        if r.cell in ("E", "F") and mi == (5 * int(r.minute_given)) % 60:
            o["conv"] += 1
        if mi in ((H % 12) * 5, H):
            o["rb"] += 1
            s = src_of(r)
            o["swaps"] += int(h is not None and s <= 12 and h % 12 == s % 12)
    return o


P("\n=== DESCRIPTIVE (not pre-registered; added after the data): cells A, B, C', D', C, D (stored FIN-1 / FIN-2) and E, F on one table, the F1 RB definition ===")
P("A-D: the 42-key exclusion of F1 (N = H mod 12, or H = the given minute (N mod 12) x 5). E/F: (i) the pre-registered M = H exclusion (36 keys; used for the verdict),"
  " (ii) cell A's 42 keys, (iii) M = H or (H mod 12) x 5 = M (42 keys). convert-anyway = minute slot = 5 x M (mod 60), not the truth.")
_ambA = lambda r: (r.position % 12 == r.hour % 12) or (r.hour == r.minute_given)
_variants = [("M=H (36, prereg)", lambda r: r.minute_given == r.hour),
             ("A's 42 keys", lambda r: (r.position % 12 == r.hour % 12) or (r.hour == (r.position % 12) * 5)),
             ("M=H or 5H=M (42)", lambda r: (r.minute_given == r.hour) or ((r.hour % 12) * 5 == r.minute_given))]
for m in MODELS:
    fp, lp = os.path.join(ROOT, args.final, m, "final_clock.csv"), os.path.join(ROOT, args.dir, m, "lookalike.csv")
    if not (os.path.exists(fp) and os.path.exists(lp)):
        continue
    f, L = pd.read_csv(fp), pd.read_csv(lp)
    rows = []
    for c in ["A", "B", "Cp", "Dp", "C", "D"]:
        o = _rb_table(f[f.cell == c], (lambda r: r.position) if c in ("A", "B") else (lambda r: r.minute_given), lambda r: (r.position % 12) * 5, _ambA)
        rows.append({"cell": c, "exclusion": "F1 42 keys", **o})
    for c in ["E", "F"]:
        for lab, amb in _variants:
            rows.append({"cell": c, "exclusion": lab, **_rb_table(L[L.cell == c], lambda r: r.minute_given, lambda r: int(r.minute_given), amb)})
    T = pd.DataFrame(rows)
    a = int(T.iloc[0]["rb"])
    T["parsed %"] = (100 * T.parsed / T.n).round(1)
    T["RB / RB(A) %"] = [round(100 * x / a) if a and c == "E" else "" for x, c in zip(T.rb, T.cell)]
    P(f"\n{m}:")
    P(T[["cell", "exclusion", "n", "parsed %", "keys", "rb", "swaps", "RB / RB(A) %", "conv"]].rename(columns={"keys": "scored keys", "rb": "RB", "conv": "convert-anyway"}).to_string(index=False))
P("\n=== DESCRIPTIVE, post hoc (added 2026-11-28 after the LA1 results): minute slot = 5 x the given minute number, per cell ===")
P("Scored keys as above (A-D': F1 42-key exclusion, 390; E/F: M = H excluded, 396); minute-slot accuracy over the scored keys (unparsed = wrong).")
P("A, B: 5 x N is the requested conversion (= minute right). C', D', E, F: 'converted anyway' = minute slot = 5 x the given minute, counted only on TESTABLE keys,")
P("where 5 x the given minute is a valid minute (<= 59) different from the truth: C'/D' only M = 5 and M = 10 (N = 1, 2); E/F M = 1..11.")
_conv_rows = []
for m in MODELS:
    fp, lp = os.path.join(ROOT, args.final, m, "final_clock.csv"), os.path.join(ROOT, args.dir, m, "lookalike.csv")
    if not (os.path.exists(fp) and os.path.exists(lp)):
        continue
    f, L = pd.read_csv(fp), pd.read_csv(lp)
    for c in ["A", "B", "Cp", "Dp", "E", "F"]:
        d = f[f.cell == c] if c in ("A", "B", "Cp", "Dp") else L[L.cell == c]
        amb = _ambA if c in ("A", "B", "Cp", "Dp") else (lambda r: r.minute_given == r.hour)
        n = ok = tk = cv = 0
        for r in d.itertuples():
            if amb(r):
                continue
            n += 1
            h, mi = ML.parse_hhmm(str(r.raw_output))
            truth = (r.position % 12) * 5 if c in ("A", "B", "Cp", "Dp") else int(r.minute_given)
            ok += int(mi is not None and mi == truth)
            if c in ("A", "B"):
                continue
            g = int(r.minute_given)
            if 5 * g <= 59 and 5 * g != truth:
                tk += 1
                cv += int(mi is not None and mi == 5 * g)
        _conv_rows.append({"model": m, "cell": c, "scored keys": n, "minute-slot %": round(100 * ok / n, 1) if n else None,
                           "x5 as asked (A, B)": f"{ok}/{n}" if c in ("A", "B") else "", "converted anyway / testable keys": "" if c in ("A", "B") else f"{cv}/{tk}"})
if _conv_rows:
    P(pd.DataFrame(_conv_rows).to_string(index=False))
outp = args.out or os.path.join(ROOT, args.dir, "lookalike_report.txt")
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
