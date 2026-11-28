"""analyze_LW1.py (CPU only): LW1, layer-window localisation on held-out prompts (PREREG_MECHANISM.md thirty-ninth entry; exploratory). Evaluates, as written:
  validity: gates G15 + smoke (lw1_gate.json), parse >= 80% (HH:MM) in every held-out cell, RB_intact >= 20, RB_intact - RB_all >= 10 (else NOT EVALUABLE);
  Gemma-4B discovery: the window with the fewest RB over the scored keys, ties -> earliest; checked against the window the run used;
  predictions per model: (a) RB_intact - RB_win >= 0.5 x (RB_intact - RB_all); (b) minute accuracy H_win - rand_win, paired on the 432 keys, 95% percentile
  key bootstrap (10000, seed 0), lower bound > 0; (c) |minute accuracy rand_win - intact| <= 2.0 points; supported = (a) and (b) and (c);
  summary: "the window localisation replicates on held-out prompts" if >= 2 of 3 models are supported.
  RB (F1): minute slot (H mod 12) x 5 or H, not the truth (N mod 12) x 5; keys N = H (mod 12) or H = (N mod 12) x 5 excluded. Minute accuracy over all keys, unparsed = wrong.
usage: python analysis/analyze_LW1.py [--dir results/lw1] [--out <report>]"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lw1 as LW  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/lw1")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it")
ap.add_argument("--out", default=None)
args = ap.parse_args()
out = []
P = lambda s="": (print(s), out.append(s))
CELLS = ["intact", "H_all", "H_win", "rand_win"]


def label(d):
    s = [LW.score(r.raw, int(r.N), int(r.H)) for r in d.itertuples()]
    for k in ("parsed", "scored", "rb", "minute_ok", "swap", "hour_ok"):
        d[k] = [x[k] for x in s]
    d["whole"] = d.minute_ok & d.hour_ok
    return d


def boot_lower_upper(v, n_boot=10000, seed=0):
    v = np.asarray(v, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


P("=== LW1: layer-window localisation on held-out prompts (thirty-ninth entry) ===")
supported, evaluated = 0, 0
for m in args.models.split(","):
    base = os.path.join(ROOT, args.dir, m)
    hp, gp = os.path.join(base, "lw1_heldout.csv"), os.path.join(base, "lw1_gate.json")
    P(f"\n{m}:")
    if not os.path.exists(gp):
        P("  lw1_gate.json NOT FOUND -> not run")
        continue
    gate = json.load(open(gp))
    g_ok = bool(gate["G15"]["pass"]) and bool(gate["smoke"]["pass"])
    P(f"  G15 {'PASS' if gate['G15']['pass'] else 'FAIL'} ({ {k: v for k, v in gate['G15'].items() if k != 'pass'} }); smoke {gate['smoke']['parsed']} -> {'PASS' if gate['smoke']['pass'] else 'FAIL'}")
    if not g_ok or not os.path.exists(hp):
        P("  => NOT EVALUABLE (gate failed or no held-out results)")
        continue
    cfgp = os.path.join(base, "lw1_run_config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    d = label(pd.read_csv(hp))
    win_used = tuple(int(x) for x in d[d.cell == "H_win"][["start", "end"]].iloc[0])
    dp = os.path.join(base, "lw1_discovery.csv")
    if os.path.exists(dp):
        dd = pd.read_csv(dp)
        rule_win, counts = LW.choose_window(dd.to_dict("records"))
        P("  discovery (ORIGINAL prompts), RB per window: " + ", ".join(f"[{a},{b}) {c}" for (a, b), c in sorted(counts.items())))
        P(f"  rule (fewest RB, ties -> earliest): [{rule_win[0]},{rule_win[1]}); window used in the run: [{win_used[0]},{win_used[1]}) -> {'consistent' if tuple(rule_win) == win_used else 'MISMATCH'}")
        if tuple(rule_win) != win_used:
            P("  => NOT EVALUABLE (discovery rule and run disagree)")
            continue
    else:
        P(f"  window (fixed in the entry): [{win_used[0]},{win_used[1]})")
    rows, w = [], {}
    for c in CELLS:
        x = d[d.cell == c].set_index(["lead", "N", "H"]).sort_index()
        w[c] = x
        rows.append({"cell": c, "n": len(x), "parsed %": round(100 * x.parsed.mean(), 1), "scored keys": int(x.scored.sum()), "RB": int(x.rb.sum()), "full swaps": int(x.swap.sum()),
                     "minute %": round(100 * x.minute_ok.mean(), 1), "whole-time %": round(100 * x.whole.mean(), 1)})
    P(pd.DataFrame(rows).to_string(index=False))
    R = {r["cell"]: r for r in rows}
    low = [c for c in CELLS if R[c]["parsed %"] < 80]
    ri, ra, rw, rr = (R[c]["RB"] for c in CELLS)
    reasons = []
    if low:
        reasons.append(f"parse < 80% in {low}")
    if ri < 20:
        reasons.append(f"RB_intact {ri} < 20")
    if ri - ra < 10:
        reasons.append(f"RB_intact - RB_all = {ri - ra} < 10")
    if reasons:
        P("  => NOT EVALUABLE: " + "; ".join(reasons))
        continue
    evaluated += 1
    a_ok = (ri - rw) >= 0.5 * (ri - ra)
    idx = w["intact"].index
    v = w["H_win"].loc[idx].minute_ok.values.astype(float) - w["rand_win"].loc[idx].minute_ok.values.astype(float)
    mb, lo, hi = boot_lower_upper(v)
    b_ok = lo > 0
    c_diff = 100 * (w["rand_win"].minute_ok.mean() - w["intact"].minute_ok.mean())
    c_ok = abs(c_diff) <= 2.0
    P(f"  (a) RB_intact - RB_win = {ri - rw} vs 0.5 x (RB_intact - RB_all) = {0.5 * (ri - ra):.1f} -> {'holds' if a_ok else 'NOT'}")
    P(f"  (b) minute accuracy H_win - rand_win = {100 * mb:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] (lower bound > 0) -> {'holds' if b_ok else 'NOT'}")
    P(f"  (c) minute accuracy rand_win - intact = {c_diff:+.1f} points (|.| <= 2.0) -> {'holds' if c_ok else 'NOT'}")
    ok = a_ok and b_ok and c_ok
    supported += int(ok)
    P(f"  => {m}: {'SUPPORTED' if ok else 'NOT supported'}")
    P(f"  descriptive: H_win - H_all minute accuracy {100 * (w['H_win'].minute_ok.mean() - w['H_all'].minute_ok.mean()):+.1f} points; dtype env {cfg.get('env')}")
P(f"\nSUMMARY: {supported} of 3 models supported ({evaluated} evaluable) -> "
  + ("the window localisation REPLICATES on held-out prompts" if supported >= 2 else "the window localisation does NOT replicate on held-out prompts (as defined: >= 2 of 3 supported)"))
outp = args.out or os.path.join(ROOT, args.dir, "lw1_report.txt")
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
