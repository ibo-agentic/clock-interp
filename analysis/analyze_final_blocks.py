"""analyze_final_blocks.py (CPU only): part 3 of the final round (PREREG_MECHANISM.md twenty-ninth entry, item 6): the blocks on the reorder + conversion (RC) prompt of the money / eggs tasks, for the
qualifying small model x task cells (FIN-4). Gates and validity exactly as in the twenty-fifth entry (G14-style gate, B1-B4) and the R-1..R-4 analogues, computed with the same code path as section 8
(P-5) of analysis/analyze_battery.py; only the labels are the money / eggs labels of final_round.py (twenty-ninth entry, item 5):
  tie (excluded from swap / leak counts) = the ambiguous keys of item 5 (money u = v or u = 5v; eggs u = v or u = 12v); slot1_ok = slot 1 = u; whole = correct; swap = full swap; leak = one-way leak.
  B1 compares the parsed intact answers with the parsed cached RC replies of the same keys (results/final/<model>/final_<task>.csv).
usage: python analysis/analyze_final_blocks.py [--dir results/final] [--qualify results/final/qualify.json] [--out <report>]"""
import argparse
import json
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
ap.add_argument("--qualify", default="results/final/qualify.json")
ap.add_argument("--out", default=None)
args = ap.parse_args()
out = []
P = lambda s="": (print(s), out.append(s))
CELLS = ["intact", "block2", "mirror", "both", "random_mirror", "random_both"]


def labels(d, task):
    d = d.copy()
    d["parsed"] = [F.parse_task(task, r) for r in d.raw_output]
    d["label"] = [F.label_task(task, int(u), int(v), "RC", p) for u, v, p in zip(d.u, d.v, d.parsed)]
    fac = F.FACTOR[task]
    d["tie"] = (d.u == d.v) | (d.u == fac * d.v)
    d["parsed_ok"] = d.label != "unparsed"
    d["slot1_ok"] = [int(p is not None and p[0] == u) for p, u in zip(d.parsed, d.u)]
    d["whole"] = (d.label == "correct").astype(int)
    d["swap"] = ((d.label == "swap") & ~d.tie).astype(int)
    d["leak"] = ((d.label == "leak") & ~d.tie).astype(int)
    return d


qual = json.load(open(os.path.join(ROOT, args.qualify))) if os.path.exists(os.path.join(ROOT, args.qualify)) else {}
P("=== FINAL ROUND PART 3: blocks on the RC prompt (twenty-ninth entry item 6; rules of the twenty-fifth entry; half keys, 144) ===")
P(f"qualifying cells: {json.dumps(qual)}")
for m, tasks in qual.items():
    for t in tasks:
        p = os.path.join(ROOT, args.dir, m, "battery_blocks.csv")
        if not os.path.exists(p):
            P(f"  {m} / {t}: battery_blocks.csv NOT FOUND")
            continue
        bl = pd.read_csv(p).rename(columns={"raw": "raw_output"})
        d = labels(bl[bl.task == t], t)
        gp = os.path.join(ROOT, args.dir, m, f"battery_blocks_gate_{t}.csv")
        gate = pd.read_csv(gp) if os.path.exists(gp) else None
        w = {c: d[d.cell == c].set_index(["u", "v"]) for c in CELLS}
        idx = w["intact"].index
        for c in w:
            w[c] = w[c].loc[idx]
        notie = ~w["intact"].tie.values
        n = len(idx)
        cp = os.path.join(ROOT, args.dir, m, f"final_{t}.csv")
        ct = labels(pd.read_csv(cp).query("cell == 'RC'"), t).set_index(["u", "v"]).loc[idx] if os.path.exists(cp) else None
        if ct is not None:
            same = [(a == b) or (a is None and b is None) for a, b in zip(w["intact"].parsed, ct.parsed)]
            b1 = float(np.mean(same))
        else:
            b1 = float("nan")
        b2 = {c: float((w[c].raw_output.astype(str) != w["intact"].raw_output.astype(str)).mean()) for c in ("mirror", "both")}
        b3 = all(w[c].m_fired.all() for c in ("mirror", "both", "random_mirror", "random_both")) and all(w[c][w[c].has_boundary].h_fired.all() for c in ("block2", "both", "random_both"))
        b4 = float(w["intact"].has_boundary.mean())
        usable = int(w["intact"].parsed_ok.sum())
        gate_ok = gate is not None and bool(gate.iloc[0]["pass"])
        vok = bool(gate_ok and b1 >= 0.90 and all(v >= 0.10 for v in b2.values()) and b3 and b4 >= 0.90 and usable >= 30)
        P(f"\n  {m} / {t}: n={n} (ambiguous keys {int((~notie).sum())}); gate {'pass' if gate_ok else 'FAIL/missing'}"
          + (f" (empty-block diff {gate.iloc[0]['empty_block_max_diff_nats']}, mirror changed {gate.iloc[0]['mirror_changed']}, every layer {gate.iloc[0]['fired_every_layer']})" if gate is not None else "")
          + f"; B1 intact parsed answers vs cached RC replies {100 * b1:.1f}% (>= 90); B2 mirror {100 * b2['mirror']:.1f}% both {100 * b2['both']:.1f}% (>= 10); "
          f"B3 {b3}; B4 boundary {100 * b4:.1f}% (>= 90), usable {usable} (>= 30) -> validity {'OK' if vok else 'FAILED'}")
        cl = np.array([f"{u}_{v}" for u, v in idx])

        def diff(c, ref, col):
            v = w[c][col].values - w[ref][col].values
            mm, lo, hi = ML.cluster_bootstrap_ci(v, cl, n_boot=10000, seed=0)
            return 100 * mm, 100 * lo, 100 * hi

        sw = {c: int(w[c].swap.values[notie].sum()) for c in w}
        rows = [{"cell": c, "parsed %": round(100 * w[c].parsed_ok.mean(), 1), "whole %": round(100 * w[c].whole.mean(), 1), "slot1 %": round(100 * w[c].slot1_ok.mean(), 1),
                 "swaps": sw[c], "leaks": int(w[c].leak.values[notie].sum()), "omissions": int((w[c].label == "omission").sum()), "other": int((w[c].label.isin(["other", "rb_other"])).sum()),
                 "changed vs intact %": round(100 * float((w[c].raw_output.astype(str) != w["intact"].raw_output.astype(str)).mean()), 1)} for c in CELLS]
        P(pd.DataFrame(rows).to_string(index=False))
        r1a = sw["both"] <= 0.5 * sw["intact"]
        h = diff("mirror", "intact", "slot1_ok")
        r1 = r1a and h[0] >= 4 and h[1] > 0
        wb, wbh = diff("both", "intact", "whole"), diff("both", "block2", "whole")
        r2 = wb[0] >= 4 and wb[1] > 0 and wbh[0] > 0 and wbh[1] > 0
        wrm, wrb = diff("random_mirror", "intact", "whole"), diff("random_both", "intact", "whole")
        r3 = abs(wrm[0]) <= 2 and abs(wrb[0]) <= 2 and all(abs(sw[c] - sw["intact"]) <= 0.15 * sw["intact"] for c in ("random_mirror", "random_both"))
        base = (w["intact"].slot1_ok.values == 1)
        keep = {c: float((w[c].slot1_ok.values[base] == 1).mean()) if base.sum() else float("nan") for c in ("mirror", "both")}
        r4 = all(v >= 0.95 for v in keep.values())
        P(f"    R-1 swaps both {sw['both']} vs intact {sw['intact']} (<= 50%): {r1a}; mirror slot-1 gain {h[0]:+.1f} [{h[1]:+.1f},{h[2]:+.1f}] -> {'holds' if r1 else 'NOT'}")
        P(f"    R-2 whole-answer: both - intact {wb[0]:+.1f} [{wb[1]:+.1f},{wb[2]:+.1f}]; both - block2 {wbh[0]:+.1f} [{wbh[1]:+.1f},{wbh[2]:+.1f}] -> {'holds' if r2 else 'NOT'}")
        P(f"    R-3 random controls: whole-answer {wrm[0]:+.1f} [{wrm[1]:+.1f},{wrm[2]:+.1f}], {wrb[0]:+.1f} [{wrb[1]:+.1f},{wrb[2]:+.1f}]; swaps {sw['random_mirror']}, {sw['random_both']} vs {sw['intact']} -> {'holds' if r3 else 'NOT'}")
        P(f"    R-4 keys with correct intact slot 1 ({int(base.sum())}) that keep it: mirror {100 * keep['mirror']:.1f}%, both {100 * keep['both']:.1f}% -> {'holds' if r4 else 'NOT'}")
        P(f"    => {m} / {t}: " + ("validity FAILED: not interpretable" if not vok else ("SUPPORTED" if r1 and r2 and r3 and r4 else "NOT supported")))
outp = args.out or os.path.join(ROOT, args.dir, "final_blocks_report.txt")
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
