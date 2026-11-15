"""analyze_role_isolation.py (CPU only): the role-isolation (E3d-mirror) experiment, pre-registered in the nineteenth deviations entry (exploratory).
Cells: intact, H_all (minute-slot hour-token block), mirror (hour-slot rows blind to the minute-number tokens), both (mirror + H_all), random_mirror, random_both.
Metrics: hour-slot accuracy (hour slot = H, mod 12), minute-slot accuracy, WHOLE-TIME accuracy (hour slot = H and minute right), full swaps (hour slot = N and minute = Hx5), one-way leaks (hour slot = H and minute = Hx5);
paired differences vs intact with cluster-bootstrap 95% CIs (clusters = (N,H) cells, 10000 resamples, seed 0).  Primary subset = keys whose intact reply parsed; sensitivity = all keys.
Validity: V1 re-run intact AND H_all raw replies identical to the reference run for >= 95% of keys; V2 mirror and both differ from intact in >= 10% of keys; V3 hook accounting (mirror part fired in 100% of the generations of the
four mirror-type cells; minute-slot part fired in 100% of the generations containing ':' in H_all, both, random_both); G14 gate file passed.
Predictions: R-1 swaps(both) <= 50% of intact AND hour-slot accuracy(mirror) - intact >= +4 points with CI > 0; R-2 whole-time(both) - intact >= +4 points with CI > 0 AND whole-time(both) - whole-time(H_all) > 0 with CI > 0;
R-3 |whole-time(random_mirror) - intact| <= 2 points AND |whole-time(random_both) - intact| <= 2 points AND both random swap counts within +/-15% of intact;
R-4 among keys whose intact hour slot is H, >= 95% keep hour slot H in mirror and in both.
usage: python analysis/analyze_role_isolation.py --model gemma-3-4b-it [--new results/mech_e3_roleiso/<model>/e3d_roleiso.csv] [--ref results/mech_e3/<model>/e3d_knockout.csv] [--out <report.txt>]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--new", default=None)
ap.add_argument("--ref", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
m = args.model
new_p = args.new or f"results/mech_e3_roleiso/{m}/e3d_roleiso.csv"
ref_p = args.ref or f"results/mech_e3/{m}/e3d_knockout.csv"
out_p = args.out or os.path.join(os.path.dirname(new_p), "roleiso_report.txt")
KEY = ["lead", "N", "H"]
CELLS = ["intact", "H_all", "mirror", "both", "random_mirror", "random_both"]
out = []
P = lambda s="": (print(s), out.append(s))


def classify(r):
    if pd.isna(r.pred_hour) or pd.isna(r.pred_minute):
        return "unparsed", "unparsed"
    H, N, h, mi = int(r.H), int(r.N), int(r.pred_hour), int(r.pred_minute)
    hs = "H" if h % 12 == H % 12 else ("N" if h % 12 == N % 12 else "other")
    truth, leak = (N * 5) % 60, (H % 12) * 5
    if mi == truth:
        cat = "correct"
    elif mi == leak and hs == "H":
        cat = "a_one_way_leak"
    elif mi == leak and hs == "N":
        cat = "b_full_swap"
    elif mi == leak:
        cat = "c1_leak_minute_other_hour"
    else:
        cat = "other_minute_error"
    return cat, hs


new = pd.read_csv(os.path.join(ROOT, new_p))
ref = pd.read_csv(os.path.join(ROOT, ref_p))
w = {}
for c in CELLS:
    d = new[new.cell == c].set_index(KEY)
    if len(d):
        cl = [classify(r) for r in d.reset_index().itertuples()]
        d["cat"] = [x[0] for x in cl]
        d["hs"] = [x[1] for x in cl]
        d["hour_ok"] = (d.hs == "H").astype(float)
        d["min_ok"] = d.minute_correct.astype(float)
        d["whole"] = ((d.hs == "H") & d.minute_correct.astype(bool)).astype(float)
        d["swap"] = (d.cat == "b_full_swap").astype(float)
        d["oneway"] = (d.cat == "a_one_way_leak").astype(float)
        w[c] = d
missing = [c for c in CELLS if c not in w]
P(f"=== role isolation, {m}: file {new_p} (cells present: {[c for c in CELLS if c in w]}; missing: {missing}) ===")
if missing:
    raise SystemExit("incomplete run: " + str(missing))
idx = w["intact"].index
for c in CELLS:
    w[c] = w[c].loc[idx]
n = len(idx)

# ------------------------------------------------------------------ validity
P("\n--- validity ---")
valid = True
gp = os.path.join(ROOT, os.path.dirname(new_p), "roleiso_gate.csv")
if os.path.exists(gp):
    g = pd.read_csv(gp).iloc[0]
    P(f"G14 gate file: empty-block diff {g.empty_block_max_diff_nats:.2e}, mirror changed {g.mirror_changed}, fired every layer {g.fired_every_layer}, pass {g['pass']}")
    valid &= bool(g["pass"])
else:
    P("G14 gate file: NOT FOUND")
    valid = False
rk = {c: ref[ref.cell == c].set_index(KEY) for c in ("intact", "H_all")}
for c in ("intact", "H_all"):
    v1 = float((w[c].raw.astype(str) == rk[c].loc[idx].raw.astype(str)).mean())
    P(f"V1 {c}: re-run raw replies identical to the reference run for {100 * v1:.1f}% of {n} keys (need >= 95%) -> {'OK' if v1 >= 0.95 else 'FAILED'}")
    valid &= v1 >= 0.95
for c in ("mirror", "both"):
    v2 = float((w[c].raw.astype(str) != w["intact"].raw.astype(str)).mean())
    P(f"V2 {c}: differs from intact in {100 * v2:.1f}% of keys (need >= 10%) -> {'OK' if v2 >= 0.10 else 'FAILED'}")
    valid &= v2 >= 0.10
for c in ("mirror", "both", "random_mirror", "random_both"):
    ok = bool(w[c].m_fired.astype(bool).all())
    P(f"V3 {c}: mirror part fired in {int(w[c].m_fired.astype(bool).sum())}/{n} generations (need all) -> {'OK' if ok else 'FAILED'}")
    valid &= ok
for c in ("H_all", "both", "random_both"):
    d = w[c][w[c].has_colon.astype(bool)]
    ok = bool(d.h_fired.astype(bool).all())
    P(f"V3 {c}: minute-slot part fired in {int(d.h_fired.astype(bool).sum())}/{len(d)} generations with a ':' (need all) -> {'OK' if ok else 'FAILED'}")
    valid &= ok
P(f"VALIDITY: {'all checks OK' if valid else 'FAILED -> the affected results are not interpretable (nineteenth entry item 5)'}")

# ------------------------------------------------------------------ tables
parsed = (w["intact"].cat != "unparsed").values
cl_all = np.array([f"{a}_{b}" for (_, a, b) in idx])


def diff(c, ref_c, met, mask):
    v = (w[c][met].values - w[ref_c][met].values)[mask]
    mm, lo, hi = ML.cluster_bootstrap_ci(v, cl_all[mask], n_boot=10000, seed=0)
    return 100 * mm, 100 * lo, 100 * hi


results = {}
for tag, mask in (("PRIMARY (keys whose intact reply parsed)", parsed), ("SENSITIVITY (all keys)", np.ones(n, bool))):
    P(f"\n=== {tag}: n = {int(mask.sum())} ===")
    rows = []
    for c in CELLS:
        d = w[c][mask]
        hsv = d.hs.values
        rows.append({"cell": c, "hour-slot acc %": round(100 * d.hour_ok.mean(), 1), "minute-slot acc %": round(100 * d.min_ok.mean(), 1), "WHOLE-TIME acc %": round(100 * d.whole.mean(), 1),
                     "full swaps": int(d.swap.sum()), "one-way leaks": int(d.oneway.sum()), "hour slot = N": int((hsv == "N").sum()),
                     "d whole vs intact (pts) [CI]": "" if c == "intact" else "%+.1f [%+.1f,%+.1f]" % diff(c, "intact", "whole", mask),
                     "d hour-slot vs intact (pts) [CI]": "" if c == "intact" else "%+.1f [%+.1f,%+.1f]" % diff(c, "intact", "hour_ok", mask),
                     "d minute-slot vs intact (pts) [CI]": "" if c == "intact" else "%+.1f [%+.1f,%+.1f]" % diff(c, "intact", "min_ok", mask)})
    P(pd.DataFrame(rows).T.to_string(header=False))
    sw = {c: int(w[c][mask].swap.sum()) for c in CELLS}
    r1a = sw["both"] <= 0.5 * sw["intact"]
    h = diff("mirror", "intact", "hour_ok", mask)
    r1b = h[0] >= 4 and h[1] > 0
    wb = diff("both", "intact", "whole", mask)
    wbh = diff("both", "H_all", "whole", mask)
    r2 = wb[0] >= 4 and wb[1] > 0 and wbh[0] > 0 and wbh[1] > 0
    wrm = diff("random_mirror", "intact", "whole", mask)
    wrb = diff("random_both", "intact", "whole", mask)
    r3 = abs(wrm[0]) <= 2 and abs(wrb[0]) <= 2 and all(abs(sw[c] - sw["intact"]) <= 0.15 * sw["intact"] for c in ("random_mirror", "random_both"))
    base_h = (w["intact"].hs.values == "H") & mask
    keep = {c: float((w[c].hs.values[base_h] == "H").mean()) if base_h.sum() else float("nan") for c in ("mirror", "both")}
    r4 = all(v >= 0.95 for v in keep.values())
    P(f"  R-1 swaps: both {sw['both']} vs intact {sw['intact']} (need <= 50%): {r1a}; mirror hour-slot gain {h[0]:+.1f} [{h[1]:+.1f},{h[2]:+.1f}] (need >= +4, CI > 0): {r1b}  -> {'holds' if r1a and r1b else 'does NOT hold'}")
    P(f"  R-2 whole-time: both - intact {wb[0]:+.1f} [{wb[1]:+.1f},{wb[2]:+.1f}] (need >= +4, CI > 0); both - H_all {wbh[0]:+.1f} [{wbh[1]:+.1f},{wbh[2]:+.1f}] (need CI > 0) -> {'holds' if r2 else 'does NOT hold'}")
    P(f"  R-3 random controls: whole-time random_mirror {wrm[0]:+.1f}, random_both {wrb[0]:+.1f} (need |.| <= 2); swaps random_mirror {sw['random_mirror']}, random_both {sw['random_both']} vs intact {sw['intact']} (need within 15%) -> {'holds' if r3 else 'does NOT hold'}")
    P(f"  R-4 collateral: keys with intact hour slot H that keep it: mirror {100 * keep['mirror']:.1f}%, both {100 * keep['both']:.1f}% (need >= 95%) -> {'holds' if r4 else 'does NOT hold'}")
    results[tag] = (r1a and r1b, r2, r3, r4)
    # ---- exploratory add-ons (not part of R-1..R-4): control-adjusted contrasts and the "already right" harm check
    P("  [exploratory] control-adjusted (treatment minus its matched random control), points [CI]:")
    for t_, r_ in (("mirror", "random_mirror"), ("both", "random_both")):
        P(f"    {t_} - {r_}: whole-time %+.1f [%+.1f,%+.1f]; hour-slot %+.1f [%+.1f,%+.1f]; minute-slot %+.1f [%+.1f,%+.1f]"
          % (diff(t_, r_, "whole", mask) + diff(t_, r_, "hour_ok", mask) + diff(t_, r_, "min_ok", mask)))
    right = (w["intact"].whole.values == 1) & mask
    P(f"  [exploratory] keys whose INTACT whole-time answer was already right (n = {int(right.sum())}): still right / lost / newly right among the other keys:")
    for c in CELLS[1:]:
        still = int((w[c].whole.values[right] == 1).sum())
        newly = int(((w[c].whole.values == 1) & ~right & mask).sum())
        P(f"    {c}: still right {still}, lost {int(right.sum()) - still}, newly right {newly}")
P("\n=== SUMMARY ===")
for tag, (a, b, c, d) in results.items():
    P(f"{tag}: R-1 {a}, R-2 {b}, R-3 {c}, R-4 {d}; all four hold: {a and b and c and d}; validity {'OK' if valid else 'FAILED'}")
os.makedirs(os.path.dirname(os.path.join(ROOT, out_p)), exist_ok=True)
open(os.path.join(ROOT, out_p), "w", encoding="utf8").write("\n".join(out) + "\n")
