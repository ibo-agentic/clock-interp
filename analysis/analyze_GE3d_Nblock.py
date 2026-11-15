"""analyze_GE3d_Nblock.py (CPU only): the Gemma-4B reverse control (minute-number block N_all), pre-registered in the eighteenth deviations entry.
Validity: V1 re-run `intact` raw replies identical to those of GE3d run 2 for >= 95% of keys; V2 `N_all` differs from `intact` for >= 50% of keys.
Prediction (primary = keys whose intact reply parsed; sensitivity = all keys): leak rate (minute = (H mod 12) x 5) up >= 10 points of trials AND minute accuracy down >= 10 points, 95% cluster-bootstrap CIs
(over (N,H) cells, 10000 resamples, seed 0) excluding 0. Also the error-type split (one-way leak / full swap / hour-slot accuracy), descriptive.
usage: python analysis/analyze_GE3d_Nblock.py [--new results/mech_e3_Nblock/gemma-3-4b-it/e3d_knockout.csv] [--ref results/mech_e3/gemma-3-4b-it/e3d_knockout.csv] [--out results/mech_e3_Nblock/gemma-3-4b-it/Nblock_report.txt]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--new", default="results/mech_e3_Nblock/gemma-3-4b-it/e3d_knockout.csv")
ap.add_argument("--ref", default="results/mech_e3/gemma-3-4b-it/e3d_knockout.csv")
ap.add_argument("--out", default="results/mech_e3_Nblock/gemma-3-4b-it/Nblock_report.txt")
args = ap.parse_args()
KEY = ["lead", "N", "H"]
out = []
P = lambda s="": (print(s), out.append(s))


def cat_of(r):
    if pd.isna(r.pred_hour) or pd.isna(r.pred_minute):
        return "unparsed"
    H, N, h, m = int(r.H), int(r.N), int(r.pred_hour), int(r.pred_minute)
    truth, leak = (N * 5) % 60, (H % 12) * 5
    if m == truth:
        return "correct"
    hs = "H" if h % 12 == H % 12 else ("N" if h % 12 == N % 12 else "other")
    if m == leak:
        return "a_one_way_leak" if hs == "H" else ("b_full_swap" if hs == "N" else "c1_minute_Hx5_hour_other")
    return "other_minute_error"


new = pd.read_csv(os.path.join(ROOT, args.new))
ref = pd.read_csv(os.path.join(ROOT, args.ref))
ni = new[new.cell == "intact"].set_index(KEY)
nn = new[new.cell == "N_all"].set_index(KEY).loc[ni.index]
ri = ref[ref.cell == "intact"].set_index(KEY).loc[ni.index]
n = len(ni)
v1 = float((ni.raw.astype(str) == ri.raw.astype(str)).mean())
v2 = float((nn.raw.astype(str) != ni.raw.astype(str)).mean())
P(f"V1 reproducibility: re-run intact raw replies identical to the reference intact replies for {100 * v1:.1f}% of {n} keys (need >= 95%) -> {'OK' if v1 >= 0.95 else 'FAILED'}")
P(f"V2 the block acts: N_all differs from intact for {100 * v2:.1f}% of keys (need >= 50%) -> {'OK' if v2 >= 0.5 else 'FAILED'}")
valid = v1 >= 0.95 and v2 >= 0.5
if not valid:
    P("=> validity condition FAILED: the N_all result is not interpretable (eighteenth entry item 3).")

for d in (ni, nn):
    d["cat"] = [cat_of(r) for r in d.reset_index().itertuples()]
    d["leak"] = (d.label == "leak").astype(float)
    d["acc"] = d.minute_correct.astype(float)
cl_all = np.array([f"{a}_{b}" for (_, a, b) in ni.index])
parsed = (ni.cat != "unparsed").values
res = {}
for tag, mask in (("PRIMARY: keys whose intact reply parsed", parsed), ("SENSITIVITY: all keys", np.ones(n, bool))):
    P(f"\n=== {tag} (n = {int(mask.sum())}) ===")
    row = {}
    for met, nm in (("leak", "leak rate (minute = Hx5)"), ("acc", "minute accuracy")):
        v = (nn[met].values - ni[met].values)[mask]
        m, lo, hi = ML.cluster_bootstrap_ci(v, cl_all[mask], n_boot=10000, seed=0)
        row[met] = (100 * m, 100 * lo, 100 * hi)
        P(f"  {nm}: intact {100 * ni[met].values[mask].mean():.1f}% -> N_all {100 * nn[met].values[mask].mean():.1f}%, change {100 * m:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    ok_leak = row["leak"][0] >= 10 and row["leak"][1] > 0
    ok_acc = row["acc"][0] <= -10 and row["acc"][2] < 0
    P(f"  leaks up >= 10 points with CI > 0: {ok_leak}; accuracy down >= 10 points with CI < 0: {ok_acc} -> reverse control {'SUPPORTED' if ok_leak and ok_acc else 'NOT supported'}" + ("" if valid else "  [validity FAILED]"))
    res[tag] = ok_leak and ok_acc

P("\n=== error-type split, all keys (432): intact vs N_all ===")
rows = []
for nm, d in (("intact", ni), ("N_all", nn)):
    vc = d.cat.value_counts()
    hs = pd.Series(["unparsed" if pd.isna(r.pred_hour) else ("H" if int(r.pred_hour) % 12 == int(r.H) % 12 else ("N" if int(r.pred_hour) % 12 == int(r.N) % 12 else "other")) for r in d.reset_index().itertuples()])
    rows.append({"cell": nm, **{k: int(vc.get(k, 0)) for k in ["correct", "a_one_way_leak", "b_full_swap", "c1_minute_Hx5_hour_other", "other_minute_error", "unparsed"]},
                 "hour_slot_acc_%": round(100 * (hs[hs != "unparsed"] == "H").mean(), 1), "hour_slot_is_N": int((hs == "N").sum())})
P(pd.DataFrame(rows).to_string(index=False))
P(f"\nSUMMARY: validity {'OK' if valid else 'FAILED'}; primary {'supported' if res['PRIMARY: keys whose intact reply parsed'] else 'not supported'}; sensitivity {'supported' if res['SENSITIVITY: all keys'] else 'not supported'}")
open(os.path.join(ROOT, args.out), "w", encoding="utf8").write("\n".join(out) + "\n")
