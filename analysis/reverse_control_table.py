"""reverse_control_table.py (CPU only): E3d cells side by side - intact, hour-token block (H_all), random-span block (random_all), REVERSE control = block the minute-number token(s)
(N_all) - for every model that has them. Per cell: leaks, minute accuracy, change vs intact (paired, cluster bootstrap over (N,H) cells, 10000 resamples, seed 0), and what the blocked answers become.
Cells present in results/mech_e3/<model>/e3d_knockout.csv: N_all exists only for the `full` E3d mode (Qwen-3B, InternVL3-2B); Qwen-7B and Gemma-4B ran the `min` mode (intact, H_all, random_all).
usage: python analysis/reverse_control_table.py -> results/mech_e3/reverse_control_table.csv, reverse_control_report.txt"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

KEY = ["lead", "N", "H"]
MODELS = ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b"]
CELLS = [("intact", "intact"), ("H_all", "hour-token block"), ("random_all", "random-span block (control)"), ("N_all", "minute-number block (REVERSE control)")]
out = []
P = lambda s="": (print(s), out.append(s))
rows = []
for m in MODELS:
    d = pd.read_csv(os.path.join(ROOT, "results/mech_e3", m, "e3d_knockout.csv"))
    d["leak"] = (d.label == "leak").astype(float)
    d["acc"] = d.minute_correct.astype(float)
    w = {c: d[d.cell == c].set_index(KEY) for c in d.cell.unique() if c in dict(CELLS)}
    idx = w["intact"].index
    cl = np.array([n * 100 + h for (_, n, h) in idx])  # numeric (N, H) labels, as in mech_e3._summarize_d
    for cell, name in CELLS:
        if cell not in w:
            rows.append({"model": m, "cell": cell, "description": name, "status": "NOT RUN (this model ran the minimal E3d cells)"})
            continue
        x = w[cell].loc[idx]
        r = {"model": m, "cell": cell, "description": name, "status": "run", "n": len(idx), "leaks": int(x.leak.sum()), "minute_acc_%": round(100 * x.acc.mean(), 1)}
        for met in ("acc", "leak"):
            if cell == "intact":
                r[f"{met}_change_vs_intact_pts"] = ""
            else:
                v = x[met].values - w["intact"].loc[idx, met].values
                mm, lo, hi = ML.cluster_bootstrap_ci(v, cl, n_boot=10000, seed=0)
                r[f"{met}_change_vs_intact_pts"] = f"{100 * mm:+.1f} [{100 * lo:+.1f},{100 * hi:+.1f}]"
        vc = x.label.value_counts()
        r["labels"] = ", ".join(f"{k} {int(vc.get(k, 0))}" for k in ("correct", "leak", "adjacent", "default_0_30", "other", "unparsed"))
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results/mech_e3/reverse_control_table.csv"), index=False)
P("=== E3d cells side by side: hour-token block vs random-span control vs REVERSE control (block the minute-number token) ===")
P(df.drop(columns=["n"], errors="ignore").to_string(index=False))
open(os.path.join(ROOT, "results/mech_e3/reverse_control_report.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
