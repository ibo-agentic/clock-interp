"""claim_intervals.py (CPU, stored replies only; POST HOC, EXPLORATORY; PREREG_MECHANISM.md forty-ninth entry): cluster-bootstrap intervals for the claim counts.
Writes results/stat_checks/claim_intervals.{csv,txt} only.   usage: python analysis/claim_intervals.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lw1 as LW  # noqa: E402
import mech_lib as ML  # noqa: E402

N_BOOT, SEED = 10000, 0
KEY = ["lead", "N", "H"]


def read(*p):
    return pd.read_csv(os.path.join(ROOT, "results", *p), keep_default_na=False)


def scored(d, raw="raw"):
    """Per-key lw1.score of one cell, indexed by (lead, N, H)."""
    assert len(d) == 432 and not d.duplicated(KEY).any()
    rows = [{"lead": r.lead, "N": int(r.N), "H": int(r.H), **LW.score(getattr(r, raw), int(r.N), int(r.H)),
             "label": getattr(r, "label", "")} for r in d.itertuples()]
    return pd.DataFrame(rows).set_index(KEY).sort_index()


def interval(first, second, keys):
    """first / second: 0/1 per key. Returns counts, drop (points) and share removed with cluster intervals."""
    a, b = first.loc[keys].to_numpy(float), second.loc[keys].to_numpy(float)
    cl = np.array([n * 100 + h for (_, n, h) in keys])
    drop, lo, hi = ML.cluster_bootstrap_ci(a - b, cl, n_boot=N_BOOT, seed=SEED)
    u, inv = np.unique(cl, return_inverse=True)       # same resampling scheme as ML.cluster_bootstrap_ci, for the ratio
    sa, sb = np.bincount(inv, a, len(u)), np.bincount(inv, b, len(u))
    idx = np.random.default_rng(SEED).integers(0, len(u), size=(N_BOOT, len(u)))
    fa, fb = sa[idx].sum(1), sb[idx].sum(1)
    keep = fa > 0
    slo, shi = np.percentile((fa[keep] - fb[keep]) / fa[keep], [2.5, 97.5])
    return {"n_keys": len(keys), "clusters": len(u), "first": int(a.sum()), "second": int(b.sum()),
            "drop_pts": 100 * drop, "drop_lo": 100 * lo, "drop_hi": 100 * hi,
            "share_pct": 100 * (a.sum() - b.sum()) / a.sum(), "share_lo": 100 * slo, "share_hi": 100 * shi, "left_out": int((~keep).sum())}


rows = []
for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"):
    lw = read("lw1", m, "lw1_heldout.csv")
    fin = read("final", m, "final_clock.csv").rename(columns={"lead_in_id": "lead", "position": "N", "hour": "H", "raw_output": "raw"})
    e3 = read("mech_e3", m, "e3d_knockout.csv")
    pairs = {"band block (LW1 intact - H_win)": (scored(lw[lw.cell == "intact"]), scored(lw[lw.cell == "H_win"])),
             "hour first (final A - B)": (scored(fin[fin.cell == "A"]), scored(fin[fin.cell == "B"])),
             "E3d (intact - H_all)": (scored(e3[e3.cell == "intact"]), scored(e3[e3.cell == "H_all"]))}
    for contrast, (x, y) in pairs.items():
        assert x.index.equals(y.index)
        measures = [("role errors", x.rb.astype(int), y.rb.astype(int), x.scored)]
        if contrast.startswith("E3d"):
            measures.append(("leak label", (x.label == "leak").astype(int), (y.label == "leak").astype(int), pd.Series(True, index=x.index)))
        for measure, a, b, mask in measures:
            sets = [("all scored", list(x.index[mask.astype(bool)]))]
            if m == "gemma-3-4b-it":
                sets.append(("parsed unblocked", list(x.index[mask.astype(bool) & x.parsed.astype(bool)])))
            for sname, keys in sets:
                rows.append({"model": m, "contrast": contrast, "measure": measure, "keys": sname, **interval(a, b, keys)})

t = pd.DataFrame(rows)
# reproduction of already published counts
pub = {("band block (LW1 intact - H_win)", "role errors"): [(49, 16), (110, 43), (170, 29)],
       ("hour first (final A - B)", "role errors"): [(42, 6), (117, 10), (143, 14)],
       ("E3d (intact - H_all)", "leak label"): [(40, 13), (117, 28), (131, 25)]}
for (c, me), want in pub.items():
    got = t[(t.contrast == c) & (t.measure == me) & (t["keys"] == "all scored")]
    assert list(zip(got["first"], got["second"])) == want, (c, me, list(zip(got["first"], got["second"])))
out = os.path.join(ROOT, "results", "stat_checks")
t.round(3).to_csv(os.path.join(out, "claim_intervals.csv"), index=False)
txt = "\n".join(f"{r.model:<14} {r.contrast:<32} {r.measure:<11} {r['keys']:<16} n={r.n_keys} cl={r.clusters}: {r['first']:>3} -> {r['second']:>3}  "
                f"drop {r.drop_pts:.1f} [{r.drop_lo:.1f}, {r.drop_hi:.1f}] pts  share {r.share_pct:.1f}% [{r.share_lo:.1f}, {r.share_hi:.1f}]  left out {r.left_out}"
                for _, r in t.iterrows())
open(os.path.join(out, "claim_intervals.txt"), "w", encoding="utf-8", newline="\n").write(txt + "\n")
print(txt)
