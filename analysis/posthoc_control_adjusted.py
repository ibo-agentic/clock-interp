"""posthoc_control_adjusted.py (CPU only; POST HOC, EXPLORATORY; added 2026-11-28; no verdict depends on it).
Targeted block minus its size-matched random-span control, paired on the same keys, for
  E3d            H_all - random_all            (results/mech_e3/<model>/e3d_knockout.csv)
  role isolation both - random_both, mirror - random_mirror   (results/mech_e3_roleiso/<model>/e3d_roleiso.csv)
for Qwen-3B, InternVL3-2B, Gemma-4B (Qwen-7B E3d as reference). Metrics per key: minute slot correct (minute accuracy, points),
full swap (hour slot = N mod 12 AND minute = (H mod 12) x 5, keys with N != H mod 12; count), whole time (hour AND minute right; points).
CIs: 95% percentile bootstrap over KEYS (10000 resamples, seed 0; the paired per-key difference is resampled) and, as a sensitivity,
the cluster bootstrap over (N, H) cells (mech_lib.cluster_bootstrap_ci, the clustering of the earlier control-adjusted numbers).
Key sets: all 432 keys; for Gemma-4B also the keys whose intact reply parsed (384), the primary set of GE3d run 2 and of role isolation.
Also: the spread of the InternVL3-2B E3d random-span control (one random draw of question-token positions per key, seeded by the key;
the positions were not saved, so the spread is described over keys, lead-ins and bootstrap resamples, not over draws).
usage: python analysis/posthoc_control_adjusted.py -> results/mech_e3/posthoc_control_adjusted.{txt,csv}"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

out = []
P = lambda s="": (print(s), out.append(s))
KEY = ["lead", "N", "H"]


def per_key(d):
    d = d.copy()
    ph, pm = pd.to_numeric(d.pred_hour, errors="coerce"), pd.to_numeric(d.pred_minute, errors="coerce")
    d["min_ok"] = d.minute_correct.astype(bool).astype(int)
    d["whole"] = (d.minute_correct.astype(bool) & d.hour_correct.astype(bool)).astype(int)
    d["swap"] = ((ph % 12 == d.N % 12) & (pm == (d.H % 12) * 5) & (d.N % 12 != d.H % 12)).astype(int)
    d["leak_label"] = (d.label == "leak").astype(int)
    return d.set_index(KEY)


def boot_keys(v, n_boot=10000, seed=0, total=False):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    stats = v[idx].sum(1) if total else v[idx].mean(1)
    est = v.sum() if total else v.mean()
    return est, np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def contrast(eff, ctl, keys):
    a, b = eff.loc[keys], ctl.loc[keys]
    cl = np.array([f"{n}_{h}" for (_, n, h) in keys])
    res = {}
    for col, total in (("min_ok", False), ("whole", False), ("swap", True)):
        v = a[col].values - b[col].values
        est, lo, hi = boot_keys(v, total=total)
        if total:
            m, clo, chi = ML.cluster_bootstrap_ci(v, cl, n_boot=10000, seed=0)
            k = len(v)
            res[col] = (est, lo, hi, m * k, clo * k, chi * k)
        else:
            m, clo, chi = ML.cluster_bootstrap_ci(v, cl, n_boot=10000, seed=0)
            res[col] = (100 * est, 100 * lo, 100 * hi, 100 * m, 100 * clo, 100 * chi)
    return res, int(a.swap.sum()), int(b.swap.sum())


rows = []
P("=== POST HOC / EXPLORATORY: targeted block minus random-span control, paired on the same keys (pre-registered verdicts unchanged) ===")
P("minute / whole: difference in accuracy, points; swaps: difference in the swap COUNT. [key bootstrap 95% CI] {(N,H)-cell cluster bootstrap 95% CI}")
specs = []
for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b"):
    specs.append(("E3d", m, os.path.join(ROOT, "results/mech_e3", m, "e3d_knockout.csv"), [("H_all", "random_all")]))
for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"):
    specs.append(("role isolation", m, os.path.join(ROOT, "results/mech_e3_roleiso", m, "e3d_roleiso.csv"), [("both", "random_both"), ("mirror", "random_mirror")]))
for exp, m, path, pairs in specs:
    d = pd.read_csv(path)
    cells = {c: per_key(d[d.cell == c]) for c in set(d.cell)}
    intact = cells["intact"]
    sets = [("all keys", list(intact.index))]
    if m == "gemma-3-4b-it":
        sets.append(("intact parsed", [k for k, lab in intact.label.items() if lab != "unparsed"]))
    for eff, ctl in pairs:
        for sname, keys in sets:
            r, se, sc = contrast(cells[eff], cells[ctl], keys)
            mn, wh, sw = r["min_ok"], r["whole"], r["swap"]
            P(f"  {exp:<15} {m:<14} {eff} - {ctl:<13} {sname:<13} n={len(keys)}: minute {mn[0]:+.1f} [{mn[1]:+.1f}, {mn[2]:+.1f}] {{{mn[4]:+.1f}, {mn[5]:+.1f}}}; "
              f"swaps {se} vs {sc} = {sw[0]:+.0f} [{sw[1]:+.0f}, {sw[2]:+.0f}] {{{sw[4]:+.0f}, {sw[5]:+.0f}}}; whole {wh[0]:+.1f} [{wh[1]:+.1f}, {wh[2]:+.1f}]")
            rows.append({"experiment": exp, "model": m, "contrast": f"{eff} - {ctl}", "key_set": sname, "n_keys": len(keys),
                         "minute_diff_pts": round(mn[0], 2), "minute_ci_lo": round(mn[1], 2), "minute_ci_hi": round(mn[2], 2), "minute_cluster_lo": round(mn[4], 2), "minute_cluster_hi": round(mn[5], 2),
                         "swaps_effect": se, "swaps_control": sc, "swap_count_diff": sw[0], "swap_ci_lo": sw[1], "swap_ci_hi": sw[2], "swap_cluster_lo": round(sw[4], 1), "swap_cluster_hi": round(sw[5], 1),
                         "whole_diff_pts": round(wh[0], 2), "whole_ci_lo": round(wh[1], 2), "whole_ci_hi": round(wh[2], 2)})

P("\n=== InternVL3-2B E3d random-span control: what is there and its spread ===")
d = pd.read_csv(os.path.join(ROOT, "results/mech_e3/internvl3-2b/e3d_knockout.csv"))
it, rd = per_key(d[d.cell == "intact"]), per_key(d[d.cell == "random_all"])
rd = rd.loc[it.index]
diff = rd.min_ok.values - it.min_ok.values
P("Design (mech_e3.py `rand_positions`, `d_cells`): ONE random_all cell; for each of the 432 keys, len(H span) positions drawn without replacement from the")
P("question-token span, seed = hash((lead, N, H)); i.e. 432 draws, one per key; the drawn positions are not stored in the CSV, so the control effect cannot be")
P("split by draw. Spread over keys and lead-ins:")
P(f"  minute accuracy intact {100 * it.min_ok.mean():.1f}% -> random {100 * rd.min_ok.mean():.1f}% = {100 * diff.mean():+.1f} points; keys gained {int((diff == 1).sum())}, lost {int((diff == -1).sum())}, "
  f"unchanged {int((diff == 0).sum())}; reply text changed in {int((rd.raw.astype(str).values != it.raw.astype(str).values).sum())} of 432 keys")
e, lo, hi = boot_keys(diff)
P(f"  key bootstrap of the control effect: {100 * e:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points")
for lead in sorted(it.index.get_level_values("lead").unique()):
    m_ = it.index.get_level_values("lead") == lead
    P(f"  lead-in {lead}: {100 * diff[m_].mean():+.1f} points (n={int(m_.sum())}); leaks {int(it.leak_label.values[m_].sum())} -> {int(rd.leak_label.values[m_].sum())}")
cell = pd.Series(diff, index=it.index).groupby(level=["N", "H"]).mean() * 100
P(f"  per (N, H) cell (3 keys each, 144 cells): mean {cell.mean():+.1f}, SD {cell.std():.1f}, min {cell.min():+.1f}, max {cell.max():+.1f} points; "
  f"cells with a positive / zero / negative change: {int((cell > 0).sum())} / {int((cell == 0).sum())} / {int((cell < 0).sum())}")
P(f"  leaks {int(it.leak_label.sum())} -> {int(rd.leak_label.sum())}; full swaps {int(it.swap.sum())} -> {int(rd.swap.sum())}")
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results/mech_e3/posthoc_control_adjusted.csv"), index=False)
open(os.path.join(ROOT, "results/mech_e3/posthoc_control_adjusted.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
