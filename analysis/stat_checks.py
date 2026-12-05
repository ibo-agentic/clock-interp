"""stat_checks.py (CPU, stored data only; POST HOC, EXPLORATORY; PREREG_MECHANISM.md forty-eighth entry): (a) combined swap+leak permutation percentile for image errors,
(b) cluster-bootstrap intervals beside the key-bootstrap ones, (c) Gemma-3-4B parse-rate sensitivity. Writes results/stat_checks/ only.   usage: python analysis/stat_checks.py"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lw1 as LW  # noqa: E402
import mech_lib as ML  # noqa: E402

OUT = os.path.join(ROOT, "results", "stat_checks")
os.makedirs(OUT, exist_ok=True)
out = []


def P(s=""):
    print(s)
    out.append(s)


def functions_of(script, names, extra):
    """Take function definitions from an existing analysis script without running it (it writes result files on import)."""
    tree = ast.parse(open(os.path.join(ROOT, "analysis", script), encoding="utf-8").read())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    ns = dict(extra)
    exec(compile(mod, script, "exec"), ns)
    return ns


def csv(*p):
    return pd.read_csv(os.path.join(ROOT, "results", *p))


# ------------------------------------------------------------------ (a)
IM = functions_of("analyze_image_role_errors.py", ("circ", "classify"), {"np": np, "pd": pd})
MODELS = ["qwen2.5-vl-3b", "qwen2.5-vl-7b", "internvl3-2b", "internvl3-8b", "gemma-3-4b-it", "gemma-3-12b-it"]
P("=== (a) full swaps + one-way leaks TOGETHER against the permutation null (1000 permutations, seed 0) ===")
rows = []
for src, fname in (("behaviour", "results.csv"), ("describe", "describe.csv")):
    for m in MODELS:
        d = csv(m, fname)
        H, mi, ph, pm = d.true_hour.values, d.true_minute.values, d.pred_hour.values.astype(float), d.pred_minute.values.astype(float)
        for tol in (3, 0):
            c = IM["classify"](H, mi, ph, pm, tol)
            assert not (c["swap"] & c["leak"]).any()
            obs = int((c["swap"] | c["leak"]).sum())
            rng = np.random.default_rng(0)
            perm = []
            for _ in range(1000):
                idx = rng.permutation(len(ph))
                q = IM["classify"](H, mi, ph[idx], pm[idx], tol)
                perm.append((q["swap"] | q["leak"]).mean())
            n, p95, mean = len(d), float(np.percentile(perm, 95)), float(np.mean(perm))
            rows.append({"set": src, "model": m, "tol": f"+/-{tol}" if tol else "exact", "n": n, "swaps": int(c["swap"].sum()), "leaks": int(c["leak"].sum()), "total": obs,
                         "total_pct": round(100 * obs / n, 2), "chance_mean_pct": round(100 * mean, 2), "chance_p95_pct": round(100 * p95, 2), "above_p95": bool(obs / n > p95)})
            r = rows[-1]
            P(f"  {src:<9} {m:<15} tol {r['tol']:<5} total {obs:>3}/{n} = {r['total_pct']:5.2f}%  chance {r['chance_mean_pct']:.2f}%  p95 {r['chance_p95_pct']:.2f}%  -> {'ABOVE' if r['above_p95'] else 'NOT above'}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "image_total_percentile.csv"), index=False)
old = csv("mechanism_E0", "image_role_errors.csv")
for r in rows:      # reproduction check against the stored report
    o = old[old.source.str.startswith(r["set"]) & (old.model == r["model"]) & (old.tol == r["tol"])].iloc[0]
    assert (int(o.full_swap), int(o.one_way_leak)) == (r["swaps"], r["leaks"]), r

# ------------------------------------------------------------------ (b)
PH = functions_of("posthoc_control_adjusted.py", ("per_key", "boot_keys"), {"np": np, "pd": pd, "KEY": ["lead", "N", "H"]})


def cluster_ci(v, keys, total=False):
    cl = np.array([n * 100 + h for (_, n, h) in keys])
    _, lo, hi = ML.cluster_bootstrap_ci(np.asarray(v, float), cl, n_boot=10000, seed=0)
    f = len(v) if total else 100.0
    return lo * f, hi * f


bout = []


def add(source, model, contrast, metric, keys, v, total=False):
    est, lo, hi = PH["boot_keys"](v, total=total)
    f = 1.0 if total else 100.0
    clo, chi = cluster_ci(v, keys, total)
    ex = lambda a, b: bool(a > 1e-9 or b < -1e-9)
    bout.append({"source": source, "model": model, "contrast": contrast, "metric": metric, "n_keys": len(keys), "estimate": round(f * est, 3), "key_lo": round(f * lo, 3), "key_hi": round(f * hi, 3),
                 "cluster_lo": round(float(clo), 3), "cluster_hi": round(float(chi), 3), "key_excludes_0": ex(f * lo, f * hi), "cluster_excludes_0": ex(clo, chi)})


for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"):
    d = csv("lw1", m, "lw1_heldout.csv")
    d["ok"] = [int(LW.score(r.raw, int(r.N), int(r.H))["minute_ok"]) for r in d.itertuples()]
    w = {c: d[d.cell == c].set_index(["lead", "N", "H"]).sort_index().ok for c in ("intact", "H_all", "H_win", "rand_win")}
    keys = list(w["intact"].index)
    for a, b in (("H_win", "rand_win"), ("rand_win", "intact"), ("H_win", "H_all")):
        add("LW1", m, f"{a} - {b}", "minute", keys, w[a].loc[keys].values - w[b].loc[keys].values)
specs = [("E3d", m, ("mech_e3", m, "e3d_knockout.csv"), [("H_all", "random_all")]) for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b")]
specs += [("role isolation", m, ("mech_e3_roleiso", m, "e3d_roleiso.csv"), [("both", "random_both"), ("mirror", "random_mirror")]) for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it")]
for exp, m, path, pairs in specs:
    d = csv(*path)
    cells = {c: PH["per_key"](d[d.cell == c]) for c in set(d.cell)}
    intact = cells["intact"]
    sets = [("", list(intact.index))]
    if m == "gemma-3-4b-it":
        sets.append((" (parsed)", [k for k, lab in intact.label.items() if lab != "unparsed"]))
    for eff, ctl in pairs:
        for sname, keys in sets:
            for col, metric, total in (("min_ok", "minute", False), ("whole", "whole", False), ("swap", "swap count", True)):
                add(exp, m, f"{eff} - {ctl}{sname}", metric, keys, cells[eff].loc[keys][col].values - cells[ctl].loc[keys][col].values, total)
b = pd.DataFrame(bout)
b.to_csv(os.path.join(OUT, "cluster_vs_key.csv"), index=False)
P("\n=== (b) estimate [key bootstrap] {cluster bootstrap, numeric (N,H) labels}; 10000 resamples, seed 0 ===")
for r in b.itertuples():
    P(f"  {r.source:<15} {r.model:<14} {r.contrast:<30} {r.metric:<10} n={r.n_keys}: {r.estimate:+.1f} [{r.key_lo:+.1f}, {r.key_hi:+.1f}] {{{r.cluster_lo:+.1f}, {r.cluster_hi:+.1f}}}"
      + ("   CONCLUSION CHANGES" if r.key_excludes_0 != r.cluster_excludes_0 else ""))
P(f"  contrasts: {len(b)}; conclusions changed (excludes 0 under one method only): {int((b.key_excludes_0 != b.cluster_excludes_0).sum())}")

# ------------------------------------------------------------------ (c)
G = "gemma-3-4b-it"
grows = []


def gemma(source, cell, scored, parsed, rb):
    n_s, n_ps, k = int(sum(scored)), int(sum(s and p for s, p in zip(scored, parsed))), int(sum(rb))
    grows.append({"source": source, "cell": cell, "parsed_of_432": int(sum(parsed)), "role_errors": k, "scored_keys": n_s, "pct_unparsed_as_none": round(100 * k / n_s, 1),
                  "parsed_scored_keys": n_ps, "pct_parsed_only": round(100 * k / n_ps, 1)})
    assert len(parsed) == 432, (source, cell)


for source, path in (("final", ("final", G, "final_clock.csv")), ("LA1", ("lookalike", G, "lookalike.csv")), ("WD1", ("wd1", G, "wd1.csv"))):
    d = csv(*path)
    for cell, x in d.groupby("cell", sort=False):
        scored, parsed, rb = [], [], []
        for r in x.itertuples():
            _, mm = ML.parse_hhmm(str(r.raw_output))
            N, H, M = int(r.position), int(r.hour), int(r.minute_given)
            la = cell in ("E", "F")
            amb = (M == H) if la else ((N % 12 == H % 12) or (H == M))
            truth = M if la else (N % 12) * 5
            scored.append(not amb)
            parsed.append(mm is not None)
            rb.append(mm is not None and not amb and mm != truth and mm in ((H % 12) * 5, H))
        gemma(source, cell, scored, parsed, rb)
for source, fname in (("LW1 held-out", "lw1_heldout.csv"), ("LW1 discovery", "lw1_discovery.csv")):
    d = csv("lw1", G, fname)
    for cell, x in d.groupby("cell", sort=False):
        s = [LW.score(r.raw, int(r.N), int(r.H)) for r in x.itertuples()]
        gemma(source, cell, [q["scored"] for q in s], [q["parsed"] for q in s], [q["rb"] for q in s])
pd.DataFrame(grows).to_csv(os.path.join(OUT, "gemma_parse_sensitivity.csv"), index=False)
P("\n=== (c) Gemma-3-4B: role errors with unparsed counted as none vs among parsed scored keys only ===")
for r in grows:
    P(f"  {r['source']:<14} {r['cell']:<12} parsed {r['parsed_of_432']:>3}/432   errors {r['role_errors']:>3}: {r['pct_unparsed_as_none']:5.1f}% of {r['scored_keys']}   |   {r['pct_parsed_only']:5.1f}% of {r['parsed_scored_keys']}")

open(os.path.join(OUT, "stat_checks_report.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
