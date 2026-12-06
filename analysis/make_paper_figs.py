"""make_paper_figs.py (CPU only; no model run): writes the data behind paper figures 2-5 to results/paper_figs/ from the stored result files.
  fig2_layer_windows.csv : per model, layer-window and all-layer cells of E3d (original prompts) and LW1 (discovery on original prompts; held-out cells).
  fig3_causal_table.csv  : E3d pre-registered contrasts, reverse control, role isolation R-1..R-4 numbers, post-hoc block-minus-random contrasts, LW1.
  fig4_when_table.csv    : role errors per cell (A, B, C', D', C, D, E, F, A'', B'') per model, recomputed from the raw replies.
  fig5_generality.csv    : per test, design features (a)/(b)/(c) and role errors per model, TRANSCRIBED from docs/generality_table.md (not recomputed).
Every row carries its source file, run, dtype, denominator and status (pre-registered with entry, or post hoc / descriptive).
The recomputed counts are checked against the reported numbers (assertions); the script fails if one differs.
usage: python analysis/make_paper_figs.py"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402

import lw1 as LW  # noqa: E402
import mech_lib as ML  # noqa: E402

OUT = os.path.join("results", "paper_figs")
os.makedirs(OUT, exist_ok=True)
SMALL = ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"]
NL = {"qwen2.5-vl-3b": 36, "internvl3-2b": 28, "gemma-3-4b-it": 34, "qwen2.5-vl-7b": 28}
E3D_RUN = {"qwen2.5-vl-3b": ("D3-Q", "fp16"), "internvl3-2b": ("D3-IVL", "fp16"), "gemma-3-4b-it": ("GE3d run 2", "bf16"), "qwen2.5-vl-7b": ("D3-Q", "fp16")}
LW1_DT = {"qwen2.5-vl-3b": "fp16", "internvl3-2b": "bf16", "gemma-3-4b-it": "bf16"}
FIN_DT = {"qwen2.5-vl-3b": "fp16", "internvl3-2b": "bf16", "gemma-3-4b-it": "bf16", "qwen2.5-vl-7b": "fp16"}


def f1_stats(d, raw="raw", n="N", h="H"):
    """F1 definition via lw1.score: RB over scored keys, swaps, minute and whole-time accuracy over all keys (unparsed = wrong)."""
    s = pd.DataFrame([LW.score(r[raw], int(r[n]), int(r[h])) for _, r in d.iterrows()])
    return dict(n_keys=len(d), scored_keys=int(s.scored.sum()), parsed_pct=round(100 * s.parsed.mean(), 1), RB=int(s.rb.sum()), full_swaps=int(s.swap.sum()),
                minute_pct=round(100 * s.minute_ok.mean(), 1), whole_pct=round(100 * (s.minute_ok & s.hour_ok).mean(), 1))


# ---------------- figure 2: layer windows ----------------
rows = []
for m in SMALL:
    e = pd.read_csv(f"results/mech_e3/{m}/e3d_knockout.csv")
    run, dt = E3D_RUN[m]
    for c, g in e.groupby("cell", sort=False):
        kind = "window" if c.startswith("H_win") else ("cumulative to end" if c.startswith("H_cum") else c)
        st = f1_stats(g)
        rows.append({"model": m, "n_layers": NL[m], "prompt_set": "original (E3d)", "cell": c, "kind": kind, "start": int(g.start.iloc[0]), "end": int(g.end.iloc[0]),
                     **st, "leak_label": int((g.label == "leak").sum()), "source": f"results/mech_e3/{m}/e3d_knockout.csv", "run": run, "dtype": dt,
                     "status": "E3d window/cumulative sweep: exploratory (the pre-registered E3d rule is all-layer only)" if kind in ("window", "cumulative to end")
                     else "E3d cell (pre-registered rule uses intact / H_all / random_all)"})
    if m == "gemma-3-4b-it":
        dd = pd.read_csv("results/lw1/gemma-3-4b-it/lw1_discovery.csv")
        for (a, b), g in dd.groupby(["start", "end"]):
            rows.append({"model": m, "n_layers": NL[m], "prompt_set": "original (LW1 discovery)", "cell": f"H_win{a}-{b}", "kind": "window", "start": a, "end": b,
                         **f1_stats(g), "leak_label": None, "source": "results/lw1/gemma-3-4b-it/lw1_discovery.csv", "run": "LW1", "dtype": "bf16",
                         "status": "pre-registered discovery sweep (39th entry item 4)"})
    h = pd.read_csv(f"results/lw1/{m}/lw1_heldout.csv")
    for c, g in h.groupby("cell", sort=False):
        rows.append({"model": m, "n_layers": NL[m], "prompt_set": "held-out (LW1)", "cell": c, "kind": c, "start": int(g.start.iloc[0]), "end": int(g.end.iloc[0]),
                     **f1_stats(g), "leak_label": None, "source": f"results/lw1/{m}/lw1_heldout.csv", "run": "LW1", "dtype": LW1_DT[m],
                     "status": "pre-registered (39th entry); verdict 41st entry"})
F2 = pd.DataFrame(rows)
chk = {(r.model, r.prompt_set, r.cell): r.RB for r in F2.itertuples()}
assert chk[("qwen2.5-vl-3b", "held-out (LW1)", "intact")] == 49 and chk[("internvl3-2b", "held-out (LW1)", "H_win")] == 43 and chk[("gemma-3-4b-it", "held-out (LW1)", "rand_win")] == 171
assert chk[("gemma-3-4b-it", "original (LW1 discovery)", "H_win20-24")] == 34
lk = {(r.model, r.cell): r.leak_label for r in F2.itertuples() if r.prompt_set == "original (E3d)"}
assert lk[("qwen2.5-vl-3b", "H_win24-28")] == 16 and lk[("internvl3-2b", "H_win20-24")] == 37 and lk[("internvl3-2b", "H_win16-20")] == 87
F2.to_csv(os.path.join(OUT, "fig2_layer_windows.csv"), index=False)

# ---------------- figure 4: when table ----------------
CELLS = [("A", "final", "A"), ("B", "final", "B"), ("C'", "final", "Cp"), ("D'", "final", "Dp"), ("C", "final", "C"), ("D", "final", "D"),
         ("E", "lookalike", "E"), ("F", "lookalike", "F"), ("A''", "wd1", "App"), ("B''", "wd1", "Bpp")]
DESC = {"A": "minute first, 'the number N', conversion", "B": "hour first, 'the number N', conversion", "C'": "minute first, 'minute M' (M = 5N), no conversion; parallel wording (F1 primary)",
        "D'": "hour first, 'minute M', no conversion", "C": "minute first, no conversion, minimal wording (F1 secondary)", "D": "hour first, minimal wording",
        "E": "minute first, 'minute N' (1-12 look-alike), no conversion", "F": "hour first, look-alike", "A''": "cell A with hour clause 'at hour H' (no shared phrase)",
        "B''": "cell B with hour clause 'at hour H'"}
FILE = {"final": "results/final/{m}/final_clock.csv", "lookalike": "results/lookalike/{m}/lookalike.csv", "wd1": "results/wd1/{m}/wd1.csv"}
RUN = {"final": "FIN-1 (Gemma-4B: FIN-2)", "lookalike": "LA1", "wd1": "WD1"}
STATUS = {"final": "pre-registered F1 (29th entry); verdict 31st entry", "lookalike": "pre-registered LA1 (32nd entry); verdict 36th entry",
          "wd1": "pre-registered WD1 (40th entry); verdict 42nd entry"}


def when_stats(d, la):
    o = dict(n_keys=len(d), parsed=0, scored=0, RB=0, swaps=0, minute_ok=0)
    for r in d.itertuples():
        hh, mi = ML.parse_hhmm(str(r.raw_output))
        N, H, truth = int(r.position), int(r.hour), int(r.minute_given)
        excl = (truth == H) if la else ((N % 12 == H % 12) or (H == (N % 12) * 5))
        o["parsed"] += mi is not None
        o["minute_ok"] += int(mi is not None and mi == truth)
        if excl:
            continue
        o["scored"] += 1
        if mi is not None and mi != truth and mi in ((H % 12) * 5, H):
            o["RB"] += 1
            o["swaps"] += int(hh is not None and hh % 12 == (N % 12 if not la else truth % 12))
    return o


rows = []
for m in SMALL + ["qwen2.5-vl-7b"]:
    ra = None
    for lab, src, c in CELLS:
        d = pd.read_csv(FILE[src].format(m=m))
        d = d[d.cell == c]
        o = when_stats(d, src == "lookalike")
        ra = o["RB"] if lab == "A" else ra
        rows.append({"model": m, "cell": lab, "description": DESC[lab], "n_keys": o["n_keys"], "parsed_pct": round(100 * o["parsed"] / o["n_keys"], 1),
                     "scored_keys": o["scored"], "exclusion": "M = H (36 keys; LA1 pre-registered)" if src == "lookalike" else "F1: N = H mod 12 or H = 5(N mod 12) (42 keys)",
                     "RB": o["RB"], "RB_pct_of_A": round(100 * o["RB"] / ra) if ra else None, "full_swaps": o["swaps"],
                     "minute_correct_n": o["minute_ok"], "minute_pct_all_keys": round(100 * o["minute_ok"] / o["n_keys"], 1),
                     "source": FILE[src].format(m=m), "run": RUN[src] if not (src == "final" and m == "gemma-3-4b-it") else "FIN-2", "dtype": FIN_DT[m], "status": STATUS[src] + ("; Qwen-7B descriptive reference" if m == "qwen2.5-vl-7b" else "")})
F4 = pd.DataFrame(rows)
rb = {(r.model, r.cell): r.RB for r in F4.itertuples()}
EXPECT = {"A": (42, 117, 143, 6), "B": (6, 10, 14, 0), "C'": (6, 21, 4, 0), "D'": (0, 2, 0, 0), "C": (5, 5, 9, 1), "D": (1, 1, 2, 0),
          "E": (10, 51, 23, 0), "F": (3, 7, 0, 0), "A''": (23, 85, 59, 5), "B''": (1, 6, 12, 0)}
for c, vals in EXPECT.items():
    got = tuple(rb[(m, c)] for m in SMALL + ["qwen2.5-vl-7b"])
    assert got == vals, (c, got, vals)
F4.to_csv(os.path.join(OUT, "fig4_when_table.csv"), index=False)

# ---------------- figure 3: causal table ----------------
rows = []
for m in SMALL + ["qwen2.5-vl-7b"]:
    s = pd.read_csv(f"results/mech_e3/{m}/e3d_summary.csv").set_index("cell")
    v = json.load(open(f"results/mech_e3/{m}/e3d_prereg_verdict.json"))
    run, dt = E3D_RUN[m]
    for c in ("H_all", "random_all", "N_all"):
        if c not in s.index:
            continue
        r = s.loc[c]
        rows.append({"experiment": "E3d" if c != "N_all" else "E3d reverse control (N_all)", "model": m, "contrast": f"{c} - intact", "key_set": "all keys", "n_keys": 432,
                     "metric": "minute-slot accuracy (pts)", "value": round(100 * r.acc_diff, 1), "ci_lo": round(100 * r.acc_lo, 1), "ci_hi": round(100 * r.acc_hi, 1),
                     "count_intact": int(r.leak_n_intact), "count_cell": int(r.leak_n), "count_name": "leak label (minute = 5(H mod 12))",
                     "verdict": ("M_bind_supported=" + str(v["M_bind_supported"]).lower()) if c == "H_all" else "",
                     "source": f"results/mech_e3/{m}/e3d_summary.csv; e3d_prereg_verdict.json", "run": run, "dtype": dt,
                     "status": ("pre-registered E3d (PREREG section 4); Gemma-4B exploratory, outside the Holm family" if c != "N_all" else ("not interpretable (separate run)" if m == "gemma-3-4b-it" else "pre-registered control (PREREG section 4), no numeric threshold, not part of the E3d verdict rule"))
                     + ("; Qwen-7B specificity control" if m == "qwen2.5-vl-7b" else "")})
for m, lines in ((m, open(f"results/mech_e3_roleiso/{m}/roleiso_report.txt", encoding="utf8").read().splitlines()) for m in SMALL):
    prim = lines[28:32]
    r1 = re.search(r"both (\d+) vs intact (\d+).*gain ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", prim[0])
    r2 = re.search(r"both - intact ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\].*both - H_all ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", prim[1])
    r3 = re.search(r"random_mirror ([+-][\d.]+), random_both ([+-][\d.]+)", prim[2])
    ok = re.search(r"PRIMARY .*all four hold: (\w+)", chr(10).join(lines)).group(1)
    den = 384 if m == "gemma-3-4b-it" else 432
    base = {"experiment": "role isolation", "model": m, "key_set": "intact parsed" if den == 384 else "all keys (all parsed)", "n_keys": den,
            "source": f"results/mech_e3_roleiso/{m}/roleiso_report.txt", "run": "GE3dN", "dtype": "bf16" if m != "qwen2.5-vl-3b" else "fp16",
            "status": "pre-registered, exploratory (19th entry); verdict 21st entry", "verdict": "supported" if ok == "True" else "not supported"}
    rows.append({**base, "contrast": "both vs intact: swaps", "metric": "full swaps", "count_intact": int(r1.group(2)), "count_cell": int(r1.group(1)), "count_name": "full swaps"})
    rows.append({**base, "contrast": "mirror - intact (R-1)", "metric": "hour-slot accuracy (pts)", "value": float(r1.group(3)), "ci_lo": float(r1.group(4)), "ci_hi": float(r1.group(5))})
    rows.append({**base, "contrast": "both - intact (R-2)", "metric": "whole-time accuracy (pts)", "value": float(r2.group(1)), "ci_lo": float(r2.group(2)), "ci_hi": float(r2.group(3))})
    rows.append({**base, "contrast": "both - H_all (R-2)", "metric": "whole-time accuracy (pts)", "value": float(r2.group(4)), "ci_lo": float(r2.group(5)), "ci_hi": float(r2.group(6))})
    rows.append({**base, "contrast": "random_mirror / random_both - intact (R-3)", "metric": "whole-time accuracy (pts)", "value": f"{r3.group(1)} / {r3.group(2)}"})
p = pd.read_csv("results/mech_e3/posthoc_control_adjusted.csv")
for r in p.itertuples():
    rows.append({"experiment": f"{r.experiment} (post hoc)", "model": r.model, "contrast": r.contrast, "key_set": r.key_set, "n_keys": r.n_keys, "metric": "minute-slot accuracy (pts)",
                 "value": r.minute_diff_pts, "ci_lo": r.minute_ci_lo, "ci_hi": r.minute_ci_hi, "ci_method": "key bootstrap 10000, seed 0 (cluster CI in the source file)",
                 "count_intact": r.swaps_control, "count_cell": r.swaps_effect, "count_name": "full swaps: control (random) vs block",
                 "whole_diff_pts": r.whole_diff_pts, "whole_ci_lo": r.whole_ci_lo, "whole_ci_hi": r.whole_ci_hi,
                 "source": "results/mech_e3/posthoc_control_adjusted.csv", "run": "E3d / GE3dN runs", "dtype": "as the source run",
                 "status": "POST HOC, exploratory (38th entry); no verdict"})
lw = open("results/lw1/lw1_report.txt", encoding="utf8").read()
for m in SMALL:
    blk = lw.split(f"\n{m}:")[1].split("\n\n")[0]
    a = re.search(r"\(a\) RB_intact - RB_win = (\d+) vs 0.5 x \(RB_intact - RB_all\) = ([\d.]+)", blk)
    b = re.search(r"\(b\) minute accuracy H_win - rand_win = ([+-][\d.]+) points \[([+-][\d.]+), ([+-][\d.]+)\]", blk)
    c = re.search(r"\(c\) minute accuracy rand_win - intact = ([+-][\d.]+)", blk)
    sup = "SUPPORTED" in blk.split("=>")[-1] and "NOT supported" not in blk
    base = {"experiment": "LW1 (held-out prompts)", "model": m, "key_set": "all keys", "n_keys": 432, "source": "results/lw1/lw1_report.txt", "run": "LW1", "dtype": LW1_DT[m],
            "status": "pre-registered, exploratory (39th entry); verdict 41st entry", "verdict": "supported" if sup else "not supported"}
    rows.append({**base, "key_set": "scored keys", "n_keys": 390, "contrast": "(a) RB_intact - RB_win vs 0.5 x (RB_intact - RB_all)", "metric": "RB count", "value": int(a.group(1)), "ci_lo": None, "ci_hi": None, "count_name": f"bar {a.group(2)}"})
    rows.append({**base, "contrast": "(b) H_win - rand_win", "metric": "minute-slot accuracy (pts)", "value": float(b.group(1)), "ci_lo": float(b.group(2)), "ci_hi": float(b.group(3)), "ci_method": "key bootstrap 10000, seed 0"})
    rows.append({**base, "contrast": "(c) rand_win - intact", "metric": "minute-slot accuracy (pts)", "value": float(c.group(1))})
F3 = pd.DataFrame(rows)
F3.to_csv(os.path.join(OUT, "fig3_causal_table.csv"), index=False)

# ---------------- figure 5: generality (transcribed) ----------------
G = "docs/generality_table.md"
T = [  # test, a, b, c, keys, model, role errors (definition), correct %, verdict, table
    ("clock cell A (minute first)", "yes", "yes", "yes", 432, {"qwen2.5-vl-3b": 42, "internvl3-2b": 117, "gemma-3-4b-it": 143, "qwen2.5-vl-7b": 6}, "RB (F1)", "reference", "fig4 / results/final"),
    ("clock order flip (OG run, flipped order)", "no", "yes", "yes", 432, {"qwen2.5-vl-3b": 6, "internvl3-2b": 8, "gemma-3-4b-it": 12, "qwen2.5-vl-7b": 0}, "RB (OG definition: minute = 5(H mod 12), not correct)", "recency reading (3 small models)", f"{G} 3a"),
    ("date, day first", "yes", "no", "no", 336, {"qwen2.5-vl-3b": 0, "internvl3-2b": 9, "gemma-3-4b-it": 0, "qwen2.5-vl-7b": 1}, "swaps (+ leaks 0)", "P-1 not evaluable (floor); OG date prediction not supported", f"{G} 3b"),
    ("date, month first", "no", "no", "no", 336, {"qwen2.5-vl-3b": 0, "internvl3-2b": 2, "gemma-3-4b-it": 0, "qwen2.5-vl-7b": 0}, "swaps + leaks (IVL-2B 1 + 1)", "as above", f"{G} 3b"),
    ("coordinates, y first", "yes", "no", "no", 324, {"qwen2.5-vl-3b": 0, "internvl3-2b": 0, "gemma-3-4b-it": 0, "qwen2.5-vl-7b": 0}, "swaps + leaks", "P-1 not evaluable (floor)", f"{G} 3b"),
    ("scoreboard, away first", "yes", "partial", "no", 324, {"qwen2.5-vl-3b": 0, "internvl3-2b": 1, "gemma-3-4b-it": 0, "qwen2.5-vl-7b": 0}, "swaps + leaks", "P-1 not evaluable (floor)", f"{G} 3b"),
    ("money RC (reorder + conversion)", "yes", "no", "yes", 288, {"internvl3-2b": 27}, "RB (F2 definition)", "F2 money not supported (RN 48 > RC 27); other models not run (smoke gate)", f"{G} 3d"),
    ("money RN (reorder, no conversion)", "yes", "no", "no", 288, {"internvl3-2b": 48}, "RB (F2 definition)", "F2 comparison cell", f"{G} 3d"),
    ("eggs RC (reorder + conversion)", "yes", "no", "yes", 288, {"gemma-3-4b-it": 2, "qwen2.5-vl-7b": 0}, "RB (F2 definition)", "F2 eggs not supported (RC < 20); other models not run (smoke gate)", f"{G} 3d"),
    ("hour-first describe (images, FIN-3)", "no", "yes", "yes", 480, {"qwen2.5-vl-3b": 65, "internvl3-2b": 64, "gemma-3-4b-it": 34}, "RB of final answers (minute-first: 42 / 72 / 30)", "D-1 not supported", "FINDINGS section 23"),
]
rows = []
for test, a, b, c, k, vals, dfn, verdict, src in T:
    for m, v in vals.items():
        rows.append({"test": test, "a_target_first": a, "b_shared_role_free_phrase": b, "c_conversion": c, "keys": k, "model": m, "role_errors": v, "definition": dfn,
                     "verdict": verdict, "source": src, "transcribed": True})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig5_generality.csv"), index=False)
# ---------------- window-size sweep figure (POST HOC, EXPLORATORY) ----------------
# Share of held-out role errors removed vs window size k, from results/window_sweep/<m>/sweep_heldout.csv (the merged sweep; PREREG 45th-47th and 50th entries).
# Solid = real block in the chosen window, dashed = random-words control. Exploratory: windows were chosen on the discovery prompts, one model per family.
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
NAMES = {"qwen2.5-vl-3b": "Qwen2.5-VL-3B", "internvl3-2b": "InternVL3-2B", "gemma-3-4b-it": "Gemma-3-4B"}
BASE_RB = {"qwen2.5-vl-3b": 49, "internvl3-2b": 110, "gemma-3-4b-it": 170}
rows = []
for m in SMALL:
    h = pd.read_csv(os.path.join("results", "window_sweep", m, "sweep_heldout.csv"))
    base = int(h[h.cell == "intact"].role_errors.iloc[0])
    assert base == BASE_RB[m], (m, base)
    for r in h[h.cell != "intact"].itertuples():
        rows.append({"model": m, "k": int(r.k), "cell": "block" if r.cell == "H_win" else "random words", "start": int(r.chosen_start), "layers": f"[{r.chosen_start},{r.chosen_start + r.k})",
                     "role_errors": int(r.role_errors), "no_block_role_errors": base, "share_removed_pct": round(100 * (base - r.role_errors) / base, 1), "minute_acc_pct": round(100 * r.minute_acc, 1),
                     "damage": int(r.correct_to_wrong), "repaired": int(r.wrong_to_correct), "scored_keys": 390,
                     "source": f"results/window_sweep/{m}/sweep_heldout.csv", "status": "POST HOC, exploratory (45th-47th, 50th entries)"})
W = pd.DataFrame(rows)
W.to_csv(os.path.join(OUT, "fig_window_sweep.csv"), index=False)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for m, col in zip(SMALL, ("#1f77b4", "#d95f02", "#1b9e77")):
    for cell, ls, mk in (("block", "-", "o"), ("random words", "--", "s")):
        d = W[(W.model == m) & (W.cell == cell)].sort_values("k")
        ax.plot(d.k, d.share_removed_pct, ls, marker=mk, color=col, label=NAMES[m] if cell == "block" else None, alpha=1.0 if cell == "block" else 0.7)
ax.set_xticks([1, 2, 4, 6, 8])
ax.set_xlabel("window size k (layers)")
ax.set_ylabel("held-out role errors removed (%)")
ax.set_title("Window-size sweep (post hoc, exploratory)" + chr(10) + "solid: block; dashed: random-words control", fontsize=9)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_window_sweep.png"), dpi=150)
plt.close(fig)
print("wrote", ", ".join(sorted(os.listdir(OUT))), "to", OUT, "(recomputed counts match the reported numbers)")
