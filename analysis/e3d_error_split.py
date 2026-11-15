"""e3d_error_split.py (CPU only): E3d outcomes split by error type for Qwen-3B, InternVL3-2B and Gemma-4B.
Per cell (intact, H_all = hour-token block, random_all = random-span block; N_all = minute-number block where it was run):
  correct (minute slot right), (a) one-way leak (minute = Hx5, hour slot = H), (b) full swap (hour slot = N AND minute = Hx5), c1 (minute = Hx5, hour slot other), other minute errors, unparsed;
  hour-slot accuracy (hour slot = H, over parsed answers) and minute-slot accuracy (over all keys, unparsed = wrong), plus how often the hour slot holds N.
Transitions: for keys with N != H, the category of the INTACT answer vs the category after the block; in particular the former full-swap keys: is the HOUR slot still wrong after blocking?
(The block starts at the first ':' and acts on minute-slot queries, so the hour slot, written before the colon, is generated from the unchanged prefix.)
usage: python analysis/e3d_error_split.py -> results/mech_e3/e3d_error_split_report.txt, e3d_error_split.csv, e3d_swap_transitions.csv"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

KEY = ["lead", "N", "H"]
MODELS = ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"]
CATS = ["correct", "a_one_way_leak", "b_full_swap", "c1_minute_Hx5_hour_other", "c3_other_minute_error", "c4_unparsed"]
out = []
P = lambda s="": (print(s), out.append(s))


def cat_of(r):
    if pd.isna(r.pred_hour) or pd.isna(r.pred_minute):
        return "c4_unparsed"
    H, N, h, m = int(r.H), int(r.N), int(r.pred_hour), int(r.pred_minute)
    truth, leak = (N * 5) % 60, (H % 12) * 5
    if m == truth:
        return "correct"
    hs = "H" if h % 12 == H % 12 else ("N" if h % 12 == N % 12 else "other")
    if m == leak:
        return "a_one_way_leak" if hs == "H" else ("b_full_swap" if hs == "N" else "c1_minute_Hx5_hour_other")
    return "c3_other_minute_error"


def hour_slot(r):
    if pd.isna(r.pred_hour):
        return "unparsed"
    H, N, h = int(r.H), int(r.N), int(r.pred_hour)
    return "H" if h % 12 == H % 12 else ("N" if h % 12 == N % 12 else "other")


rows, trans = [], []
for m in MODELS:
    d = pd.read_csv(os.path.join(ROOT, "results/mech_e3", m, "e3d_knockout.csv"))
    d = d[d.cell.isin(["intact", "H_all", "random_all", "N_all"])].copy()
    d["cat"] = [cat_of(r) for r in d.itertuples()]
    d["hs"] = [hour_slot(r) for r in d.itertuples()]
    d["mslot_ok"] = d.cat == "correct"
    for cell in ["intact", "H_all", "random_all", "N_all"]:
        x = d[d.cell == cell]
        if not len(x):
            rows.append({"model": m, "cell": cell, "status": "NOT RUN"})
            continue
        vc = x.cat.value_counts()
        parsed = x[x.hs != "unparsed"]
        r = {"model": m, "cell": cell, "n": len(x)}
        r.update({k: int(vc.get(k, 0)) for k in CATS})
        r["hour_slot_acc_%"] = round(100 * (parsed.hs == "H").mean(), 1)
        r["hour_slot_is_N"] = int((x.hs == "N").sum())
        r["minute_slot_acc_%"] = round(100 * x.mslot_ok.mean(), 1)
        rows.append(r)
    # transitions on keys with N != H
    nn = d[d.H.astype(int) % 12 != d.N.astype(int) % 12]
    base = nn[nn.cell == "intact"].set_index(KEY)
    for cell in ["H_all", "random_all", "N_all"]:
        y = nn[nn.cell == cell].set_index(KEY)
        if not len(y):
            continue
        y = y.loc[base.index]
        for src in ("b_full_swap", "a_one_way_leak"):
            ks = base.index[base.cat == src]
            z = y.loc[ks]
            vc = z.cat.value_counts()
            hs = z.hs.value_counts()
            trans.append({"model": m, "intact_category": src, "n_keys": len(ks), "cell": cell,
                          **{f"after_{k}": int(vc.get(k, 0)) for k in CATS},
                          "hour_slot_H": int(hs.get("H", 0)), "hour_slot_N": int(hs.get("N", 0)), "hour_slot_other": int(hs.get("other", 0)), "hour_slot_unparsed": int(hs.get("unparsed", 0))})
df = pd.DataFrame(rows)
tr = pd.DataFrame(trans)
df.to_csv(os.path.join(ROOT, "results/mech_e3/e3d_error_split.csv"), index=False)
tr.to_csv(os.path.join(ROOT, "results/mech_e3/e3d_swap_transitions.csv"), index=False)
P("=== A. E3d cells split by error type (432 keys per cell; a = one-way leak, b = full swap) ===")
P(df.to_string(index=False))
P("\n=== B. What the former intact full-swap / one-way-leak keys become after the block (keys with N != H); hour_slot_* = the hour slot of the blocked answer ===")
P(tr.to_string(index=False))
P("\n=== C. Whole-time accuracy (hour slot = H AND minute slot right) per cell, all 432 keys: the hour slot is written before the ':' and is not changed by any block ===")
rows = []
for m in MODELS:
    d = pd.read_csv(os.path.join(ROOT, "results/mech_e3", m, "e3d_knockout.csv"))
    for cell in ["intact", "H_all", "random_all", "N_all"]:
        x = d[d.cell == cell]
        if not len(x):
            continue
        ok = [(not pd.isna(r.pred_hour)) and int(r.pred_hour) % 12 == int(r.H) % 12 and bool(r.minute_correct) for r in x.itertuples()]
        rows.append({"model": m, "cell": cell, "n": len(x), "whole_time_correct": int(sum(ok)), "whole_time_acc_%": round(100 * sum(ok) / len(x), 1), "minute_slot_acc_%": round(100 * x.minute_correct.astype(bool).mean(), 1)})
P(pd.DataFrame(rows).to_string(index=False))
open(os.path.join(ROOT, "results/mech_e3/e3d_error_split_report.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
