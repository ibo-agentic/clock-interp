"""error_split.py (CPU only): split the minute-slot errors of every model's text-only / conversion-test answers into
  (a) ONE-WAY LEAK  : minute slot = (H mod 12) x 5  AND hour slot = H            (the hour number was converted into the minute slot, the hour slot is intact)
  (b) FULL SWAP     : hour slot = N (the minute-hand number) AND minute slot = (H mod 12) x 5   (the two numbers exchanged slots: a geometric hand swap)
  (c) OTHER         : everything else that is a minute error or unparsed, reported in sub-types:
        c1 minute = H x 5 but the hour slot is neither H nor N, c2 hour slot = N but minute != H x 5, c3 all remaining minute errors, c4 unparsed
plus 'correct' (minute slot = truth). H = hour number in the prompt, N = minute-hand number in the prompt (truth minute = N x 5 mod 60). Hour slots are compared mod 12
(Qwen-7B writes 00 for 12). Keys with N = H (36 of 432) cannot show a leak or a swap (the leak minute equals the truth) and are kept in the 'correct'/'other' counts but excluded from the
confusion matrix. Reads results/<model>/conversion_test.csv (4 conditions x 432) and text_only_v2.csv (task b, all phrasings).
usage: python analysis/error_split.py -> results/mechanism_E0/error_split_report.txt, error_split.csv, error_split_matrix_text_only.csv"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

import mech_lib as ML  # noqa: E402

MODELS = ["qwen2.5-vl-3b", "qwen2.5-vl-7b", "internvl3-2b", "internvl3-8b", "gemma-3-4b-it", "gemma-3-12b-it"]
CONDS = ["text_only", "matching_clock", "blank", "mismatched_clock"]
CATS = ["correct", "a_one_way_leak", "b_full_swap", "c1_minute_Hx5_hour_other", "c2_hour_is_N_minute_not_Hx5", "c3_other_minute_error", "c4_unparsed"]
out = []
P = lambda s="": (print(s), out.append(s))


def classify(raw, H, N):
    h, m = ML.parse_hhmm(str(raw))
    truth = (int(N) * 5) % 60
    leak = (int(H) % 12) * 5
    if m is None:
        return "c4_unparsed", "unparsed", "unparsed"
    hs = "H" if h % 12 == int(H) % 12 else ("N" if h % 12 == int(N) % 12 else "other")
    ms = "truth" if m == truth else ("Hx5" if m == leak else "other")
    if m == truth:
        return "correct", hs, ms
    if ms == "Hx5" and hs == "H":
        return "a_one_way_leak", hs, ms
    if ms == "Hx5" and hs == "N":
        return "b_full_swap", hs, ms
    if ms == "Hx5":
        return "c1_minute_Hx5_hour_other", hs, ms
    if hs == "N":
        return "c2_hour_is_N_minute_not_Hx5", hs, ms
    return "c3_other_minute_error", hs, ms


def table(d, hcol="hour", ncol="position"):
    rows = [classify(r.raw_output, getattr(r, hcol), getattr(r, ncol)) for r in d.itertuples()]
    cat = pd.Series([r[0] for r in rows], index=d.index)
    return cat, pd.Series([r[1] for r in rows], index=d.index), pd.Series([r[2] for r in rows], index=d.index)


recs, mats = [], []
P("=== A. Category counts per model and condition (conversion_test, n = 432 per condition; text_only_v2 task b pooled over phrasings) ===")
P("   a = one-way leak (minute = Hx5, hour slot = H); b = full swap (hour slot = N and minute = Hx5); c1-c4 = other minute errors / unparsed; correct = minute slot right")
for m in MODELS:
    c = pd.read_csv(os.path.join(ROOT, "results", m, "conversion_test.csv"))
    c = c[c.model == m]
    rows = []
    for cond in CONDS:
        d = c[c.condition == cond]
        cat, hs, ms = table(d)
        vc = cat.value_counts()
        row = {"model": m, "source": f"conversion:{cond}", "n": len(d)}
        row.update({k: int(vc.get(k, 0)) for k in CATS})
        rows.append(row)
        if cond == "text_only":
            nn = d[d.hour.astype(int) % 12 != d.position.astype(int) % 12]
            idx = nn.index
            mat = pd.crosstab(hs[idx].rename("hour slot"), ms[idx].rename("minute slot"))
            mat = mat.reindex(index=["H", "N", "other", "unparsed"], columns=["truth", "Hx5", "other", "unparsed"], fill_value=0)
            mats.append((m, len(nn), mat))
    t = pd.read_csv(os.path.join(ROOT, "results", m, "text_only_v2.csv"))
    tb = t[t.task == "b"]
    tb = tb.assign(hour=tb.hour.astype(int))
    cat, _, _ = table(tb)
    vc = cat.value_counts()
    row = {"model": m, "source": "text_only_v2:task_b_pooled", "n": len(tb)}
    row.update({k: int(vc.get(k, 0)) for k in CATS})
    rows.append(row)
    recs.extend(rows)
df = pd.DataFrame(recs)
P(df.to_string(index=False))
df.to_csv(os.path.join(ROOT, "results/mechanism_E0/error_split.csv"), index=False)

P("\n=== B. Confusion-style table, text-only (conversion text_only; keys with N != H, n = 396 per model): rows = hour slot of the answer, columns = minute slot ===")
P("   hour slot: H = the prompt's hour number, N = the prompt's minute-hand number, other, unparsed; minute slot: truth = N x 5, Hx5 = leak minute, other.")
allm = []
for m, n, mat in mats:
    P(f"\n{m} (n = {n}):")
    P(mat.to_string())
    x = mat.copy()
    x.insert(0, "model", m)
    allm.append(x.reset_index())
pd.concat(allm).to_csv(os.path.join(ROOT, "results/mechanism_E0/error_split_matrix_text_only.csv"), index=False)

P("\n=== C. One-way leak vs full swap, text-only (conversion): errors split ===")
rows = []
for m in MODELS:
    r = df[(df.model == m) & (df.source == "conversion:text_only")].iloc[0]
    err = r.n - r.correct
    rows.append({"model": m, "minute errors (incl. unparsed)": int(err), "a one-way leaks": r.a_one_way_leak, "b full swaps": r.b_full_swap, "c other": int(err - r.a_one_way_leak - r.b_full_swap),
                 "swap share of leak-minute answers": f"{r.b_full_swap}/{r.a_one_way_leak + r.b_full_swap + r.c1_minute_Hx5_hour_other}"})
P(pd.DataFrame(rows).to_string(index=False))
for src in ("conversion:matching_clock", "conversion:blank", "conversion:mismatched_clock", "text_only_v2:task_b_pooled"):
    sw = int(df[df.source == src].b_full_swap.sum())
    lk = int(df[df.source == src].a_one_way_leak.sum())
    P(f"   {src}: total one-way leaks over the 6 models = {lk}, total full swaps = {sw}")

P("\n=== D. The same split on the IMAGE answers (describe_check final answer, data_positions/, 480 clocks; N = H clocks excluded) ===")
P("   This is where a geometric hand swap would show: the model reads the minute hand as the hour hand and vice versa, i.e. answer hour = N and answer minute = Hx5.")
rows = []
for m in MODELS:
    d = pd.read_csv(os.path.join(ROOT, "results", m, "describe.csv"))
    d = d[d.true_hour_number.astype(int) % 12 != d.true_minute_number.astype(int) % 12]
    cnt = dict.fromkeys(CATS, 0)
    for r in d.itertuples():
        H, N = int(r.true_hour_number), int(r.true_minute_number)
        if pd.isna(r.pred_hour) or pd.isna(r.pred_minute):
            cnt["c4_unparsed"] += 1
            continue
        h, mi = int(r.pred_hour), int(r.pred_minute)
        truth, leak = (N * 5) % 60, (H % 12) * 5
        hs = "H" if h % 12 == H % 12 else ("N" if h % 12 == N % 12 else "other")
        if mi == truth:
            cnt["correct"] += 1
        elif mi == leak and hs == "H":
            cnt["a_one_way_leak"] += 1
        elif mi == leak and hs == "N":
            cnt["b_full_swap"] += 1
        elif mi == leak:
            cnt["c1_minute_Hx5_hour_other"] += 1
        elif hs == "N":
            cnt["c2_hour_is_N_minute_not_Hx5"] += 1
        else:
            cnt["c3_other_minute_error"] += 1
    rows.append({"model": m, "n": len(d), **cnt})
P(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results/mechanism_E0/error_split_image_describe.csv"), index=False)
open(os.path.join(ROOT, "results/mechanism_E0/error_split_report.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
