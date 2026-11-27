"""analyze_image_role_errors.py (CPU only): part 5 of the twenty-ninth deviations entry (descriptive, no prediction). How many errors in the EXISTING image results are geometric full swaps or one-way
leaks, per model, with chance baselines.
Sources: behaviour on data/ (results/<model>/results.csv, 500 clocks, arbitrary minutes) and the final answers of the describe prompt on data_positions/ (results/<model>/describe.csv, 480 clocks).
Definitions (as pre-registered): H = true hour, m = true minute, N = number nearest the minute hand = round(m / 5) mod 12 (12 for 0); hour-hand position in numbers hp = (H mod 12) + m / 60;
the hour hand read as a minute hand gives 5 x hp minutes.
  correct      final hour = H (mod 12) and final minute = m
  full swap    final hour = N (mod 12) and final minute within +/-tol minutes (circular) of 5 x hp
  one-way leak final hour = H (mod 12) and final minute within +/-tol of 5 x hp (and not correct)
  other / unparsed
tol = 3 (primary) and the stricter exact version (final minute = round(5 x hp)).  Added in the analysis (not in the entry, disclosed): images where a swap or leak cannot be told apart from the truth
(N = H mod 12 for swaps; |m - 5 x hp| <= tol for leaks) are counted as 'ambiguous' and excluded from that class, and a number-based variant (final minute = 5 x (H mod 12), final hour = N; the definition of
analysis/error_split.py) is shown beside the geometric one. Chance baseline: the final answers are shuffled across images (1000 permutations, seed 0); mean and 95th percentile of the class rates.
usage: python analysis/analyze_image_role_errors.py -> results/mechanism_E0/image_role_errors_report.txt, image_role_errors.csv"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = ["qwen2.5-vl-3b", "qwen2.5-vl-7b", "internvl3-2b", "internvl3-8b", "gemma-3-4b-it", "gemma-3-12b-it"]
out = []
P = lambda s="": (print(s), out.append(s))


def circ(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 60
    return np.minimum(d, 60 - d)


def classify(H, m, ph, pm, tol):
    """vectorised; returns dict of boolean arrays (correct, swap, leak, swap_amb, leak_amb, parsed)."""
    H, m = np.asarray(H) % 12, np.asarray(m)
    parsed = ~(pd.isna(ph) | pd.isna(pm))
    ph_ = np.where(parsed, np.nan_to_num(np.asarray(ph, float)), -99).astype(int) % 12
    pm_ = np.where(parsed, np.nan_to_num(np.asarray(pm, float)), -99)
    N = np.round(m / 5).astype(int) % 12
    hp5 = 5 * (H + m / 60)
    target = np.round(hp5) if tol == 0 else hp5
    near = (circ(pm_, target) <= (0 if tol == 0 else tol)) & parsed
    correct = parsed & (ph_ == H) & (pm_ == m)
    swap_amb = (N == H)
    leak_amb = circ(m, target) <= (0 if tol == 0 else tol)
    swap = parsed & ~correct & (ph_ == N) & near & ~swap_amb
    leak = parsed & ~correct & (ph_ == H) & near & ~leak_amb
    return {"correct": correct, "swap": swap, "leak": leak, "parsed": parsed, "swap_amb": swap_amb, "leak_amb": leak_amb}


def number_based(H, m, ph, pm):
    H, m = np.asarray(H) % 12, np.asarray(m)
    parsed = ~(pd.isna(ph) | pd.isna(pm))
    ph_ = np.where(parsed, np.nan_to_num(np.asarray(ph, float)), -99).astype(int) % 12
    pm_ = np.where(parsed, np.nan_to_num(np.asarray(pm, float)), -99)
    N = np.round(m / 5).astype(int) % 12
    correct = parsed & (ph_ == H) & (pm_ == m)
    leakv = (pm_ == 5 * H) & parsed & ~correct & (5 * H != m)
    return {"swap": leakv & (ph_ == N) & (N != H), "leak": leakv & (ph_ == H)}


def chance(H, m, ph, pm, tol, n_perm=1000, seed=0):
    rng = np.random.default_rng(seed)
    ph, pm = np.asarray(ph, float), np.asarray(pm, float)
    s, l = [], []
    for _ in range(n_perm):
        idx = rng.permutation(len(ph))
        c = classify(H, m, ph[idx], pm[idx], tol)
        s.append(c["swap"].mean())
        l.append(c["leak"].mean())
    return np.mean(s), np.percentile(s, 95), np.mean(l), np.percentile(l, 95)


rows = []
for src, fname, hcol, mcol in (("behaviour data/ (500)", "results.csv", "true_hour", "true_minute"), ("describe final answer data_positions/ (480)", "describe.csv", "true_hour", "true_minute")):
    P(f"=== {src} ===")
    for model in MODELS:
        p = os.path.join(ROOT, "results", model, fname)
        if not os.path.exists(p):
            P(f"  {model}: {fname} NOT FOUND")
            continue
        d = pd.read_csv(p)
        H, m, ph, pm = d[hcol].values, d[mcol].values, d.pred_hour.values, d.pred_minute.values
        nb = number_based(H, m, ph, pm)
        for tol in (3, 0):
            c = classify(H, m, ph, pm, tol)
            n = len(d)
            cs, cs95, cl, cl95 = chance(H, m, ph, pm, tol)
            r = {"source": src, "model": model, "tol": f"+/-{tol}" if tol else "exact", "n": n, "parsed": int(c["parsed"].sum()), "correct": int(c["correct"].sum()),
                 "full_swap": int(c["swap"].sum()), "one_way_leak": int(c["leak"].sum()),
                 "other_errors": int((c["parsed"] & ~c["correct"] & ~c["swap"] & ~c["leak"]).sum()), "unparsed": int((~c["parsed"]).sum()),
                 "swap_ambiguous_images": int(c["swap_amb"].sum()), "leak_ambiguous_images": int(c["leak_amb"].sum()),
                 "chance_swap_mean_%": round(100 * cs, 2), "chance_swap_p95_%": round(100 * cs95, 2), "chance_leak_mean_%": round(100 * cl, 2), "chance_leak_p95_%": round(100 * cl95, 2),
                 "number_based_swap": int(nb["swap"].sum()), "number_based_leak": int(nb["leak"].sum())}
            rows.append(r)
            P(f"  {model:<15} tol {r['tol']:<6} correct {r['correct']:>3}/{n}  swaps {r['full_swap']:>3} ({100 * r['full_swap'] / n:.1f}%; chance {r['chance_swap_mean_%']:.1f}%, p95 {r['chance_swap_p95_%']:.1f}%)"
              f"  leaks {r['one_way_leak']:>3} ({100 * r['one_way_leak'] / n:.1f}%; chance {r['chance_leak_mean_%']:.1f}%, p95 {r['chance_leak_p95_%']:.1f}%)  other {r['other_errors']:>3}  unparsed {r['unparsed']:>2}"
              + (f"  | number-based: swaps {r['number_based_swap']}, leaks {r['number_based_leak']}" if tol == 3 else ""))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results/mechanism_E0/image_role_errors.csv"), index=False)
open(os.path.join(ROOT, "results/mechanism_E0/image_role_errors_report.txt"), "w", encoding="utf8").write("\n".join(out) + "\n")
