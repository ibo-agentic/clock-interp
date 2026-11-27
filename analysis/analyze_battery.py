"""analyze_battery.py (CPU only): the role-binding battery (PREREG_MECHANISM.md twenty-fifth entry; exploratory).
Reads results/battery/<model>/{battery_text,battery_image,battery_probe,battery_blocks}.csv (+ run configs, gate files) and evaluates, as written: validity S3 / S4 / B1-B4, the qualification rule (swaps + one-way leaks >= 20
pooled over both orders, text-only, full keys), P-1 (small models vs Qwen-7B, exact paired McNemar, Holm over 3), P-2 (size within a family), P-3 (order), P-4 (image, scored only with probe accuracy >= 50% and >= 10 half-key
swaps), P-5 (blocks, R-1..R-4 analogues, qualifying cells only), the battery verdicts and the floor rule.
usage: python analysis/analyze_battery.py [--dir results/battery] [--og results/order_generality] [--models ...] [--out <report.txt>] [--qualify_json <path>]"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import battery as B  # noqa: E402
import mech_lib as ML  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/battery")
ap.add_argument("--og", default="results/order_generality")
ap.add_argument("--models", default="qwen2.5-vl-3b,internvl3-2b,gemma-3-4b-it,qwen2.5-vl-7b,internvl3-8b,gemma-3-12b-it")
ap.add_argument("--out", default=None)
ap.add_argument("--qualify_json", default=None)
args = ap.parse_args()
MODELS = args.models.split(",")
SMALL = [m for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it") if m in MODELS]
REF = "qwen2.5-vl-7b"
FAMILIES = [("qwen2.5-vl-3b", "qwen2.5-vl-7b"), ("internvl3-2b", "internvl3-8b"), ("gemma-3-4b-it", "gemma-3-12b-it")]
IMAGE_MODELS = ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b", "internvl3-8b"]
out = []
P = lambda s="": (print(s), out.append(s))


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def read(model, name):
    p = os.path.join(ROOT, args.dir, model, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def add_labels(d):
    d = d.copy()
    parsed = [B.parse(r.task, r.raw_output) for r in d.itertuples()]
    d["s1"] = [p[0] if p else np.nan for p in parsed]
    d["s2"] = [p[1] if p else np.nan for p in parsed]
    d["label"] = [B.label(int(r.u), int(r.v), p) for r, p in zip(d.itertuples(), parsed)]
    d["tie"] = d.u == d.v
    d["parsed_ok"] = d.label != "unparsed"
    d["slot1_ok"] = [int(p is not None and p[0] == u) for p, u in zip(parsed, d.u)]
    d["slot2_ok"] = [int(p is not None and p[1] == v) for p, v in zip(parsed, d.v)]
    d["whole"] = (d.label == "correct").astype(int)
    d["swap"] = ((d.label == "swap") & ~d.tie).astype(int)
    d["leak"] = (d.label.isin(["leak_12", "leak_21"]) & ~d.tie).astype(int)
    return d


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f},{100 * hi:.1f}] ({k}/{n})" if n else "n/a"


TEXT = {m: (add_labels(read(m, "battery_text.csv")) if read(m, "battery_text.csv") is not None else None) for m in MODELS}
IMAGE = {m: (add_labels(read(m, "battery_image.csv")) if read(m, "battery_image.csv") is not None else None) for m in MODELS}
PROBE = {m: (add_labels(read(m, "battery_probe.csv")) if read(m, "battery_probe.csv") is not None else None) for m in MODELS}

# ---------------------------------------------------------------- 1. text-only table, S3, S4
P("=== 1. TEXT-ONLY: per model, task, order (full keys; swap / leak counts exclude ties u = v) ===")
rows = []
for m in MODELS:
    if TEXT[m] is None:
        P(f"{m}: battery_text.csv NOT FOUND")
        continue
    for t in B.TASKS:
        for o in B.ORDERS:
            x = TEXT[m][(TEXT[m].task == t) & (TEXT[m].order == o)]
            if not len(x):
                continue
            nt = x[~x.tie]
            rows.append({"model": m, "task": t, "order": o, "n": len(x), "parsed %": round(100 * x.parsed_ok.mean(), 1), "correct %": round(100 * x.whole.mean(), 1),
                         "slot1 %": round(100 * x.slot1_ok.mean(), 1), "slot2 %": round(100 * x.slot2_ok.mean(), 1), "swaps": rate(int(nt.swap.sum()), len(nt)),
                         "leaks 1->2 / 2->1": f"{int((nt.label == 'leak_12').sum())} / {int((nt.label == 'leak_21').sum())}", "other": int((x.label == 'other').sum()), "unparsed": int((x.label == 'unparsed').sum())})
P(pd.DataFrame(rows).to_string(index=False) if rows else "no text results")

P("\n=== 2. VALIDITY ===")
valid = {}
for m in MODELS:
    for src, DD, conds in (("text", TEXT, ["text"]), ("image", IMAGE, ["matching", "blank"]), ("probe", PROBE, ["probe"])):
        if DD[m] is None:
            continue
        for t in B.TASKS:
            for c in conds:
                for o in (B.ORDERS if src != "probe" else ["none"]):
                    x = DD[m][(DD[m].task == t) & (DD[m].condition == c) & (DD[m].order == o)]
                    if len(x):
                        valid[(m, t, c, o)] = bool(x.parsed_ok.mean() >= 0.90)
bad = [k for k, v in valid.items() if not v]
P(f"S3 parse rate >= 90% in every model x task x condition x order cell: {len(valid) - len(bad)} of {len(valid)} cells pass; failing cells: {bad if bad else 'none'}")
for m in ["qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b"]:
    ogp = os.path.join(ROOT, args.og, m, "date_task.csv")
    if TEXT.get(m) is None or not os.path.exists(ogp):
        P(f"S4 {m}: not evaluable (battery text or order_generality date file missing)")
        continue
    og = pd.read_csv(ogp)
    og["order"] = og.order.map({"month_first": "slot1_first", "day_first": "slot2_first"})
    mine = TEXT[m][TEXT[m].task == "date"].set_index(["order", "u", "v"])
    og = og.rename(columns={"month": "u", "day": "v"}).set_index(["order", "u", "v"]).loc[mine.index]
    same = float((mine.raw_output.astype(str) == og.raw_output.astype(str)).mean())
    P(f"S4 {m}: date text-only replies identical to the order_generality replies for {100 * same:.1f}% of {len(mine)} key-orders (need >= 95%) -> {'OK' if same >= 0.95 else 'FAILED'}")

# ---------------------------------------------------------------- 3. qualification
P("\n=== 3. QUALIFICATION (swaps + one-way leaks >= 20, text-only, both orders pooled, full keys) ===")
qual, rows = {}, []
for m in MODELS:
    if TEXT[m] is None:
        continue
    for t in B.TASKS:
        x = TEXT[m][(TEXT[m].task == t) & ~TEXT[m].tie]
        s, l = int(x.swap.sum()), int(x.leak.sum())
        q = (s + l) >= 20
        rows.append({"model": m, "task": t, "swaps": s, "leaks": l, "swaps+leaks": s + l, "qualifies": q, "of n": len(x), "upper CI of the role-error rate %": round(100 * wilson(s + l, len(x))[1], 1)})
        qual.setdefault(m, {})[t] = q
P(pd.DataFrame(rows).to_string(index=False) if rows else "none")
qj = {m: [t for t in B.TASKS if qual.get(m, {}).get(t)] for m in SMALL}
P("blocks to run (small models x qualifying tasks): " + json.dumps(qj))
if args.qualify_json:
    json.dump(qj, open(args.qualify_json, "w"), indent=1)

# ---------------------------------------------------------------- 4. P-1
P("\n=== 4. P-1 (generality of role errors): each small model's pooled swap rate > Qwen-7B's; exact paired McNemar on key-order pairs, Holm over 3, adjusted p < 0.05 ===")
status = {}
for t in B.TASKS:
    if TEXT.get(REF) is None:
        P(f"{t}: Qwen-7B text missing, not evaluable")
        continue
    r7 = TEXT[REF][(TEXT[REF].task == t) & ~TEXT[REF].tie].set_index(["order", "u", "v"])
    ps, info = [], []
    for m in SMALL:
        if TEXT.get(m) is None:
            continue
        x = TEXT[m][(TEXT[m].task == t) & ~TEXT[m].tie].set_index(["order", "u", "v"]).loc[r7.index]
        b = int(((x.swap == 1) & (r7.swap == 0)).sum())
        c = int(((x.swap == 0) & (r7.swap == 1)).sum())
        ps.append(mcnemar(b, c))
        info.append((m, int(x.swap.sum()), int(r7.swap.sum()), len(x), b, c))
    adj = holm(np.array(ps)) if ps else []
    hold = 0
    for (m, ks, kr, n, b, c), pa in zip(info, adj):
        h = ks > kr and pa < 0.05
        hold += int(h)
        P(f"  {t} / {m}: swaps {rate(ks, n)} vs Qwen-7B {rate(kr, n)}; small-only {b}, 7B-only {c}; Holm p = {pa:.2g} -> {'higher' if h else 'not higher / n.s.'}")
    evaluable = any(qual.get(m, {}).get(t) for m in SMALL)
    status[t] = "not evaluable (floor: no small model has >= 20 role errors)" if not evaluable else ("SUPPORTED" if hold == 3 else ("PARTIAL" if hold >= 1 else "NOT supported"))
    P(f"  => task {t}: {status[t]} ({hold} of {len(info)} small models)")
n_sup = sum(s == "SUPPORTED" for s in status.values())
n_eval = sum(not s.startswith("not evaluable") for s in status.values())
n_part = sum(s in ("SUPPORTED", "PARTIAL") for s in status.values())
if n_eval < 2:
    verdict = "role errors were found only in clock-like tasks (fewer than 2 evaluable new tasks); nothing more is claimed"
else:
    verdict = "generality SUPPORTED (>= 2 tasks supported)" if n_sup >= 2 else ("PARTIAL (>= 2 tasks partial or better)" if n_part >= 2 else "NOT supported")
P(f"BATTERY VERDICT (P-1): {verdict}")

# ---------------------------------------------------------------- 5. P-2
P("\n=== 5. P-2 (size within a family): the larger model's pooled swap rate is lower, in family x task cells where the small model has >= 20 swaps ===")
cells = []
for small, big in FAMILIES:
    for t in B.TASKS:
        if TEXT.get(small) is None or TEXT.get(big) is None:
            continue
        xs = TEXT[small][(TEXT[small].task == t) & ~TEXT[small].tie].set_index(["order", "u", "v"])
        xb = TEXT[big][(TEXT[big].task == t) & ~TEXT[big].tie].set_index(["order", "u", "v"]).loc[xs.index]
        if int(xs.swap.sum()) < 20:
            P(f"  {small} -> {big} / {t}: small model has {int(xs.swap.sum())} < 20 swaps: not scored")
            continue
        b = int(((xs.swap == 1) & (xb.swap == 0)).sum())
        c = int(((xs.swap == 0) & (xb.swap == 1)).sum())
        p = mcnemar(b, c)
        lower = int(xb.swap.sum()) < int(xs.swap.sum())
        cells.append((small, big, t, lower, p))
        P(f"  {small} {int(xs.swap.sum())} -> {big} {int(xb.swap.sum())} swaps ({t}): {'lower' if lower else 'NOT lower'}, exact McNemar p = {p:.2g}{' (clear)' if lower and p < 0.05 else ''}")
P(f"P-2: {sum(c[3] for c in cells)} of {len(cells)} scored family x task cells have a lower swap rate for the larger model; {sum(c[3] and c[4] < 0.05 for c in cells)} clearly (p < 0.05)")

# ---------------------------------------------------------------- 6. P-3
P("\n=== 6. P-3 (order): swap rate slot2_first minus slot1_first >= +5 points, and the slot1_first swap rate above Qwen-7B's (small models) ===")
for t in B.TASKS:
    for m in SMALL + [REF]:
        if TEXT.get(m) is None:
            continue
        x = TEXT[m][(TEXT[m].task == t) & ~TEXT[m].tie]
        r = {o: x[x.order == o].swap.mean() * 100 for o in B.ORDERS}
        if m == REF:
            P(f"  {t} / {m} (reference): swap rate slot1_first {r['slot1_first']:.1f}%, slot2_first {r['slot2_first']:.1f}%")
            continue
        ref1 = TEXT[REF][(TEXT[REF].task == t) & ~TEXT[REF].tie & (TEXT[REF].order == "slot1_first")].swap.mean() * 100 if TEXT.get(REF) is not None else float("nan")
        a = r["slot2_first"] - r["slot1_first"] >= 5
        b = r["slot1_first"] > ref1
        P(f"  {t} / {m}: slot1_first {r['slot1_first']:.1f}%, slot2_first {r['slot2_first']:.1f}% (diff {r['slot2_first'] - r['slot1_first']:+.1f}; positional-copy component {'yes' if a else 'no'}); slot1_first vs Qwen-7B {ref1:.1f}% (role-binding component {'yes' if b else 'no'})")

# ---------------------------------------------------------------- 7. probe + P-4
P("\n=== 7. PERCEPTION PROBE (both numbers right, 60 keys) and P-4 (image) ===")
probe_acc = {}
for m in IMAGE_MODELS:
    if PROBE.get(m) is None:
        continue
    for t in B.TASKS:
        x = PROBE[m][PROBE[m].task == t]
        probe_acc[(m, t)] = float(x.whole.mean()) if len(x) else float("nan")
        P(f"  probe {m} / {t}: {rate(int(x.whole.sum()), len(x))}; slot1 {100 * x.slot1_ok.mean():.0f}%, slot2 {100 * x.slot2_ok.mean():.0f}%")
for t in B.TASKS:
    held, scored = 0, 0
    for m in [mm for mm in SMALL if mm in IMAGE_MODELS]:
        if IMAGE.get(m) is None or TEXT.get(m) is None:
            continue
        hk = set(B.half_keys(t))
        tx = TEXT[m][(TEXT[m].task == t) & ~TEXT[m].tie]
        tx = tx[[(u, v) in hk for u, v in zip(tx.u, tx.v)]]
        s_text = int(tx.swap.sum())
        mt = IMAGE[m][(IMAGE[m].task == t) & (IMAGE[m].condition == "matching") & ~IMAGE[m].tie]
        bl = IMAGE[m][(IMAGE[m].task == t) & (IMAGE[m].condition == "blank") & ~IMAGE[m].tie]
        s_m, s_b = int(mt.swap.sum()), int(bl.swap.sum())
        pa = probe_acc.get((m, t), float("nan"))
        if not (pa >= 0.5) or s_text < 10:
            P(f"  {t} / {m}: not scored (probe {100 * pa:.0f}% , half-key text swaps {s_text}; need probe >= 50% and swaps >= 10); matching {s_m}, blank {s_b}")
            continue
        scored += 1
        a, b = s_m <= 0.5 * s_text, abs(s_b - s_text) <= 0.3 * s_text
        held += int(a and b)
        P(f"  {t} / {m}: text swaps {s_text} -> matching {s_m} ({'<= 50%' if a else '> 50%'}), blank {s_b} ({'within' if b else 'outside'} +/-30%)")
    P(f"  => P-4 task {t}: " + ("not evaluable (< 2 scored small models)" if scored < 2 else ("SUPPORTED" if held >= 2 else "NOT supported")) + f" ({held} of {scored} scored small models hold)")

P("\n=== 7b. IMAGE CONDITIONS, descriptive (half keys, both orders; swap / leak counts exclude ties): correct % / swaps / leaks / unparsed ===")
rows = []
for m in IMAGE_MODELS:
    for t in B.TASKS:
        r = {"model": m, "task": t}
        for nm, DD, cond in (("text(half keys)", TEXT, "text"), ("matching", IMAGE, "matching"), ("blank", IMAGE, "blank")):
            if DD.get(m) is None:
                continue
            x = DD[m][(DD[m].task == t) & (DD[m].condition == cond)]
            if cond == "text":
                hk = set(B.half_keys(t))
                x = x[[(u, v) in hk for u, v in zip(x.u, x.v)]]
            nt = x[~x.tie]
            r[nm] = f"{100 * x.whole.mean():.1f}% / {int(nt.swap.sum())} / {int(nt.leak.sum())} / {int((x.label == 'unparsed').sum())}" if len(x) else "n/a"
        rows.append(r)
P(pd.DataFrame(rows).to_string(index=False) if rows else "none")

# ---------------------------------------------------------------- 8. P-5 blocks
P("\n=== 8. P-5 (causal blocks, qualifying small model x task cells; canonical order, half keys) ===")
cell_ok = {}
for m in SMALL:
    bl = read(m, "battery_blocks.csv")
    if bl is None:
        P(f"  {m}: battery_blocks.csv NOT FOUND (blocks not run yet)")
        continue
    bl = bl.rename(columns={"raw": "raw_output"})
    bl["order"] = "slot1_first"
    bl["condition"] = bl.cell
    for t in sorted(bl.task.unique()):
        d = add_labels(bl[bl.task == t].assign(task=t))
        gate = read(m, f"battery_blocks_gate_{t}.csv")
        w = {c: d[d.cell == c].set_index(["u", "v"]) for c in ["intact", "block2", "mirror", "both", "random_mirror", "random_both"]}
        idx = w["intact"].index
        for c in w:
            w[c] = w[c].loc[idx]
        notie = ~w["intact"].tie.values
        n = len(idx)
        # validity
        ct = TEXT[m][(TEXT[m].task == t) & (TEXT[m].order == "slot1_first")].set_index(["u", "v"]).loc[idx] if TEXT.get(m) is not None else None
        b1 = float(((w["intact"].s1 == ct.s1) & (w["intact"].s2 == ct.s2) | (w["intact"].s1.isna() & ct.s1.isna())).mean()) if ct is not None else float("nan")
        b2 = {c: float((w[c].raw_output.astype(str) != w["intact"].raw_output.astype(str)).mean()) for c in ("mirror", "both")}
        b3 = all(w[c].m_fired.all() for c in ("mirror", "both", "random_mirror", "random_both")) and all(w[c][w[c].has_boundary].h_fired.all() for c in ("block2", "both", "random_both"))
        b4 = float(w["intact"].has_boundary.mean())
        usable = int(w["intact"].parsed_ok.sum())
        vok = bool((gate is not None and bool(gate.iloc[0]["pass"])) and b1 >= 0.90 and all(v >= 0.10 for v in b2.values()) and b3 and b4 >= 0.90 and usable >= 30)
        P(f"  {m} / {t}: n={n}; gate {'pass' if gate is not None and bool(gate.iloc[0]['pass']) else 'FAIL/missing'}; B1 intact parsed answers vs cached text {100 * b1:.1f}% (>= 90); B2 mirror {100 * b2['mirror']:.1f}% both {100 * b2['both']:.1f}% (>= 10); "
          f"B3 {b3}; B4 boundary {100 * b4:.1f}% (>= 90), usable {usable} (>= 30) -> validity {'OK' if vok else 'FAILED'}")
        cl = np.array([f"{u}_{v}" for u, v in idx])

        def diff(c, ref, col, mask=slice(None)):
            v = (w[c][col].values - w[ref][col].values)[mask]
            mm, lo, hi = ML.cluster_bootstrap_ci(v, cl[mask], n_boot=10000, seed=0)
            return 100 * mm, 100 * lo, 100 * hi

        sw = {c: int(w[c].swap.values[notie].sum()) for c in w}
        P("    " + " | ".join(f"{c}: whole {100 * w[c].whole.mean():.1f}% slot1 {100 * w[c].slot1_ok.mean():.1f}% swaps {sw[c]} leaks {int(w[c].leak.values[notie].sum())}" for c in w))
        r1a = sw["both"] <= 0.5 * sw["intact"]
        h = diff("mirror", "intact", "slot1_ok")
        r1 = r1a and h[0] >= 4 and h[1] > 0
        wb, wbh = diff("both", "intact", "whole"), diff("both", "block2", "whole")
        r2 = wb[0] >= 4 and wb[1] > 0 and wbh[0] > 0 and wbh[1] > 0
        wrm, wrb = diff("random_mirror", "intact", "whole"), diff("random_both", "intact", "whole")
        r3 = abs(wrm[0]) <= 2 and abs(wrb[0]) <= 2 and all(abs(sw[c] - sw["intact"]) <= 0.15 * sw["intact"] for c in ("random_mirror", "random_both"))
        base = (w["intact"].slot1_ok.values == 1)
        keep = {c: float((w[c].slot1_ok.values[base] == 1).mean()) if base.sum() else float("nan") for c in ("mirror", "both")}
        r4 = all(v >= 0.95 for v in keep.values())
        P(f"    R-1 swaps both {sw['both']} vs intact {sw['intact']} (<= 50%): {r1a}; mirror slot-1 gain {h[0]:+.1f} [{h[1]:+.1f},{h[2]:+.1f}] -> {'holds' if r1 else 'NOT'}")
        P(f"    R-2 whole-answer: both - intact {wb[0]:+.1f} [{wb[1]:+.1f},{wb[2]:+.1f}]; both - block2 {wbh[0]:+.1f} [{wbh[1]:+.1f},{wbh[2]:+.1f}] -> {'holds' if r2 else 'NOT'}")
        P(f"    R-3 random controls: whole-answer {wrm[0]:+.1f}, {wrb[0]:+.1f}; swaps {sw['random_mirror']}, {sw['random_both']} vs {sw['intact']} -> {'holds' if r3 else 'NOT'}")
        P(f"    R-4 keys with correct intact slot 1 that keep it: mirror {100 * keep['mirror']:.1f}%, both {100 * keep['both']:.1f}% -> {'holds' if r4 else 'NOT'}")
        qualifies = bool(qual.get(m, {}).get(t))
        cell_ok[(m, t)] = (qualifies, vok, r1 and r2 and r3 and r4)
        P(f"    => {m} / {t}: " + ("not a qualifying cell (floor)" if not qualifies else ("validity FAILED: not interpretable" if not vok else ("SUPPORTED" if r1 and r2 and r3 and r4 else "NOT supported"))))
if cell_ok:
    sup = {t: sum(1 for m in SMALL if cell_ok.get((m, t), (0, 0, 0))[0] and cell_ok.get((m, t), (0, 0, 0))[1] and cell_ok.get((m, t), (0, 0, 0))[2]) for t in B.TASKS}
    qual_n = {t: sum(1 for m in SMALL if cell_ok.get((m, t), (0, 0, 0))[0]) for t in B.TASKS}
    ok_tasks = sum(1 for t in B.TASKS if sup[t] >= 2)
    evaluable = sum(1 for t in B.TASKS if qual_n[t] >= 2)
    P(f"CAUSAL GENERALITY (P-5): supported cells per task {sup}; qualifying small models per task {qual_n}; " + ("not evaluable (fewer than 2 tasks have >= 2 qualifying small models)" if evaluable < 2
      else ("SUPPORTED (>= 2 tasks with >= 2 supported small models)" if ok_tasks >= 2 else "NOT supported")))

P("\n=== 9. CLOCK (reused; text-only, existing error split) ===")
es = os.path.join(ROOT, "results/mechanism_E0/error_split.csv")
if os.path.exists(es):
    e = pd.read_csv(es)
    e = e[e.source == "conversion:text_only"][["model", "n", "correct", "a_one_way_leak", "b_full_swap"]]
    P(e.to_string(index=False))
outp = args.out or os.path.join(ROOT, args.dir, "battery_report.txt")
open(outp, "w", encoding="utf8").write("\n".join(out) + "\n")
