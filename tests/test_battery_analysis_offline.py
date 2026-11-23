"""Exercises analysis/analyze_battery.py on FABRICATED battery results (random answers with model-specific swap rates; the numbers mean nothing, only the code paths are tested): the report is produced, the
qualification JSON lists the small models x tasks with >= 20 swaps + leaks, a task without role errors is reported as 'not evaluable (floor)', P-1..P-5 and the validity lines appear, and a failed validity check is reported.
usage: python tests/test_battery_analysis_offline.py"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import battery as B  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


FMT = {"date": lambda a, b: f"{a:02d}/{b:02d}", "coords": lambda a, b: f"({a}, {b})", "score": lambda a, b: f"{a}-{b}"}
rng = np.random.default_rng(1)
# swap probability per model and task (coords: nobody swaps -> the floor rule must trigger for that task)
SWAP = {"qwen2.5-vl-3b": {"date": .3, "coords": 0.0, "score": .25}, "internvl3-2b": {"date": .25, "coords": 0.0, "score": .3}, "gemma-3-4b-it": {"date": .4, "coords": 0.0, "score": .35},
        "qwen2.5-vl-7b": {"date": .01, "coords": 0.0, "score": .01}, "internvl3-8b": {"date": .1, "coords": 0.0, "score": .08}, "gemma-3-12b-it": {"date": .12, "coords": 0.0, "score": .1}}


def answer(task, u, v, p_swap):
    if rng.random() < p_swap:
        return FMT[task](v, u)
    return FMT[task](u, v)


with tempfile.TemporaryDirectory() as tmp:
    base, og = os.path.join(tmp, "battery"), os.path.join(tmp, "og")
    for m, sw in SWAP.items():
        d = os.path.join(base, m)
        os.makedirs(d, exist_ok=True)
        rows, irows, prows = [], [], []
        for t in B.TASKS:
            for u, v in B.keys(t):
                for o in B.ORDERS:
                    rows.append({"model": m, "task": t, "condition": "text", "order": o, "u": u, "v": v, "prompt": "p", "image": "", "raw_output": answer(t, u, v, sw[t])})
            for u, v in B.half_keys(t):
                for c in ("matching", "blank"):
                    for o in B.ORDERS:
                        irows.append({"model": m, "task": t, "condition": c, "order": o, "u": u, "v": v, "prompt": "p", "image": "x", "raw_output": answer(t, u, v, sw[t] * (0.2 if c == "matching" else 1.0))})
            for u, v in B.probe_keys(t):
                prows.append({"model": m, "task": t, "condition": "probe", "order": "none", "u": u, "v": v, "prompt": "p", "image": "x", "raw_output": FMT[t](u, v)})
        pd.DataFrame(rows).to_csv(os.path.join(d, "battery_text.csv"), index=False)
        if m != "gemma-3-12b-it":
            pd.DataFrame(irows).to_csv(os.path.join(d, "battery_image.csv"), index=False)
            pd.DataFrame(prows).to_csv(os.path.join(d, "battery_probe.csv"), index=False)
        if m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"):
            brow = []
            for t in ("date", "score"):
                for u, v in B.half_keys(t):
                    for c in B.CELLS if hasattr(B, "CELLS") else ["intact", "block2", "mirror", "both", "random_mirror", "random_both"]:
                        ps = {"intact": sw[t], "block2": sw[t] * 0.5, "mirror": sw[t] * 0.3, "both": sw[t] * 0.05, "random_mirror": sw[t], "random_both": sw[t]}[c]
                        brow.append({"model": m, "task": t, "cell": c, "u": u, "v": v, "raw": answer(t, u, v, ps), "m_fired": c in ("mirror", "both", "random_mirror", "random_both"),
                                     "h_fired": c in ("block2", "both", "random_both"), "has_boundary": True})
                pd.DataFrame([{"task": t, "empty_block_max_diff_nats": 0.0, "mirror_changed": "6/6", "fired_every_layer": True, "pass": True}]).to_csv(os.path.join(d, f"battery_blocks_gate_{t}.csv"), index=False)
            pd.DataFrame(brow).to_csv(os.path.join(d, "battery_blocks.csv"), index=False)
    # order_generality date replies for S4: identical to the battery text replies for three models, different for one
    for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it", "qwen2.5-vl-7b"):
        t = pd.read_csv(os.path.join(base, m, "battery_text.csv"))
        t = t[t.task == "date"].copy()
        t["order"] = t.order.map({"slot1_first": "month_first", "slot2_first": "day_first"})
        t = t.rename(columns={"u": "month", "v": "day"})
        if m == "qwen2.5-vl-7b":
            t["raw_output"] = "99/99"
        os.makedirs(os.path.join(og, m), exist_ok=True)
        t[["model", "order", "month", "day", "prompt", "raw_output"]].to_csv(os.path.join(og, m, "date_task.csv"), index=False)
    qj = os.path.join(tmp, "q.json")
    r = subprocess.run([sys.executable, "analysis/analyze_battery.py", "--dir", base, "--og", og, "--out", os.path.join(tmp, "rep.txt"), "--qualify_json", qj], capture_output=True, text=True)
    out = r.stdout
    check("analysis script runs", r.returncode == 0, r.stderr[-400:])
    q = json.load(open(qj))
    check("qualification: coordinates never qualifies (floor), date and score qualify for the three small models", all(q[m] == ["date", "score"] for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it")), str(q))
    check("task coords reported as not evaluable (floor)", "task coords: not evaluable (floor" in out)
    check("P-1 date and score supported, battery verdict printed", "task date: SUPPORTED" in out and "task score: SUPPORTED" in out and "BATTERY VERDICT (P-1): " in out)
    check("S4 identical for three models, FAILED for the one made different", out.count("-> OK") >= 3 and "S4 qwen2.5-vl-7b" in out and "FAILED" in out.split("S4 qwen2.5-vl-7b")[1].splitlines()[0])
    check("P-2, P-3, probe and P-4, P-5 sections present", all(s in out for s in ("P-2: ", "P-3 (order)", "PERCEPTION PROBE", "P-5 (causal blocks", "CAUSAL GENERALITY (P-5)")))
    check("blocks: the fabricated 'both' cell reduces swaps and R-1/R-2 hold for a qualifying cell", "R-1 swaps both" in out and "-> holds" in out)
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
