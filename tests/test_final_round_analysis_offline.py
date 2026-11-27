"""Exercises analysis/analyze_final_round.py on FABRICATED results (the numbers mean nothing; only the code paths are tested): F1 classifies a fabricated 'interaction' model and a fabricated
'order alone' model correctly, F2 and the qualification JSON react to a fabricated RC-only error pattern, D-1 / D-2 and the reproducibility line are produced.
usage: python tests/test_final_round_analysis_offline.py"""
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

import final_round as F  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


rng = np.random.default_rng(0)
# probability of a role-binding answer (minute = H x 5) per model and clock cell
P_RB = {"qwen2.5-vl-3b": {"A": .3, "B": .02, "C": .02, "D": .02, "Cp": .03, "Dp": .02},      # interaction
        "internvl3-2b": {"A": .3, "B": .02, "C": .28, "D": .02, "Cp": .28, "Dp": .02},       # order alone
        "gemma-3-4b-it": {"A": .3, "B": .1, "C": .2, "D": .1, "Cp": .15, "Dp": .1},          # mixed
        "qwen2.5-vl-7b": {c: .0 for c in F.CLOCK_CELLS}}
with tempfile.TemporaryDirectory() as tmp:
    base = os.path.join(tmp, "final")
    for m, pr in P_RB.items():
        os.makedirs(os.path.join(base, m))
        rows = []
        for lead, n, h in F.clock_keys():
            for c in F.CLOCK_CELLS:
                mm = (h % 12) * 5 if rng.random() < pr[c] else (n % 12) * 5
                rows.append({"model": m, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": F.minute_of(n), "prompt": "p", "raw_output": f"{h:02d}:{mm:02d}"})
        pd.DataFrame(rows).to_csv(os.path.join(base, m, "final_clock.csv"), index=False)
        for task in F.TASK_T:
            rows = []
            for u, v in F.task_keys(task):
                for c in F.TASK_CELLS:
                    p_err = (0.3 if c == "RC" else 0.01) if m != "qwen2.5-vl-7b" else 0.0
                    b = F.FACTOR[task] * u if rng.random() < p_err else F.FACTOR[task] * v
                    raw = f"${u}.{b:02d}" if task == "money" else f"{u}-{b}"
                    rows.append({"model": m, "task": task, "cell": c, "u": u, "v": v, "prompt": "p", "raw_output": raw})
            pd.DataFrame(rows).to_csv(os.path.join(base, m, f"final_{task}.csv"), index=False)
    # describe: minute-first (stored, in --ref) and hour-first (in --dir) for the small models
    refd = os.path.join(tmp, "ref")
    dp = pd.read_csv("data_positions/data.csv")
    for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it"):
        for where, p_rb in ((os.path.join(refd, m, "describe.csv"), .3), (os.path.join(base, m, "describe_hourfirst.csv"), .05)):
            rows = []
            for r in dp.itertuples():
                H, mi = r.hour, r.minute
                N = round(mi / 5) % 12 or 12
                pm = (H % 12) * 5 if rng.random() < p_rb else mi
                raw = f"The long minute hand is pointing at the number {N}. The short hour hand is pointing at the number {H}. The time is {H:02d}:{pm:02d}."
                rows.append({"filename": r.filename, "true_hour": H, "true_minute": mi, "true_minute_number": N, "true_hour_number": H, "said_minute_number": N, "said_hour_number": H,
                             "pred_hour": H, "pred_minute": pm, "raw_answer": raw, "minute_desc_ok": True, "hour_desc_ok": True, "answer_ok": pm == mi})
            os.makedirs(os.path.dirname(where), exist_ok=True)
            pd.DataFrame(rows).to_csv(where, index=False)
        ref = pd.read_csv(os.path.join(refd, m, "describe.csv"))
        ref.iloc[np.unique(np.round(np.linspace(0, 479, 60)).astype(int))].to_csv(os.path.join(base, m, "describe_repro60.csv"), index=False)
    qj = os.path.join(tmp, "q.json")
    r = subprocess.run([sys.executable, "analysis/analyze_final_round.py", "--dir", base, "--ref", refd, "--og", os.path.join(tmp, "none"), "--qualify_json", qj, "--out", os.path.join(tmp, "rep.txt")],
                       capture_output=True, text=True)
    o = r.stdout
    check("analysis runs", r.returncode == 0, r.stderr[-500:])
    check("F1: the fabricated 'interaction' model", "F1 PRIMARY (C', D'): RB A" in o and "INTERACTION" in o.split("qwen2.5-vl-3b:")[1].split("internvl3-2b:")[0])
    check("F1: the fabricated 'order alone' model", "ORDER ALONE" in o.split("internvl3-2b:")[1].split("gemma-3-4b-it:")[0])
    check("F1: the fabricated 'mixed' model", "MIXED" in o.split("gemma-3-4b-it:")[1].split("qwen2.5-vl-7b:")[0])
    q = json.load(open(qj))
    check("qualification: all small models x both tasks (fabricated RC errors)", all(sorted(q[m]) == ["eggs", "money"] for m in ("qwen2.5-vl-3b", "internvl3-2b", "gemma-3-4b-it")), str(q))
    check("F2 supported for both fabricated tasks", "F2 money: SUPPORTED" in o and "F2 eggs: SUPPORTED" in o and "GENERALISES" in o)
    check("part 4: reproducibility line, D-1 and D-2 lines", "reproducibility, 60 re-run" in o and "100.0% (need >= 95%)" in o and "D-1 qwen2.5-vl-3b" in o and "D-2 qwen2.5-vl-3b" in o)
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
