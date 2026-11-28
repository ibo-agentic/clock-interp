"""Offline test of the look-alike test (thirty-second entry): lookalike.py (prompts, keys, smoke gate with saved replies, run loop; tiny random Gemma3, CPU) and analysis/analyze_lookalike.py on
FABRICATED replies (the numbers mean nothing; only the code paths are tested). RB(A) is recomputed from the real stored results/final cell A and must equal the F1 numbers (42 / 117 / 143).
usage: python tests/test_lookalike_offline.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import final_round as FR  # noqa: E402
import lookalike as LA  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompt assertions for every key (E / F = C' / D' with only the minute value changed)", LA.check_prompts())
check("432 keys", len(LA.keys()) == 432)
k = next(x for x in LA.keys() if x[1] == 7 and x[2] == 3)
check("E wording (owner's sentence)", LA.la_prompt("E", *k).endswith("The long minute hand is pointing at minute 7, and the short hour hand is pointing at the number 3. What time does the clock show? Answer only in HH:MM format."))
check("F wording", LA.la_prompt("F", *k).endswith("The short hour hand is pointing at the number 3, and the long minute hand is pointing at minute 7. What time does the clock show? Answer only in HH:MM format."))
check("parser reads H:0M", FR.parse_clock_ok("03:07") == (3, 7) and FR.parse_clock_ok("3:07") == (3, 7))

with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ad = T.make_ctx(model, proc, os.path.join(tmp, "x")).adapter
    ad.load = lambda model_id=None: None
    refused = False
    try:
        LA.generate_all(ad, "tiny", os.path.join(tmp, "g1"), 4, smoke=True)
    except SystemExit as e:
        refused = "SMOKE GATE FAILED" in str(e)
    sm = pd.read_csv(os.path.join(tmp, "g1", ad.short_name, "lookalike_smoke_smoke.csv"))
    check("smoke gate refuses a toy model; its replies are saved (5 keys x 2 cells)", refused and len(sm) == 10 and set(sm.cell) == {"E", "F"} and "raw_output" in sm.columns)
    real = FR._gen
    FR._gen = lambda adapter, prompt, max_new: "03:07"
    try:
        LA.generate_all(ad, "tiny", os.path.join(tmp, "g2"), 4, smoke=True)
    finally:
        FR._gen = real
    r = pd.read_csv(os.path.join(tmp, "g2", ad.short_name, "lookalike_smoke.csv"))
    check("run loop writes 5 keys x 2 cells after a passing gate", len(r) == 10 and set(r.cell) == {"E", "F"} and (r.minute_given == r.position).all())

    # analysis on fabricated replies: RB(E) fraction per model chosen to give 2 'conversion' models and 1 'look-alike' model
    rng = np.random.default_rng(0)
    p_rb = {"qwen2.5-vl-3b": .01, "internvl3-2b": .3, "gemma-3-4b-it": .02, "qwen2.5-vl-7b": 0.0}
    base = os.path.join(tmp, "la")
    for m, p in p_rb.items():
        rows = []
        for lead, n, h in LA.keys():
            for c in LA.LA_CELLS:
                mm = (h % 12) * 5 if (c == "E" and rng.random() < p) else n
                rows.append({"model": m, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": n, "prompt": "p", "raw_output": f"{h:02d}:{mm:02d}"})
        os.makedirs(os.path.join(base, m))
        pd.DataFrame(rows).to_csv(os.path.join(base, m, "lookalike.csv"), index=False)
    res = subprocess.run([sys.executable, "analysis/analyze_lookalike.py", "--dir", base, "--out", os.path.join(tmp, "rep.txt")], capture_output=True, text=True)
    o = res.stdout
    check("analysis runs", res.returncode == 0, res.stderr[-400:])
    check("RB(A) recomputed from the stored cell A equals F1 (42 / 117 / 143)",
          "RB(A) (stored cell A, F1 definition): 42" in o.split("internvl3-2b:")[0] and "definition): 117" in o and "definition): 143" in o)
    check("fabricated: 2 conversion + 1 look-alike -> CONVERSION ACCOUNT", "VERDICT: CONVERSION ACCOUNT" in o and "look-alike (>= 50%)" in o.split("internvl3-2b:")[1])
    d = pd.read_csv(os.path.join(base, "internvl3-2b", "lookalike.csv"))
    d = d[d.cell == "E"]
    mi = d.raw_output.str.split(":").str[1].astype(int)
    exp = int(((mi == (d.hour % 12) * 5) & (mi != d.minute_given) & (d.minute_given != d.hour)).sum())
    n_on_amb = int(((mi == (d.hour % 12) * 5) & (d.minute_given == d.hour)).sum())
    row = [l for l in o.split("internvl3-2b:")[1].splitlines() if l.strip().startswith("E ")][0].split()
    check("RB(E) = independent count with the M = H keys excluded", int(row[3]) == exp, f"(report {row[3]}, expected {exp}; fabricated errors on M = H keys: {n_on_amb})")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
