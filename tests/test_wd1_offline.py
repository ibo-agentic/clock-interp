"""Offline test of WD1 (fortieth entry): wd1.py (prompt assertions, keys, smoke gate with saved replies on a tiny random Gemma3, run loop) and
analysis/analyze_WD1.py on FABRICATED A''/B'' replies (verdict paths; the numbers mean nothing). RB(A) is recomputed from the real stored
results/final cell A and must equal the F1 numbers (42 / 117 / 143). CPU only.   usage: python tests/test_wd1_offline.py"""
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
import test_gemma_e3d_offline as T  # noqa: E402
import wd1 as WD  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompt assertions for every key (minute clause = cell A; only 'the number H' -> 'hour H')", WD.check_prompts())
check("432 keys", len(WD.keys()) == 432)
k = next(x for x in WD.keys() if x[0] == 0 and x[1] == 7 and x[2] == 3)
check("A'' wording", WD.wd_prompt("App", *k) == "The long minute hand is pointing at the number 7, and the short hour hand is pointing at hour 3. " + FR.Q_TAIL)
check("B'' wording", WD.wd_prompt("Bpp", *k) == "The short hour hand is pointing at hour 3, and the long minute hand is pointing at the number 7. " + FR.Q_TAIL)
k2 = next(x for x in WD.keys() if x[1] == 4 and x[2] == 4)
check("N = H key: only the hour clause changes", WD.wd_prompt("App", *k2).count("the number 4") == 1 and "pointing at hour 4" in WD.wd_prompt("App", *k2))

with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ad = T.make_ctx(model, proc, os.path.join(tmp, "x")).adapter
    ad.load = lambda model_id=None: None
    refused = False
    try:
        WD.generate_all(ad, "tiny", os.path.join(tmp, "g1"), 4, smoke=True)
    except SystemExit as e:
        refused = "SMOKE GATE FAILED" in str(e)
    sm = pd.read_csv(os.path.join(tmp, "g1", ad.short_name, "wd1_smoke_smoke.csv"))
    check("smoke gate refuses a toy model; its replies are saved (5 keys x 2 cells)", refused and len(sm) == 10 and set(sm.cell) == {"App", "Bpp"} and "raw_output" in sm.columns)
    real = FR._gen
    FR._gen = lambda adapter, prompt, max_new: "03:35"
    try:
        WD.generate_all(ad, "tiny", os.path.join(tmp, "g2"), 4, smoke=True)
    finally:
        FR._gen = real
    r = pd.read_csv(os.path.join(tmp, "g2", ad.short_name, "wd1_smoke.csv"))
    check("run loop writes 5 keys x 2 cells after a passing gate", len(r) == 10 and set(r.cell) == {"App", "Bpp"})

    rng = np.random.default_rng(0)
    p_rb = {"qwen2.5-vl-3b": .02, "internvl3-2b": .3, "gemma-3-4b-it": .05, "qwen2.5-vl-7b": 0.0}
    base = os.path.join(tmp, "wd")
    for m, p in p_rb.items():
        rows = []
        for lead, n, h in WD.keys():
            for c in WD.WD_CELLS:
                mm = (h % 12) * 5 if (c == "App" and rng.random() < p) else (n % 12) * 5
                rows.append({"model": m, "cell": c, "lead_in_id": lead, "position": n, "hour": h, "minute_given": FR.minute_of(n), "prompt": "p", "raw_output": f"{h:02d}:{mm:02d}"})
        os.makedirs(os.path.join(base, m))
        pd.DataFrame(rows).to_csv(os.path.join(base, m, "wd1.csv"), index=False)
    res = subprocess.run([sys.executable, "analysis/analyze_WD1.py", "--dir", base, "--out", os.path.join(tmp, "rep.txt")], capture_output=True, text=True)
    o = res.stdout
    check("analysis runs", res.returncode == 0, res.stderr[-400:])
    check("RB(A) from the stored cell A = F1 (42 / 117 / 143)", "RB(A) 42;" in o and "RB(A) 117;" in o and "RB(A) 143;" in o)
    check("fabricated: 2 small models <= 30%, 1 >= 50% -> SHARED-WORDING ACCOUNT", "VERDICT: SHARED-WORDING ACCOUNT" in o and "not-wording side" in o.split("internvl3-2b:")[1].split("gemma-3-4b-it:")[0])
    d = pd.read_csv(os.path.join(base, "internvl3-2b", "wd1.csv"))
    d = d[d.cell == "App"]
    mi = d.raw_output.str.split(":").str[1].astype(int)
    exp = int(((mi == (d.hour % 12) * 5) & (mi != (d.position % 12) * 5) & (d.position % 12 != d.hour % 12) & (d.hour != (d.position % 12) * 5)).sum())
    line = [l for l in o.split("internvl3-2b:")[1].splitlines() if l.strip().startswith("A''")][0].split()
    check("RB(A'') = independent count with the 42-key exclusion", int(line[4]) == exp, f"(report {line[4]}, expected {exp})")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
