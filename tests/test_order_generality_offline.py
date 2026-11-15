"""Offline test (tiny random Gemma3, character-level tokenizer, CPU) of order_generality.py: prompts (V2 check), CSV shapes, the smoke gate refuses a model whose replies do not parse,
and the analysis script runs on the produced files.  It tests code, not science.   usage: python tests/test_order_generality_offline.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import pandas as pd  # noqa: E402

import order_generality as O  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("V2 prompt check (original == conversion_test.prompt_for; flipped == clauses exchanged; 432 keys)", O.check_prompts())
check("432 clock keys and 336 date keys", len(O.clock_keys()) == 432 and len(O.date_keys()) == 336)
check("date prompts", O.date_prompt("month_first", 3, 17) == "The month is 3 and the day is 17. Write the date as MM/DD." and O.date_prompt("day_first", 3, 17) == "The day is 17 and the month is 3. Write the date as MM/DD.")
with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ctx = T.make_ctx(model, proc, os.path.join(tmp, "x"))
    ad = ctx.adapter
    try:
        O.generate_all(ad, "tiny", ["clock", "date"], os.path.join(tmp, "smoke"), 4, smoke=True)
        gate_refused = False
    except SystemExit as e:
        gate_refused = "SMOKE GATE FAILED" in str(e)
    check("smoke gate refuses a toy model whose replies do not parse", gate_refused)
    out = os.path.join(tmp, "full")
    O.generate_all(ad, "tiny", ["clock", "date"], out, 4, smoke=False)
    d = os.path.join(out, ad.short_name)
    of, dt = pd.read_csv(os.path.join(d, "order_flip.csv")), pd.read_csv(os.path.join(d, "date_task.csv"))
    check("order_flip.csv has 864 rows, both orders, 432 keys each", len(of) == 864 and of.groupby("order").size().to_dict() == {"flipped": 432, "original": 432})
    check("date_task.csv has 672 rows, both orders, 336 keys each", len(dt) == 672 and dt.groupby("order").size().to_dict() == {"day_first": 336, "month_first": 336})
    check("same key in both orders has different prompts", (of[of.order == "original"].prompt.values != of[of.order == "flipped"].prompt.values).all())
    check("run config written", os.path.exists(os.path.join(d, "order_generality_run_config.json")))
    r = subprocess.run([sys.executable, "analysis/analyze_order_generality.py", "--dir", out, "--ref", os.path.join(tmp, "noref"), "--models", ad.short_name, "--out", os.path.join(tmp, "rep.txt")],
                       capture_output=True, text=True)
    check("analysis script runs on the produced files", r.returncode == 0 and "PART 2" in r.stdout, r.stderr[-300:])
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
