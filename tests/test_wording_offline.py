"""Offline test of wording_test.py (fifty-ninth entry): prompts, rule boundaries, synthetic end-to-end run and analysis. No model, no GPU, no stored results read.
usage: python tests/test_wording_offline.py"""
import contextlib
import io
import os
import re
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402

import final_round as FR  # noqa: E402
import lw1 as LW  # noqa: E402
import paraphrase_test as P5  # noqa: E402
import wording_test as W  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompt assertions (144 keys, no lead-in, A/B unchanged, each variant one edit of its base)", W.check_prompts())
check("12 cells", W.CELLS == ["Am", "Ah", "W1m", "W1h", "W2m", "W2h", "W3m", "W3h", "P1m", "P1h", "P1Nm", "P1Nh"])
q = " What time does the clock show? Answer only in HH:MM format."
want = {"Am": "The long minute hand is pointing at the number 7, and the short hour hand is pointing at the number 3.",
        "W1m": "The minute hand is pointing at the number 7, and the hour hand is pointing at the number 3.",
        "W2m": "The long minute hand is pointing at 7, and the short hour hand is pointing at 3.",
        "W3m": "The long minute hand points to the number 7, and the short hour hand points to the number 3.",
        "P1m": "The minute hand points to 7 and the hour hand points to 3.",
        "P1Nm": "The minute hand points to the number 7 and the hour hand points to the number 3."}
for c, t in want.items():
    check(f"{c} text is the text of the entry (N=7, H=3)", W.prompt_of(c, 7, 3) == t + q)
check("A and P1 are the prompts already run (final round A/B, SO5 P1m/P1h)", all(W.prompt_of("P1" + o, n, h) == P5.prompt_of("P1" + o, n, h) for _, n, h in W.keys() for o in "mh")
      and all(W.prompt_of("Am", n, h) == FR.clock_prompt("A", 0, n, h) and W.prompt_of("Ah", n, h) == FR.clock_prompt("B", 0, n, h) for _, n, h in W.keys()))
check("hour-first texts name the hour hand first", all(W.prompt_of(w + "h", 7, 3).index("hour") < W.prompt_of(w + "h", 7, 3).index("minute") for w in W.WORDINGS))
check("130 scored keys", sum(LW.score("01:00", n, h)["scored"] for _, n, h in W.keys()) == 130)
M = lambda a, w2, p, pa=(144, 144, 144): W.model_result({"Am": (pa[0], a), "W2m": (pa[1], w2), "P1Nm": (pa[2], p)})
check("supports at both boundaries (W2 = 50% of A, P1N = 50% of A)", M(40, 20, 20) == "supports")
check("W2 above 50% -> does not support", M(40, 21, 40) == "does_not_support")
check("P1N below 50% -> does not support", M(40, 0, 19) == "does_not_support")
check("odd A: 50% is not rounded", M(41, 20, 21) == "supports" and M(41, 21, 21) == "does_not_support" and M(41, 20, 20) == "does_not_support")
x = "not_interpretable"
check("A role errors 19 -> not interpretable, 20 -> interpretable", M(19, 0, 19) == x and M(20, 10, 10) == "supports")
check("parse 116/144 passes, 115/144 does not (each of A, W2, P1N)", M(40, 0, 40, (116, 116, 116)) == "supports" and all(M(40, 0, 40, p) == x for p in ((115, 144, 144), (144, 115, 144), (144, 144, 115))))
O = W.overall
check("overall: 2 of 3", O({"a": "supports", "b": "supports", "c": "does_not_support"}) == "NUMBER PHRASE ACCOUNT HOLDS" and O({"a": "supports", "b": "does_not_support", "c": x}) == "NOT SHOWN")
check("overall: fewer than 2 interpretable", O({"a": "supports", "b": x, "c": x}).startswith("NOT INTERPRETABLE"))
check("constants", (W.MAX_NEW, W.PARSE_VALID, W.MIN_A_RB, W.W2_MAX, W.P1N_MIN, W.MODEL_MIN) == (32, 0.80, 20, 0.5, 0.5, 2))


class Fake:
    """Minute-first prompts that say "the number" get the hour in the minute slot on half of the keys; everything else is answered correctly."""
    def __init__(self, name):
        self.short_name, self.calls = name, []

    def load(self, model_id):
        pass

    def build_inputs(self, image, prompt):
        assert image is None
        return prompt

    def generate_answer(self, prompt, max_new_tokens):
        self.calls.append(max_new_tokens)
        t = prompt.split("What time")[0]
        nums = [int(v) for v in re.findall(r"\d+", t)]
        minute_first = t.index("minute") < t.index("hour")
        n, h = nums if minute_first else nums[::-1]
        if minute_first and "the number" in t and (n * 7 + h) % 2 == 0:
            return f"{n:02d}:{(h % 12) * 5:02d}"
        return f"{h:02d}:{(n % 12) * 5:02d}"


saved = {k: sys.modules.get(k) for k in ("adapters", "transformers")}
with tempfile.TemporaryDirectory() as tmp:
    out, st, so5 = os.path.join(tmp, "out"), os.path.join(tmp, "stored"), os.path.join(tmp, "so5")
    calls = []
    for m in W.MODELS:
        ad = Fake(m)
        am, tm = types.ModuleType("adapters"), types.ModuleType("transformers")
        am.get_adapter = lambda model_id, adapter_name, ad=ad: ad
        am.output_dir_for = lambda o, a: os.path.join(o, a.short_name)
        tm.set_seed = lambda s: None
        sys.modules.update({"adapters": am, "transformers": tm})
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            W.run("fake/" + m, m, out)
        calls += ad.calls
        d = pd.read_csv(os.path.join(out, m, "wording.csv"), keep_default_na=False)
        os.makedirs(os.path.join(st, m))
        os.makedirs(os.path.join(so5, m))
        d[d.cell.isin(["Am", "Ah"])].assign(cell=lambda x: x.cell.map({"Am": "A", "Ah": "B"})).to_csv(os.path.join(st, m, "final_clock.csv"), index=False)
        d[d.cell.isin(["P1m", "P1h"])].to_csv(os.path.join(so5, m, "paraphrase.csv"), index=False)
    check("end-to-end: 1728 rows per model, 144 per cell, 32 new tokens", len(d) == 1728 and set(d.cell.value_counts()) == {144} and set(calls) == {32} and len(calls) == 5184)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        W.analyze(out, st, so5)
    rep = buf.getvalue()
    check("end-to-end: account holds; A and P1 identity 144/144 in both orders; files written", "VERDICT (rule of the entry): NUMBER PHRASE ACCOUNT HOLDS" in rep and rep.count("identical to stored 144/144") == 12
          and "W1 100.0%" in rep and "P1 0.0%" in rep and os.path.exists(os.path.join(out, "so7_report.txt")) and os.path.exists(os.path.join(out, "so7_summary.csv")), rep[-600:])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        W.analyze(os.path.join(tmp, "none"), st, so5)
    check("no runs -> NOT INTERPRETABLE", "VERDICT (rule of the entry): NOT INTERPRETABLE" in buf.getvalue())
for k, v in saved.items():
    if v is None:
        sys.modules.pop(k, None)
    else:
        sys.modules[k] = v

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
