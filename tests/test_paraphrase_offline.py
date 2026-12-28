"""Offline test of paraphrase_test.py (fifty-seventh entry): prompts, rule boundaries, synthetic end-to-end run and analysis. No model, no GPU, no stored results read.
usage: python tests/test_paraphrase_offline.py"""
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
import paraphrase_test as P  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompt assertions (144 keys, no lead-in, unchanged final question, P4 = A/B with number words)", P.check_prompts())
check("10 cells: A, B and four paraphrases in two orders", P.CELLS == ["A", "B", "P1m", "P1h", "P2m", "P2h", "P3m", "P3h", "P4m", "P4h"])
q = "What time does the clock show? Answer only in HH:MM format."
check("P1m text (N=7, H=3)", P.prompt_of("P1m", 7, 3) == "The minute hand points to 7 and the hour hand points to 3. " + q)
check("P2m text", P.prompt_of("P2m", 7, 3) == "On an analog clock, the minute hand is at 7 while the hour hand is at 3. " + q)
check("P3m text", P.prompt_of("P3m", 7, 3) == "The clock's long hand, for minutes, is on the 7, and its short hand, for hours, is on the 3. " + q)
check("P4m text", P.prompt_of("P4m", 7, 3) == "The long minute hand is pointing at the number seven, and the short hour hand is pointing at the number three. " + q)
check("hour-first texts name the hour hand first", all(P.prompt_of(k + "h", 7, 3).index("hour") < P.prompt_of(k + "h", 7, 3).index("minute") for k in P.PARAS))
check("130 scored keys", sum(LW.score("01:00", n, h)["scored"] for _, n, h in P.keys()) == 130)
R = P.paraphrase_result
check("holds: half of A, >= 10, hour first removes >= 50% (all boundaries inclusive)", R(40, (144, 20), (144, 10)) == "holds")
check("fails: below half of A", R(40, (144, 19), (144, 0)) == "fails")
check("fails: fewer than 10 errors", R(10, (144, 9), (144, 0)) == "fails" and R(10, (144, 10), (144, 0)) == "holds")
check("fails: hour first removes < 50%", R(40, (144, 20), (144, 11)) == "fails")
check("parse 116/144 passes, 115/144 does not (either order)", R(40, (116, 30), (116, 0)) == "holds" and R(40, (115, 30), (144, 0)) == "not_interpretable" and R(40, (144, 30), (115, 0)) == "not_interpretable")
M = P.model_result
h, f, x = "holds", "fails", "not_interpretable"
res = lambda *v: dict(zip(P.PARAS, v))
check("model: 3 of 4 hold -> robust; 2 -> not", M(144, res(h, h, h, f)) == "robust" and M(144, res(h, h, f, f)) == "not_robust")
check("model: cell A parse < 80% or < 3 interpretable paraphrases -> not interpretable", M(115, res(h, h, h, h)) == x and M(144, res(h, h, x, x)) == x and M(144, res(h, h, h, x)) == "robust")
O = P.overall
check("overall: 2 of 3", O({"a": "robust", "b": "robust", "c": "not_robust"}) == "ROBUST TO WORDING" and O({"a": "robust", "b": "not_robust", "c": x}).startswith("NOT SHOWN"))
check("overall: fewer than 2 interpretable", O({"a": "robust", "b": x, "c": x}).startswith("NOT INTERPRETABLE"))
check("constants", (P.MAX_NEW, P.PARSE_VALID, P.MIN_RB, P.PARA_MIN, P.MODEL_MIN) == (32, 0.80, 10, 3, 2))


class Fake:
    """Minute-first prompts get the hour in the minute slot on half of the keys; hour-first prompts are answered correctly."""
    def __init__(self, name):
        self.short_name, self.calls = name, []

    def load(self, model_id):
        pass

    def build_inputs(self, image, prompt):
        assert image is None
        return prompt

    def generate_answer(self, prompt, max_new_tokens):
        self.calls.append(max_new_tokens)
        words = {w: str(i + 1) for i, w in enumerate(P.WORDS)}
        t = re.sub(r"\b(" + "|".join(P.WORDS) + r")\b", lambda m: words[m.group(1)], prompt.split("What time")[0])
        nums = [int(v) for v in re.findall(r"\d+", t)]
        minute_first = t.index("minute") < t.index("hour")
        n, h_ = nums if minute_first else nums[::-1]
        if minute_first and (n * 7 + h_) % 2 == 0:
            return f"{n:02d}:{(h_ % 12) * 5:02d}"
        return f"{h_:02d}:{(n % 12) * 5:02d}"


saved = {k: sys.modules.get(k) for k in ("adapters", "transformers")}
with tempfile.TemporaryDirectory() as tmp:
    out, st = os.path.join(tmp, "out"), os.path.join(tmp, "stored")
    calls = []
    for m in P.MODELS:
        ad = Fake(m)
        am, tm = types.ModuleType("adapters"), types.ModuleType("transformers")
        am.get_adapter = lambda model_id, adapter_name, ad=ad: ad
        am.output_dir_for = lambda o, a: os.path.join(o, a.short_name)
        tm.set_seed = lambda s: None
        sys.modules.update({"adapters": am, "transformers": tm})
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            P.run("fake/" + m, m, out)
        calls += ad.calls
        d = pd.read_csv(os.path.join(out, m, "paraphrase.csv"), keep_default_na=False)
        os.makedirs(os.path.join(st, m))
        d[d.cell.isin(["A", "B"])].to_csv(os.path.join(st, m, "final_clock.csv"), index=False)
    check("end-to-end: 1440 rows per model, 144 per cell, 32 new tokens", len(d) == 1440 and set(d.cell.value_counts()) == {144} and set(calls) == {32} and len(calls) == 4320)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.analyze(out, st)
    rep = buf.getvalue()
    check("end-to-end: verdict ROBUST TO WORDING, stored identity 144/144, files written", "VERDICT (rule of the entry): ROBUST TO WORDING" in rep and "identical to stored (no lead-in) 144/144" in rep
          and os.path.exists(os.path.join(out, "so5_report.txt")) and os.path.exists(os.path.join(out, "so5_summary.csv")), rep[-500:])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.analyze(os.path.join(tmp, "none"), st)
    check("no runs -> NOT INTERPRETABLE", "VERDICT (rule of the entry): NOT INTERPRETABLE" in buf.getvalue())
for k, v in saved.items():
    if v is None:
        sys.modules.pop(k, None)
    else:
        sys.modules[k] = v

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
