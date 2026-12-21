"""Offline test of slot_order_json.py (fifty-third entry): prompts, JSON parser (all forms), labels, verdict rule, smoke gate, token limits, end-to-end analysis on synthetic csvs. No model, no GPU.
usage: python tests/test_slot_order_json_offline.py"""
import contextlib
import io
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402

import final_round as FR  # noqa: E402
import slot_order as SO  # noqa: E402
import slot_order_json as J  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


P = J.parse_json_reply
check("prompts: S2b/S3 differ from A only in the final question; S2b/S3 differ only in key order (432 keys)", J.check_prompts())
check("token limits: A 32 (stored cell A), S2b and S3 64", J.MAX_NEW == {"A": 32, "S2b": 64, "S3": 64})
check("S2b prompt ends with the minute-first form", J.json_prompt("S2b", 1, 3, 7).endswith('{"minute": <number>, "hour": <number>}.'))
check("S3 prompt ends with the hour-first form", J.json_prompt("S3", 1, 3, 7).endswith('{"hour": <number>, "minute": <number>}.'))

# parser forms: (reply, parsed, minute, hour, order, fenced, extra_text, str_number)
cases = [
    ('{"minute": 35, "hour": 7}', True, 35, 7, "minute_first", False, False, False),
    ('{"hour": 7, "minute": 35}', True, 35, 7, "hour_first", False, False, False),
    ('```json\n{"minute": 35, "hour": 7}\n```', True, 35, 7, "minute_first", True, False, False),
    ('```\n{"hour": 7, "minute": 0}\n```', True, 0, 7, "hour_first", True, False, False),
    ('Here is the answer: {"minute": 35, "hour": 7}', True, 35, 7, "minute_first", False, True, False),
    ('{"minute": 35, "hour": 7}\n\nThe hour hand points at 7.', True, 35, 7, "minute_first", False, True, False),
    ('Sure!\n```json\n{"hour": 7, "minute": 35}\n```\nHope this helps.', True, 35, 7, "hour_first", True, True, False),
    ('{"minute": "35", "hour": 7}', True, 35, 7, "minute_first", False, False, True),
    ('{"minute": "35", "hour": "7"}', True, 35, 7, "minute_first", False, False, True),
    ('{"minute":35,"hour":7}', True, 35, 7, "minute_first", False, False, False),
    ('{\n  "hour": 12,\n  "minute": 0\n}', True, 0, 12, "hour_first", False, False, False),
    ('**{"minute": 5, "hour": 3}**', True, 5, 3, "minute_first", False, True, False),   # markdown asterisks count as extra text
]
bad = []
for raw, pa, mi, ho, od, fe, ex, st in cases:
    r = P(raw)
    got = (r["parsed"], r["minute"], r["hour"], r["order"], r["fenced"], r["extra_text"], r["str_number"])
    if got != (pa, mi, ho, od, fe, ex, st):
        bad.append((raw, got))
check("parser: accepted forms (either key order, fenced, prose before / after, string numbers, compact, multi-line)", not bad, str(bad))
check("parser: prose before the object", P('The time is {"minute": 35, "hour": 7}')["parsed"] and P('The time is {"minute": 35, "hour": 7}')["extra_text"])
check("parser: prose after the object", P('{"minute": 35, "hour": 7} That is the time.')["parsed"])
check("parser: string numbers accepted and converted", P('{"minute": "05", "hour": "7"}')["minute"] == 5 and P('{"minute": "05", "hour": "7"}')["str_number"])

unparsed = [
    ('{"minute": 35.0, "hour": 7}', "value"), ('{"minute": 35, "hour": 7.0}', "value"), ('{"minute": true, "hour": 7}', "value"), ('{"minute": null, "hour": 7}', "value"),
    ('{"minute": -5, "hour": 7}', "value"), ('{"minute": 35, "hour": -1}', "value"), ('{"minute": "35 ", "hour": 7}', "value"), ('{"minute": "", "hour": 7}', "value"),
    ('{"minute": "thirty", "hour": 7}', "value"), ('{"minute": "-5", "hour": 7}', "value"), ('{"minute": 1e1, "hour": 7}', "value"), ('{"minute": [35], "hour": 7}', "value"),
    ('{"minute": 35, "hour": 7, "second": 0}', "keys"), ('{"minute": 35}', "keys"), ('{"hour": 7}', "keys"), ('{"Minute": 35, "Hour": 7}', "keys"), ('{}', "keys"),
    ('{"minute": 35, "minute": 40, "hour": 7}', "duplicate_key"), ('{"minute": 35, "hour": 7, "hour": 8}', "duplicate_key"),
    ('{"minute": 35, "hour": 7} {"minute": 5, "hour": 3}', "several_objects"), ('First {"minute": 35, "hour": 7} then {"hour": 3, "minute": 5}', "several_objects"),
    ('```json\n{"minute": 35, "hour": 7}\n```\n```json\n{"minute": 5, "hour": 3}\n```', "several_objects"),
    ('{"minute": 35, "hour": 7', "no_object"), ('{"minute": 35, "hou', "no_object"), ('```json\n{"minute": 35, "hour"', "no_object"),
    ('{"minute": <number>, "hour": <number>}', "no_object"), ('M minutes past H', "no_object"), ('7:35', "no_object"), ('', "no_object"), ('35', "no_object"),
    ('{minute: 35, hour: 7}', "no_object"), ("{'minute': 35, 'hour': 7}", "no_object"),
]
bad = [(raw, P(raw)["parsed"], P(raw)["reason"], why) for raw, why in unparsed if P(raw)["parsed"] or P(raw)["reason"] != why]
check("parser: rejected / unparsed forms (35.0, true, null, negative, extra / missing / duplicate keys, two objects, truncated, template, prose)", not bad, str(bad))
check("parser: two objects -> unparsed", not P('{"minute": 35, "hour": 7} {"minute": 5, "hour": 3}')["parsed"])
check("parser: truncated object -> unparsed", not P('{"minute": 35, "hour": 7')["parsed"] and not P('{"minute": 35, "ho')["parsed"])
check("parser: unparsed is not a role error", not J.label_row("S2b", '{"minute": 35, "hour": 7', 3, 7)["rb"] and not J.label_row("S2b", '{"minute": 35, "hour": 7', 3, 7)["parsed"])
check("parser: nested object in a value is rejected (not counted as a second object)", P('{"minute": {"a": 1}, "hour": 7}')["reason"] == "value")

# labels through lw1.score (N=3: truth 15; H=7: leak 35 and copy 7)
L = J.label_row
check("S2b role error: minute 5*H", (lambda x: x["rb"] and x["parsed"] and x["scored"] and not x["minute_ok"])(L("S2b", '{"minute": 35, "hour": 3}', 3, 7)))
check("S3 role error: minute copy of H", L("S3", '{"hour": 3, "minute": 7}', 3, 7)["rb"])
check("S2b correct minute is not a role error", (lambda x: x["minute_ok"] and not x["rb"])(L("S2b", '{"minute": 15, "hour": 7}', 3, 7)))
check("string number scored like an integer", L("S3", '{"hour": "3", "minute": "35"}', 3, 7)["rb"])
check("other wrong minute is not a role error", not L("S2b", '{"minute": 20, "hour": 7}', 3, 7)["rb"])
check("excluded key N=7,H=7 is never scored", not L("S2b", '{"minute": 35, "hour": 7}', 7, 7)["scored"] and not L("S2b", '{"minute": 35, "hour": 7}', 7, 7)["rb"])
check("H=12: leak is minute 0", L("S2b", '{"minute": 0, "hour": 12}', 3, 12)["rb"])
check("hour value of role errors: =N / =H (descriptive)", L("S2b", '{"minute": 35, "hour": 3}', 3, 7)["rb_hour_is_N"] and L("S2b", '{"minute": 35, "hour": 7}', 3, 7)["rb_hour_is_H"])
check("order_matches: S2b minute first yes, hour first no", L("S2b", '{"minute": 15, "hour": 7}', 3, 7)["order_matches"] is True and L("S2b", '{"hour": 7, "minute": 15}', 3, 7)["order_matches"] is False)
check("order_matches: S3 hour first yes", L("S3", '{"hour": 7, "minute": 15}', 3, 7)["order_matches"] is True)
check("cell A scored with lw1.score on the HH:MM reply", L("A", "03:35", 3, 7)["rb"] and L("A", "03:35", 3, 7)["parsed"] and not L("A", "03:15", 3, 7)["rb"])
keys = FR.clock_keys()
check("scored keys = 390 of 432 (as in the paper)", sum(L("S2b", '{"minute": 0, "hour": 1}', n, h)["scored"] for (_, n, h) in keys) == 390)

# verdict rule
V = lambda r, v=None: J.verdict_json(r, v or {m: True for m in r})[0]
R = lambda a, b: {"S2b": a, "S3": b}
check("verdict slot-order (3 of 3)", V({"a": R(.1, .9), "b": R(.0, .6), "c": R(.2, .8)}) == "SLOT-ORDER ACCOUNT")
check("verdict slot-order (2 of 3, boundaries 30% and 50% inclusive)", V({"a": R(.3, .5), "b": R(.0, 1.0), "c": R(.9, .9)}) == "SLOT-ORDER ACCOUNT")
check("verdict role-binding (2 of 3, 50% inclusive)", V({"a": R(.5, .5), "b": R(1.0, .8), "c": R(.1, .9)}) == "ROLE-BINDING ACCOUNT")
check("verdict mixed: S2b <= 30% but S3 between 30% and 50%", V({"a": R(.1, .4), "b": R(.1, .4), "c": R(.1, .4)}) == "MIXED")
check("verdict mixed: S3 <= 30% (the format itself lowered the errors)", V({"a": R(.1, .1), "b": R(.1, .1), "c": R(.1, .1)}) == "MIXED")
check("verdict mixed: one supports each account", V({"a": R(.1, .9), "b": R(.9, .9), "c": R(.4, .4)}) == "MIXED")
check("verdict: invalid model counts for neither account", V({"a": R(.1, .9), "b": R(.1, .9), "c": R(.1, .9)}, {"a": True, "b": False, "c": False}).startswith("NOT INTERPRETABLE"))
check("verdict: exactly 2 valid models both supporting -> slot-order", V({"a": R(.1, .9), "b": R(.1, .9), "c": R(.9, .9)}, {"a": True, "b": True, "c": False}) == "SLOT-ORDER ACCOUNT")
check("verdict: fewer than 2 valid models", V({"a": R(.1, .1)}).startswith("NOT INTERPRETABLE"))
check("the two accounts cannot both hold (no model supports both)", all(not (r["S2b"] <= .3 and r["S2b"] >= .5) for r in (R(x / 10, 1) for x in range(11))))

# smoke gate and constants
check("smoke gate: 5 of 10 passes, 4 of 10 fails", J.smoke_gate_ok({"A": 5, "S2b": 10, "S3": 10}) and not J.smoke_gate_ok({"A": 10, "S2b": 4, "S3": 10}))
check("bars: parse 80%, RB(A) >= 20, thresholds 30% / 50%", J.PARSE_VALID == 0.80 and J.MIN_RB_A == 20 and J.SO_MAX == 0.30 and J.RB_MIN == 0.50)
check("reference cell A counts are those of the fifty-second entry", J.REF_A == {"qwen2.5-vl-3b": 42, "internvl3-2b": 117, "gemma-3-4b-it": 143})
check("paper sentences: slot-order / role-binding / mixed / not interpretable",
      "fell to 10%/10%/10% of cell A's" in J.paper_sentence("SLOT-ORDER ACCOUNT", {m: {"S2b": 10.0, "S3": 80.0} for m in J.MODELS}) and "stayed at 80%/80%/80%" in J.paper_sentence("SLOT-ORDER ACCOUNT", {m: {"S2b": 10.0, "S3": 80.0} for m in J.MODELS})
      and "(minute first 70%/70%/70%, hour first 90%/90%/90% of cell A's)" in J.paper_sentence("ROLE-BINDING ACCOUNT", {m: {"S2b": 70.0, "S3": 90.0} for m in J.MODELS})
      and "gemma-3-4b-it S2b 10%, S3 40%" in J.paper_sentence("MIXED", {m: {"S2b": 10.0, "S3": 40.0} for m in J.MODELS})
      and "no account was tested" in J.paper_sentence("NOT INTERPRETABLE (x)", {}))

# end-to-end analysis on synthetic csvs
def fake(model, a_fn, b_fn, c_fn):
    rows = []
    for cell, fn in (("A", a_fn), ("S2b", b_fn), ("S3", c_fn)):
        for lead, n, h in keys:
            rows.append({"model": model, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "minute_true": (n % 12) * 5, "max_new_tokens": J.MAX_NEW[cell], "prompt": "", "raw_output": fn(n, h)})
    return pd.DataFrame(rows)


half = lambda n, h: (n * 7 + h) % 2 == 0
A_fn = lambda n, h: f"{n:02d}:{(h % 12) * 5:02d}" if half(n, h) else f"{n:02d}:{(n % 12) * 5:02d}"
lo = lambda n, h: '{"minute": %d, "hour": %d}' % ((n % 12) * 5, h)                                      # no role errors (minute first)
hi = lambda n, h: ('{"hour": %d, "minute": %d}' % (n, (h % 12) * 5)) if half(n, h) else ('{"hour": %d, "minute": %d}' % (n, (n % 12) * 5))   # about half role errors
junk = lambda n, h: "I think it is half past"
with tempfile.TemporaryDirectory() as tmp:
    st = os.path.join(tmp, "stored")
    for m in J.MODELS:
        d = fake(m, A_fn, lo, hi)
        os.makedirs(os.path.join(tmp, "out", m)); d.to_csv(os.path.join(tmp, "out", m, "slot_order_json.csv"), index=False)
        os.makedirs(os.path.join(st, m)); d[d.cell == "A"].to_csv(os.path.join(st, m, "final_clock.csv"), index=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        J.analyze(os.path.join(tmp, "out"), st)
    rep = buf.getvalue()
    check("analysis: A re-run string-identical to stored (432/432)", "identical to the stored final_clock.csv cell A: 432/432" in rep)
    check("analysis: verdict SLOT-ORDER ACCOUNT and its sentence", "VERDICT (rule of the entry): SLOT-ORDER ACCOUNT" in rep and "depend on the order of the answer slots" in rep, rep[-400:])
    check("analysis: forms reported (order, fenced, extra text, string numbers, unparsed)", "minute-first 432" in rep and "hour-first 432" in rep and "fenced 0" in rep and "extra text 0" in rep and "string numbers 0" in rep and "unparsed 0" in rep)
    check("analysis: summary csv and report written", os.path.exists(os.path.join(tmp, "out", "slot_order_json_summary.csv")) and os.path.exists(os.path.join(tmp, "out", "slot_order_json_report.txt")))
    # not interpretable: unparsable S2b everywhere
    for m in J.MODELS:
        d = fake(m, A_fn, junk, hi)
        d.to_csv(os.path.join(tmp, "out", m, "slot_order_json.csv"), index=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        J.analyze(os.path.join(tmp, "out"), st)
    check("analysis: parse < 80% -> NOT INTERPRETABLE", "VERDICT (rule of the entry): NOT INTERPRETABLE" in buf.getvalue() and "model not scored" in buf.getvalue())
check("slot_order.py is imported unchanged (its own constants still those of the fifty-second entry)", SO.SMOKE_MIN == 5 and SO.CELLS == ["S1", "S2"] and SO.PARSE_VALID == 0.80)

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
