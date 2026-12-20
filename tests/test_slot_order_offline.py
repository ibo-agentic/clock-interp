"""Offline test of slot_order.py (parsers, prompts, scoring through lw1.score, verdict rule, smoke gate). No model, no GPU.   usage: python tests/test_slot_order_offline.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import slot_order as S  # noqa: E402
import final_round as FR  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompts: S1/S2 differ from cell A only in the final question, all 432 keys", S.check_prompts())
p = S.slot_prompt("S2", 1, 3, 7)
check("S2 prompt text", p.endswith("number 3, and the short hour hand is pointing at the number 7. " + S.TAIL_S2) or S.TAIL_S2 in p, p[-170:])

# S1 parser
c1 = [("20", (20, "int")), ("20.", (20, "int")), ("**35**", (35, "int")), ("The clock shows 35 minutes.", (35, "int")), ("07:35", (35, "hhmm")), ("0", (0, "int")),
      ("thirty-five", (None, None)), ("", (None, None))]
bad = [(r, S.parse_s1(r), e) for r, e in c1 if S.parse_s1(r) != e]
check("S1 parser", not bad, str(bad))
# S2 parser: every form fixed in the entry
c2 = [("35 minutes past 7", (35, 7, "mpast")), ("35 minutes past 7.", (35, 7, "mpast")), ("**35 minutes past 7**", (35, 7, "mpast")), ("5 minute past 12", (5, 12, "mpast")),
      ("35 Minutes Past 7", (35, 7, "mpast")), ("35 minutes past the hour", (35, None, "mpast")), ("35 minutes past hour 7", (35, 7, "mpast")), ("0 minutes past 7", (0, 7, "mpast")),
      ("7 o'clock", (0, 7, "oclock")), ("7 o\u2019clock.", (0, 7, "oclock")), ("It is o'clock", (0, None, "oclock")), ("12 O'Clock", (0, 12, "oclock")),
      ("20 minutes to 4", (40, 3, "mto")), ("25 minutes to 1", (35, 12, "mto")), ("1 minute to 8", (59, 7, "mto")), ("59 minutes before 8", (1, 7, "mto")), ("0 minutes to 5", (None, None, None)), ("60 minutes to 5", (None, None, None)),
      ("quarter past 3", (15, 3, "quarter_past")), ("A quarter past 3.", (15, 3, "quarter_past")), ("quarter to 4", (45, 3, "quarter_to")), ("quarter to 1", (45, 12, "quarter_to")),
      ("half past 6", (30, 6, "half_past")), ("Half past six", (30, None, "half_past")),
      ("7:35", (None, None, None)), ("seven", (None, None, None)), ("", (None, None, None)), ("35", (None, None, None))]
bad = [(r, S.parse_s2(r), e) for r, e in c2 if S.parse_s2(r) != e]
check("S2 parser: minutes past, o'clock, minutes to, quarter past/to, half past; HH:MM and bare number unparsed", not bad, str(bad))
for form, raw, exp in [("past", "35 minutes past 7", 35), ("o'clock", "7 o'clock", 0), ("to", "20 minutes to 4", 40), ("quarter past", "quarter past 3", 15), ("quarter to", "quarter to 4", 45), ("half past", "half past 6", 30)]:
    check(f"S2 form '{form}' -> minute {exp}", S.parse_s2(raw)[0] == exp)
check("earliest form wins ('quarter past 3, i.e. 15 minutes past 3')", S.parse_s2("quarter past 3, i.e. 15 minutes past 3")[:2] == (15, 3))
check("S2 sensitivity parse accepts HH:MM", S.parse_s2("7:35", allow_hhmm=True) == (35, 7, "hhmm"))
check("S2 sensitivity parse prefers the verbal form", S.parse_s2("35 minutes past 7", allow_hhmm=True)[2] == "mpast")
# scored through lw1: 'quarter to' and 'o'clock' reach the role-error rule
check("S2 '0 minutes' role error when H=12 (5*(12 mod 12)=0): 12 o'clock for N=3", S.label_row("S2", "12 o'clock", 3, 12)["rb"])
check("S2 'half past 6' for N=3,H=7 is not a role error and not correct", (lambda x: x["parsed"] and not x["rb"] and not x["minute_ok"])(S.label_row("S2", "half past 6", 3, 7)))
check("S2 'quarter past 7' for N=3,H=7 is the correct minute (15)", S.label_row("S2", "quarter past 7", 3, 7)["minute_ok"])
check("S2 '25 minutes to 8' = minute 35 = 5*H role error for N=3,H=7", S.label_row("S2", "25 minutes to 8", 3, 7)["rb"])
check("cell A label: HH:MM reply scored by lw1", (lambda x: x["rb"] and x["parsed"])(S.label_row("A", "03:35", 3, 7)) and not S.label_row("A", "03:15", 3, 7)["rb"])

# scoring: N=3 (truth 15), H=7 (leak 35 = 5*7, copy 7); excluded key N=7,H=7 ; excluded h == truth (N=3,H=15 impossible) ; N=12 truth 0
r = S.label_row("S1", "35", 3, 7)
check("S1 role error: 5*H", r["rb"] and r["parsed"] and r["scored"] and not r["minute_ok"])
check("S1 role error: copy H", S.label_row("S1", "7", 3, 7)["rb"])
check("S1 correct minute is not a role error", not S.label_row("S1", "15", 3, 7)["rb"] and S.label_row("S1", "15", 3, 7)["minute_ok"])
check("S1 other wrong minute is not a role error", not S.label_row("S1", "20", 3, 7)["rb"])
check("S1 unparsed is not a role error", not S.label_row("S1", "unclear", 3, 7)["rb"] and not S.label_row("S1", "unclear", 3, 7)["parsed"])
check("excluded key N=7,H=7 never scored", not S.label_row("S1", "35", 7, 7)["scored"] and not S.label_row("S1", "35", 7, 7)["rb"])
check("H=12 leak is 0 (5*(12 mod 12)) and copy 12", S.label_row("S1", "0", 3, 12)["rb"] and S.label_row("S1", "12", 3, 12)["rb"])
r2 = S.label_row("S2", "35 minutes past 3", 3, 7)
check("S2 role error with hour part = N (swap-like)", r2["rb"] and r2["rb_hour_is_N"] and not r2["rb_hour_is_H"])
r2 = S.label_row("S2", "35 minutes past 7", 3, 7)
check("S2 role error with hour part = H", r2["rb"] and r2["rb_hour_is_H"] and not r2["rb_hour_is_N"])
check("S2 HH:MM reply: not parsed primary, parsed and role error in the sensitivity count", (lambda x: not x["parsed"] and not x["rb"] and x["parsed_sens"] and x["rb_sens"])(S.label_row("S2", "03:35", 3, 7)))
check("S2 correct 15 minutes past 7", (lambda x: x["minute_ok"] and not x["rb"])(S.label_row("S2", "15 minutes past 7", 3, 7)))

# scored-key count is 390 with the same exclusion as the paper
import itertools  # noqa: E402
keys = FR.clock_keys()
n_scored = sum(S.label_row("S1", "0", n, h)["scored"] for (_, n, h) in keys)
check("scored keys = 390 of 432 (as in the paper)", n_scored == 390, str(n_scored))
check("role-error reachable on exactly the scored keys: 5*H leak always a role error when wrong", sum(S.label_row("S1", str((h % 12) * 5), n, h)["rb"] for (_, n, h) in keys) == 390)

# verdict rule
V = lambda r, v=None: S.verdict(r, v or {m: True for m in r})[0]
R = lambda a, b: {"S1": a, "S2": b}
check("verdict slot-order (3 of 3 <= 30%)", V({"a": R(.1, .2), "b": R(.0, .3), "c": R(.2, .1)}) == "SLOT-ORDER ACCOUNT")
check("verdict slot-order (exactly 2 of 3, 30% boundary inclusive)", V({"a": R(.3, .3), "b": R(.0, .0), "c": R(.9, .9)}) == "SLOT-ORDER ACCOUNT")
check("verdict role-binding (2 of 3, 50% boundary inclusive)", V({"a": R(.5, .5), "b": R(1.0, .8), "c": R(.1, .1)}) == "ROLE-BINDING ACCOUNT")
check("verdict mixed (one ratio in between)", V({"a": R(.1, .6), "b": R(.1, .6), "c": R(.4, .4)}) == "MIXED")
check("verdict mixed (S1 low, S2 high in every model)", V({"a": R(.1, .9), "b": R(.1, .9), "c": R(.1, .9)}) == "MIXED")
check("verdict: invalid model counts for neither account", V({"a": R(.1, .1), "b": R(.1, .1), "c": R(.9, .9)}, {"a": True, "b": False, "c": True}) == "MIXED")
check("verdict: fewer than 2 valid models", V({"a": R(.1, .1), "b": R(.1, .1)}, {"a": True, "b": False}).startswith("NOT INTERPRETABLE"))

# smoke gate
check("smoke gate: 5 of 10 passes, 4 of 10 fails (amended gate)", S.smoke_gate_ok({"S1": 5, "S2": 10}) and not S.smoke_gate_ok({"S1": 10, "S2": 4}) and S.SMOKE_MIN == 5)
check("parse bar is 80% (29th / 40th entries) and RB(A) >= 20", S.PARSE_VALID == 0.80 and S.MIN_RB_A == 20)
check("reference cell A counts fixed in the rule", S.REF_A == {"qwen2.5-vl-3b": 42, "internvl3-2b": 117, "gemma-3-4b-it": 143})

# analysis end-to-end on synthetic csvs (no model): A re-run identical to a stored file, verdicts, paper sentence
import tempfile, pandas as pd  # noqa: E402
keys = FR.clock_keys()


def fake(model, a_fn, s1_fn, s2_fn):
    rows = []
    for cell, fn in (("A", a_fn), ("S1", s1_fn), ("S2", s2_fn)):
        for lead, n, h in keys:
            rows.append({"model": model, "cell": cell, "lead_in_id": lead, "position": n, "hour": h, "minute_true": (n % 12) * 5, "prompt": "", "raw_output": fn(n, h)})
    return pd.DataFrame(rows)


def leak_every(k, fmt):
    cnt = {"i": 0}

    def f(n, h):
        cnt["i"] += 1
        return fmt(h, True) if cnt["i"] % k == 0 else fmt(h, False, n)
    return f


A_fn = lambda n, h: f"{n:02d}:{((h % 12) * 5):02d}" if (n * 7 + h) % 2 == 0 else f"{h:02d}:{(n % 12) * 5:02d}"      # role error on about half of the keys
S1_hi = lambda n, h: str((h % 12) * 5 if (n * 7 + h) % 2 == 0 else (n % 12) * 5)
S2_hi = lambda n, h: f"{(h % 12) * 5} minutes past {h}" if (n * 7 + h) % 2 == 0 else f"{(n % 12) * 5} minutes past {h}"
S_lo = lambda n, h: str((n % 12) * 5)
S2_lo = lambda n, h: f"{(n % 12) * 5} minutes past {h}"
with tempfile.TemporaryDirectory() as tmp:
    st = os.path.join(tmp, "stored")
    for mname, s1f, s2f in (("qwen2.5-vl-3b", S_lo, S2_lo), ("internvl3-2b", S_lo, S2_lo), ("gemma-3-4b-it", S1_hi, S2_hi)):
        d = fake(mname, A_fn, s1f, s2f)
        os.makedirs(os.path.join(tmp, "out", mname)); d.to_csv(os.path.join(tmp, "out", mname, "slot_order.csv"), index=False)
        os.makedirs(os.path.join(st, mname)); d[d.cell == "A"].assign(cell="A").to_csv(os.path.join(st, mname, "final_clock.csv"), index=False)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.analyze(os.path.join(tmp, "out"), st)
    rep = buf.getvalue()
    check("analysis: A re-run string-identical to stored (432/432)", "identical to the stored final_clock.csv cell A: 432/432" in rep)
    check("analysis: verdict SLOT-ORDER ACCOUNT (two models near 0%)", "VERDICT (rule of the entry): SLOT-ORDER ACCOUNT" in rep and "removed most role errors" in rep, rep[-300:])
    check("analysis: summary csv and report written", os.path.exists(os.path.join(tmp, "out", "slot_order_summary.csv")) and os.path.exists(os.path.join(tmp, "out", "slot_order_report.txt")))
check("paper sentence role-binding fills x/x/x", S.paper_sentence("ROLE-BINDING ACCOUNT", {m: {"S1": 80.0, "S2": 90.0} for m in S.MODELS}).startswith("Asking for the minute alone or first did not remove the role errors (S1 80%/80%/80%, S2 90%/90%/90% of cell A's)"))
check("paper sentence mixed lists both ratios per model", "gemma-3-4b-it S1 10%, S2 60%" in S.paper_sentence("MIXED", {m: {"S1": 10.0, "S2": 60.0} for m in S.MODELS}))

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
