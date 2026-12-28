"""Offline test of recency_test.py (fifty-fifth entry): prompts for all 432 keys, K rules, labels, chance count, rule boundaries, smoke gate, synthetic end-to-end run and analysis. No model, no GPU, no stored results read.
usage: python tests/test_recency_offline.py"""
import contextlib
import io
import os
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402

import final_round as FR  # noqa: E402
import recency_test as R  # noqa: E402
import slot_order as SO  # noqa: E402
from text_only_v2 import LEAD_INS  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


keys = FR.clock_keys()
ks = R.assign_k()

# ---- prompts
check("432 keys, 3 lead-ins", len(keys) == 432 and len({k[0] for k in keys}) == 3)
check("prompts: K_end / K_start are cell A plus exactly the room sentence (432 keys)", R.check_prompts())
check("cell A is the stored cell A prompt (432 keys)", all(R.prompt_of("A", l, n, h, ks[(l, n, h)]) == FR.clock_prompt("A", l, n, h) for (l, n, h) in keys))
bad = []
for (l, n, h) in keys:
    k = ks[(l, n, h)]
    room = f"The clock is in room number {k}."
    sent = SO.A_SENTENCE.format(N=n, H=h).strip()
    e, s = R.prompt_of("K_end", l, n, h, k), R.prompt_of("K_start", l, n, h, k)
    lead = LEAD_INS[l]
    if not (e.startswith(lead) and s.startswith(lead) and f"{sent} {room} {FR.Q_TAIL}" in e and f"{room} {sent} {FR.Q_TAIL}" in s
            and e.endswith(FR.Q_TAIL) and s.endswith(FR.Q_TAIL) and e.count(room) == 1 and s.count(room) == 1 and len(e) == len(s)):
        bad.append((l, n, h, e, s))
check("prompts: lead-in first; order and spacing of the three sentences; same K and same length in K_end and K_start", not bad, str(bad[:1]))

# ---- K rules
circ = lambda x: (x - 1) % 12 + 1
check("every key has a valid K", all(R.valid_ks(n, h) for (_, n, h) in keys) and len(ks) == 432)
check("K in 1..12, never 6 or 12", all(1 <= k <= 11 and k != 6 for k in ks.values()))
check("K is never N, H, N-1 or N+1 (circular)", all(k not in (n, h, circ(n - 1), circ(n + 1)) for (_, n, h), k in ks.items()))
check("K and 5*(K mod 12) differ from the true minute, H and 5*(H mod 12)",
      all(x not in ((n % 12) * 5, h, (h % 12) * 5) for (_, n, h), k in ks.items() for x in (k, (k % 12) * 5)))
check("circular neighbours: N=12 bans 11 and 1; N=1 bans 12 and 2", not {11, 1} & set(R.valid_ks(12, 3)) and not {2} & set(R.valid_ks(1, 3)))
check("valid_ks is exactly the rule (brute force over 144 (N,H))",
      all(R.valid_ks(n, h) == [k for k in range(1, 13) if k not in (6, 12, n, h, circ(n - 1), circ(n + 1))
                               and not {k, (k % 12) * 5} & {(n % 12) * 5, h, (h % 12) * 5}] for n in range(1, 13) for h in range(1, 13)))
counts = [sum(1 for x in ks.values() if x == v) for v in R.K_VALUES]
check("K spread as evenly as possible: 10 values, counts differ by <= 1", len(counts) == 10 and sum(counts) == 432 and max(counts) - min(counts) <= 1, str(dict(zip(R.K_VALUES, counts))))
check("K is deterministic (second call identical)", R.assign_k() == ks and R.SEED == 0)

# ---- labels
L = R.label_row
# N=3 (truth 15), H=7 (H-error minutes 7 and 35), K=9 (K-error minutes 9 and 45)
check("H-error full swap (hour slot = N)",(lambda x: x["h_err"] and x["swap"] and not x["copy"] and not x["h_other_hour"])(L("03:35", 3, 7, 9)))
check("H-error one-way copy (hour slot correct)", (lambda x: x["h_err"] and x["copy"] and not x["swap"])(L("07:35", 3, 7, 9)))
check("H-error with another hour", (lambda x: x["h_err"] and x["h_other_hour"] and not x["swap"] and not x["copy"])(L("05:07", 3, 7, 9)))
check("K-error: minute K", (lambda x: x["k_err"] and not x["h_err"])(L("07:09", 3, 7, 9)))
check("K-error: minute 5*K", L("07:45", 3, 7, 9)["k_err"])
check("correct minute is neither", (lambda x: x["minute_ok"] and x["hour_ok"] and not x["h_err"] and not x["k_err"])(L("07:15", 3, 7, 9)))
check("other wrong minute is neither", not L("07:20", 3, 7, 9)["h_err"] and not L("07:20", 3, 7, 9)["k_err"])
check("K in the hour slot is not a K-error", not L("09:15", 3, 7, 9)["k_err"])
check("unparsed is neither", (lambda x: not x["parsed"] and not x["h_err"] and not x["k_err"])(L("The hour hand points at 9.", 3, 7, 9)))
check("excluded key (N=H=7) is never scored", not L("07:45", 7, 7, 9)["k_err"] and not L("07:45", 7, 7, 9)["scored"])
check("390 scored keys", sum(L("01:00", n, h, ks[(l, n, h)])["scored"] for (l, n, h) in keys) == 390)
both = [1 for (l, n, h), k in ks.items() for pm in range(60) if (lambda x: x["h_err"] and x["k_err"])(L(f"01:{pm:02d}", n, h, k))]
check("H-error and K-error never overlap (all keys, all minutes 00-59)", not both)

# ---- chance count: cell A replies scored with the assigned K, which was not shown
A_fake = [(f"{h:02d}:{(k * 5):02d}" if i % 4 == 0 else f"{h:02d}:{(n % 12) * 5:02d}", n, h, k) for i, ((l, n, h), k) in enumerate(ks.items())]
exp = sum(1 for i, ((l, n, h), k) in enumerate(ks.items()) if i % 4 == 0 and not (n % 12 == h % 12 or h == (n % 12) * 5))
check("chance count: K-errors of cell A use the same assigned K", sum(L(*r)["k_err"] for r in A_fake) == exp, str(exp))

# ---- rule boundaries
C = lambda a=100, he=60, hs=60, ke=0, ka=0, pa=432, pe=432, ps=432: {"parsed": {"A": pa, "K_end": pe, "K_start": ps}, "h": {"A": a, "K_end": he, "K_start": hs}, "k": {"A": ka, "K_end": ke, "K_start": 0}}
V = R.model_verdict
check("parse 346/432 (80.1%) passes, 345/432 (79.9%) does not", V(C(pa=346, pe=346, ps=346)) == "role" and V(C(pe=345)) == "not_interpretable" and V(C(pa=345)) == "not_interpretable" and V(C(ps=345)) == "not_interpretable")
check("cell A H-errors: 20 passes, 19 does not", V(C(a=20, he=20, hs=20)) == "role" and V(C(a=19, he=19, hs=19)) == "not_interpretable")
check("extra sentence: K_start 49% -> extra_sentence, 50% -> not", V(C(hs=49)) == "extra_sentence" and V(C(hs=50)) == "role")
check("extra sentence beats recency", V(C(hs=10, he=5, ke=80)) == "extra_sentence")
check("recency: excess K strictly greater than K_end H-errors", V(C(he=30, ke=31)) == "recency" and V(C(he=30, ke=30)) == "mixed")
check("recency subtracts the chance count", V(C(he=30, ke=35, ka=5)) == "mixed" and V(C(he=30, ke=36, ka=5)) == "recency")
check("role: K_end H-errors 50% passes, 49% does not", V(C(he=50)) == "role" and V(C(he=49)) == "mixed")
check("role: excess K 10% of cell A's H-errors passes, above does not", V(C(ke=10)) == "role" and V(C(ke=11)) == "mixed" and V(C(ke=15, ka=5)) == "role" and V(C(a=117, he=80, hs=80, ke=11)) == "role" and V(C(a=117, he=80, hs=80, ke=12)) == "mixed")
check("negative excess is fine", V(C(ke=0, ka=7)) == "role")
W = R.overall_verdict
check("overall: 2 recency", W({"a": "recency", "b": "recency", "c": "role"}) == "RECENCY ACCOUNT")
check("overall: 2 role", W({"a": "role", "b": "role", "c": "not_interpretable"}) == "ROLE ACCOUNT")
check("overall: one each -> mixed", W({"a": "role", "b": "recency", "c": "mixed"}) == "MIXED")
check("overall: extra-sentence models count for neither but are interpreted", W({"a": "extra_sentence", "b": "extra_sentence", "c": "role"}) == "MIXED")
check("overall: fewer than 2 interpretable", W({"a": "role", "b": "not_interpretable", "c": "not_interpretable"}).startswith("NOT INTERPRETABLE"))
check("constants", (R.PARSE_VALID, R.MIN_RB_A, R.SMOKE_MIN, R.N_SMOKE, R.MAX_NEW, R.EXTRA_MIN, R.ROLE_MIN_H, R.ROLE_MAX_K) == (0.80, 20, 5, 10, 32, 0.50, 0.50, 0.10))
check("reference cell A counts", R.REF_A == {"qwen2.5-vl-3b": 42, "internvl3-2b": 117, "gemma-3-4b-it": 143})


# ---- synthetic end-to-end run with a fake adapter (run() and analyze() on disk)
class Fake:
    """Replies by cell: A copies H into the minute slot for half the keys; K_start the same; K_end copies the room number."""
    dtype_name = "float16"

    def __init__(self, name, end_mode):
        self.short_name, self.end_mode, self.calls = name, end_mode, []

    def load(self, model_id):
        pass

    def build_inputs(self, image, prompt):
        assert image is None
        return prompt

    def generate_answer(self, prompt, max_new_tokens):
        import re
        self.calls.append(max_new_tokens)
        n = int(re.search(r"minute hand is pointing at the number (\d+)", prompt).group(1))
        h = int(re.search(r"hour hand is pointing at the number (\d+)", prompt).group(1))
        room = re.search(r"room number (\d+)\.", prompt)
        half = (n * 7 + h) % 2 == 0
        if room and prompt.index("room number") > prompt.index("hour hand") and self.end_mode == "recency":
            return f"{h:02d}:{int(room.group(1)) * 5:02d}"
        return f"{n:02d}:{(h % 12) * 5:02d}" if half else f"{h:02d}:{(n % 12) * 5:02d}"


def fake_modules(adapter):
    m = types.ModuleType("adapters")
    m.get_adapter = lambda model_id, adapter_name: adapter
    m.output_dir_for = lambda out, ad: os.path.join(out, ad.short_name)
    t = types.ModuleType("transformers")
    t.set_seed = lambda s: None
    return {"adapters": m, "transformers": t}


saved = {k: sys.modules.get(k) for k in ("adapters", "transformers")}
with tempfile.TemporaryDirectory() as tmp:
    out, st = os.path.join(tmp, "out"), os.path.join(tmp, "stored")
    for mode, want in (("recency", "RECENCY ACCOUNT"), ("role", "ROLE ACCOUNT")):
        calls = []
        for m in R.MODELS:
            ad = Fake(m, mode)
            sys.modules.update(fake_modules(ad))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                R.run("fake/" + m, m, out, smoke=False)
            calls += ad.calls
            d = pd.read_csv(os.path.join(out, m, "recency.csv"), keep_default_na=False)
            os.makedirs(os.path.join(st, m), exist_ok=True)
            d[d.cell == "A"].to_csv(os.path.join(st, m, "final_clock.csv"), index=False)
        check(f"end-to-end ({mode}): 1296 rows, 432 per cell, K stored and equal across cells", len(d) == 1296 and set(d.cell.value_counts()) == {432}
              and d.groupby(["lead_in_id", "position", "hour"]).K.nunique().max() == 1 and dict(zip(zip(d.lead_in_id, d.position, d.hour), d.K)) == ks)
        check(f"end-to-end ({mode}): 32 new tokens in every call (smoke 30 + full 1296 per model)", set(calls) == {32} and len(calls) == 3 * (30 + 1296))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            R.analyze(out, st)
        rep = buf.getvalue()
        check(f"end-to-end ({mode}): verdict {want}", f"VERDICT (rule of the entry): {want}" in rep, rep[-600:])
        check(f"end-to-end ({mode}): A string-identical to stored, chance line, report and summary written", "string-identical 432/432" in rep and "(chance: K not shown)" in rep
              and os.path.exists(os.path.join(out, "recency_report.txt")) and os.path.exists(os.path.join(out, "recency_summary.csv")))
        S = pd.read_csv(os.path.join(out, "recency_summary.csv"))
        a = S[(S.model == R.MODELS[0]) & (S.cell == "A")].iloc[0]
        check(f"end-to-end ({mode}): swaps + copies + other = H-errors", (S.full_swaps + S.one_way_copies + S.h_errors_other_hour == S.h_errors).all() and a.h_errors > 100 and a.scored_keys == 390)
        for m in R.MODELS:
            for f in os.listdir(os.path.join(out, m)):
                os.remove(os.path.join(out, m, f))
    bad_dir = os.path.join(tmp, "bad")
    os.makedirs(os.path.join(bad_dir, R.MODELS[0]))
    d.assign(K=1).to_csv(os.path.join(bad_dir, R.MODELS[0], "recency.csv"), index=False)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            R.analyze(bad_dir, st)
        check("analysis refuses a K column that differs from assign_k()", False)
    except AssertionError:
        check("analysis refuses a K column that differs from assign_k()", True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.analyze(os.path.join(tmp, "empty"), st)
    check("analysis: no runs -> NOT INTERPRETABLE", "VERDICT (rule of the entry): NOT INTERPRETABLE" in buf.getvalue())

    class Junk(Fake):
        def generate_answer(self, prompt, max_new_tokens):
            return "I do not know"

    ad = Junk(R.MODELS[0], "role")
    sys.modules.update(fake_modules(ad))
    gated = False
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            R.run("fake/x", R.MODELS[0], os.path.join(tmp, "gate"), smoke=False)
    except SystemExit:
        gated = True
    check("smoke gate: unparsable model is skipped, no recency.csv", gated and not os.path.exists(os.path.join(tmp, "gate", R.MODELS[0], "recency.csv"))
          and os.path.exists(os.path.join(tmp, "gate", R.MODELS[0], "recency_smoke.csv")))
for k, v in saved.items():
    if v is None:
        sys.modules.pop(k, None)
    else:
        sys.modules[k] = v

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
