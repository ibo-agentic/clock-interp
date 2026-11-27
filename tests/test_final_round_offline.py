"""Offline test of the final round (twenty-ninth entry): final_round.py (prompts, keys, parsers, labels, run loop with the smoke gate), the additive battery_blocks.py task entries (money, eggs: spans,
boundary masks, the battery tasks unchanged), and the additive describe_check.py prompt-order option (default prompt and output unchanged; hour-first = exact mirror; subset).
Tiny random Gemma3, character-level tokenizer, CPU.  Tests code, not science.   usage: python tests/test_final_round_offline.py"""
import hashlib
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import battery as B  # noqa: E402
import battery_blocks as BB  # noqa: E402
import describe_check as DC  # noqa: E402
import final_round as F  # noqa: E402
import mech_lib as ML  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

REAL_FORWARD = ML.forward_logits
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


# ---------------- final_round: prompts, keys, parsers, labels
check("prompt assertions for every key (A == b2, B == OG flipped, C'/D' differ only in the minute target, money/eggs controls differ only in the conversion clause)", F.check_prompts())
check("key counts 432 / 288 / 288; block half keys 144", len(F.clock_keys()) == 432 and len(F.task_keys("money")) == 288 and len(F.task_keys("eggs")) == 288 and len(F.block_task("money")[0]) == 144)
cases = [("money", "$7.15", (7, 15)), ("money", "The amount is $12.05.", (12, 5)), ("money", "**$3.60**", (3, 60)), ("money", "seven", None),
         ("eggs", "7-36", (7, 36)), ("eggs", "Box 7 - 36", (7, 36)), ("eggs", "7–96", (7, 96)), ("eggs", "none", None)]
bad = [(t, s, F.parse_task(t, s), e) for t, s, e in cases if F.parse_task(t, s) != e]
check("task parsers", not bad, str(bad))
lab = [F.label_task("money", 7, 3, "RC", p) for p in [(7, 15), (7, 35), (7, 7), (3, 35), (15, 7), (7, 3), (9, 35), (7, 40), None]]
check("money labels: correct, leak (5D), leak (copy D), swap (N), swap (C), omission, rb_other, other, unparsed", lab == ["correct", "leak", "leak", "swap", "swap", "omission", "rb_other", "other", "unparsed"], str(lab))
lab = [F.label_task("eggs", 5, 2, "IC", p) for p in [(5, 24), (5, 60), (2, 60), (5, 2), (5, 23)]]
check("eggs labels: correct, leak (12B), swap, omission, other", lab == ["correct", "leak", "swap", "omission", "other"], str(lab))
check("RN cell: copying v is NOT an omission (no conversion asked)", F.label_task("money", 7, 3, "RN", (7, 3)) == "other")

# ---------------- describe_check: default prompt unchanged, hour-first mirror
OLD_PROMPT = ("Look at the clock. Which number is the long minute hand pointing at? Then which number is the short hour hand pointing at? Finally give the time as HH:MM.")
check("describe_check.PROMPT unchanged", DC.PROMPT == OLD_PROMPT)
check("PROMPT_HOUR_FIRST = PROMPT with only the two hands swapped",
      DC.PROMPT_HOUR_FIRST == OLD_PROMPT.replace("long minute", "@@").replace("short hour", "long minute").replace("@@", "short hour"))

with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ctx = T.make_ctx(model, proc, os.path.join(tmp, "x"))
    ad = ctx.adapter
    ad.load = lambda model_id=None: None
    ad.default_model_id = "tiny"
    import adapters
    adapters.get_adapter = lambda **kw: ad
    # describe_check: which prompt reaches the model, which rows are used, which file is written
    seen = []
    real_build = ad.build_inputs
    ad.build_inputs = lambda path, prompt: (seen.append(prompt), real_build(path, prompt))[1]
    DC.main(data_csv="data_positions/data.csv", images_dir="data_positions", out_csv=os.path.join(tmp, "d_default.csv"), max_images=3)
    check("describe_check default: PROMPT is used", seen == [OLD_PROMPT] * 3)
    seen.clear()
    DC.main(data_csv="data_positions/data.csv", images_dir="data_positions", out_csv=os.path.join(tmp, "d_hour.csv"), max_images=3, prompt_order="hour_first")
    check("describe_check hour_first: the mirror prompt is used", seen == [DC.PROMPT_HOUR_FIRST] * 3)
    seen.clear()
    r = DC.main(data_csv="data_positions/data.csv", images_dir="data_positions", out_csv=os.path.join(tmp, "d_sub.csv"), subset_n=60)
    check("describe_check subset_n=60: 60 evenly spaced images", len(r) == 60 and len(seen) == 60 and r.filename.iloc[0] == "bal_0000.png" and r.filename.iloc[-1] == "bal_0479.png")
    cols = list(pd.read_csv(os.path.join(tmp, "d_default.csv")).columns)
    check("describe_check output columns unchanged", cols == list(pd.read_csv(os.path.join(tmp, "d_hour.csv")).columns) and "prompt" not in cols)
    ad.build_inputs = real_build
    # ---------------- final_round run loop: gate refuses the toy model; bypassed -> rows
    gate_refused = False
    try:
        F.generate_all(ad, "tiny", ["clock", "tasks"], os.path.join(tmp, "f1"), 4, smoke=True)
    except SystemExit as e:
        gate_refused = "SMOKE GATE FAILED" in str(e)
    check("smoke gate refuses a toy model whose replies do not parse", gate_refused)
    import types
    real_gen = F._gen
    calls = {"n": 0}

    def fake_gen(adapter, prompt, max_new):
        calls["n"] += 1
        return "10:30" if "clock" in prompt else ("$1.05" if "$D.CC" in prompt else "1-12")
    F._gen = fake_gen
    try:
        F.generate_all(ad, "tiny", ["clock", "tasks"], os.path.join(tmp, "f2"), 4, smoke=True)
    finally:
        F._gen = real_gen
    d = os.path.join(tmp, "f2", ad.short_name)
    c, m, e = (pd.read_csv(os.path.join(d, f)) for f in ("final_clock_smoke.csv", "final_money_smoke.csv", "final_eggs_smoke.csv"))
    check("rows: clock 5 keys x 6 cells, money and eggs 5 keys x 4 cells", len(c) == 30 and set(c.cell) == set(F.CLOCK_CELLS) and len(m) == 20 and len(e) == 20 and set(m.cell) == set(F.TASK_CELLS))

    # ---------------- battery_blocks: money / eggs spans and boundary masks
    for task, chars, (u, v) in (("money", "$7.15 ", (7, 3)), ("eggs", "7-36 ", (7, 3))):
        ks, pfn, order = BB.task_api(task)
        rp = BB.RolePrompt(ad, pfn(u, v), order)
        tk = ad.processor.tokenizer
        check(f"[{task}] RC prompt: the first number is v (slot2_first), spans decode right",
              order == "slot2_first" and tk.decode([int(rp.ids[0, i]) for i in rp.spans["v"]]).strip() == str(v) and tk.decode([int(rp.ids[0, i]) for i in rp.spans["u"]]).strip() == str(u))
        P = rp.P
        U = torch.as_tensor(rp.spans["u"], dtype=torch.long)
        V = torch.as_tensor(rp.spans["v"], dtype=torch.long)
        attn = ML.find_attention_modules(ad.decoder_layers())
        seq = [tk.convert_tokens_to_ids(ch) for ch in chars]

        def run(b2, mk):
            st = {"step": 0}

            def fake(adapter, ids):
                out = REAL_FORWARD(adapter, ids).clone()
                k = min(st["step"], len(seq) - 1)
                out[:, -1, :] = -1e4
                out[:, -1, seq[k]] = 1e4
                st["step"] += 1
                return out
            seen_m = {}
            ML.forward_logits = fake
            bs = ML.BlockState()
            h = None
            try:
                with ML.block_attention(ad, (0, len(attn)), bs):
                    def hk(_m, args, kwargs):
                        mm, _ = ML._extract_mask(args, kwargs)
                        seen_m[0] = (mm[0, 0] == 0).cpu()
                    h = attn[0].register_forward_pre_hook(hk, with_kwargs=True)
                    res = BB.slot_generate(ad, rp.ids, bs, task=task, block2_key=b2, mirror_key=mk, max_new=10)
            finally:
                if h is not None:
                    h.remove()
                ML.forward_logits = REAL_FORWARD
            return res, seen_m[0]
        (t0, _, f0), ref = run(None, None)
        (t1, cnt, f1), s_ = run(U, V)
        bidx = 2 if task == "money" else 1                    # '$7.15': boundary '.' at index 2; '7-36': '-' at index 1
        cpos = P + bidx
        good = bool((~s_[P - 1:cpos][:, V]).all()) and bool((~s_[cpos:][:, U]).all()) and bool((s_[:P - 1] == ref[:P - 1]).all())
        check(f"[{task}] scripted answer, boundary found, slot-1 rows blind to v, slot-2 rows blind to u, earlier rows untouched", f0 and f1 and t0.strip() == chars.strip() and good, f"{t0!r}")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
