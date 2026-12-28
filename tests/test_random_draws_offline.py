"""Offline test of random_draws_test.py (fifty-eighth entry) on a TINY RANDOM Gemma3: draws, layers, resume, deadline, stored-reply check, counts, summary and criterion. CPU, no download.
usage: python tests/test_random_draws_offline.py"""
import contextlib
import io
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import conversion_test as CT  # noqa: E402
import lw1 as LW  # noqa: E402
import mech_lib as ML  # noqa: E402
import random_draws_test as S  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("part a = the original 432 cell A keys and prompts; part b = the held-out LW1 keys and prompts",
      S.keys("a") == CT.build_groups() and S.keys("b") == LW.keys() and S.prompt_of("a", 1, 7, 3) == CT.prompt_for(1, 7, 3) and S.prompt_of("b", 1, 7, 3) == LW.heldout_prompt(1, 7, 3))
check("dtypes: InternVL3-2B fp16 in part a (Table 3), bf16 in part b (Table 4); Qwen fp16; Gemma bf16",
      S.DTYPE == {"a": {"qwen2.5-vl-3b": "float16", "internvl3-2b": "float16", "gemma-3-4b-it": "bfloat16"}, "b": {"qwen2.5-vl-3b": "float16", "internvl3-2b": "bfloat16", "gemma-3-4b-it": "bfloat16"}})
check("windows of Table 4", S.WINDOWS == {"qwen2.5-vl-3b": (24, 28), "internvl3-2b": (20, 24), "gemma-3-4b-it": (20, 24)} and all(S.WINDOWS[m] == LW.WINDOWS[m] for m in LW.WINDOWS))
seeds = [S.draw_seed(p, d, *k) for p in S.PARTS for d in range(10) for k in S.keys(p)]
check("8640 distinct new seeds; 10 draws; 24 new tokens", len(set(seeds)) == len(seeds) == 8640 and S.N_DRAWS == 10 and S.MAX_NEW == 24)

with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ad = T.make_ctx(model, proc, os.path.join(tmp, "x")).adapter
    ad.short_name = "gemma-3-4b-it"
    with torch.no_grad():
        for name, w in model.named_parameters():          # sharper attention, so that the gate's "all-layer block changes the output" can be seen on a random model
            if "self_attn" in name or "embed_tokens" in name or "lm_head" in name:
                w *= 8
    tp = ML.TextPrompt(ad, S.prompt_of("a", 0, 7, 10))
    draws = [S.key_positions("a", c, tp.spans, 0, 7, 10) for c in S.DRAWS]
    check("draws: span size, inside the question span, disjoint from N and H, deterministic, not all equal",
          all(len(d) == len(tp.spans["H"]) and set(d) <= set(tp.spans["question"]) and not set(d) & set(tp.spans["H"] + tp.spans["N"]) for d in draws)
          and draws == [S.key_positions("a", c, tp.spans, 0, 7, 10) for c in S.DRAWS] and len({tuple(d) for d in draws}) > 1)
    check("real block = H span; intact blocks nothing", S.key_positions("a", "real", tp.spans, 0, 7, 10) == tp.spans["H"] and S.key_positions("a", "intact", tp.spans, 0, 7, 10) is None)
    check("layers: part a all, part b the window", S.layers_of("a", "draw3", "gemma-3-4b-it", 34) == (0, 34) and S.layers_of("b", "real", "gemma-3-4b-it", 34) == (20, 24))
    S.WINDOWS["gemma-3-4b-it"] = (0, 2)                     # the tiny model has 3 layers
    sub = S.keys("b")[:3]
    out, ref = os.path.join(tmp, "out"), os.path.join(tmp, "ref.csv")
    calls = []

    def gen(adapter, ids, st, key_pos=None, max_new=24):
        calls.append(max_new)
        return "01:00"

    with contextlib.redirect_stdout(io.StringIO()):
        r1 = S.run(None, None, "b", out, ref, deadline=time.time() - 1, adapter=ad, key_list=sub, gen=gen)
    check("deadline passed: nothing is run, the part is reported incomplete", r1 == "incomplete" and not calls)
    with contextlib.redirect_stdout(io.StringIO()):
        r2 = S.run(None, None, "b", out, ref, adapter=ad, key_list=sub, gen=gen)
    files = [S.cell_path(out, "gemma-3-4b-it", "b", c) for c in S.CELLS]
    check("one file per cell, 12 cells, 24 new tokens", r2 == "complete" and all(S.cell_complete(f, 3) for f in files) and set(calls) == {24} and len(calls) == 36, str(len(calls)))
    os.remove(files[5])
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        S.run(None, None, "b", out, ref, adapter=ad, key_list=sub, gen=gen)
    check("resume: intact, the real block and the missing draw are run, no other draw", len(calls) == 9 and S.cell_complete(files[5], 3))
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        S.run(None, None, "b", out, ref, adapter=ad, key_list=sub, gen=gen)
    check("nothing left: nothing is run; one stored-reply check per session that ran a draw", not calls and len(S.read_checks(out, "gemma-3-4b-it", "b")) == 2)
    pd.DataFrame([{"model": "gemma-3-4b-it", "part": "b", "cell": c, "lead": l, "N": n, "H": h, "raw": "01:00"} for c in ("intact", "real") for l, n, h in sub]).to_csv(ref, index=False)
    chk = S.compare_stored(ref, out, "gemma-3-4b-it", "b")
    check("stored check: identical and same HH:MM counted; replicates", chk["intact"] == {"of": 3, "identical": 3, "same_hhmm": 3} and chk["replicates"], str(chk))
    d = pd.read_csv(ref)
    d.loc[0, "raw"] = "02:00"
    d.to_csv(ref, index=False)
    check("stored check: below 95% -> not a replication", not S.compare_stored(ref, out, "gemma-3-4b-it", "b")["replicates"])
    check("stored check: no reference file -> None", S.compare_stored(os.path.join(tmp, "none.csv"), out, "gemma-3-4b-it", "b") is None)
    S.WINDOWS["gemma-3-4b-it"] = (20, 24)

C = lambda rb, mc: {"n": 432, "parsed": 432, "role_errors": rb, "leaks": rb, "minute_correct": mc}
c = {"intact": C(100, 200), "real": C(30, 260), **{d: C(100, 200) for d in S.DRAWS}}
c["draw0"] = C(30, 200)
c["draw1"] = C(31, 200)
s = S.summarize_part(c)
check("summary: mean, range, draws reaching the real reduction (equal counts)", s["real_reduction"] == 70 and s["draws_reaching_real"] == 1 and s["role_errors"]["min"] == 30 and s["role_errors"]["max"] == 100
      and abs(s["role_errors"]["mean"] - 86.1) < 1e-9, str(s))
up = lambda k: S.summarize_part({**c, **{d: C(100, 200 + k) for d in S.DRAWS}})
check("criterion: |mean change| < 2 points (8 keys = 1.85 passes, 9 keys = 2.08 does not, either sign)", up(8)["control_criterion_met"] and not up(9)["control_criterion_met"] and not up(-9)["control_criterion_met"])
check("criterion uses the mean over draws, not each draw", S.summarize_part({**c, **{d: C(100, 200 + (20 if i % 2 else -20)) for i, d in enumerate(S.DRAWS)}})["control_criterion_met"])
x = pd.DataFrame([{"raw": "03:35", "N": 3, "H": 7}, {"raw": "03:15", "N": 3, "H": 7}, {"raw": "none", "N": 3, "H": 7}])
check("counts: role errors, leaks, minute correct, parsed", S.cell_counts(x, "a") == {"n": 3, "parsed": 2, "role_errors": 1, "leaks": 1, "minute_correct": 1} and S.cell_counts(x, "b")["minute_correct"] == 1)

with tempfile.TemporaryDirectory() as tmp:
    out, ref = os.path.join(tmp, "out"), os.path.join(tmp, "ref.csv")
    refrows = []
    for part in S.PARTS:
        for m in S.MODELS:
            os.makedirs(os.path.join(out, m), exist_ok=True)
            for cell in S.CELLS:
                fn = (lambda n, h: f"{h:02d}:{(n % 12) * 5:02d}") if cell == "real" else (lambda n, h: f"{h:02d}:{(h % 12) * 5:02d}" if (n + h) % 2 else f"{h:02d}:{(n % 12) * 5:02d}")
                rows = [{"lead": l, "N": n, "H": h, "raw": fn(n, h)} for l, n, h in S.keys(part)]
                pd.DataFrame(rows).to_csv(S.cell_path(out, m, part, cell), index=False)
                if cell in ("intact", "real"):
                    refrows += [{"model": m, "part": part, "cell": cell, **r} for r in rows]
    pd.DataFrame(refrows).to_csv(ref, index=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.analyze(out, ref)
    rep = buf.getvalue()
    check("analysis: both parts, criterion MET, InternVL3-2B statement, files written", rep.count("-> control criterion (< 2) MET") == 6 and "does not change the original confirmatory verdict of InternVL3-2B" in rep
          and os.path.exists(os.path.join(out, "so6_report.txt")) and os.path.exists(os.path.join(out, "so6_summary.csv")), rep[-300:])
    os.remove(S.cell_path(out, "internvl3-2b", "b", "draw9"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.analyze(out, ref)
    check("analysis: a missing draw -> INCOMPLETE, no criterion", "INCOMPLETE (11 of 12 cells)" in buf.getvalue())

if os.path.exists(os.path.join("results", "lw1", "gemma-3-4b-it", "lw1_heldout.csv")):
    with tempfile.TemporaryDirectory() as tmp:
        n = S.make_ref(os.path.join(tmp, "r.csv"))
        check("make_ref from the stored files: 2 parts x 3 models x 2 cells x 432", n == 5184)
        if os.path.exists(S.REF_DEFAULT):
            check("the reference file to upload equals the stored files", open(S.REF_DEFAULT, "rb").read() == open(os.path.join(tmp, "r.csv"), "rb").read())
else:
    print("  [SKIP] stored result files not present (Kaggle): make_ref is checked locally")

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
