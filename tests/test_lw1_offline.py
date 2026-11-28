"""Offline test of LW1 (thirty-ninth entry): lw1.py (prompt assertions, keys, F1 scoring, discovery rule incl. ties, spans and random positions on a tiny random
Gemma3, G15 gate, smoke gate refusing a toy model, run loop with saved key positions, the discovery path) and analysis/analyze_LW1.py on FABRICATED results
(supported / not supported / not evaluable paths; the numbers mean nothing). CPU only.   usage: python tests/test_lw1_offline.py"""
import json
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

import lw1 as LW  # noqa: E402
import test_gemma_e3d_offline as T  # noqa: E402
from text_only_v2 import LEAD_INS  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")


check("prompt assertions (hand clauses byte-identical to cell A, new lead-ins)", LW.check_prompts())
check("432 held-out keys; lead-ins unused before", len(LW.keys()) == 432 and not set(LW.LEADS_HELDOUT) & set(LEAD_INS))
check("held-out prompt text", LW.heldout_prompt(1, 7, 3) == "A clock is described in words. The long minute hand is pointing at the number 7, and the short hour hand is pointing at the number 3. "
      "What time does the clock show? Answer only in HH:MM format.")
s = [LW.score(x, 7, 3) for x in ("03:35", "03:15", "07:15", "03:03", "03:40", "none")]
check("F1 scoring: correct / one-way leak / swap / copy H / other / unparsed",
      [(x["rb"], x["minute_ok"], x["swap"], x["parsed"]) for x in s] == [(False, True, False, True), (True, False, False, True), (True, False, True, True), (True, False, False, True), (False, False, False, True), (False, False, False, False)])
check("F1 exclusion: N = H and H = (N mod 12) x 5 keys are not scored", not LW.score("05:25", 5, 5)["scored"] and not LW.score("05:05", 1, 5)["scored"] and LW.score("05:05", 2, 5)["scored"])
rows = [{"start": a, "end": b, "N": 7, "H": 3, "raw": r} for (a, b), rs in (((0, 4), ["03:15", "03:35"]), ((4, 8), ["03:15", "03:35"]), ((8, 12), ["03:15", "03:15"])) for r in rs]
check("discovery rule: fewest RB, ties -> earliest window", LW.choose_window(rows)[0] == (0, 4))
check("Gemma-4B windows (34 layers): 9 windows, last [32, 34)", LW.windows_for(34) == [(s_, min(s_ + 4, 34)) for s_ in range(0, 34, 4)] and len(LW.windows_for(34)) == 9 and LW.windows_for(34)[-1] == (32, 34))

with tempfile.TemporaryDirectory() as tmp:
    model, proc = T.build_char_gemma(window=1024)
    ad = T.make_ctx(model, proc, os.path.join(tmp, "x")).adapter
    ad.load = lambda model_id=None: None
    import mech_lib as ML
    tp = ML.TextPrompt(ad, LW.heldout_prompt(2, 11, 4))
    rp = LW.rand_positions(tp.spans, len(tp.spans["H"]), 2, 11, 4)
    check("spans found on a held-out prompt; random positions inside the question span, disjoint from N/H, deterministic",
          rp is not None and set(rp) <= set(tp.spans["question"]) and not set(rp) & (set(tp.spans["H"]) | set(tp.spans["N"])) and rp == LW.rand_positions(tp.spans, len(tp.spans["H"]), 2, 11, 4))
    L = len(ad.decoder_layers())
    gok, info = LW.g15_gate(ad, lambda *k: ML.TextPrompt(ad, LW.heldout_prompt(*k)), (0, min(2, L)), smoke=True)
    check("G15 on the tiny model: empty block no-op and hook count = window size", info["empty_block_max_diff_nats"] < 1e-3 and info["hook_count_equals_window"], str(info))
    refused = False
    try:
        LW.run("tiny", None, os.path.join(tmp, "r1"), smoke=True, adapter=ad, window_override=(0, min(2, L)))
    except SystemExit as e:
        refused = "GATE FAILED" in str(e)
    gj = os.path.join(tmp, "r1", ad.short_name, "lw1_gate_smoke.json")
    check("smoke gate refuses a toy model whose replies do not parse; gate file written", refused and os.path.exists(gj) and not json.load(open(gj))["smoke"]["pass"])
    real_gate = LW.g15_gate
    LW.g15_gate = lambda *a, **k: (True, {"note": "bypassed in test"})
    fake = lambda adapter, ids, st, key_pos: "03:15"
    try:
        LW.run("tiny", None, os.path.join(tmp, "r2"), smoke=True, adapter=ad, gen=fake, window_override=(0, min(2, L)))
        h = pd.read_csv(os.path.join(tmp, "r2", ad.short_name, "lw1_heldout_smoke.csv"))
        rw = h[h.cell == "rand_win"]
        check("run loop: 4 cells on held-out keys, key positions saved for every blocked cell",
              set(h.cell) == {"intact", "H_all", "H_win", "rand_win"} and h[h.cell != "intact"].key_pos.notna().all() and (h[h.cell == "intact"].key_pos.isna()).all())
        check("saved random positions equal the rule", all(json.loads(r.key_pos) == LW.rand_positions(ML.TextPrompt(ad, LW.heldout_prompt(r.lead, r.N, r.H)).spans,
                                                                                            len(ML.TextPrompt(ad, LW.heldout_prompt(r.lead, r.N, r.H)).spans["H"]), r.lead, r.N, r.H) for r in rw.itertuples()))
        LW.DISCOVERY_MODELS = (ad.short_name,)
        LW.run("tiny", None, os.path.join(tmp, "r3"), smoke=True, adapter=ad, gen=fake)
        dsc = pd.read_csv(os.path.join(tmp, "r3", ad.short_name, "lw1_discovery_smoke.csv"))
        cfg = json.load(open(os.path.join(tmp, "r3", ad.short_name, "lw1_run_config_smoke.json")))
        check("discovery path: all windows on ORIGINAL prompts, then the rule's window used on held-out prompts",
              set(dsc.prompt_set) == {"original"} and dsc.cell.nunique() == len(LW.windows_for(L)) and tuple(cfg["window"]) == LW.choose_window(dsc.to_dict("records"))[0])
    finally:
        LW.g15_gate = real_gate

    # ---- analysis on fabricated full-size results
    rng = np.random.default_rng(0)
    base = os.path.join(tmp, "lw1")

    def fab(model, p_rb, p_ok, window, disc=None, gate_ok=True):
        d = os.path.join(base, model)
        os.makedirs(d)
        json.dump({"G15": {"pass": gate_ok}, "smoke": {"pass": True, "parsed": "5/5"}}, open(os.path.join(d, "lw1_gate.json"), "w"))
        json.dump({"env": {"CLOCK_DTYPE": "x"}, "window": list(window)}, open(os.path.join(d, "lw1_run_config.json"), "w"))
        rows = []
        for cell in ("intact", "H_all", "H_win", "rand_win"):
            for lead, n, h in LW.keys():
                u = rng.random()
                mm = (h % 12) * 5 if u < p_rb[cell] else ((n % 12) * 5 if u < p_rb[cell] + p_ok[cell] else 59)
                rng_l = (-1, -1) if cell == "intact" else ((0, 36) if cell == "H_all" else window)
                rows.append({"prompt_set": "heldout", "cell": cell, "start": rng_l[0], "end": rng_l[1], "lead": lead, "N": n, "H": h, "key_pos": "", "raw": f"{h:02d}:{mm:02d}"})
        pd.DataFrame(rows).to_csv(os.path.join(d, "lw1_heldout.csv"), index=False)
        if disc:
            pd.DataFrame([{"prompt_set": "original", "cell": f"H_win{a}-{b}", "start": a, "end": b, "lead": 0, "N": 7, "H": 3, "key_pos": "", "raw": r}
                          for (a, b), rs in disc for r in rs]).to_csv(os.path.join(d, "lw1_discovery.csv"), index=False)
    fab("qwen2.5-vl-3b", {"intact": .15, "H_all": .03, "H_win": .05, "rand_win": .15}, {"intact": .6, "H_all": .72, "H_win": .70, "rand_win": .6}, (24, 28))
    fab("internvl3-2b", {"intact": .3, "H_all": .05, "H_win": .25, "rand_win": .3}, {"intact": .5, "H_all": .75, "H_win": .55, "rand_win": .58}, (20, 24))
    fab("gemma-3-4b-it", {"intact": .01, "H_all": .0, "H_win": .0, "rand_win": .01}, {"intact": .5, "H_all": .5, "H_win": .5, "rand_win": .5}, (4, 8),
        disc=[((0, 4), ["03:15", "03:15"]), ((4, 8), ["03:35", "03:35"]), ((8, 12), ["03:35", "03:35"])])
    r = subprocess.run([sys.executable, "analysis/analyze_LW1.py", "--dir", base, "--out", os.path.join(tmp, "rep.txt")], capture_output=True, text=True)
    o = r.stdout
    check("analysis runs", r.returncode == 0, r.stderr[-400:])
    part = lambda a, b: o.split(a + ":")[1].split(b + ":")[0] if b else o.split(a + ":")[1]
    check("fabricated supported model", "=> qwen2.5-vl-3b: SUPPORTED" in o)
    check("fabricated model failing (a) and (c) -> NOT supported", "=> internvl3-2b: NOT supported" in o and "(a)" in part("internvl3-2b", "gemma-3-4b-it"))
    check("fabricated model with RB_intact < 20 -> NOT EVALUABLE; discovery rule consistency reported", "NOT EVALUABLE" in part("gemma-3-4b-it", None) and "consistent" in part("gemma-3-4b-it", None))
    check("summary line (1 of 3 supported -> does not replicate)", "1 of 3 models supported" in o and "does NOT replicate" in o)
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
